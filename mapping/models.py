"""
models.py -- network architectures built from memlayers.py.   Every model implements the small `Learner` interface that
common.fit() drives, so that the plain networks, the memory networks and the gated network share one training loop.

    PlainMLP          dense baseline
    MemoryNet         encoder -> MemoryLayer -> head, optionally with a parallel dense path
                        mode  'hard_none' | 'hard_aux' | 'ste' | 'soft'      (how gradient gets through the lookup)
                        dense False = memory in series (T3, T4, T6)      True = parallel / residual (T5)
    GatedMemoryNet    plain MLP + memory tapped from a hidden layer; memory answers only when confident (T5)
    KnnLM             frozen plain MLP + append-only store of every training embedding (baseline)
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from memlayers import MemoryLayer, calibrate_tau, route


# ------------------------------------------------------------------------------------------------ interface
class Learner(nn.Module):
    """what common.fit() needs.  Subclasses override only what they use."""
    epoch = 0

    def loss(self, xb, yb) -> torch.Tensor:                     # forward + loss (backward is done by the caller)
        raise NotImplementedError

    def after_backward(self, xb, yb):                           # local (non-gradient) rules, after optimizer.step()
        pass

    def end_epoch(self, X, y, epoch):                           # structural updates, e.g. pruning
        pass

    def init_memory(self, X, y):
        pass

    @torch.no_grad()
    def predict(self, X, chunk: int = 4096):
        return torch.cat([self.logits(X[i:i + chunk]).argmax(1) for i in range(0, len(X), chunk)])

    def logits(self, x):
        raise NotImplementedError

    def n_entries(self) -> int:
        return 0

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ------------------------------------------------------------------------------------------------ dense baseline
class PlainMLP(Learner):
    def __init__(self, dims: Sequence[int]):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, return_hidden: bool = False):
        hs, a = [], x
        for i, l in enumerate(self.layers):
            a = l(a)
            if i < len(self.layers) - 1:
                a = F.relu(a)
                hs.append(a)
        return (a, hs) if return_hidden else a

    logits = forward

    def loss(self, xb, yb):
        return F.cross_entropy(self(xb), yb)


# ------------------------------------------------------------------------------------------------ memory in the network
class MemoryNet(Learner):
    """
        x -> encoder -> z (unit vector) -> MemoryLayer -> value -> head -> logits  [+ dense_head(z) if dense]

    mode      what the encoder is trained by
      hard_none  nothing from the memory path (gradient is cut by the lookup)   -> encoder stays random
      hard_aux   an auxiliary linear classifier on z
      ste        straight-through gradient of the soft readout
      soft       the interpolating readout, fully differentiable
    dense     parallel dense path: logits = head(memory(z)) + dense_head(z); memory then only has to store what the dense path misses
    drift     keys follow their anchors when the encoder changes (MemoryLayer.refresh_keys)
    grow      False = fixed-size memory (init_n random training samples, no insertion, no pruning)
    """

    def __init__(self, d_in: int, ncls: int, mode: str = "soft", dense: bool = False, drift: bool = False,
                 grow: bool = True, hidden: int = 128, key_dim: int = 16, value_dim: int = 16, k: int = 8,
                 temperature: float = 0.07, lr_value: float = 0.1, attract_rate: float = 0.1,
                 max_entries: int | None = None, ins_start: int = 0, ins_max: int = 6, prune_start: int = 4,
                 prune_dead: bool = True, min_support: int = 1, overwrite_sim: float | None = None,
                 init_n: int | None = None, drift_every: int = 5):
        super().__init__()
        assert mode in ("hard_none", "hard_aux", "ste", "soft")
        readout = {"hard_none": "hard", "hard_aux": "hard", "ste": "ste", "soft": "soft"}[mode]
        self.encoder = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, key_dim))
        self.memory = MemoryLayer(key_dim, value_dim, readout, k, temperature, max_entries, lr_value, attract_rate, overwrite_sim)
        self.head = nn.Linear(value_dim, ncls)
        self.dense_head = nn.Linear(key_dim, ncls) if dense else None
        self.aux_head = nn.Linear(key_dim, ncls) if mode == "hard_aux" else None
        self.mode, self.ncls, self.drift, self.grow, self.drift_every = mode, ncls, drift, grow, drift_every
        self.ins_start, self.ins_max, self.prune_start, self.prune_dead = ins_start, ins_max, prune_start, prune_dead
        self.min_support, self.init_n, self._steps, self._c = min_support, init_n, 0, {}

    # ---- forward
    def encode(self, x):
        return F.normalize(self.encoder(x), dim=-1)

    def _dense(self, z):
        return self.dense_head(z) if self.dense_head is not None else None

    def logits(self, x):
        z = self.encode(x)
        d = self._dense(z)
        out = self.head(self.memory(z).value)
        return out if d is None else out + d

    def loss(self, xb, yb):
        z = self.encode(xb)
        out = self.memory(z)
        d = self._dense(z)
        logits = self.head(out.value) + (0.0 if d is None else d)
        loss = F.cross_entropy(logits, yb)
        if self.aux_head is not None:
            loss = loss + F.cross_entropy(self.aux_head(z), yb)
        self._c = dict(z=z.detach(), out=out, logits=logits.detach(), dense=None if d is None else d.detach())
        return loss

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad_(False)

    # ---- local rules
    def _value_for(self, z, y, dense_logits, s: float = 5.0):
        """memory value that makes the whole network output logits s*onehot(y) for this z (pseudo-inverse of the head)"""
        tgt = -self.head.bias.detach().expand(len(z), -1).clone()
        if dense_logits is not None:
            tgt = tgt - dense_logits
        tgt[torch.arange(len(z)), y] += s
        return tgt @ torch.linalg.pinv(self.head.weight.detach().T)

    @torch.no_grad()
    def after_backward(self, xb, yb):
        c = self._c
        self.memory.apply_value_grads(len(xb))
        correct = c["logits"].argmax(1) == yb
        self.memory.attract(c["z"], c["out"].idx, correct)
        if self.grow and self.epoch >= self.ins_start:
            score = c["logits"].softmax(1).gather(1, yb[:, None]).squeeze(1)
            dl = c["dense"]
            self.memory.insert_errors(c["z"], ~correct, score,
                                      lambda sel: self._value_for(c["z"][sel], yb[sel], None if dl is None else dl[sel]),
                                      anchors=xb, max_new=self.ins_max)
        self._steps += 1
        if self.drift and self._steps % self.drift_every == 0:
            self.memory.refresh_keys(self.encode)

    @torch.no_grad()
    def init_memory(self, X, y):
        if self.init_n is not None:
            sel = torch.randperm(len(X), device=X.device)[:self.init_n]
        else:                                                         # one random sample per class
            sel = torch.stack([(y == c).nonzero().flatten()[torch.randint(int((y == c).sum()), (1,))][0] for c in y.unique()])
        z = self.encode(X[sel])
        self.memory.write(z, self._value_for(z, y[sel], self._dense(z)), anchors=X[sel])

    @torch.no_grad()
    def _encode_all(self, X, chunk: int = 4096):
        return torch.cat([self.encode(X[i:i + chunk]) for i in range(0, len(X), chunk)])

    @torch.no_grad()
    def end_epoch(self, X, y, epoch):
        if not self.grow or epoch < self.prune_start or len(self.memory) <= 15:
            return
        Z = self._encode_all(X)
        dl = self._dense(Z)
        self.memory.prune(
            Z, y, lambda v, sl: self.head(v) + (0.0 if dl is None else dl[sl]),
            dense_ok=None if dl is None else dl.argmax(1) == y, min_support=self.min_support, prune_dead=self.prune_dead,
            acc_fn=lambda: (self.predict(X) == y).float().mean().item())

    @torch.no_grad()
    def predict(self, X, chunk: int = 2048):
        chunk = max(64, min(chunk, 6_000_000 // max(len(self.memory), 1)))
        return torch.cat([self.logits(X[i:i + chunk]).argmax(1) for i in range(0, len(X), chunk)])

    def n_entries(self):
        return len(self.memory)

    def n_params(self):
        return super().n_params() + len(self.memory) * (self.memory.key_dim + self.memory.value_dim)


# ------------------------------------------------------------------------------------------------ gated memory + parallel network
class GatedMemoryNet(Learner):
    """
        x -> dense MLP -> prediction                                   (always available)
              |
              +-- tap: hidden layer `tap`, L2-normalised = key  ->  MemoryLayer(hard)  ->  (label, confidence)

    inference: memory answers if confidence >= tau, otherwise it abstains and the dense network answers.
    training : samples that the memory answers confidently do not train the dense network (gate=True), so exceptions stop
               competing with the rule for the dense weights; a sample the whole system gets wrong is stored.
    drift    : keys are recomputed from the stored raw anchors every `refresh_every` steps.
    """

    def __init__(self, dims: Sequence[int], tap: int = 1, tau_train: float = 0.92, gate: bool = True, ins_start: int = 0,
                 ins_max: int = 6, refresh_every: int = 20, label_scale: float = 5.0, max_entries: int | None = None):
        super().__init__()
        self.dense, self.tap, self.ncls = PlainMLP(dims), tap, dims[-1]
        self.memory = MemoryLayer(dims[tap], self.ncls, readout="hard", max_entries=max_entries)
        self.tau_train, self.tau, self.gate = tau_train, tau_train, gate
        self.ins_start, self.ins_max, self.refresh_every, self.label_scale = ins_start, ins_max, refresh_every, label_scale
        self._steps, self._c = 0, {}

    def _hidden(self, x):
        logits, hs = self.dense(x, return_hidden=True)
        return logits, F.normalize(hs[self.tap - 1], dim=-1)

    def loss(self, xb, yb):
        logits, h = self._hidden(xb)
        routed = torch.zeros(len(xb), dtype=torch.bool, device=xb.device)
        with torch.no_grad():
            out = self.memory(h)
            if self.gate and self.epoch >= self.ins_start and len(self.memory):
                routed = out.conf >= self.tau_train
        ce = F.cross_entropy(logits, yb, reduction="none")
        self._c = dict(h=h.detach(), logits=logits.detach(), routed=routed, mem_pred=out.value.argmax(1))
        return (ce * (~routed).float()).sum() / len(xb)           # memory-answered samples give the dense net no gradient

    @torch.no_grad()
    def after_backward(self, xb, yb):
        c = self._c
        if self.epoch >= self.ins_start:
            pred = torch.where(c["routed"], c["mem_pred"], c["logits"].argmax(1))
            score = c["logits"].softmax(1).gather(1, yb[:, None]).squeeze(1)
            self.memory.insert_errors(c["h"], pred != yb, score,
                                      lambda sel: self.label_scale * F.one_hot(yb[sel], self.ncls).float(),
                                      anchors=xb, max_new=self.ins_max)
        self._steps += 1
        if self._steps % self.refresh_every == 0:
            self.memory.refresh_keys(lambda a: self.dense(a, return_hidden=True)[1][self.tap - 1], mode="replace")

    @torch.no_grad()
    def parts(self, X, chunk: int = 2000):
        """dense prediction, memory prediction, memory confidence (-1 = memory empty, i.e. 'no answer')"""
        dp, mp, cf = [], [], []
        for i in range(0, len(X), chunk):
            logits, h = self._hidden(X[i:i + chunk])
            out = self.memory(h)
            dp.append(logits.argmax(1)); mp.append(out.value.argmax(1)); cf.append(out.conf)
        return torch.cat(dp), torch.cat(mp), torch.cat(cf)

    @torch.no_grad()
    def predict(self, X, tau: float | None = None):
        dp, mp, cf = self.parts(X)
        return route(cf, mp, dp, self.tau if tau is None else tau)

    def logits(self, x):
        raise NotImplementedError("use predict()/parts(): the output is a routed label, not logits")

    @torch.no_grad()
    def calibrate(self, Xva, yva):
        self.tau = calibrate_tau(*self.parts(Xva)[::-1][::-1][::-1][::-1], yva) if False else calibrate_tau(
            self.parts(Xva)[2], self.parts(Xva)[1], self.parts(Xva)[0], yva)
        return self.tau

    def n_entries(self):
        return len(self.memory)

    def n_params(self):
        return super().n_params() + len(self.memory) * (self.memory.key_dim + 1)


# ------------------------------------------------------------------------------------------------ kNN-LM style baseline
class KnnLM:
    """frozen PlainMLP + store of (penultimate embedding, label);  p = lam * p_knn + (1 - lam) * p_dense
    lam and the kernel temperature are tuned on a held-out set.  New facts are appended (the store is never edited)."""

    def __init__(self, net: PlainMLP, k: int = 8):
        self.net, self.k, self.ncls = net.eval(), k, net.layers[-1].out_features

    @torch.no_grad()
    def _emb(self, X):
        return self.net(X, return_hidden=True)[1][-1]

    @torch.no_grad()
    def store(self, X, y):
        self.E, self.y = self._emb(X), y.clone()

    @torch.no_grad()
    def append(self, X, y):
        self.E, self.y = torch.cat([self.E, self._emb(X)]), torch.cat([self.y, y])

    @torch.no_grad()
    def _nbrs(self, X, chunk: int = 1000):
        E = self._emb(X)
        D, L = [], []
        for i in range(0, len(E), chunk):
            d, j = torch.cdist(E[i:i + chunk], self.E).pow(2).topk(self.k, dim=1, largest=False)
            D.append(d); L.append(self.y[j])
        return torch.cat(D), torch.cat(L)

    @torch.no_grad()
    def _probs(self, X, lam, T, nb):
        D, L = nb
        p_knn = torch.zeros(len(X), self.ncls, device=X.device).scatter_add_(1, L, torch.softmax(-D / T, 1))
        return lam * p_knn + (1 - lam) * torch.softmax(self.net(X), 1)

    @torch.no_grad()
    def tune(self, Xva, yva):
        nb = self._nbrs(Xva)
        med = nb[0].min(1).values.median().item() + 1e-9
        best = (-1.0, 0.5, med)
        for c in (0.1, 0.3, 1.0, 3.0):
            for lam in (0.2, 0.4, 0.6, 0.8, 0.95):
                a = (self._probs(Xva, lam, c * med, nb).argmax(1) == yva).float().mean().item()
                if a > best[0]:
                    best = (a, lam, c * med)
        _, self.lam, self.T = best

    @torch.no_grad()
    def predict(self, X):
        return self._probs(X, self.lam, self.T, self._nbrs(X)).argmax(1)

    def n_entries(self):
        return len(self.y)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters()) + len(self.y) * self.E.shape[1]
