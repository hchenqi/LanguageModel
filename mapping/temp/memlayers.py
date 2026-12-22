"""
memlayers.py -- mapping-table modules (PyTorch).  Nothing here depends on the other files of the repo.

    AdaptiveInterp1D   v1  1-D piecewise-linear table that grows where the fit is bad and shrinks where it is not
    PrototypeTable     v2  d-dim nearest-neighbour table (discrete mapping); "literal" and "improved" learning rules
    MemoryLayer        v3-v5  key/value memory that sits inside a network: variable size, readout hard | soft | ste,
                              returns (value, confidence) so that a downstream router can ignore it
    route, calibrate_tau       confidence gate: memory answers if confidence >= tau, otherwise the parallel network does

Conventions
  * the tables have a variable size, so their contents are *buffers*, not nn.Parameters;
    state_dict()/load_state_dict() work for any size (see MemoryLayer._load_from_state_dict)
  * learning rules that are not gradient descent (insert on error, attraction, pruning, drift compensation)
    are explicit methods that the training loop calls; see models.py / tasks for how they are wired
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

INF = float("inf")


# =============================================================================================== helpers
def greedy_remove(cand: torch.Tensor, owner: torch.Tensor, runner_up: torch.Tensor,
                  max_frac: Optional[float] = None, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Pick entries to delete from the candidates, in random order, but never an entry whose owned samples fall back
    on an entry that has already been picked (two entries that cover each other must not vanish together).
    cand (M,) bool;  owner, runner_up (N,) long: nearest and second-nearest entry of every sample."""
    M = cand.numel()
    removed = torch.zeros(M, dtype=torch.bool, device=cand.device)
    ids = torch.nonzero(cand).flatten().cpu()
    if len(ids) == 0:
        return removed
    ids = ids[torch.randperm(len(ids), generator=generator)].tolist()
    order = torch.argsort(owner, stable=True)
    starts = torch.searchsorted(owner[order], torch.arange(M + 1, device=owner.device)).tolist()
    fallback = runner_up[order]
    n = 0
    for j in ids:
        if max_frac is not None and n >= max_frac * M:
            break
        a, b = starts[j], starts[j + 1]
        if n and b > a and removed[fallback[a:b]].any():
            continue
        removed[j] = True
        n += 1
    return removed


def route(conf: torch.Tensor, mem_pred: torch.Tensor, dense_pred: torch.Tensor, tau: float) -> torch.Tensor:
    """confidence gate: the memory answers when conf >= tau, otherwise the parallel network answers"""
    return torch.where(conf >= tau, mem_pred, dense_pred)


@torch.no_grad()
def calibrate_tau(conf, mem_pred, dense_pred, y, grid=None) -> float:
    """pick the threshold that maximises accuracy of the routed system on held-out data (ties -> larger tau)"""
    grid = grid if grid is not None else torch.linspace(0.5, 1.0, 26).tolist() + [1.01]   # 1.01 = never use the memory
    best = (-1.0, 1.01)
    for t in grid:
        a = (route(conf, mem_pred, dense_pred, t) == y).float().mean().item()
        if a > best[0] + 1e-9 or (abs(a - best[0]) <= 1e-9 and t > best[1]):
            best = (a, t)
    return best[1]


# =============================================================================================== v1: 1-D interpolating table
class AdaptiveInterp1D(nn.Module):
    """
    y = piecewise-linear interpolation between the two bracketing knots (constant outside the range).
    forward() is differentiable w.r.t. its input (through the interpolation weights), so the table can sit
    behind a trainable layer; the knot values are trained with a local rule (fit_step), not by autograd.

      fit_step : every knot moves toward the weight-averaged error of the samples it influences
      refine   : split segments whose residual is large (or whose knot values / x-gap differ a lot)
      prune    : drop knots that lie on the chord of their neighbours (after a grace period)
      fit      : loop of the three with a stop rule on the worst held-out segment
    """

    def __init__(self, lo: float = 0.0, hi: float = 1.0, n0: int = 32, y0: float = 0.0,
                 max_entries: int = 5000, knots=None):
        super().__init__()
        x = torch.as_tensor(knots, dtype=torch.float32).clone() if knots is not None else torch.linspace(lo, hi, n0)
        self.register_buffer("x", x)
        self.register_buffer("y", torch.full_like(x, float(y0)))
        self.register_buffer("age", torch.zeros_like(x, dtype=torch.long))   # structural rounds since creation
        self.max_entries = max_entries

    def __len__(self):
        return self.x.numel()

    def _locate(self, xs):
        i = (torch.searchsorted(self.x, xs.contiguous(), right=True) - 1).clamp(0, len(self) - 2)
        t = ((xs - self.x[i]) / (self.x[i + 1] - self.x[i])).clamp(0.0, 1.0)
        return i, t

    def forward(self, xs):
        i, t = self._locate(xs)
        return self.y[i] * (1 - t) + self.y[i + 1] * t

    @torch.no_grad()
    def fit_step(self, xb, yb, lr: float = 0.8, eps: float = 1e-3) -> float:
        n = len(self)
        i, t = self._locate(xb)
        wl, wr = 1 - t, t
        err = self.y[i] * wl + self.y[i + 1] * wr - yb
        num = torch.zeros(n, device=xb.device).index_add_(0, i, wl * err).index_add_(0, i + 1, wr * err)
        den = torch.zeros(n, device=xb.device).index_add_(0, i, wl).index_add_(0, i + 1, wr)
        self.y -= lr * num / (den + eps)
        return err.pow(2).mean().sqrt().item()

    @torch.no_grad()
    def segment_stats(self, xs, ys):
        m = len(self) - 1
        i, _ = self._locate(xs)
        r = self(xs) - ys
        cnt = torch.bincount(i, minlength=m)
        sse = torch.zeros(m, device=xs.device).index_add_(0, i, r * r)
        return cnt, (sse / cnt.clamp_min(1)).sqrt()

    def _set(self, x, y, age):
        self.x, self.y, self.age = x, y, age

    @torch.no_grad()
    def refine(self, xs, ys, tol_ins, dy_max=0.25, dx_max=0.05, dx_min=1e-6, min_cnt=3) -> int:
        self.age += 1
        cnt, rms = self.segment_stats(xs, ys)
        dx, dy = self.x[1:] - self.x[:-1], (self.y[1:] - self.y[:-1]).abs()
        want = (((cnt >= min_cnt) & (rms > tol_ins)) | (dy > dy_max) | (dx > dx_max)) & (dx > 4 * dx_min)
        idx = torch.nonzero(want).flatten()
        room = self.max_entries - len(self)
        if len(idx) > room:
            idx = idx[torch.argsort(rms[idx], descending=True)[:max(room, 0)]]
        if len(idx) == 0:
            return 0
        xn = self.x[idx] + dx[idx] * (0.3 + 0.4 * torch.rand(len(idx), device=xs.device))   # random point inside the segment
        yn = self(xn)                                                                       # lies on the current line
        x = torch.cat([self.x, xn]); y = torch.cat([self.y, yn]); a = torch.cat([self.age, torch.zeros_like(idx)])
        o = torch.argsort(x)
        self._set(x[o], y[o], a[o])
        return len(idx)

    @torch.no_grad()
    def prune(self, xs, ys, tol_rm, tol_ins, grace=3, parity=0, dx_min=1e-6) -> int:
        n = len(self)
        if n < 4:
            return 0
        xl, xm, xr = self.x[:-2], self.x[1:-1], self.x[2:]
        chord = self.y[:-2] + (self.y[2:] - self.y[:-2]) * (xm - xl) / (xr - xl)
        dev = (self.y[1:-1] - chord).abs()
        _, rms = self.segment_stats(xs, ys)
        ok = (dev < tol_rm) & (rms[:-1] < 0.5 * tol_ins) & (rms[1:] < 0.5 * tol_ins)
        ok &= self.age[1:-1] >= grace              # fresh knots are collinear by construction: give them time
        ok &= (torch.arange(1, n - 1, device=xs.device) % 2 == parity)      # never drop two neighbours at once
        keep = torch.ones(n, dtype=torch.bool, device=xs.device)
        keep[1:-1] = ~ok
        close = ((self.x[1:] - self.x[:-1]) < dx_min) & ((self.y[1:] - self.y[:-1]).abs() < tol_rm)   # merge near-duplicates
        j = torch.nonzero(close).flatten() + 1
        keep[j[j < n - 1]] = False
        removed = int((~keep).sum())
        self._set(self.x[keep], self.y[keep], self.age[keep])
        return removed

    @torch.no_grad()
    def fit(self, X, Y, Xv, Yv, steps=4000, batch=20000, struct_every=20, prune_every=3, stop_tol=0.02):
        """grow/prune loop; stops when the worst segment (>=3 held-out samples) has rmse < stop_tol"""
        tol_ins, hist, rnd = 0.5 * stop_tol, [], 0
        for step in range(1, steps + 1):
            b = torch.randint(0, len(X), (min(batch, len(X)),), device=X.device)
            loss = self.fit_step(X[b], Y[b])
            if step % struct_every:
                continue
            rnd += 1
            val = (self(Xv) - Yv).pow(2).mean().sqrt().item()
            vc, vr = self.segment_stats(Xv, Yv)
            worst = vr[vc >= 3].max().item() if (vc >= 3).any() else INF
            hist.append((step, loss, val, len(self)))
            if worst < stop_tol:
                break
            self.refine(X, Y, tol_ins)
            if rnd % prune_every == 0:
                self.prune(X, Y, tol_rm=0.1 * stop_tol, tol_ins=tol_ins, grace=3, parity=rnd % 2)
        return hist, step


# =============================================================================================== v2: d-dim discrete table
class PrototypeTable(nn.Module):
    """
    Discrete mapping x -> value of the nearest stored key (no interpolation), for regression-style values.

    'literal' rules (the original design):  the k nearest keys move toward x and their values toward y, closer ones faster;
                                              split an entry whose samples disagree; merge entries that are close in key and value
    'improved' rules (error-gated):          nudge the winner only if it already predicts the sample within tau,
                                              otherwise store the sample itself; drop entries that their runner-up makes redundant
    """

    def __init__(self, key_dim: int = 1, value_dim: int = 1, max_entries: Optional[int] = None):
        super().__init__()
        self.register_buffer("keys", torch.zeros(0, key_dim))
        self.register_buffer("values", torch.zeros(0, value_dim))
        self.max_entries = max_entries

    def __len__(self):
        return self.keys.shape[0]

    def reset(self, keys, values):
        self.keys, self.values = keys.clone(), values.clone()

    @torch.no_grad()
    def nearest(self, x, k=2, chunk=4096):
        k = min(k, len(self))
        D, I = [], []
        for i in range(0, len(x), chunk):
            d, j = torch.cdist(x[i:i + chunk], self.keys).topk(k, dim=1, largest=False)
            D.append(d); I.append(j)
        return torch.cat(D), torch.cat(I)

    @torch.no_grad()
    def forward(self, x):
        return self.values[self.nearest(x, 1)[1][:, 0]]

    def _add(self, k, v):
        self.keys = torch.cat([self.keys, k]); self.values = torch.cat([self.values, v])

    def _drop(self, removed):
        self.keys, self.values = self.keys[~removed], self.values[~removed]

    # ---- literal design
    @torch.no_grad()
    def literal_step(self, xb, yb, k: int = 2, lr: float = 0.5):
        M, d = len(self), xb.shape[1]
        dist, idx = self.nearest(xb, 2)
        if k == 1:
            w = torch.stack([torch.ones_like(dist[:, 0]), torch.zeros_like(dist[:, 0])], 1)
        else:
            w = dist.flip(1) / (dist.sum(1, keepdim=True) + 1e-12)           # the closer neighbour gets the larger weight
        flat = idx.reshape(-1)
        den = torch.zeros(M, 1, device=xb.device).index_add_(0, flat, w.reshape(-1, 1))
        gx = torch.zeros_like(self.keys).index_add_(0, flat, (w.unsqueeze(-1) * (xb.unsqueeze(1) - self.keys[idx])).reshape(-1, d))
        gy = torch.zeros_like(self.values).index_add_(0, flat, (w.unsqueeze(-1) * (yb.unsqueeze(1) - self.values[idx])).reshape(-1, yb.shape[1]))
        self.keys += lr * gx / (den + 1.0)
        self.values += lr * gy / (den + 1.0)

    @torch.no_grad()
    def literal_split(self, X, Y, split_var: float, n_extra: int = 2) -> int:
        """add random copies next to an entry whose samples pull its value in different directions"""
        M, d = len(self), X.shape[1]
        o = self.nearest(X, 1)[1][:, 0]
        n = torch.bincount(o, minlength=M).float()
        mean = torch.zeros_like(self.values).index_add_(0, o, Y) / n.clamp_min(1).unsqueeze(1)
        var = torch.zeros(M, device=X.device).index_add_(0, o, (Y - mean[o]).pow(2).sum(1)) / n.clamp_min(1)
        sp = torch.nonzero((n >= 2) & (var > split_var)).flatten()
        room = ((self.max_entries or 10 ** 9) - M) // n_extra
        if len(sp) > room:
            sp = sp[torch.randperm(len(sp), device=sp.device)[:max(room, 0)]]
        if len(sp) == 0:
            return 0
        D = torch.cdist(self.keys[sp], self.keys)
        D[torch.arange(len(sp)), sp] = INF
        half = 0.5 * D.min(1).values                                          # half-distance to the nearest other entry
        jitter = (torch.rand(len(sp), n_extra, d, device=X.device) * 2 - 1) * half[:, None, None]
        self._add((self.keys[sp].unsqueeze(1) + jitter).reshape(-1, d), self.values[sp].repeat_interleave(n_extra, 0))
        return len(sp)

    @torch.no_grad()
    def literal_merge(self, tol_x: float, tol_y: float) -> int:
        """merge mutual nearest neighbours whose keys AND values are both close"""
        M = len(self)
        if M < 4:
            return 0
        D = torch.cdist(self.keys, self.keys); D.fill_diagonal_(INF)
        nd, ni = D.min(1)
        ar = torch.arange(M, device=D.device)
        ok = (ni[ni] == ar) & (ar < ni) & (nd < tol_x) & ((self.values - self.values[ni]).abs().amax(1) < tol_y)
        i = torch.nonzero(ok).flatten()
        if len(i) == 0:
            return 0
        j = ni[i]
        self.keys[i] = 0.5 * (self.keys[i] + self.keys[j]); self.values[i] = 0.5 * (self.values[i] + self.values[j])
        removed = torch.zeros(M, dtype=torch.bool, device=D.device); removed[j] = True
        self._drop(removed)
        return len(i)

    # ---- improved design
    @torch.no_grad()
    def improved_step(self, xb, yb, tau: float, lr: float = 0.3, dx_min: float = 1e-12) -> int:
        """returns the number of entries inserted"""
        M = len(self)
        dist, idx = self.nearest(xb, 1)
        o = idx[:, 0]
        err = yb - self.values[o]
        score = err.abs().amax(1)
        bad = score > tau
        g = ~bad
        if g.any():                                                           # agree -> refine the winner
            cnt = torch.bincount(o[g], minlength=M).float().unsqueeze(1)
            self.keys += lr * torch.zeros_like(self.keys).index_add_(0, o[g], xb[g] - self.keys[o[g]]) / (cnt + 1)
            self.values += lr * torch.zeros_like(self.values).index_add_(0, o[g], err[g]) / (cnt + 1)
        ib = torch.nonzero(bad).flatten()
        if len(ib) == 0:
            return 0
        ib = ib[torch.argsort(score[ib], descending=True)]                    # disagree -> store the worst sample of each cell
        oi, pos = o[ib], torch.arange(len(ib), device=xb.device)
        first = torch.full((M,), len(ib), device=xb.device).scatter_reduce(0, oi, pos, "amin")
        ib = ib[first[oi] == pos]
        dup = (xb[ib] - self.keys[o[ib]]).norm(dim=1) < dx_min
        self.values[o[ib][dup]] = yb[ib][dup]
        ins = ib[~dup]
        ins = ins[torch.randperm(len(ins), device=ins.device)][:max((self.max_entries or 10 ** 9) - M, 0)]
        if len(ins):
            self._add(xb[ins], yb[ins])
        return len(ins)

    @torch.no_grad()
    def prune_redundant(self, X, Y, tol: float, generator=None) -> int:
        """drop entries whose runner-up already predicts all their samples within tol (error-bounded merge)"""
        M = len(self)
        if M < 4:
            return 0
        _, idx = self.nearest(X, 2)
        o, r2 = idx[:, 0], idx[:, 1]
        alt = (Y - self.values[r2]).abs().amax(1)
        worst = torch.zeros(M, device=X.device).scatter_reduce(0, o, alt, "amax")
        removed = greedy_remove(worst <= tol, o, r2, None, generator)
        self._drop(removed)
        return int(removed.sum())


# =============================================================================================== v3-v5: memory layer
class MemOut(NamedTuple):
    value: torch.Tensor     # (B, value_dim)  zeros if the memory is empty
    conf: torch.Tensor      # (B,) cosine similarity of the nearest key; -1 when the memory is empty ("no answer")
    idx: torch.Tensor       # (B,) nearest entry; -1 when the memory is empty


class MemoryLayer(nn.Module):
    """
    Key/value memory with a variable number of entries, usable as a layer inside any network.

        out = layer(z)          z: (B, key_dim) query (normalised inside)  ->  MemOut(value, conf, idx)

    readout
        'hard' : value of the nearest key.  No gradient reaches z (the lookup cuts the graph).
        'soft' : softmax(sim/T)-weighted mix of the k nearest values (the interpolating design); dz and d(values) flow.
        'ste'  : forward = nearest value, backward = the soft path (straight-through).

    values are trained by SGD *through the loss*:  loss.backward(); layer.apply_value_grads(batch_size)
    everything else is an explicit local rule:     write / overwrite / attract / insert_errors / prune / refresh_keys

    Typical training step (see models.MemoryNet):
        out = layer(z);  loss = CE(head(out.value));  loss.backward();  optimizer.step()
        layer.apply_value_grads(B)                       # values (before any structural change)
        layer.attract(z, out.idx, correct)               # keys follow the samples they already serve
        layer.insert_errors(z, wrong, score, value_fn, anchors=x)    # grow on error
        layer.refresh_keys(embed_fn)                     # every few steps: compensate drift of the upstream network
        layer.prune(Z, y, logits_fn, ...)                # every epoch: shrink on evidence
    """

    def __init__(self, key_dim: int, value_dim: int, readout: str = "soft", k: int = 8, temperature: float = 0.07,
                 max_entries: Optional[int] = None, lr_value: float = 0.1, attract_rate: float = 0.1,
                 overwrite_sim: Optional[float] = None):
        super().__init__()
        assert readout in ("hard", "soft", "ste")
        self.key_dim, self.value_dim, self.readout, self.k, self.temperature = key_dim, value_dim, readout, k, temperature
        self.max_entries, self.lr_value, self.attract_rate, self.overwrite_sim = max_entries, lr_value, attract_rate, overwrite_sim
        self.register_buffer("keys", torch.zeros(0, key_dim))          # unit vectors
        self.register_buffer("values", torch.zeros(0, value_dim))
        self.register_buffer("anchor_emb", torch.zeros(0, key_dim))    # embedding of each anchor at its last refresh
        self.register_buffer("anchors", torch.zeros(0))                # raw inputs the entries were created from (for drift)
        self._leaf: Optional[torch.Tensor] = None
        self._skip = 0

    def __len__(self):
        return self.keys.shape[0]

    def extra_repr(self):
        return f"key_dim={self.key_dim}, value_dim={self.value_dim}, readout={self.readout}, entries={len(self)}"

    # ---- read
    def _values_leaf(self):
        if self.training and torch.is_grad_enabled() and len(self):
            self._leaf = self.values.detach().requires_grad_(True)       # shares storage with the buffer
            return self._leaf
        self._leaf = None
        return self.values

    def forward(self, z: torch.Tensor) -> MemOut:
        B, M = z.shape[0], len(self)
        if M == 0:
            return MemOut(z.new_zeros(B, self.value_dim), z.new_full((B,), -1.0),
                          torch.full((B,), -1, dtype=torch.long, device=z.device))
        q = F.normalize(z, dim=-1)
        top_sim, top_idx = (q @ self.keys.t()).topk(1 if self.readout == "hard" else min(self.k, M), dim=1)
        vals, nearest = self._values_leaf(), top_idx[:, 0]
        if self.readout == "hard":
            v = vals[nearest]
        else:
            p = torch.softmax(top_sim / self.temperature, dim=1).unsqueeze(-1)
            if self.readout == "soft":
                v = (p * vals[top_idx]).sum(1)
            else:                                                       # ste: hard forward, soft backward
                v_soft = (p * vals.detach()[top_idx]).sum(1)
                v = vals[nearest] + (v_soft - v_soft.detach())
        return MemOut(v, top_sim[:, 0].detach(), nearest)

    @torch.no_grad()
    def apply_value_grads(self, batch_size: int):
        """SGD step on the values with the gradient of the *summed* loss (call after loss.backward())"""
        if self._leaf is not None and self._leaf.grad is not None:
            self.values.add_(self._leaf.grad, alpha=-self.lr_value * batch_size)
        self._leaf = None

    # ---- write
    @torch.no_grad()
    def write(self, keys, values, anchors=None):
        keys = F.normalize(keys.detach(), dim=-1)
        if self.max_entries is not None:
            room = self.max_entries - len(self)
            if room <= 0:
                return 0
            keys, values = keys[:room], values[:room]
            anchors = anchors[:room] if anchors is not None else None
        self.keys = torch.cat([self.keys, keys])
        self.values = torch.cat([self.values, values.detach()])
        self.anchor_emb = torch.cat([self.anchor_emb, keys])
        if anchors is not None:
            a = anchors.detach()
            self.anchors = a.clone() if self.anchors.numel() == 0 else torch.cat([self.anchors, a])
        return len(keys)

    @torch.no_grad()
    def overwrite(self, j, key, value, anchor=None):
        k = F.normalize(key, dim=-1)
        self.keys[j], self.values[j], self.anchor_emb[j] = k, value, k
        if anchor is not None and self.anchors.numel():
            self.anchors[j] = anchor

    @torch.no_grad()
    def attract(self, z, idx, mask, rate: Optional[float] = None):
        """gated attraction: keys[j] moves toward the mean query among the samples (mask) that j owns"""
        if len(self) == 0 or not mask.any():
            return
        q, j = F.normalize(z[mask], dim=-1), idx[mask]
        acc = torch.zeros_like(self.keys).index_add_(0, j, q - self.keys[j])
        cnt = torch.zeros(len(self), device=z.device).index_add_(0, j, torch.ones(len(j), device=z.device))
        t = cnt > 0
        self.keys[t] = F.normalize(self.keys[t] + (rate or self.attract_rate) * acc[t] / cnt[t].unsqueeze(1), dim=-1)

    @torch.no_grad()
    def insert_errors(self, z, wrong, score, value_fn: Callable[[torch.Tensor], torch.Tensor], anchors=None,
                      max_new: int = 6, dedup_sim: float = 0.97) -> int:
        """store up to max_new of the samples flagged `wrong`, lowest `score` first (e.g. probability of the true class);
        near-duplicates inside the batch are skipped; value_fn(batch_indices) -> values for the new entries"""
        cand = torch.nonzero(wrong).flatten()
        if len(cand) == 0:
            return 0
        q = F.normalize(z, dim=-1)
        chosen = []
        for c in cand[torch.argsort(score[cand])].tolist():
            if len(chosen) >= max_new:
                break
            if chosen and (q[chosen] @ q[c]).max() > dedup_sim:
                continue
            chosen.append(c)
        sel = torch.tensor(chosen, device=z.device)
        keys_new, vnew = q[sel], value_fn(sel)
        anc = anchors[sel] if anchors is not None else None
        if self.overwrite_sim is not None and len(self):                  # same key already stored -> overwrite it (edits)
            best, nb = (keys_new @ self.keys.t()).max(1)
            dup = best > self.overwrite_sim
            for a, j in zip(torch.nonzero(dup).flatten().tolist(), nb[dup].tolist()):
                self.overwrite(j, keys_new[a], vnew[a], anc[a] if anc is not None else None)
            keep = ~dup
            keys_new, vnew = keys_new[keep], vnew[keep]
            anc = anc[keep] if anc is not None else None
            if len(keys_new) == 0:
                return 0
        return self.write(keys_new, vnew, anc)

    # ---- drift: the upstream network changes, so the stored keys must follow
    @torch.no_grad()
    def refresh_keys(self, embed_fn: Callable[[torch.Tensor], torch.Tensor], mode: str = "shift", chunk: int = 4096):
        """re-embed the stored raw anchors with the current upstream network.
        mode 'shift'  : keys += new_embedding - old_embedding   (keeps what attraction has learned)
        mode 'replace': keys  = new_embedding"""
        if len(self) == 0 or self.anchors.numel() == 0:
            return
        new = torch.cat([F.normalize(embed_fn(self.anchors[i:i + chunk]), dim=-1) for i in range(0, len(self), chunk)])
        self.keys = new if mode == "replace" else F.normalize(self.keys + (new - self.anchor_emb), dim=-1)
        self.anchor_emb = new

    # ---- shrink
    def _snapshot(self):
        return tuple(t.clone() for t in (self.keys, self.values, self.anchor_emb, self.anchors))

    def _restore(self, s):
        self.keys, self.values, self.anchor_emb, self.anchors = s

    def _drop(self, removed):
        keep = ~removed
        self.keys, self.values, self.anchor_emb = self.keys[keep], self.values[keep], self.anchor_emb[keep]
        if self.anchors.numel():
            self.anchors = self.anchors[keep]

    @torch.no_grad()
    def _stats(self, Z, y, logits_fn, dense_ok, chunk, need_now):
        N = len(Z)
        o = torch.empty(N, dtype=torch.long, device=Z.device); r2 = torch.empty_like(o)
        ok2 = torch.empty(N, dtype=torch.bool, device=Z.device); okn = torch.zeros_like(ok2)
        chunk = max(64, min(chunk, 6_000_000 // max(len(self), 1)))
        for i in range(0, N, chunk):
            sl = slice(i, i + chunk)
            top = (F.normalize(Z[sl], dim=-1) @ self.keys.t()).topk(2, dim=1).indices
            o[sl], r2[sl] = top[:, 0], top[:, 1]
            ok = logits_fn(self.values[top[:, 1]], sl).argmax(1) == y[sl]          # right with the runner-up instead?
            if dense_ok is not None:
                ok |= dense_ok[sl]                                                    # or right with the parallel net alone?
            ok2[sl] = ok
            if need_now:
                okn[sl] = logits_fn(self(Z[sl]).value, sl).argmax(1) == y[sl]
        return o, r2, ok2, okn

    @torch.no_grad()
    def prune(self, Z, y, logits_fn: Callable, dense_ok=None, max_frac: float = 0.15, min_support: int = 1,
              prune_dead: bool = True, acc_fn: Optional[Callable[[], float]] = None, chunk: int = 2048, generator=None) -> int:
        """
        Z (N, key_dim) current embeddings of the training set, y (N,) targets,
        logits_fn(values, sl) -> logits for the samples Z[sl] if their memory value were `values`,
        dense_ok (N,) optional: the parallel network alone is already right.
          (1) redundancy : remove an entry if, without it, its runner-up (or the parallel net) is right for every sample it owns.
                           Skipped entries that own no sample unless prune_dead (only valid for a stationary stream).
                           If acc_fn() drops by > 0.5 pt the removal is undone and retried after 2 calls.
          (2) support    : (min_support > 1) remove entries needed by fewer than min_support training samples.
        returns the number of removed entries."""
        removed_total = 0
        if len(self) >= 3 and self._skip == 0:
            o, r2, ok2, _ = self._stats(Z, y, logits_fn, dense_ok, chunk, need_now=False)
            M = len(self)
            owned, bad = torch.bincount(o, minlength=M), torch.bincount(o[~ok2], minlength=M)
            rem = greedy_remove((bad == 0) & ((owned > 0) | prune_dead), o, r2, max_frac, generator)
            if rem.any():
                before, snap = (acc_fn() if acc_fn else None), self._snapshot()
                self._drop(rem)
                if acc_fn is not None and acc_fn() < before - 0.005:
                    self._restore(snap); self._skip = 2
                else:
                    removed_total += int(rem.sum())
        elif self._skip > 0:
            self._skip -= 1
        if min_support > 1 and len(self) > 15:
            o, r2, ok2, okn = self._stats(Z, y, logits_fn, dense_ok, chunk, need_now=True)
            util = torch.bincount(o[okn & ~ok2], minlength=len(self))             # samples that need this entry
            rem = greedy_remove(util < min_support, o, r2, None, generator)
            self._drop(rem)
            removed_total += int(rem.sum())
        return removed_total

    # ---- variable-size state_dict
    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for name in ("keys", "values", "anchor_emb", "anchors"):
            if prefix + name in state_dict:
                setattr(self, name, torch.zeros_like(state_dict[prefix + name]))    # resize to the saved size
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
