#!/usr/bin/env python3
"""
A dynamic memory layer inside a neural network (pure NumPy, hand-written backprop).

    x --[encoder MLP, L2-normalised]--> z --[MEMORY LAYER: keys K, values V, grows/shrinks]--> v --[linear head]--> logits

Memory layer read-out modes (the question: how does gradient get through a lookup?)
    hard_none : nearest entry only; gradient cut off -> encoder gets NO signal (random features)
    hard_aux  : nearest entry only; encoder trained by an auxiliary linear classifier on z
    ste       : nearest entry forward, soft-interpolation gradient backward (straight-through)
    soft      : your ORIGINAL design: interpolate the k nearest entries, fully differentiable

Memory-side rules (same for all modes, local, non-gradient):
    keys   : gated attraction  K_j += eta (z - K_j)   when the winner j classifies the sample correctly
    values : SGD on the loss (the only gradient the layer itself receives)
    grow   : misclassified sample -> store it (key = z, anchor = x, value = pinv(head) @ target logits)
    shrink : drop an entry if its runner-up already classifies all samples it owns correctly
    drift  : optional drift compensation: K += f_now(anchor) - f_before(anchor)   (input evolves!)

CLI:  python memnet.py gradcheck | x1 | x2 | plot
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "legacy")   # raw outputs of the original NumPy runs
os.makedirs(RES, exist_ok=True)
import sys, json, time
import numpy as np


# ------------------------------------------------------------------ utils
def relu(a): return np.maximum(a, 0)

def softmax(a):
    a = a - a.max(-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(-1, keepdims=True)

def ce(logits, y):
    p = softmax(logits); B = len(y)
    loss = -np.log(p[np.arange(B), y] + 1e-12).mean()
    d = p.copy(); d[np.arange(B), y] -= 1
    return loss, d / B

def he(rng, i, o): return rng.normal(0, np.sqrt(2.0 / i), (i, o))

def unit(a): return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)


class Adam:
    def __init__(self, params, lr, b1=.9, b2=.999):
        self.p, self.lr, self.b1, self.b2, self.t = params, lr, b1, b2, 0
        self.m = [np.zeros_like(a) for a in params]; self.v = [np.zeros_like(a) for a in params]

    def step(self, grads):
        self.t += 1
        for a, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= self.b1; m += (1 - self.b1) * g
            v *= self.b2; v += (1 - self.b2) * g * g
            a -= self.lr * (m / (1 - self.b1 ** self.t)) / (np.sqrt(v / (1 - self.b2 ** self.t)) + 1e-8)


# ------------------------------------------------------------------ plain MLP baseline
class PlainNet:
    def __init__(self, rng, dims, lr=2e-3, name="plain"):
        self.name = name
        self.W = [he(rng, a, b) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        self.opt = Adam(self.W + self.b, lr)

    def forward(self, x):
        self.acts, a = [x], x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            a = a @ W + b
            if i < len(self.W) - 1: a = relu(a)
            self.acts.append(a)
        return a

    def train_step(self, xb, yb):
        loss, d = ce(self.forward(xb), yb)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i], gb[i] = self.acts[i].T @ d, d.sum(0)
            if i > 0: d = (d @ self.W[i].T) * (self.acts[i] > 0)
        self.opt.step(gW + gb)
        return loss

    def predict(self, x): return self.forward(x).argmax(1)
    def init_memory(self, *a): pass
    def end_epoch(self, *a): pass
    def n_entries(self): return 0
    def n_params(self): return sum(w.size for w in self.W) + sum(b.size for b in self.b)


# ------------------------------------------------------------------ network with memory layer
class MemNet:
    def __init__(self, rng, mode, d_in=64, H=128, d=16, v=16, ncls=10, k=8, tau=0.07, lr=2e-3,
                 lr_v=0.1, eta=0.1, max_pts=600, drift=False, ins_max=6, prune_start=4, prune_dead=True, dense=False, ins_start=0, grow=True, overwrite_sim=None, min_support=1, name=None,
                 dtype=np.float64):
        assert mode in ("hard_none", "hard_aux", "ste", "soft")
        self.mode, self.k, self.tau, self.lr_v, self.eta = mode, k, tau, lr_v, eta
        self.max_pts, self.drift, self.ins_max, self.prune_start = max_pts, drift, ins_max, prune_start
        self.prune_dead = prune_dead      # removing entries that own no sample assumes a stationary data stream
        self.name = name or mode + ("+drift" if drift else "")
        self.W1, self.b1 = he(rng, d_in, H), np.zeros(H)
        self.W2, self.b2 = he(rng, H, d), np.zeros(d)
        self.Wh, self.bh = he(rng, v, ncls), np.zeros(ncls)
        self.Wa, self.ba = he(rng, d, ncls), np.zeros(ncls)
        self.dense = dense                  # parallel dense path: logits = dense(z) + head(memory(z))
        self.Wd, self.bd = he(rng, d, ncls), np.zeros(ncls)
        enc = [self.W1, self.b1, self.W2, self.b2] + ([self.Wa, self.ba] if mode == "hard_aux" else []) \
            + ([self.Wd, self.bd] if dense else [])
        self.enc_names = ["W1", "b1", "W2", "b2"] + (["Wa", "ba"] if mode == "hard_aux" else []) \
            + (["Wd", "bd"] if dense else [])
        self.opt_enc = Adam(enc, lr) if (mode != "hard_none" or dense) else None
        self.opt_head = Adam([self.Wh, self.bh], lr)
        self.train_enc = True
        self.K, self.V = np.zeros((0, d)), np.zeros((0, v))
        self.A, self.E = np.zeros((0, d_in)), np.zeros((0, d))      # anchors (raw inputs), their last embedding
        self.grow, self.overwrite_sim, self.init_n = grow, overwrite_sim, None   # grow=False: fixed-size memory
        self.min_support = min_support    # keep an entry only if >= this many training samples NEED it (1 = off)
        self.ins_start, self.epoch = ins_start, 0     # growth warm-up (epochs): lets the dense path learn first
        self.hold, self.steps = 0, 0

    # ---- encoder
    def enc(self, x):
        a1 = x @ self.W1 + self.b1; h = relu(a1); zr = h @ self.W2 + self.b2
        n = np.linalg.norm(zr, axis=1, keepdims=True) + 1e-8
        return zr / n, (x, a1, h, n)

    def enc_back(self, cache, z, dz):
        x, a1, h, n = cache
        dzr = (dz - z * (z * dz).sum(1, keepdims=True)) / n          # through the L2 normalisation
        dh = (dzr @ self.W2.T) * (a1 > 0)
        return {"W1": x.T @ dh, "b1": dh.sum(0), "W2": h.T @ dzr, "b2": dzr.sum(0)}

    def _dense(self, z): return z @ self.Wd + self.bd if self.dense else 0.0

    def _value_for(self, z, y, s=5.0):
        """value whose head output makes the whole network emit logits s*onehot(y) for this z"""
        tgt = -np.tile(self.bh, (len(z), 1)) - self._dense(z); tgt[np.arange(len(z)), y] += s
        return tgt @ np.linalg.pinv(self.Wh)

    # ---- memory read-out
    def readout(self, z):
        S = z @ self.K.T; M = S.shape[1]; r = {"S": S, "j": S.argmax(1)}
        if self.mode in ("soft", "ste"):
            k = min(self.k, M)
            idx = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < M else np.tile(np.arange(M), (len(z), 1))
            r["idx"] = idx; r["p"] = softmax(np.take_along_axis(S, idx, 1) / self.tau)
        if self.mode == "soft": v = (r["p"][..., None] * self.V[r["idx"]]).sum(1)
        else: v = self.V[r["j"]]
        return v, r

    def fwd_bwd(self, xb, yb):
        z, ec = self.enc(xb)
        v, r = self.readout(z)
        logits = v @ self.Wh + self.bh + self._dense(z)
        loss, dl = ce(logits, yb)
        g = {"Wh": v.T @ dl, "bh": dl.sum(0)}
        dv = dl @ self.Wh.T
        dz = None
        if self.dense:
            g["Wd"], g["bd"] = z.T @ dl, dl.sum(0); dz = dl @ self.Wd.T
        if self.mode in ("soft", "ste"):                               # gradient reaches the encoder
            idx, p = r["idx"], r["p"]
            dp = np.einsum("bv,bkv->bk", dv, self.V[idx])
            ds = p * (dp - (p * dp).sum(1, keepdims=True)) / self.tau
            dm = np.einsum("bk,bkd->bd", ds, self.K[idx])
            dz = dm if dz is None else dz + dm
        if self.mode == "hard_aux":
            _, da = ce(z @ self.Wa + self.ba, yb)
            g["Wa"], g["ba"] = z.T @ da, da.sum(0); dz = da @ self.Wa.T
        if dz is not None: g.update(self.enc_back(ec, z, dz))
        gV = (r["idx"], r["p"][..., None] * dv[:, None, :]) if self.mode == "soft" else (r["j"], dv)
        return loss, g, gV, z, logits, r

    # ---- training step
    def train_step(self, xb, yb):
        loss, g, gV, z, logits, r = self.fwd_bwd(xb, yb)
        B = len(xb)
        if self.opt_enc is not None and self.train_enc:
            self.opt_enc.step([g[n] for n in self.enc_names])
        self.opt_head.step([g["Wh"], g["bh"]])
        np.add.at(self.V, gV[0], -self.lr_v * B * gV[1])               # values: SGD on summed loss
        ok = logits.argmax(1) == yb; j = r["j"]
        if ok.any():                                                   # keys: gated attraction toward z
            acc = np.zeros_like(self.K); cnt = np.zeros(len(self.K))
            np.add.at(acc, j[ok], z[ok] - self.K[j[ok]]); np.add.at(cnt, j[ok], 1)
            t = cnt > 0
            self.K[t] = unit(self.K[t] + self.eta * acc[t] / cnt[t, None])
        if self.grow: self._insert(xb, yb, z, logits)                  # grow on error
        self.steps += 1
        if self.drift and self.steps % 5 == 0: self._compensate_drift()
        return loss

    def _insert(self, xb, yb, z, logits, s=5.0):
        room = self.max_pts - len(self.K)
        bad = np.flatnonzero(logits.argmax(1) != yb)
        if room <= 0 or len(bad) == 0 or self.epoch < self.ins_start: return
        p = softmax(logits)
        bad = bad[np.argsort(p[bad, yb[bad]])]                         # worst first
        acc = []
        for c in bad:
            if len(acc) >= min(self.ins_max, room): break
            if acc and (z[acc] @ z[c]).max() > 0.97: continue          # near-duplicate in this batch
            acc.append(c)
        acc = np.array(acc)
        vnew = self._value_for(z[acc], yb[acc], s)                     # network output == target logits
        if self.overwrite_sim is not None and len(self.K):             # same key already stored -> overwrite it
            sim = z[acc] @ self.K.T; nb = sim.argmax(1); dup = sim[np.arange(len(acc)), nb] > self.overwrite_sim
            for a_i, j_ in zip(np.flatnonzero(dup), nb[dup]):
                self.V[j_], self.A[j_], self.K[j_], self.E[j_] = vnew[a_i], xb[acc[a_i]], z[acc[a_i]], z[acc[a_i]]
            acc, vnew = acc[~dup], vnew[~dup]
            if len(acc) == 0: return
        self.K = np.vstack([self.K, z[acc]]); self.V = np.vstack([self.V, vnew])
        self.A = np.vstack([self.A, xb[acc]]); self.E = np.vstack([self.E, z[acc]])

    def _compensate_drift(self):
        if len(self.A) == 0: return
        En, _ = self.enc(self.A)
        self.K = unit(self.K + (En - self.E)); self.E = En             # keys follow their anchor's embedding

    def init_memory(self, X, y, rng):
        if self.init_n is not None: sel = rng.choice(len(X), self.init_n, replace=False)
        else: sel = np.array([rng.choice(np.flatnonzero(y == c)) for c in np.unique(y)])
        z, _ = self.enc(X[sel])
        self.K, self.V = z.copy(), self._value_for(z, y[sel])
        self.A, self.E = X[sel].copy(), z.copy()

    # ---- inference and structure
    def predict(self, x, chunk=2048):
        chunk = int(max(64, min(chunk, 6_000_000 // max(len(self.K), 1))))   # keep (chunk x M) small when M is large
        out = []
        for i in range(0, len(x), chunk):
            z, _ = self.enc(x[i:i + chunk]); v, _ = self.readout(z)
            out.append((v @ self.Wh + self.bh + self._dense(z)).argmax(1))
        return np.concatenate(out)

    def _stats(self, X, y, need_now=False):
        """per sample: owner entry, runner-up entry, 'right with runner-up (or dense alone)', 'right now'"""
        M, n = len(self.K), len(X)
        o = np.empty(n, int); r2 = np.empty(n, int); ok2 = np.empty(n, bool); okn = np.zeros(n, bool)
        ch = int(max(64, min(2000, 6_000_000 // M)))
        for i in range(0, n, ch):                                      # chunked: top-2 entries per sample
            sl = slice(i, i + ch)
            z, _ = self.enc(X[sl]); S = z @ self.K.T
            top = np.argpartition(-S, 1, axis=1)[:, :2]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(S, top, 1), axis=1), 1)
            o[sl], r2[sl] = top[:, 0], top[:, 1]
            dz_ = self._dense(z)                                       # does the network stay right with the runner-up?
            ok = (self.V[top[:, 1]] @ self.Wh + self.bh + dz_).argmax(1) == y[sl]
            if self.dense: ok |= (dz_.argmax(1) == y[sl])              # dense path alone already right -> entry not needed
            ok2[sl] = ok
            if need_now:
                v, _ = self.readout(z); okn[sl] = (v @ self.Wh + self.bh + dz_).argmax(1) == y[sl]
        return o, r2, ok2, okn

    def _greedy_remove(self, cand, o, r2, rng, max_frac):
        M = len(self.K)
        order = np.argsort(o, kind="stable"); starts = np.searchsorted(o[order], np.arange(M + 1))
        removed = set()
        for j in rng.permutation(np.flatnonzero(cand)):
            if max_frac is not None and len(removed) >= max_frac * M: break
            if removed and any(rr in removed for rr in r2[order[starts[j]:starts[j + 1]]]): continue   # never drop a pair that cover each other
            removed.add(j)
        return removed

    def _drop(self, removed):
        keep = np.ones(len(self.K), bool); keep[list(removed)] = False
        self.K, self.V, self.A, self.E = self.K[keep], self.V[keep], self.A[keep], self.E[keep]

    def end_epoch(self, X, y, epoch, rng, max_frac=0.15):
        M = len(self.K)
        if not self.grow or epoch < self.prune_start or M <= 15: return
        if epoch >= self.hold:                                         # (1) redundancy: runner-up already right
            o, r2, ok2, _ = self._stats(X, y)
            owned = np.bincount(o, minlength=M); bad_owner = np.bincount(o[~ok2], minlength=M)
            cand = (bad_owner == 0) & ((owned > 0) | self.prune_dead)  # evidence-based unless stationary
            removed = self._greedy_remove(cand, o, r2, rng, max_frac)
            if removed:
                before = (self.predict(X) == y).mean()
                snap = (self.K, self.V, self.A, self.E)
                self._drop(removed)
                if (self.predict(X) == y).mean() < before - 0.005:     # safeguard: undo, retry later
                    self.K, self.V, self.A, self.E = snap; self.hold = epoch + 3
        if self.min_support > 1 and len(self.K) > 15:                  # (2) corroboration: needed by >= min_support samples
            M = len(self.K)
            o, r2, ok2, okn = self._stats(X, y, need_now=True)
            util = np.bincount(o[okn & ~ok2], minlength=M)             # samples that are right now but wrong without this entry
            removed = self._greedy_remove(util < self.min_support, o, r2, rng, None)
            if removed: self._drop(removed)

    def n_entries(self): return len(self.K)
    def n_params(self):
        enc = self.W1.size + self.b1.size + self.W2.size + self.b2.size + (self.Wd.size + self.bd.size if self.dense else 0)
        return enc + self.Wh.size + self.bh.size + len(self.K) * (self.K.shape[1] + self.V.shape[1])


# ------------------------------------------------------------------ gradient check
def gradcheck():
    rng = np.random.default_rng(0)
    net = MemNet(rng, "soft", d_in=6, H=7, d=5, v=4, ncls=3, k=3, tau=0.5, dense=True)
    net.K = unit(rng.normal(size=(9, 5))); net.V = rng.normal(size=(9, 4))
    xb, yb = rng.normal(size=(5, 6)), rng.integers(0, 3, 5)
    _, g, gV, *_ = net.fwd_bwd(xb, yb)
    gVfull = np.zeros_like(net.V); np.add.at(gVfull, gV[0], gV[1])
    def L():
        z, _ = net.enc(xb); v, _ = net.readout(z)
        return ce(v @ net.Wh + net.bh + net._dense(z), yb)[0]
    worst = 0
    for name, arr, ana in [("W1", net.W1, g["W1"]), ("W2", net.W2, g["W2"]), ("b1", net.b1, g["b1"]),
                           ("Wh", net.Wh, g["Wh"]), ("Wd", net.Wd, g["Wd"]), ("V", net.V, gVfull)]:
        num = np.zeros_like(arr)
        for i in np.ndindex(arr.shape):
            old = arr[i]; arr[i] = old + 1e-6; a = L(); arr[i] = old - 1e-6; b = L(); arr[i] = old
            num[i] = (a - b) / 2e-6
        err = np.abs(num - ana).max() / (np.abs(num).max() + 1e-12)
        worst = max(worst, err); print(f"  {name:3s} max rel. error {err:.2e}")
    print("gradcheck", "PASSED" if worst < 1e-5 else "FAILED")


# ------------------------------------------------------------------ data + runner
def load_digits_split(seed, test=0.25):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    D = load_digits(); X = D.data / 16.0; y = D.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test, stratify=y, random_state=seed)
    mu = Xtr.mean(0); return Xtr - mu, ytr, Xte - mu, yte

def make_models(rng, d_in=64, ncls=10, xl=False, max_pts=600):
    kw = dict(d_in=d_in, ncls=ncls, max_pts=max_pts)
    m = {
        "plain (d=16)":       lambda: PlainNet(rng, [d_in, 128, 16, ncls], name="plain (d=16)"),
        "plain wide":         lambda: PlainNet(rng, [d_in, 128, 96, ncls], name="plain wide"),
    }
    if xl: m["plain XL"] = lambda: PlainNet(rng, [d_in, 512, 256, ncls], name="plain XL")
    m.update({
        "mem hard, no grad":  lambda: MemNet(rng, "hard_none", name="mem hard, no grad", **kw),
        "mem hard + aux":     lambda: MemNet(rng, "hard_aux", name="mem hard + aux", **kw),
        "mem hard + STE":     lambda: MemNet(rng, "ste", name="mem hard + STE", **kw),
        "mem soft (orig.)":   lambda: MemNet(rng, "soft", name="mem soft (orig.)", **kw),
        "mem soft + drift":   lambda: MemNet(rng, "soft", drift=True, name="mem soft + drift", **kw),
    })
    return m

def train(model, Xtr, ytr, Xte, yte, epochs, rng, batch=64, init=True, log_every=0, eval_every=1):
    if init: model.init_memory(Xtr, ytr, rng)
    hist = []
    for ep in range(epochs):
        model.epoch = ep
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]; model.train_step(Xtr[b], ytr[b])
        model.end_epoch(Xtr, ytr, ep, rng)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            te = float((model.predict(Xte) == yte).mean()); tr = float((model.predict(Xtr) == ytr).mean())
        else: te = tr = float("nan")
        hist.append((ep, model.n_entries(), tr, te))
        if log_every and (ep + 1) % log_every == 0:
            print(f"    ep {ep+1:3d} entries {model.n_entries():4d} train {hist[-1][2]:.3f} test {te:.3f}")
    return hist


def x1(seeds=5, epochs=60, fractions=(0.1, 0.3, 1.0)):
    res = []
    for fr in fractions:
        for seed in range(seeds):
            Xtr, ytr, Xte, yte = load_digits_split(seed)
            rng = np.random.default_rng(100 + seed)
            n = int(fr * len(Xtr)); sub = rng.permutation(len(Xtr))[:n]
            Xs, ys = Xtr[sub], ytr[sub]
            for name, mk in make_models(rng).items():
                t0 = time.time(); m = mk(); h = train(m, Xs, ys, Xte, yte, epochs, rng)
                res.append(dict(frac=fr, seed=seed, model=name, test=h[-1][3], train=h[-1][2],
                                entries=m.n_entries(), params=m.n_params(), time=time.time() - t0,
                                curve=[(a, b) for a, b, *_ in h]))
                print(f"frac {fr:.1f} seed {seed} {name:20s} test {h[-1][3]:.3f} train {h[-1][2]:.3f} "
                      f"entries {m.n_entries():4d} {time.time()-t0:5.1f}s", flush=True)
    json.dump(res, open(os.path.join(RES, "x1.json"), "w"))


def x2(seeds=5, e1=30, e2=30):
    """class-incremental: classes 0-4, then 5-9 only (no replay)."""
    res = []
    for seed in range(seeds):
        Xtr, ytr, Xte, yte = load_digits_split(seed)
        A, B = ytr < 5, ytr >= 5; At, Bt = yte < 5, yte >= 5
        rng = np.random.default_rng(200 + seed)
        variants = {
            "plain":                  lambda: PlainNet(rng, [64, 128, 16, 10], name="plain"),
            "mem soft":               lambda: MemNet(rng, "soft", prune_dead=False, name="mem soft"),
            "mem soft + drift":       lambda: MemNet(rng, "soft", drift=True, prune_dead=False, name="mem soft + drift"),
            "mem soft + drift, frozen enc": lambda: MemNet(rng, "soft", drift=True, prune_dead=False, name="mem soft + drift, frozen enc"),
            "mem hard + aux + drift": lambda: MemNet(rng, "hard_aux", drift=True, prune_dead=False, name="mem hard + aux + drift"),
        }
        for name, mk in variants.items():
            m = mk()
            train(m, Xtr[A], ytr[A], Xte[At], yte[At], e1, rng)
            a1 = float((m.predict(Xte[At]) == yte[At]).mean())
            if "frozen" in name: m.train_enc = False
            M1 = m.n_entries()
            train(m, Xtr[B], ytr[B], Xte[Bt], yte[Bt], e2, rng, init=False)
            old = float((m.predict(Xte[At]) == yte[At]).mean()); new = float((m.predict(Xte[Bt]) == yte[Bt]).mean())
            allc = float((m.predict(Xte) == yte).mean())
            res.append(dict(seed=seed, model=name, task1=a1, old=old, new=new, all=allc, M1=M1, M2=m.n_entries()))
            print(f"seed {seed} {name:30s} after T1 {a1:.3f} | after T2: old {old:.3f} new {new:.3f} all {allc:.3f} "
                  f"entries {M1}->{m.n_entries()}", flush=True)
    json.dump(res, open(os.path.join(RES, "x2.json"), "w"))


def make_models_x3(rng, d_in=32, ncls=4, max_pts=900):
    kw = dict(d_in=d_in, ncls=ncls, max_pts=max_pts)
    return {
        "plain (d=16)":          lambda: PlainNet(rng, [d_in, 128, 16, ncls], name="plain (d=16)"),
        "plain wide":            lambda: PlainNet(rng, [d_in, 128, 96, ncls], name="plain wide"),
        "plain XL":              lambda: PlainNet(rng, [d_in, 512, 256, ncls], name="plain XL"),
        "series soft+drift":     lambda: MemNet(rng, "soft", drift=True, name="series soft+drift", **kw),
        "parallel STE":          lambda: MemNet(rng, "ste", dense=True, ins_start=6, name="parallel STE", **kw),
        "parallel soft":         lambda: MemNet(rng, "soft", dense=True, ins_start=6, name="parallel soft", **kw),
        "parallel soft+drift":   lambda: MemNet(rng, "soft", dense=True, ins_start=6, drift=True, name="parallel soft+drift", **kw),
    }


def make_rule_exceptions(seed, D=32, ncls=4, E=300, n_tr=4000, n_te=2000, frac_exc=0.2, sigma=0.15, k_inf=4, n_val=0):
    """linear rule on 4 of 32 dims, except 20% of the data sits in E tight clusters with random override labels"""
    r = np.random.default_rng(seed)
    T = np.zeros((D, ncls)); T[:k_inf] = r.normal(size=(k_inf, ncls))     # rule uses only k_inf of D dims
    rule = lambda x: (x @ T).argmax(1)
    C = r.normal(size=(E, D)); lab = (rule(C) + r.integers(1, ncls, E)) % ncls     # always != rule label
    def sample(n):
        ex = r.random(n) < frac_exc
        X = r.normal(size=(n, D)); y = rule(X)
        c = r.integers(0, E, n); X[ex] = C[c][ex] + sigma * r.normal(size=(n, D))[ex]; y[ex] = lab[c][ex]
        return X, y, ex
    return (sample(n_tr), sample(n_te), sample(n_val)) if n_val else (sample(n_tr), sample(n_te))


def x3(seed=0, epochs=60):
    (Xtr, ytr, _), (Xte, yte, exte) = make_rule_exceptions(seed)
    rng = np.random.default_rng(300 + seed)
    out = []
    for name, mk in make_models_x3(rng).items():
        t0 = time.time(); m = mk(); h = train(m, Xtr, ytr, Xte, yte, epochs, rng)
        pr = m.predict(Xte)
        out.append(dict(seed=seed, model=name, all=float((pr == yte).mean()),
                        rule=float((pr == yte)[~exte].mean()), exc=float((pr == yte)[exte].mean()),
                        train=h[-1][2], entries=m.n_entries(), params=m.n_params(),
                        curve=[(a, b, c) for a, b, c, d in h], test_curve=[d for *_, d in h]))
        print(f"seed {seed} {name:20s} test all {out[-1]['all']:.3f} rule {out[-1]['rule']:.3f} "
              f"exceptions {out[-1]['exc']:.3f} | train {h[-1][2]:.3f} entries {m.n_entries():4d} "
              f"params {m.n_params():6d} {time.time()-t0:5.1f}s", flush=True)
    json.dump(out, open(os.path.join(RES, f"x3_{seed}.json"), "w"))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "gradcheck"
    if cmd == "x3": x3(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    else: {"gradcheck": gradcheck, "x1": x1, "x2": x2}[cmd]()
