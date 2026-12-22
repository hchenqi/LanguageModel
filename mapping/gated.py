#!/usr/bin/env python3
"""
Confidence-gated memory + parallel network.

  x --> dense network (the "parallel network") --> prediction            (always available)
          |
          +-- tap: hidden activation h(x), L2-normalised --> MEMORY: nearest stored key
                                                              output = (label, confidence = cosine similarity)

  inference : if confidence >= tau -> answer from memory, else memory says nothing and the dense network answers
  training  : samples that memory answers confidently are NOT used to train the dense network
              (so exceptions stop pulling on the weights that learn the rule)
              a sample that the whole system gets wrong is stored in memory (key = h(x), anchor = x)
  drift     : keys are re-computed from stored anchors every few steps, so they follow the changing network

usage:  python gated.py <E> <seed> [tap] [tau_train]
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "legacy")   # raw outputs of the original NumPy runs
os.makedirs(RES, exist_ok=True)
import sys, json, time
import numpy as np
import memnet as M

OUT = os.path.join(RES, "gated.jsonl")


class GatedNet:
    def __init__(self, rng, dims=(32, 128, 96, 4), tap=1, tau_train=0.92, ins_start=6, ins_max=6, refresh_every=20, gate=True):
        self.net = M.PlainNet(rng, list(dims)); self.tap, self.tau_train = tap, tau_train
        self.ins_start, self.ins_max, self.refresh_every, self.gate = ins_start, ins_max, refresh_every, gate
        self.K = np.zeros((0, dims[tap])); self.lab = np.zeros(0, int); self.A = np.zeros((0, dims[0]))
        self.tau, self.epoch, self.steps = tau_train, 0, 0

    # ---- memory output: (label, confidence); confidence = -1 when memory is empty ("no answer")
    def _mem(self, h):
        if len(self.K) == 0: return np.zeros(len(h), int), -np.ones(len(h))
        S = h @ self.K.T; j = S.argmax(1)
        return self.lab[j], S[np.arange(len(h)), j]

    def train_step(self, xb, yb):
        net = self.net; logits = net.forward(xb); acts = net.acts
        h = M.unit(acts[self.tap]); B = len(xb)
        routed = np.zeros(B, bool); memp = np.zeros(B, int)
        if self.gate and self.epoch >= self.ins_start and len(self.K):
            memp, conf = self._mem(h); routed = conf >= self.tau_train
        loss, d = M.ce(logits, yb)
        d[routed] = 0                                                  # memory handles these: no gradient to the dense net
        gW, gb = [None] * len(net.W), [None] * len(net.W)
        for i in reversed(range(len(net.W))):
            gW[i], gb[i] = acts[i].T @ d, d.sum(0)
            if i > 0: d = (d @ net.W[i].T) * (acts[i] > 0)
        net.opt.step(gW + gb)
        if self.epoch >= self.ins_start:                               # store what the whole system got wrong
            pred = np.where(routed, memp, logits.argmax(1))
            bad = np.flatnonzero(pred != yb)
            if len(bad):
                p = M.softmax(logits)[bad, yb[bad]]; bad = bad[np.argsort(p)]
                acc = []
                for c in bad:
                    if len(acc) >= self.ins_max: break
                    if acc and (h[acc] @ h[c]).max() > 0.97: continue
                    acc.append(c)
                acc = np.array(acc)
                self.K = np.vstack([self.K, h[acc]]); self.lab = np.concatenate([self.lab, yb[acc]]); self.A = np.vstack([self.A, xb[acc]])
        self.steps += 1
        if len(self.K) and self.steps % self.refresh_every == 0:       # drift: re-embed anchors with the current network
            net.forward(self.A); self.K = M.unit(net.acts[self.tap].copy())
        return loss

    def parts(self, X, chunk=2000):
        dp, mp, cf = [], [], []
        for i in range(0, len(X), chunk):
            lg = self.net.forward(X[i:i + chunk]); h = M.unit(self.net.acts[self.tap])
            m, c = self._mem(h); dp.append(lg.argmax(1)); mp.append(m); cf.append(c)
        return np.concatenate(dp), np.concatenate(mp), np.concatenate(cf)

    def predict(self, X, tau=None):
        dp, mp, cf = self.parts(X); return np.where(cf >= (self.tau if tau is None else tau), mp, dp)

    def calibrate(self, Xva, yva):
        dp, mp, cf = self.parts(Xva); best = (-1, 1.01)
        for t in list(np.linspace(0.5, 1.0, 26)) + [1.01]:
            a = (np.where(cf >= t, mp, dp) == yva).mean()
            if a > best[0] + 1e-9 or (abs(a - best[0]) <= 1e-9 and t > best[1]): best = (a, t)
        self.tau = best[1]

    def n_entries(self): return len(self.K)
    def n_params(self): return self.net.n_params() + len(self.K) * (self.K.shape[1] + 1)


def auroc(pos, neg):
    a = np.concatenate([pos, neg]); r = a.argsort().argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def run(E, seed, tap=1, tau_train=0.92, epochs=40, batch=128, gate=True, ins_start=6):
    n_tr = max(6 * E, 4000)
    (Xtr, ytr, _), (Xte, yte, ex), (Xva, yva, _) = M.make_rule_exceptions(seed, E=E, n_tr=n_tr, n_te=4000, frac_exc=0.5, n_val=2000)
    rng = np.random.default_rng(1000 + seed); t0 = time.time()
    g = GatedNet(rng, tap=tap, tau_train=tau_train, gate=gate, ins_start=ins_start)
    for ep in range(epochs):
        g.epoch = ep; perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]; g.train_step(Xtr[b], ytr[b])
    g.calibrate(Xva, yva)
    dp, mp, cf = g.parts(Xte); routed = cf >= g.tau; fin = np.where(routed, mp, dp)
    f = lambda p, m=slice(None): float((p == yte)[m].mean())
    row = dict(E=E, seed=seed, ins_start=ins_start, tap=tap, tau_train=tau_train, gate=gate, tau_cal=float(g.tau), entries=g.n_entries(), params=g.n_params(),
               gated_all=f(fin), gated_rule=f(fin, ~ex), gated_exc=f(fin, ex),
               dense_only_all=f(dp), dense_only_rule=f(dp, ~ex), dense_only_exc=f(dp, ex),
               memory_only_exc=f(mp, ex), memory_only_rule=f(mp, ~ex),
               answered_exc=float(routed[ex].mean()), answered_rule=float(routed[~ex].mean()),
               precision_when_answering=float((mp == yte)[routed].mean()) if routed.any() else None,
               auroc_conf=auroc(cf[ex], cf[~ex]), time=time.time() - t0)
    with open(OUT, "a") as fh: fh.write(json.dumps(row) + "\n")
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    a = sys.argv
    run(int(a[1]), int(a[2]), tap=int(a[3]) if len(a) > 3 else 1, tau_train=float(a[4]) if len(a) > 4 else 0.92,
        gate=(a[5] != "nogate") if len(a) > 5 else True, ins_start=int(a[6]) if len(a) > 6 else 6)
