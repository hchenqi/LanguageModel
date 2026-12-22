#!/usr/bin/env python3
"""
Memorisation-heavy benchmarks for the dynamic memory layer.

  A  capacity curve   : rule + E exception clusters, E = 100 ... 3000, plain nets of FIXED size
  B  streaming facts  : F random facts (noisy key -> label), then 20% of them are EDITED with
                        a few new observations and nothing else (no replay of the unedited facts)

Models
  plain wide / plain XL   dense nets (17k / 149k params)
  kNN-LM                  frozen plain-wide encoder + store of ALL training embeddings, interpolated with the
                          dense softmax; lambda and temperature tuned on a held-out set (append-only edits)
  mem dynamic             this work: grows on error, prunes on evidence, drift-compensated
  mem fixed-size          same layer and rules, same number of entries as the dynamic one ended with,
                          but chosen at random from the training data and never grown or pruned

usage:  python bench.py A <E> <seed>     |   python bench.py B <F> <seed>
        (one call = one group, appended to results/bench.jsonl)
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "legacy")   # raw outputs of the original NumPy runs
os.makedirs(RES, exist_ok=True)
import sys, json, time, copy
import numpy as np
import memnet as M

OUT = os.path.join(RES, "bench.jsonl")


class KnnLM:
    """frozen network + append-only store of (penultimate embedding, label); p = lam*p_knn + (1-lam)*p_dense"""
    def __init__(self, net, ncls, k=8):
        self.net, self.ncls, self.k = net, ncls, k

    def emb(self, X):
        self.net.forward(X); return self.net.acts[-2].copy()

    def dense(self, X): return M.softmax(self.net.forward(X))

    def store(self, X, y):
        self.E, self.y = self.emb(X), y.copy(); self.sq = (self.E ** 2).sum(1)

    def append(self, X, y):
        self.E = np.vstack([self.E, self.emb(X)]); self.y = np.concatenate([self.y, y]); self.sq = (self.E ** 2).sum(1)

    def nbrs(self, X, chunk=1000):
        E = self.emb(X); sq = (E ** 2).sum(1); D, L = [], []
        for i in range(0, len(E), chunk):
            d2 = sq[i:i + chunk, None] + self.sq[None] - 2 * E[i:i + chunk] @ self.E.T
            idx = np.argpartition(d2, self.k - 1, axis=1)[:, :self.k]
            D.append(np.take_along_axis(d2, idx, 1)); L.append(self.y[idx])
        return np.vstack(D), np.vstack(L)

    def probs(self, X, lam, T, nb):
        D, L = nb; w = M.softmax(-D / T)
        P = np.stack([(w * (L == c)).sum(1) for c in range(self.ncls)], 1)
        return lam * P + (1 - lam) * self.dense(X)

    def tune(self, Xva, yva):
        nb = self.nbrs(Xva); med = np.median(nb[0].min(1)) + 1e-9; best = (-1, 0, 1)
        for c in (0.1, 0.3, 1, 3):
            for lam in (0.2, 0.4, 0.6, 0.8, 0.95):
                a = (self.probs(Xva, lam, c * med, nb).argmax(1) == yva).mean()
                if a > best[0]: best = (a, lam, c * med)
        _, self.lam, self.T = best

    def predict(self, X): return self.probs(X, self.lam, self.T, self.nbrs(X)).argmax(1)
    def n_entries(self): return len(self.y)


def emit(rows):
    with open(OUT, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "task"}, flush=True)


# ------------------------------------------------------------------ A
def group_A(E, seed, epochs=40, batch=128, nocap=False, part=None):
    n_tr = max(6 * E, 4000)
    (Xtr, ytr, _), (Xte, yte, ex), (Xva, yva, _) = M.make_rule_exceptions(
        seed, E=E, n_tr=n_tr, n_te=4000, frac_exc=0.5, n_val=2000)
    rng = np.random.default_rng(1000 + seed); rows = []

    def rec(name, pred, entries, params, t0):
        ok = pred == yte
        rows.append(dict(task="A", size=E, seed=seed, model=name, all=float(ok.mean()), rule=float(ok[~ex].mean()),
                         exc=float(ok[ex].mean()), entries=int(entries), params=int(params), time=time.time() - t0))

    def fit(m): M.train(m, Xtr, ytr, Xte, yte, epochs, rng, batch=batch, eval_every=epochs)

    if nocap:                                  # re-run of the memory models with NO entry cap
        if part == "supp":
            t0 = time.time()
            m = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, ins_start=6, min_support=2, max_pts=10 ** 9); fit(m)
            rec("mem dynamic + support>=2 (no cap)", m.predict(Xte), m.n_entries(), m.n_params(), t0)
        elif part == "suppfixed":
            n_s = [r["entries"] for r in map(json.loads, open(OUT)) if r["task"] == "A" and r["size"] == E
                   and r["seed"] == seed and r["model"] == "mem dynamic + support>=2 (no cap)"][-1]
            t0 = time.time()
            fix = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, grow=False, max_pts=n_s)
            fix.init_n = n_s; fit(fix)
            rec("mem fixed-size (= support entries)", fix.predict(Xte), fix.n_entries(), fix.n_params(), t0)
        elif part == "dyn":
            t0 = time.time()
            dyn = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, ins_start=6, max_pts=10 ** 9); fit(dyn)
            rec("mem dynamic (no cap)", dyn.predict(Xte), dyn.n_entries(), dyn.n_params(), t0)
        else:                                  # fixed-size memory with as many entries as the uncapped dynamic one ended with
            n_dyn = [r["entries"] for r in map(json.loads, open(OUT)) if r["task"] == "A" and r["size"] == E
                     and r["seed"] == seed and r["model"] == "mem dynamic (no cap)"][-1]
            t0 = time.time()
            fix = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, grow=False, max_pts=n_dyn)
            fix.init_n = n_dyn; fit(fix)
            rec("mem fixed-size (= no-cap entries)", fix.predict(Xte), fix.n_entries(), fix.n_params(), t0)
        emit(rows); return

    t0 = time.time(); wide = M.PlainNet(rng, [32, 128, 96, 4]); fit(wide); rec("plain wide", wide.predict(Xte), 0, wide.n_params(), t0)
    t0 = time.time(); xl = M.PlainNet(rng, [32, 512, 256, 4]); fit(xl); rec("plain XL", xl.predict(Xte), 0, xl.n_params(), t0)
    t0 = time.time(); k = KnnLM(wide, 4); k.store(Xtr, ytr); k.tune(Xva, yva)
    rec("kNN-LM (frozen, stores all)", k.predict(Xte), k.n_entries(), wide.n_params() + k.n_entries() * 96, t0)
    t0 = time.time()
    dyn = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, ins_start=6, max_pts=2 * E + 400); fit(dyn)
    rec("mem dynamic", dyn.predict(Xte), dyn.n_entries(), dyn.n_params(), t0)
    t0 = time.time()
    fix = M.MemNet(rng, "soft", d_in=32, ncls=4, dense=True, drift=True, grow=False, max_pts=dyn.n_entries())
    fix.init_n = dyn.n_entries(); fit(fix)
    rec("mem fixed-size", fix.predict(Xte), fix.n_entries(), fix.n_params(), t0)
    emit(rows)


# ------------------------------------------------------------------ B
def make_facts(seed, F, D=32, C=8, obs=4, sigma=0.15, edit_frac=0.2):
    r = np.random.default_rng(seed)
    keys, lab = r.normal(size=(F, D)), r.integers(0, C, F)
    noisy = lambda f: keys[f] + sigma * r.normal(size=(len(f), D))
    f = np.repeat(np.arange(F), obs); r.shuffle(f)
    ft = np.tile(np.arange(F), 2)
    ed = r.choice(F, int(edit_frac * F), replace=False)
    new = lab.copy(); new[ed] = (lab[ed] + r.integers(1, C, len(ed))) % C
    fe = np.repeat(ed, 2); r.shuffle(fe)
    is_ed = np.zeros(F, bool); is_ed[ed] = True
    return dict(Xtr=noisy(f), ytr=lab[f], Xva=noisy(ft), yva=lab[ft], Xte=noisy(ft), yte=lab[ft],
                Xed=noisy(fe), yed=new[fe], Xte2=noisy(ft), lab_old=lab[ft], lab_new=new[ft], ed_mask=is_ed[ft], C=C)


def group_B(F, seed, epochs=40, edit_epochs=10):
    d = make_facts(seed, F); C = d["C"]
    rng = np.random.default_rng(2000 + seed); rows = []

    def rec(name, p1, p2, entries, params, t0):
        m = d["ed_mask"]
        rows.append(dict(task="B", size=F, seed=seed, model=name, recall=float((p1 == d["yte"]).mean()),
                         edited=float((p2 == d["lab_new"])[m].mean()), unedited=float((p2 == d["lab_old"])[~m].mean()),
                         entries=int(entries), params=int(params), time=time.time() - t0))

    def phase1(m, **kw): M.train(m, d["Xtr"], d["ytr"], d["Xte"], d["yte"], epochs, rng, batch=64, eval_every=epochs, **kw)
    def phase2(m): M.train(m, d["Xed"], d["yed"], d["Xte"], d["yte"], edit_epochs, rng, batch=32, init=False, eval_every=edit_epochs)

    # plain nets: fine-tune on the edits only (no replay of unedited facts)
    wide_frozen = None
    for name, dims in [("plain wide", [32, 128, 96, C]), ("plain XL", [32, 512, 256, C])]:
        t0 = time.time(); m = M.PlainNet(rng, dims); phase1(m); p1 = m.predict(d["Xte"])
        if name == "plain wide": wide_frozen = copy.deepcopy(m)
        phase2(m); rec(name, p1, m.predict(d["Xte2"]), 0, m.n_params(), t0)
    # kNN-LM: frozen net, append edits to the store
    t0 = time.time(); k = KnnLM(wide_frozen, C); k.store(d["Xtr"], d["ytr"]); k.tune(d["Xva"], d["yva"])
    p1 = k.predict(d["Xte"]); k.append(d["Xed"], d["yed"])
    rec("kNN-LM (frozen, append-only)", p1, k.predict(d["Xte2"]), k.n_entries(), wide_frozen.n_params() + k.n_entries() * 96, t0)
    # dynamic memory
    t0 = time.time()
    dyn = M.MemNet(rng, "soft", d_in=32, ncls=C, drift=True, overwrite_sim=0.95, max_pts=int(1.3 * F) + 50)
    phase1(dyn); p1 = dyn.predict(d["Xte"]); n1 = dyn.n_entries()
    dyn.prune_dead = False; phase2(dyn)
    rec("mem dynamic", p1, dyn.predict(d["Xte2"]), dyn.n_entries(), dyn.n_params(), t0)
    # fixed-size memory with the same number of entries
    t0 = time.time()
    fix = M.MemNet(rng, "soft", d_in=32, ncls=C, drift=True, grow=False, max_pts=n1); fix.init_n = n1
    phase1(fix); p1 = fix.predict(d["Xte"]); phase2(fix)
    rec("mem fixed-size", p1, fix.predict(d["Xte2"]), fix.n_entries(), fix.n_params(), t0)
    emit(rows)


if __name__ == "__main__":
    task, size, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if task == "A" and len(sys.argv) > 4 and sys.argv[4] == "nocap": group_A(size, seed, nocap=True, part=sys.argv[5])
    else: {"A": group_A, "B": group_B}[task](size, seed)
