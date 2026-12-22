#!/usr/bin/env python3
"""
Discrete (nearest-neighbour) mapping table: memorisation with grow / merge.

 A  = initial design
        - nearest k neighbours, both x and y pulled toward the sample (closer = faster)
        - split a point that is pulled in different directions (random nearby copies)
        - merge two points when x and y are both close
        - stop when stable
      (k=2 literal; k=1 ablation = winner-take-all)

 B  = improved design
        - winner-take-all lookup
        - error-gated learning: if |y - y_pred| <= tau -> nudge winner (x and y) toward the sample
                                else                   -> novelty: store the sample itself as a new point
        - redundancy removal: drop a point if its neighbours alone already predict every
          sample in its cell within tau (exact, error-bounded merge)
        - stop when every sample is within tau and nothing changes

Experiments
 E1  random x -> random y (pure memorisation)
 E2  noisy piecewise-constant target (structure: should compress)
 E3  memory-capacity sweep for B on random data
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------
class Table:
    """Sorted 1-D prototype table; lookup = nearest prototype."""

    def __init__(self, x, y):
        o = np.argsort(x, kind="stable")
        self.x = np.asarray(x, float)[o]
        self.y = np.asarray(y, float)[o]

    def __len__(self):
        return len(self.x)

    def owner(self, xs):
        M = len(self.x)
        r = np.clip(np.searchsorted(self.x, xs), 1, M - 1)
        l = r - 1
        return np.where(self.x[r] - xs < xs - self.x[l], r, l)

    def predict(self, xs):
        return self.y[self.owner(xs)]

    def sort(self):
        o = np.argsort(self.x, kind="stable")
        self.x, self.y = self.x[o], self.y[o]

    def add(self, nx, ny):
        self.x = np.concatenate([self.x, nx])
        self.y = np.concatenate([self.y, ny])
        self.sort()

    def keep(self, mask):
        self.x, self.y = self.x[mask], self.y[mask]


def init_table(M0=16):
    return Table(np.linspace(0, 1, M0), np.full(M0, 0.5))


def metrics(t, X, Y, tol):
    e = np.abs(t.predict(X) - Y)
    return float(e.mean()), float(e.max()), float((e <= tol).mean())


# ----------------------------------------------------------------------------
# A: literal design
# ----------------------------------------------------------------------------
def train_A(X, Y, k, p, rng, tol_rep):
    t, N = init_table(), len(X)
    hist, calm, prev_mae = [], 0, None
    for step in range(1, p["steps"] + 1):
        lr = p["lr0"] * p["decay"] ** step
        b = rng.integers(0, N, p["batch"])
        xb, yb = X[b], Y[b]
        M = len(t)
        r = np.clip(np.searchsorted(t.x, xb), 1, M - 1)
        l = r - 1
        dl, dr = np.abs(xb - t.x[l]), np.abs(xb - t.x[r])
        if k == 1:
            wl = (dl <= dr).astype(float); wr = 1 - wl
        else:                                   # closer neighbour gets the larger weight
            s = dl + dr + 1e-12
            wl, wr = dr / s, dl / s
        den = np.bincount(l, wl, M) + np.bincount(r, wr, M)
        gx = np.bincount(l, wl * (xb - t.x[l]), M) + np.bincount(r, wr * (xb - t.x[r]), M)
        gy = np.bincount(l, wl * (yb - t.y[l]), M) + np.bincount(r, wr * (yb - t.y[r]), M)
        t.x += lr * gx / (den + 1.0)
        t.y += lr * gy / (den + 1.0)
        t.sort()

        if step % p["S"] == 0:
            rnd = step // p["S"]
            M = len(t)
            o = t.owner(X)
            n = np.bincount(o, minlength=M)
            mean = np.bincount(o, Y, M) / np.maximum(n, 1)
            var = np.bincount(o, (Y - mean[o]) ** 2, M) / np.maximum(n, 1)
            sp = np.flatnonzero((n >= 2) & (var > p["split_var"]))      # pulled in different directions
            room = (p["max_pts"] - M) // p["n_extra"]
            if len(sp) > room:
                sp = rng.choice(sp, max(room, 0), replace=False)
            if len(sp):
                gl = np.r_[np.inf, np.diff(t.x)]; gr = np.r_[np.diff(t.x), np.inf]
                hw = 0.5 * np.minimum(gl, gr)[sp]
                nx = (t.x[sp, None] + rng.uniform(-1, 1, (len(sp), p["n_extra"])) * hw[:, None]).ravel()
                ny = np.repeat(t.y[sp], p["n_extra"])
                t.add(nx, ny)
            merged = 0
            if rnd % p["merge_every"] == 0 and len(t) > 3:               # x and y both close
                close = (np.diff(t.x) < p["tol_x"]) & (np.abs(np.diff(t.y)) < p["tol_y"])
                i = np.flatnonzero(close & (np.arange(len(t) - 1) % 2 == rnd % 2))
                if len(i):
                    t.x[i] = 0.5 * (t.x[i] + t.x[i + 1]); t.y[i] = 0.5 * (t.y[i] + t.y[i + 1])
                    m = np.ones(len(t), bool); m[i + 1] = False
                    t.keep(m); merged = len(i)
            mae, mx, rec = metrics(t, X, Y, tol_rep)
            hist.append((step, len(t), mae, rec))
            calm = calm + 1 if (len(sp) == 0 and merged == 0 and prev_mae is not None
                                and abs(mae - prev_mae) < 1e-4) else 0
            prev_mae = mae
            if calm >= p["patience"]:
                break
    return t, np.array(hist), step


# ----------------------------------------------------------------------------
# B: improved design
# ----------------------------------------------------------------------------
def prune_B(t, X, Y, tol, parity):
    """Remove prototype i if, with only its neighbours left, every sample of its cell is within tol."""
    M = len(t)
    if M < 4:
        return 0
    o = t.owner(X)
    L, R = np.clip(o - 1, 0, M - 1), np.clip(o + 1, 0, M - 1)
    useL = (np.abs(X - t.x[L]) <= np.abs(X - t.x[R])) | (o == M - 1)
    alt = np.where(useL, L, R)
    worst = np.zeros(M)
    np.maximum.at(worst, o, np.abs(Y - t.y[alt]))
    cand = (worst <= tol) & (np.arange(M) % 2 == parity)   # parity: never drop two neighbours at once
    cand[0] = cand[-1] = False
    t.keep(~cand)
    return int(cand.sum())


def train_B(X, Y, p, rng, tol_rep):
    t, N = init_table(), len(X)
    tau = p["tau"]
    hist, still = [], 0
    for step in range(1, p["steps"] + 1):
        lr = p["lr0"] * p["decay"] ** step
        b = rng.integers(0, N, p["batch"])
        xb, yb = X[b], Y[b]
        M = len(t)
        o = t.owner(xb)
        err = yb - t.y[o]
        bad = np.abs(err) > tau
        g = ~bad
        if g.any():                                   # agree -> refine the winner (x and y)
            c = np.bincount(o[g], minlength=M)
            t.x += lr * np.bincount(o[g], xb[g] - t.x[o[g]], M) / (c + 1.0)
            t.y += lr * np.bincount(o[g], err[g], M) / (c + 1.0)
        ib = np.flatnonzero(bad)                      # disagree -> novelty: store the sample itself
        if len(ib):
            ib = ib[np.lexsort((-np.abs(err[ib]), o[ib]))]            # worst sample per cell
            ib = ib[np.r_[True, o[ib][1:] != o[ib][:-1]]]
            dup = np.abs(xb[ib] - t.x[o[ib]]) < p["dx_min"]
            t.y[o[ib][dup]] = yb[ib][dup]
            ins = rng.permutation(ib[~dup])[:max(p["max_pts"] - M, 0)]
            if len(ins):
                t.add(xb[ins], yb[ins])
        else:
            t.sort()
        t.sort()

        if step % p["S"] == 0:
            rnd = step // p["S"]
            removed = prune_B(t, X, Y, p["tau_rm"], rnd % 2)
            mae, mx, rec = metrics(t, X, Y, tol_rep)
            hist.append((step, len(t), mae, rec))
            changed = removed > 0 or (hist[-1][1] != (hist[-2][1] if len(hist) > 1 else -1))
            ok = mx <= tau or len(t) >= p["max_pts"]
            still = still + 1 if (ok and not changed) else 0
            if still >= p["patience"]:
                break
    return t, np.array(hist), step


# ----------------------------------------------------------------------------
def main():
    rng = np.random.default_rng(0)
    out = {}

    # ===== E1: pure memorisation ==============================================
    N, tol = 3000, 0.01
    X = rng.uniform(0, 1, N); assert len(np.unique(X)) == N
    Y = rng.uniform(0, 1, N)
    pA = dict(steps=2000, batch=512, lr0=0.5, decay=0.997, S=10, split_var=1e-4, n_extra=2,
              max_pts=2 * N, merge_every=3, tol_x=0.25 / N, tol_y=0.02, patience=5)
    pB = dict(steps=600, batch=1024, lr0=0.3, decay=0.97, S=5, tau=tol, tau_rm=0.9 * tol,
              max_pts=2 * N, dx_min=1e-12, patience=3)
    print(f"E1  random memorisation, N={N}, recall tolerance {tol}")
    print(f"{'variant':26s} {'points':>7s} {'MAE':>8s} {'max err':>8s} {'recall':>7s} {'steps':>6s} {'time':>6s}")
    runs = {}
    for name, fn in [("A  literal (k=2)", lambda: train_A(X, Y, 2, pA, rng, tol)),
                     ("A  winner-only (k=1)", lambda: train_A(X, Y, 1, pA, rng, tol)),
                     ("B  improved", lambda: train_B(X, Y, pB, rng, tol))]:
        t0 = time.time(); t, h, st = fn(); dt = time.time() - t0
        mae, mx, rec = metrics(t, X, Y, tol)
        print(f"{name:26s} {len(t):7d} {mae:8.4f} {mx:8.3f} {rec:7.3f} {st:6d} {dt:5.1f}s")
        runs[name] = h
    out["E1"] = runs

    # ===== E2: noisy piecewise-constant target =================================
    K, N2, sigma = 40, 20000, 0.02
    bp = np.sort(rng.uniform(0, 1, K - 1)); lv = rng.uniform(0, 1, K)
    f = lambda x: lv[np.searchsorted(bp, x)]
    X2 = rng.uniform(0, 1, N2); Y2 = f(X2) + rng.normal(0, sigma, N2)
    G = np.linspace(0, 1, 200_000)
    pA2 = dict(pA, max_pts=3000, split_var=0.05 ** 2, tol_x=0.01, tol_y=0.08, steps=1500)
    pB2 = dict(pB, tau=0.1, tau_rm=0.09, max_pts=3000)
    print(f"\nE2  noisy piecewise-constant target ({K} plateaus, noise {sigma}, N={N2}); ideal ~{K} points")
    print(f"{'variant':26s} {'points':>7s} {'train MAE':>10s} {'test RMSE':>10s} {'steps':>6s}")
    fits = {}
    for name, fn in [("A  literal (k=2)", lambda: train_A(X2, Y2, 2, pA2, rng, 0.1)),
                     ("B  improved", lambda: train_B(X2, Y2, pB2, rng, 0.1))]:
        t, h, st = fn()
        mae = metrics(t, X2, Y2, 0.1)[0]
        rmse = float(np.sqrt(np.mean((t.predict(G) - f(G)) ** 2)))
        print(f"{name:26s} {len(t):7d} {mae:10.4f} {rmse:10.4f} {st:6d}")
        fits[name] = t
    out["E2"] = (fits, bp, lv, f)

    # ===== E3: capacity sweep (random data, B with a memory cap) ===============
    print(f"\nE3  capacity sweep, B on random data (N={N}) -- no structure to exploit, so memory is the limit")
    print(f"{'cap (fraction of N)':>20s} {'points':>7s} {'recall':>7s} {'MAE':>7s} {'(chance MAE of 1/3 on the rest)':>34s}")
    caps = []
    for fr in (0.25, 0.5, 0.75, 1.0):
        t, h, st = train_B(X, Y, dict(pB, max_pts=int(fr * N), steps=800), rng, tol)
        mae, mx, rec = metrics(t, X, Y, tol)
        caps.append((fr, rec, mae))
        print(f"{fr:20.2f} {len(t):7d} {rec:7.3f} {mae:7.4f} {(1 - rec) / 3:34.4f}")
    out["E3"] = caps

    # ===== plots ===============================================================
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for name, h in out["E1"].items():
        ax[0, 0].semilogy(h[:, 0], np.maximum(h[:, 2], 1e-5), label=name)
        ax[0, 1].plot(h[:, 0], h[:, 1], label=name)
    ax[0, 0].set_title("E1 random memorisation: mean abs error"); ax[0, 0].set_xlabel("step"); ax[0, 0].legend(fontsize=8)
    ax[0, 1].axhline(N, color="k", ls=":", lw=1); ax[0, 1].set_title("E1: number of points (dotted = N)")
    ax[0, 1].set_xlabel("step")
    fits, bp, lv, f = out["E2"]
    ax[1, 0].plot(G[::40], f(G[::40]), "k", lw=2, label="true")
    cols = {"A  literal (k=2)": "tab:blue", "B  improved": "tab:red"}
    for name, t in fits.items():
        ax[1, 0].plot(G[::40], t.predict(G[::40]), color=cols[name], lw=1, label=f"{name} ({len(t)} pts)")
    ax[1, 0].set_title("E2 noisy step function"); ax[1, 0].legend(fontsize=8)
    c = np.array(out["E3"])
    ax[1, 1].plot(c[:, 0], c[:, 1], "o-", label="exact recall")
    ax[1, 1].plot([0, 1], [0, 1], "k:", label="y = capacity")
    ax[1, 1].set_xlabel("memory cap / N"); ax[1, 1].set_title("E3 capacity vs recall (random data)")
    ax[1, 1].legend()
    plt.tight_layout()
    plt.savefig("1d_discrete.png", dpi=110)


if __name__ == "__main__":
    main()


'''
This design is a prototype-based nearest-neighbour memory, close to
- LVQ
- growing neural gas
- resource-allocating networks.

Problems in the literal design
- Updating several neighbours (k>1). For memorisation, a prototype must hold exactly one sample's y. If its neighbours also pull on it, its y becomes a blend of nearby samples, which is the interpolation bias trying to avoid. The pull must be winner-take-all, or the neighbourhood must shrink to zero (as in a SOM).
- Moving a prototype toward x is wrong when its y disagrees. With random y, a nearby x says nothing about y. The prototype should only be nudged toward samples it already predicts well.
- Random splitting is wasteful. The sample that caused the conflict is already the best place for a new point. Storing it directly is one-shot learning, and the random copies then need many steps to separate.
- "Merge if x and y are close" is not error-bounded. With random y it merges unrelated points by chance. A better test is whether the neighbours alone already predict every sample in the cell within a tolerance. This removal is exact and bounded.
- "Stop if stabilizes" is ambiguous. Better to stop when every sample is within tolerance and the structure has stopped changing.
- Memory has a hard floor. Random y values are incompressible, so you need about one point per sample. Held-out accuracy on random data is meaningless (expected error is 2σ², pure chance). Compression only appears when the data has structure.

Improved design (B)
- Lookup: winner-take-all.
- Learning: if |y - ŷ| ≤ τ, nudge the winner's x and y toward the sample. Otherwise store the sample itself as a new point, at most one per cell per batch.
- Merging: drop a point if its neighbours predict all its samples within τ, never removing two neighbours at once.
- Stopping: when all samples are within τ and nothing changes.

Results

Both versions run in about 3s for the whole script. The hyperparameters for A are my own picks and not tuned to their limit.

E1: random x → random y, N = 3000, tolerance 0.01

Variant	Points	Mean abs error	Max error	Recall within 0.01	Steps
A, literal (k=2)	4535	0.0046	0.47	92.0%	2000 (never stabilised)
A, winner-only (k=1)	4676	0.0004	0.24	99.6%	440
B, improved	2958	0.0001	0.008	100%	100

- Literal A creates 50% more points than there are samples, because the random copies pile up, and it never reaches exact recall.
Winner-only A confirms the k>1 diagnosis, since it fixes most of the error.
B stays within τ on every sample. It ends with 42 fewer points than N, which is only the tolerance-bounded merging.

E2: noisy step function (40 plateaus, noise 0.02), where compression should appear

Variant	Points	Test RMSE (vs the true function)
A, literal	190	0.089
B, improved	92	0.023

B lands near the noise floor of 0.02 with half the points. It does not reach the ideal of about 40, because points near the breakpoints are kept.

E3: capacity sweep on random data

Exact recall tracks the memory cap almost exactly: 26%, 51%, 76% and 100% at caps of 25%, 50%, 75% and 100% of N.
The remaining samples get roughly chance error. That is the information-theoretic limit and not a flaw in the algorithm.
Caveats
This is 1-D, where "nearest" is a sorted array. In higher dimensions you would need a KD-tree or approximate nearest-neighbour index. The novelty-insert and redundancy-removal rules carry over unchanged, but the parity trick for safe removal would need replacing.
The structured test uses a piecewise-constant target, which suits 1-NN. For smooth targets, combine this with the interpolation design from before.

Result image: error curves, point counts, the E2 fits and the capacity curve.
'''
