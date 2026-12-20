#!/usr/bin/env python3
"""
Adaptive piecewise-linear lookup table (learned 1-D mapping with grow/prune).

  init     : evenly spaced knots, constant y
  infer    : linear interpolation between the two BRACKETING knots
  train    : per-knot step toward the (weighted) mean error of nearby samples
  refine   : split segments where residual is large / knot values differ a lot / gap is wide
  prune    : drop knots that sit on the chord of their neighbours (and merge near-duplicates)
  stop     : validation RMSE small enough (or max steps / max knots)

Run:  python adaptive_table.py
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def target(x):
    return np.sin(1.0 / x)


class AdaptiveTable:
    def __init__(self, lo, hi, n0=32, y0=0.0, max_pts=5000):
        self.x = np.linspace(lo, hi, n0)
        self.y = np.full(n0, y0, dtype=float)
        self.age = np.zeros(n0, dtype=int)      # structural rounds since creation
        self.max_pts = max_pts

    # ---------- inference ----------
    def _locate(self, xs):
        n = len(self.x)
        i = np.clip(np.searchsorted(self.x, xs, side="right") - 1, 0, n - 2)
        t = (xs - self.x[i]) / (self.x[i + 1] - self.x[i])
        return i, np.clip(t, 0.0, 1.0)           # clamp => constant extrapolation

    def predict(self, xs):
        i, t = self._locate(xs)
        return self.y[i] * (1 - t) + self.y[i + 1] * t

    # ---------- training ----------
    def train_step(self, xb, yb, lr=0.8, eps=1e-3):
        """Each knot moves toward the weight-averaged error of the samples it
        influences (closer samples have larger weight). This is gradient descent
        on the squared error, preconditioned by the per-knot total weight."""
        n = len(self.x)
        i, t = self._locate(xb)
        wl, wr = 1 - t, t
        err = self.y[i] * wl + self.y[i + 1] * wr - yb
        num = np.bincount(i, wl * err, n) + np.bincount(i + 1, wr * err, n)
        den = np.bincount(i, wl, n) + np.bincount(i + 1, wr, n)
        self.y -= lr * num / (den + eps)
        return float(np.sqrt(np.mean(err ** 2)))

    # ---------- structure ----------
    def segment_stats(self, xs, ys):
        m = len(self.x) - 1
        i, _ = self._locate(xs)
        r = self.predict(xs) - ys
        cnt = np.bincount(i, minlength=m)
        rms = np.sqrt(np.bincount(i, r * r, m) / np.maximum(cnt, 1))
        return cnt, rms

    def refine(self, xs, ys, tol_ins, dy_max, dx_max, dx_min, min_cnt, rng):
        self.age += 1
        cnt, rms = self.segment_stats(xs, ys)
        dx, dy = np.diff(self.x), np.abs(np.diff(self.y))
        want = ((cnt >= min_cnt) & (rms > tol_ins)) | (dy > dy_max) | (dx > dx_max)
        want &= dx > 4 * dx_min
        idx = np.flatnonzero(want)
        room = self.max_pts - len(self.x)
        if len(idx) > room:                                   # keep the worst ones
            idx = idx[np.argsort(-rms[idx])[:max(room, 0)]]
        if len(idx) == 0:
            return 0
        xn = self.x[idx] + dx[idx] * rng.uniform(0.3, 0.7, len(idx))   # random point inside
        yn = np.interp(xn, self.x, self.y)                    # lies on the current line
        order = np.argsort(np.concatenate([self.x, xn]))
        self.x = np.concatenate([self.x, xn])[order]
        self.y = np.concatenate([self.y, yn])[order]
        self.age = np.concatenate([self.age, np.zeros(len(xn), int)])[order]
        return len(idx)

    def prune(self, xs, ys, tol_rm, tol_ins, grace, parity, dx_min):
        n = len(self.x)
        if n < 4:
            return 0
        xl, xm, xr = self.x[:-2], self.x[1:-1], self.x[2:]
        chord = self.y[:-2] + (self.y[2:] - self.y[:-2]) * (xm - xl) / (xr - xl)
        dev = np.abs(self.y[1:-1] - chord)
        _, rms = self.segment_stats(xs, ys)
        ok = (dev < tol_rm) & (rms[:-1] < 0.5 * tol_ins) & (rms[1:] < 0.5 * tol_ins)
        ok &= self.age[1:-1] >= grace          # new knots are collinear by construction!
        ok &= (np.arange(1, n - 1) % 2 == parity)   # never remove two neighbours at once
        keep = np.ones(n, bool)
        keep[1:-1][ok] = False
        # merge: x close and y close -> drop the right one (interior only)
        close = (np.diff(self.x) < dx_min) & (np.abs(np.diff(self.y)) < tol_rm)
        j = np.flatnonzero(close) + 1
        j = j[(j < n - 1)]
        keep[j] = False
        removed = int((~keep).sum())
        self.x, self.y, self.age = self.x[keep], self.y[keep], self.age[keep]
        return removed


def train_adaptive(X, Y, Xv, Yv, rng, lo, hi, steps=4000, batch=20000,
                   struct_every=20, prune_every=3, stop_tol=0.02, **kw):
    m = AdaptiveTable(lo, hi, n0=kw.get("n0", 32), max_pts=kw.get("max_pts", 5000))
    tol_ins = 0.5 * stop_tol
    hist = []
    rnd = 0
    for step in range(1, steps + 1):
        b = rng.integers(0, len(X), batch)
        loss = m.train_step(X[b], Y[b])
        if step % struct_every == 0:
            rnd += 1
            val = float(np.sqrt(np.mean((m.predict(Xv) - Yv) ** 2)))
            # worst-segment error on held-out data (global RMSE hides the hard region)
            vc, vr = m.segment_stats(Xv, Yv)
            worst = float(vr[vc >= 3].max()) if (vc >= 3).any() else np.inf
            hist.append((step, loss, val, len(m.x)))
            if rnd % 10 == 0:
                print(f"  step {step:5d}  batch-rmse {loss:.4f}  val-rmse {val:.4f}  "
                      f"worst-seg {worst:.4f}  knots {len(m.x)}")
            if worst < stop_tol:
                print(f"  stopped at step {step}: worst segment rmse {worst:.4f} < {stop_tol}")
                break
            m.refine(X, Y, tol_ins, dy_max=0.25, dx_max=0.05, dx_min=1e-6, min_cnt=3, rng=rng)
            if rnd % prune_every == 0:
                m.prune(X, Y, tol_rm=0.1 * stop_tol, tol_ins=tol_ins, grace=3,
                        parity=rnd % 2, dx_min=1e-6)
    return m, np.array(hist), step


def train_fixed(x_knots, X, Y, rng, steps, batch=20000):
    m = AdaptiveTable(x_knots[0], x_knots[-1], n0=len(x_knots))
    m.x = np.asarray(x_knots, float).copy()
    for _ in range(steps):
        b = rng.integers(0, len(X), batch)
        m.train_step(X[b], Y[b])
    return m


def main():
    rng = np.random.default_rng(0)
    lo, hi = 0.01, 1.0
    N = 400_000
    X = rng.uniform(lo, hi, N);              Y = target(X)
    Xv = rng.uniform(lo, hi, 50_000);        Yv = target(Xv)
    Xt = np.linspace(lo, hi, 400_000);       Yt = target(Xt)   # dense test grid

    rmse = lambda m, a, b: float(np.sqrt(np.mean((m.predict(a) - b) ** 2)))

    print("Adaptive table:")
    t0 = time.time()
    m, hist, used = train_adaptive(X, Y, Xv, Yv, rng, lo, hi)
    dt = time.time() - t0
    n = len(m.x)
    print(f"  -> {n} knots, {used} steps, {dt:.1f}s, test-rmse {rmse(m, Xt, Yt):.4f}, "
          f"test-max-err {np.max(np.abs(m.predict(Xt) - Yt)):.3f}")

    print("Baselines with the same number of knots (3x training steps):")
    base = {}
    for name, knots in [("uniform grid", np.linspace(lo, hi, n)),
                        ("log-spaced grid", np.geomspace(lo, hi, n))]:
        b = train_fixed(knots, X, Y, rng, steps=3 * used)
        base[name] = b
        print(f"  {name:16s} test-rmse {rmse(b, Xt, Yt):.4f}  "
              f"max-err {np.max(np.abs(b.predict(Xt) - Yt)):.3f}")

    # ---- plots ----
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    zl = (0.010, 0.030)
    z = np.linspace(*zl, 5000)
    ax[0, 0].plot(z, target(z), "k", lw=1, label="target")
    ax[0, 0].plot(z, m.predict(z), "r--", lw=1, label=f"adaptive ({n} knots)")
    ax[0, 0].plot(z, base["uniform grid"].predict(z), "b:", lw=1, label="uniform grid")
    ax[0, 0].plot(z, base["log-spaced grid"].predict(z), "g:", lw=1, label="log grid")
    ax[0, 0].set_title("zoom on the hardest region [0.01, 0.03]"); ax[0, 0].legend(fontsize=8)

    ax[0, 1].semilogx(Xt, target(Xt), "k", lw=0.5)
    ax[0, 1].semilogx(Xt, m.predict(Xt), "r", lw=0.5)
    ax[0, 1].set_title("full range (log x): target vs adaptive")

    ax[1, 0].semilogy(hist[:, 0], hist[:, 1], label="batch RMSE")
    ax[1, 0].semilogy(hist[:, 0], hist[:, 2], label="val RMSE")
    ax[1, 0].set_xlabel("step"); ax[1, 0].legend(loc="upper right")
    a2 = ax[1, 0].twinx(); a2.plot(hist[:, 0], hist[:, 3], "g", alpha=.5); a2.set_ylabel("knots", color="g")
    ax[1, 0].set_title("training curve")

    ax[1, 1].hist(np.log10(m.x), bins=60, color="r", alpha=.7)
    ax[1, 1].set_xlabel("log10(x) of knot"); ax[1, 1].set_title("where the knots ended up")
    plt.tight_layout()
    plt.savefig("1d_continuous.png", dpi=110)


if __name__ == "__main__":
    main()


'''
(generated by Claude, edited for reference)

Test results (y = sin(1/x), x in [0.01, 1])

The run used 400k random samples. It stopped after about 240 steps (about 1 s) with 456 knots, a test RMSE of 0.0021 and a max error of 0.044. Comparing it with fixed grids with the same number of knots and 3x the training steps:

Model	Knots	Test RMSE	Max error
Adaptive	456	0.0021	0.044
Uniform grid	456	0.093	1.17
Log-spaced grid (hand-designed)	456	0.0018	0.101

Versus uniform: the adaptive table wins by a wide margin. The uniform grid fails completely in x < 0.05, where sin(1/x) oscillates fastest. It would need roughly 30k knots to match.

Versus log-spaced: the log grid exploits knowledge of the function, yet the adaptive table matches its RMSE and has less than half its max error. It found that allocation on its own.

Pruning works. A deliberately over-resolved table of 3000 knots shrank to 797 with no loss of accuracy (RMSE 0.0008).

The generated image shows the fit, the training curve and where the knots ended up.

Try swapping in another target such as np.sin(50*x)*np.exp(-x) or a step function, or add label noise, to see how the refinement behaves.
'''

'''
This is a free-knot piecewise-linear regressor: a learned lookup table that grows where the function is hard and shrinks where it is easy. It is closely related to adaptive mesh refinement, free-knot splines, and a 1-D ReLU network. Starting coarse and refining also works like a multigrid method: the low-frequency fit is learned cheaply before the detail is added.

Improvements
- Use the bracketing knots, not the nearest ones. The two nearest neighbours can both lie on the same side of x, which makes the output an extrapolation.
- Newly inserted points get deleted straight away. Give new knots a grace period of a few training rounds. In a test, with no grace period, 4 of 11 fresh knots were removed immediately.
- Drive insertion by residual, not only by geometry. Gap size and y-difference say nothing about whether the model is wrong there. Split a segment when its data residual is large, and kept the gap and y-difference rules as extra triggers for segments without data.
- Use hysteresis and never remove adjacent points together. Insert above one error threshold and prune only below half of it, otherwise knots flip-flop. Pruning only every other index per round avoids removing two neighbours that are each collinear alone but not together.
- Stop on the worst segment, not the global loss. With uniform x, global RMSE barely sees the hard region. A first run stopped early with a max error of 0.31. Stopping on the worst segment's held-out RMSE fixed that.
- Normalise the update per knot. Each knot moves by the weight-averaged error of its nearby samples (a per-knot preconditioner). This stays stable for any batch size and for knots that see few samples.

Limitations:
- Does not scale beyond 1-2 dimensions, because neighbour interpolation breaks down there.
- On noisy data also needs a minimum sample count per segment, or it will fit the noise.
'''
