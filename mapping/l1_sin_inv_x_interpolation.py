"""
L1 -- interpolating adaptive table (v1) on y = sin(1/x), x in [0.01, 1].

    x (random samples) --> AdaptiveInterp1D (knots grow where the fit is bad, shrink where it is not) --> y

  adaptive      starts with 32 even knots; refine / prune every 20 steps; stops when the worst held-out segment is good enough
  uniform grid  same number of knots, evenly spaced, same local update rule (3x the steps)
  log grid      same number of knots, log-spaced (hand-designed for this function)

usage:  python lead_in/l1_sin_inv_x_interpolation.py [--seeds 1] [--quick]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, Timer, base_parser, get_device, log_row, set_seed
from memlayers import AdaptiveInterp1D

LO, HI = 0.01, 1.0
OUT = RESULTS / "l1_sin_inv_x.jsonl"


def run(seed, quick, device):
    set_seed(seed)
    n = 40_000 if quick else 400_000
    f = lambda x: torch.sin(1.0 / x)
    X = torch.empty(n, device=device).uniform_(LO, HI); Y = f(X)
    Xv = torch.empty(50_000, device=device).uniform_(LO, HI); Yv = f(Xv)
    Xt = torch.linspace(LO, HI, 400_000, device=device); Yt = f(Xt)

    def metrics(m):
        e = (m(Xt) - Yt).abs()
        return e.pow(2).mean().sqrt().item(), e.max().item()

    models, rows = {}, []
    with Timer() as t:
        ad = AdaptiveInterp1D(LO, HI, n0=32).to(device)
        hist, used = ad.fit(X, Y, Xv, Yv, steps=300 if quick else 4000, stop_tol=0.02)
    models["adaptive"] = ad
    n_knots = len(ad)
    rows.append(dict(model="adaptive", knots=n_knots, steps=used, seed=seed, time=t.dt, **dict(zip(("rmse", "max_err"), metrics(ad)))))
    for name, knots in (("uniform grid", torch.linspace(LO, HI, n_knots)), ("log grid", torch.logspace(-2, 0, n_knots))):
        m = AdaptiveInterp1D(knots=knots).to(device)
        for _ in range(3 * used):
            b = torch.randint(0, n, (min(20000, n),), device=device)
            m.fit_step(X[b], Y[b])
        models[name] = m
        rows.append(dict(model=name, knots=n_knots, steps=3 * used, seed=seed, time=0.0, **dict(zip(("rmse", "max_err"), metrics(m)))))
    for r in rows:
        log_row(OUT, r)
        print(f"{r['model']:14s} knots {r['knots']:5d}  test rmse {r['rmse']:.4f}  max err {r['max_err']:.3f}")
    return models, hist, Xt, Yt


def plot(models, hist, device):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    z = torch.linspace(0.010, 0.030, 5000, device=device)
    ax[0, 0].plot(z.cpu(), torch.sin(1 / z).cpu(), "k", lw=1, label="target")
    for (name, m), c in zip(models.items(), ("r--", "b:", "g:")):
        ax[0, 0].plot(z.cpu(), m(z).detach().cpu(), c, lw=1, label=f"{name} ({len(m)} knots)")
    ax[0, 0].set_title("hardest region [0.01, 0.03]"); ax[0, 0].legend(fontsize=8)
    Xt = torch.linspace(LO, HI, 20000, device=device)
    ax[0, 1].semilogx(Xt.cpu(), torch.sin(1 / Xt).cpu(), "k", lw=.5); ax[0, 1].semilogx(Xt.cpu(), models["adaptive"](Xt).detach().cpu(), "r", lw=.5)
    ax[0, 1].set_title("full range (log x): target vs adaptive")
    h = torch.tensor(hist)
    ax[1, 0].semilogy(h[:, 0], h[:, 1], label="batch RMSE"); ax[1, 0].semilogy(h[:, 0], h[:, 2], label="val RMSE"); ax[1, 0].legend()
    a2 = ax[1, 0].twinx(); a2.plot(h[:, 0], h[:, 3], "g", alpha=.5); a2.set_ylabel("knots", color="g"); ax[1, 0].set_title("training")
    ax[1, 1].hist(torch.log10(models["adaptive"].x).cpu(), bins=60, color="r", alpha=.7); ax[1, 1].set_xlabel("log10(x) of knot")
    ax[1, 1].set_title("where the knots ended up")
    plt.tight_layout(); plt.savefig(RESULTS / "l1_sin_inv_x.png", dpi=110)


if __name__ == "__main__":
    a = base_parser(__doc__).parse_args()
    dev = get_device(a.device)
    for s in range(a.seeds):
        out = run(s, a.quick, dev)
    plot(*out[:2], dev)
