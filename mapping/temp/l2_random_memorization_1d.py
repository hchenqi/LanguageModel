"""
L2 -- discrete mapping table (v2): memorising random pairs, and compressing structured ones.

    x --> PrototypeTable (nearest stored key, no interpolation) --> y

  E1  random x -> random y, N pairs     literal design (k=2 and k=1)  vs  improved design
  E2  noisy 40-plateau step function    does the table compress when there is structure?
  E3  capacity sweep (improved design)  recall is limited by the number of entries when y is random

  literal  : k nearest keys move toward (x, y), closer = faster; split entries whose samples disagree; merge entries close in x and y
  improved : winner-take-all; nudge the winner only if it is already right within tau, else store the sample itself;
             drop an entry when its runner-up already predicts all its samples within tau

usage:  python lead_in/l2_random_memorization_1d.py [--seeds 1] [--quick]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, Timer, base_parser, get_device, log_row, make_step_function, set_seed
from memlayers import PrototypeTable

OUT = RESULTS / "l2_random_memorization.jsonl"


def init_table(max_entries, device, M0=16):
    t = PrototypeTable(1, 1, max_entries).to(device)
    t.reset(torch.linspace(0, 1, M0, device=device)[:, None], torch.full((M0, 1), 0.5, device=device))
    return t


def metrics(t, X, Y, tol):
    e = (t(X) - Y).abs().squeeze(1)
    return e.mean().item(), e.max().item(), (e <= tol).float().mean().item()


def train_literal(X, Y, k, p, tol):
    t, N = init_table(p["max_pts"], X.device), len(X)
    hist, calm, prev, step = [], 0, None, 0
    for step in range(1, p["steps"] + 1):
        b = torch.randint(0, N, (p["batch"],), device=X.device)
        t.literal_step(X[b], Y[b], k=k, lr=p["lr0"] * p["decay"] ** step)
        if step % p["S"]:
            continue
        rnd = step // p["S"]
        split = t.literal_split(X, Y, p["split_var"], p["n_extra"])
        merged = t.literal_merge(p["tol_x"], p["tol_y"]) if rnd % p["merge_every"] == 0 else 0
        mae, _, rec = metrics(t, X, Y, tol)
        hist.append((step, len(t), mae, rec))
        calm = calm + 1 if (split == 0 and merged == 0 and prev is not None and abs(mae - prev) < 1e-4) else 0
        prev = mae
        if calm >= p["patience"]:
            break
    return t, hist, step


def train_improved(X, Y, p, tol):
    t, N = init_table(p["max_pts"], X.device), len(X)
    hist, still, step, last_M = [], 0, 0, -1
    for step in range(1, p["steps"] + 1):
        b = torch.randint(0, N, (p["batch"],), device=X.device)
        t.improved_step(X[b], Y[b], p["tau"], lr=p["lr0"] * p["decay"] ** step)
        if step % p["S"]:
            continue
        removed = t.prune_redundant(X, Y, p["tau_rm"])
        mae, mx, rec = metrics(t, X, Y, tol)
        hist.append((step, len(t), mae, rec))
        changed = removed > 0 or len(t) != last_M
        last_M = len(t)
        ok = mx <= p["tau"] or len(t) >= p["max_pts"]
        still = still + 1 if (ok and not changed) else 0
        if still >= p["patience"]:
            break
    return t, hist, step


def main(a):
    dev = get_device(a.device)
    N, tol = (600 if a.quick else 3000), 0.01
    pA = dict(steps=300 if a.quick else 2000, batch=512, lr0=0.5, decay=0.997, S=10, split_var=1e-4, n_extra=2, max_pts=2 * N,
              merge_every=3, tol_x=0.25 / N, tol_y=0.02, patience=5)
    pB = dict(steps=200 if a.quick else 600, batch=1024, lr0=0.3, decay=0.97, S=5, tau=tol, tau_rm=0.9 * tol, max_pts=2 * N, patience=3)
    e1_hist = {}
    for seed in range(a.seeds):
        set_seed(seed)
        X = torch.rand(N, 1, device=dev); Y = torch.rand(N, 1, device=dev)
        print(f"\nE1 random memorisation, N={N}, seed {seed}\n{'variant':22s}{'points':>7s}{'MAE':>9s}{'max err':>9s}{'recall':>8s}{'steps':>7s}")
        for name, fn in (("literal (k=2)", lambda: train_literal(X, Y, 2, pA, tol)), ("literal winner-only (k=1)", lambda: train_literal(X, Y, 1, pA, tol)),
                         ("improved", lambda: train_improved(X, Y, pB, tol))):
            with Timer() as tm:
                t, h, st = fn()
            mae, mx, rec = metrics(t, X, Y, tol)
            log_row(OUT, dict(exp="E1", seed=seed, model=name, points=len(t), mae=mae, max_err=mx, recall=rec, steps=st, time=tm.dt))
            print(f"{name:22s}{len(t):7d}{mae:9.4f}{mx:9.3f}{rec:8.3f}{st:7d}")
            e1_hist[name] = h
        # ---- E2
        N2 = 2000 if a.quick else 20000
        X2, Y2, f, _, _ = make_step_function(seed, 40, N2, 0.02, dev)
        G = torch.linspace(0, 1, 50000, device=dev)[:, None]
        truth = torch.as_tensor(f(G.squeeze(1).cpu().numpy()), dtype=torch.float32, device=dev)[:, None]
        pA2, pB2 = dict(pA, max_pts=3000, split_var=0.05 ** 2, tol_x=0.01, tol_y=0.08), dict(pB, tau=0.1, tau_rm=0.09, max_pts=3000)
        print(f"\nE2 noisy step function (40 plateaus, N={N2}); ideal ~40 points\n{'variant':22s}{'points':>7s}{'train MAE':>11s}{'test RMSE':>11s}")
        fits = {}
        for name, fn in (("literal (k=2)", lambda: train_literal(X2, Y2, 2, pA2, 0.1)), ("improved", lambda: train_improved(X2, Y2, pB2, 0.1))):
            t, h, st = fn()
            mae = metrics(t, X2, Y2, 0.1)[0]; rmse = (t(G) - truth).pow(2).mean().sqrt().item()
            log_row(OUT, dict(exp="E2", seed=seed, model=name, points=len(t), train_mae=mae, test_rmse=rmse, steps=st))
            print(f"{name:22s}{len(t):7d}{mae:11.4f}{rmse:11.4f}"); fits[name] = t
        # ---- E3
        print(f"\nE3 capacity sweep (improved design, random data, N={N})\n{'cap / N':>8s}{'points':>8s}{'recall':>8s}{'MAE':>8s}")
        caps = []
        for fr in (0.25, 0.5, 0.75, 1.0):
            t, _, _ = train_improved(X, Y, dict(pB, max_pts=int(fr * N), steps=3 * pB["steps"]), tol)
            mae, _, rec = metrics(t, X, Y, tol); caps.append((fr, rec))
            log_row(OUT, dict(exp="E3", seed=seed, cap=fr, points=len(t), recall=rec, mae=mae))
            print(f"{fr:8.2f}{len(t):8d}{rec:8.3f}{mae:8.4f}")
    # ---- figure (last seed)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for name, h in e1_hist.items():
        h = torch.tensor(h); ax[0, 0].semilogy(h[:, 0], h[:, 2].clamp_min(1e-5), label=name); ax[0, 1].plot(h[:, 0], h[:, 1], label=name)
    ax[0, 0].set_title("E1 mean abs error"); ax[0, 0].legend(fontsize=8); ax[0, 1].axhline(N, color="k", ls=":"); ax[0, 1].set_title("E1 number of points (dotted = N)")
    g = G[::50, 0].cpu()
    ax[1, 0].plot(g, truth[::50, 0].cpu(), "k", lw=2, label="true")
    for name, t in fits.items():
        ax[1, 0].plot(g, t(G[::50]).cpu()[:, 0], lw=1, label=f"{name} ({len(t)} pts)")
    ax[1, 0].set_title("E2 noisy step function"); ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot([c for c, _ in caps], [r for _, r in caps], "o-", label="exact recall"); ax[1, 1].plot([0, 1], [0, 1], "k:", label="y = capacity")
    ax[1, 1].set_xlabel("memory cap / N"); ax[1, 1].set_title("E3 capacity vs recall"); ax[1, 1].legend()
    plt.tight_layout(); plt.savefig(RESULTS / "l2_random_memorization.png", dpi=110)


if __name__ == "__main__":
    main(base_parser(__doc__).parse_args())
