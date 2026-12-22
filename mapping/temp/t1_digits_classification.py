"""
T1 -- digits classification (sklearn digits, 64-d input, 10 classes) with a memory layer in series.

    plain MLP :      x -> Linear(64,128) -> ReLU -> Linear(128,16) -> ReLU -> Linear(16,10)                     (+ 'wide' variant)
    memory net:      x -> Linear(64,128) -> ReLU -> Linear(128,16) -> L2-norm = z -> MemoryLayer(16 -> 16) -> Linear(16,10)
                     modes: hard_none | hard_aux | ste | soft   (how gradient passes the lookup)   +/- drift compensation
    The memory starts with one entry per class, grows on error, shrinks on evidence (prune_dead=True: stationary data).

question: does an explicit memory layer cost accuracy on an ordinary smooth task, and what happens when the lookup cuts the gradient?

usage:  python tasks/t1_digits_classification.py [--seeds 5] [--fractions 0.1 0.3 1.0] [--epochs 60] [--quick]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, accuracy, base_parser, fit, fmt, get_device, load_rows, log_row, make_digits, set_seed, Timer
from models import MemoryNet, PlainMLP

OUT = RESULTS / "t1_digits.jsonl"


def build(name, max_entries=600):
    kw = dict(d_in=64, ncls=10, max_entries=max_entries)
    return {
        "plain (d=16)":      lambda: PlainMLP([64, 128, 16, 10]),
        "plain wide":        lambda: PlainMLP([64, 128, 96, 10]),
        "mem hard, no grad": lambda: MemoryNet(mode="hard_none", **kw),
        "mem hard + aux":    lambda: MemoryNet(mode="hard_aux", **kw),
        "mem hard + STE":    lambda: MemoryNet(mode="ste", **kw),
        "mem soft (orig.)":  lambda: MemoryNet(mode="soft", **kw),
        "mem soft + drift":  lambda: MemoryNet(mode="soft", drift=True, **kw),
    }[name]()


MODELS = ["plain (d=16)", "plain wide", "mem hard, no grad", "mem hard + aux", "mem hard + STE", "mem soft (orig.)", "mem soft + drift"]


def main(a):
    dev = get_device(a.device)
    epochs = 3 if a.quick else a.epochs
    for seed in range(a.seeds):
        Xtr, ytr, Xte, yte = make_digits(seed, device=dev)
        for frac in a.fractions:
            set_seed(1000 + seed)
            sub = torch.randperm(len(Xtr), device=dev)[:max(int(frac * len(Xtr)), 50)]
            for name in MODELS:
                m = build(name).to(dev)
                with Timer() as t:
                    hist = fit(m, Xtr[sub], ytr[sub], epochs, batch=64, eval_fn=lambda mm: {"test": accuracy(mm.predict(Xte), yte)})
                row = dict(seed=seed, frac=frac, model=name, test=hist[-1]["test"], entries=m.n_entries(), params=m.n_params(),
                           time=t.dt, entries_curve=[h["entries"] for h in hist])
                log_row(OUT, row)
                print(f"seed {seed} frac {frac:.1f} {name:20s} test {row['test']:.3f} entries {row['entries']:4d} params {row['params']:6d} {t.dt:5.1f}s", flush=True)


def report():
    rows = load_rows(OUT)
    fr = sorted({r["frac"] for r in rows}); models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    print("\ntest accuracy %, mean ± std over seeds")
    print(f"{'model':20s}" + "".join(f"{'train ' + str(int(f * 100)) + '%':>14s}" for f in fr) + f"{'entries@max':>12s}{'params@max':>11s}")
    for m in models:
        sel = lambda f: [r for r in rows if r["model"] == m and r["frac"] == f]
        print(f"{m:20s}" + "".join(f"{fmt(sel(f), 'test'):>14s}" for f in fr)
              + f"{sum(r['entries'] for r in sel(fr[-1])) / len(sel(fr[-1])):12.0f}{sum(r['params'] for r in sel(fr[-1])) / len(sel(fr[-1])):11.0f}")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for m in models:
        ax[0].plot([100 * f for f in fr], [100 * sum(r["test"] for r in rows if r["model"] == m and r["frac"] == f) /
                                            max(1, sum(1 for r in rows if r["model"] == m and r["frac"] == f)) for f in fr], "o-", label=m)
    ax[0].set_xscale("log"); ax[0].set_xlabel("% of training set"); ax[0].set_ylabel("test accuracy %"); ax[0].legend(fontsize=7); ax[0].set_title("T1 digits: accuracy vs training size")
    for m in ("mem hard + aux", "mem soft (orig.)", "mem soft + drift", "mem hard, no grad"):
        c = [r["entries_curve"] for r in rows if r["model"] == m and r["frac"] == fr[-1]]
        if c:
            ax[1].plot(torch.tensor(c, dtype=torch.float).mean(0), label=m)
    ax[1].set_yscale("log"); ax[1].set_xlabel("epoch"); ax[1].set_title("number of mappings in the layer"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(RESULTS / "t1_digits.png", dpi=110)


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.3, 1.0])
    p.add_argument("--epochs", type=int, default=60)
    a = p.parse_args()
    if a.quick:
        a.seeds, a.fractions = 1, [1.0]
    main(a); report()
