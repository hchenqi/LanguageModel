"""
T2 -- class-incremental digits: train on classes 0-4, then on 5-9 only (no replay of old data), test on all ten.

    same networks as T1.  Differences for the memory nets:
      * prune_dead=False  : an entry that owns no sample in the *current* data is not evidence of redundancy
      * drift             : keys follow their anchors while the encoder keeps training on the new classes
      * 'frozen enc'      : the encoder is frozen after task 1 (only the head and the memory still change)

    plain MLP          x -> 128 -> 16 -> 10 (one shared 10-way head)
    mem soft [+drift]  x -> encoder -> z -> MemoryLayer(soft) -> head
    mem hard+aux+drift x -> encoder -> z -> MemoryLayer(hard) -> head, aux linear classifier on z trains the encoder

usage:  python tasks/t2_digits_class_incremental.py [--seeds 5] [--epochs 30] [--quick]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, accuracy, base_parser, fit, fmt, get_device, load_rows, log_row, make_digits, set_seed
from models import MemoryNet, PlainMLP

OUT = RESULTS / "t2_class_incremental.jsonl"
KW = dict(d_in=64, ncls=10, max_entries=600, prune_dead=False)
VARIANTS = {
    "plain":                         lambda: PlainMLP([64, 128, 16, 10]),
    "mem soft":                      lambda: MemoryNet(mode="soft", **KW),
    "mem soft + drift":              lambda: MemoryNet(mode="soft", drift=True, **KW),
    "mem soft + drift, frozen enc":  lambda: MemoryNet(mode="soft", drift=True, **KW),
    "mem hard + aux + drift":        lambda: MemoryNet(mode="hard_aux", drift=True, **KW),
}


def main(a):
    dev = get_device(a.device)
    e = 2 if a.quick else a.epochs
    for seed in range(a.seeds):
        Xtr, ytr, Xte, yte = make_digits(seed, device=dev)
        A, B, At, Bt = ytr < 5, ytr >= 5, yte < 5, yte >= 5
        for name, mk in VARIANTS.items():
            set_seed(200 + seed)
            m = mk().to(dev)
            fit(m, Xtr[A], ytr[A], e)
            t1, m1 = accuracy(m.predict(Xte[At]), yte[At]), m.n_entries()
            if "frozen" in name:
                m.freeze_encoder()
            fit(m, Xtr[B], ytr[B], e, init_memory=False)
            p = m.predict(Xte)
            row = dict(seed=seed, model=name, task1=t1, old=accuracy(p[At], yte[At]), new=accuracy(p[Bt], yte[Bt]),
                       all=accuracy(p, yte), entries_t1=m1, entries_t2=m.n_entries())
            log_row(OUT, row)
            print(f"seed {seed} {name:30s} after T1 {t1:.3f} | after T2: old {row['old']:.3f} new {row['new']:.3f} all {row['all']:.3f} entries {m1}->{m.n_entries()}", flush=True)


def report():
    rows = load_rows(OUT); models = [m for m in VARIANTS if any(r["model"] == m for r in rows)]
    print("\ntest accuracy %, mean ± std")
    print(f"{'model':32s}{'after T1':>12s}{'T2: old':>12s}{'T2: new':>12s}{'T2: all':>12s}")
    for m in models:
        sel = [r for r in rows if r["model"] == m]
        print(f"{m:32s}" + "".join(f"{fmt(sel, k):>12s}" for k in ("task1", "old", "new", "all")))
    fig, ax = plt.subplots(figsize=(9, 4.5)); w = 0.27
    for i, (k, lab) in enumerate((("task1", "after task 1 (classes 0-4)"), ("old", "after task 2: old classes"), ("new", "after task 2: new classes"))):
        ax.bar([j + (i - 1) * w for j in range(len(models))], [100 * sum(r[k] for r in rows if r["model"] == m) / sum(1 for r in rows if r["model"] == m) for m in models], w, label=lab)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m.replace(", ", ",\n").replace(" + ", "+\n") for m in models], fontsize=7)
    ax.set_ylim(0, 125); ax.legend(fontsize=7, ncol=3, loc="upper center"); ax.set_title("T2 class-incremental digits: forgetting")
    plt.tight_layout(); plt.savefig(RESULTS / "t2_class_incremental.png", dpi=110)


if __name__ == "__main__":
    p = base_parser(__doc__); p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    if a.quick:
        a.seeds = 1
    main(a); report()
