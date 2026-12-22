"""
T4 -- facts then edits.  F random facts (a 32-d key vector -> one of 8 labels; observed 4x with noise sigma=0.15), learned first.
      Then 20% of the facts get a NEW label, shown twice each, and *nothing else is shown* (no replay of the unedited facts).
      Test: fresh noisy observations.  Metrics: recall after phase 1 | edited facts (new label) | unedited facts (old label).

  plain wide / XL     MLP 32-128-96-8 / 32-512-256-8, fine-tuned on the edit stream only
  kNN-LM              frozen plain-wide + append-only store: edits are appended, old entries are never removed
  mem dynamic         x -> encoder -> z -> MemoryLayer(soft) -> head   (series layout), drift compensation, overwrite_sim=0.95
                      so that a new label for an already stored key overwrites the entry instead of competing with it
  mem dynamic, enc frozen in edit phase    same, but the encoder is frozen while the edits are applied
  mem fixed-size      same net, same number of entries after phase 1, never grown or pruned (edits only via the values' gradient)

usage:  python tasks/t4_fact_stream_with_edits.py [--sizes 300 1000 3000] [--seeds 2] [--quick]
"""
import sys
import copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, Timer, accuracy, base_parser, fit, fmt, get_device, load_rows, log_row, make_facts, set_seed
from models import KnnLM, MemoryNet, PlainMLP

OUT = RESULTS / "t4_fact_stream.jsonl"
ALL = ["plain wide", "plain XL", "kNN-LM (append-only)", "mem dynamic", "mem dynamic, enc frozen in edits", "mem fixed-size"]


def run_size(F, seed, models, e1, e2, dev):
    set_seed(seed)
    d = make_facts(seed, F, device=dev); C = d["ncls"]; m_ed = d["ed_mask"]
    rows = []

    def record(name, p1, p2, entries, params, dt):
        row = dict(F=F, seed=seed, model=name, recall=accuracy(p1, d["yte"]), edited=accuracy(p2, d["lab_new"], m_ed),
                   unedited=accuracy(p2, d["lab_old"], ~m_ed), entries=entries, params=params, time=dt)
        log_row(OUT, row); rows.append(row)
        print(f"F={F:5d} seed {seed} {name:34s} recall {row['recall']:.3f} edited {row['edited']:.3f} unedited {row['unedited']:.3f} entries {entries:5d}", flush=True)

    def phases(m, name, freeze=False):
        m = m.to(dev)
        with Timer() as t:
            fit(m, d["Xtr"], d["ytr"], e1, batch=64)
            p1 = m.predict(d["Xte"]); n1 = m.n_entries()
            if hasattr(m, "memory"):
                m.prune_dead = False                                   # edits do not show the other facts: not evidence of redundancy
            if freeze:
                m.freeze_encoder()
            fit(m, d["Xed"], d["yed"], e2, batch=32, init_memory=False)
        record(name, p1, m.predict(d["Xte2"]), m.n_entries(), m.n_params(), t.dt)
        return m, n1

    dyn_n, wide_frozen = None, None
    kw = dict(d_in=32, ncls=C, mode="soft", drift=True, overwrite_sim=0.95)
    for name in models:
        if name in ("plain wide", "kNN-LM (append-only)") and wide_frozen is None:
            m = PlainMLP([32, 128, 96, C]).to(dev)
            fit(m, d["Xtr"], d["ytr"], e1, batch=64); wide_frozen = copy.deepcopy(m)
            if name == "plain wide":                                # reuse the phase-1 net, then fine-tune it on the edits
                p1 = m.predict(d["Xte"]); fit(m, d["Xed"], d["yed"], e2, batch=32); record(name, p1, m.predict(d["Xte2"]), 0, m.n_params(), 0.0)
                continue
        if name == "plain XL":
            phases(PlainMLP([32, 512, 256, C]), name)
        elif name == "kNN-LM (append-only)":
            k = KnnLM(wide_frozen); k.store(d["Xtr"], d["ytr"]); k.tune(d["Xva"], d["yva"])
            p1 = k.predict(d["Xte"]); k.append(d["Xed"], d["yed"])
            record(name, p1, k.predict(d["Xte2"]), k.n_entries(), k.n_params(), 0.0)
        elif name == "mem dynamic":
            _, dyn_n = phases(MemoryNet(**kw, max_entries=int(1.3 * F) + 50), name)
        elif name == "mem dynamic, enc frozen in edits":
            phases(MemoryNet(**kw, max_entries=int(1.3 * F) + 50), name, freeze=True)
        elif name == "mem fixed-size":
            n = dyn_n or int(0.8 * F)
            phases(MemoryNet(**{**kw, "grow": False, "init_n": n, "max_entries": n}), name)
    return rows


def report():
    rows = load_rows(OUT); sizes = sorted({r["F"] for r in rows}); models = [m for m in ALL if any(r["model"] == m for r in rows)]
    print("\nrecall after phase 1 | edited facts correct | unedited facts kept     (%, mean over seeds)")
    print(f"{'model':36s}" + "".join(f"{'F=' + str(f):>28s}" for f in sizes))
    for m in models:
        line = f"{m:36s}"
        for f in sizes:
            s = [r for r in rows if r["model"] == m and r["F"] == f]
            line += f"{' | '.join(fmt(s, k)[:5] for k in ('recall', 'edited', 'unedited')) if s else '-':>28s}"
        print(line)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a_, (key, t) in zip(ax, (("recall", "recall after phase 1"), ("edited", "edited facts after edits"), ("unedited", "unedited facts after edits"))):
        for m in models:
            xs = [f for f in sizes if any(r["model"] == m and r["F"] == f for r in rows)]
            a_.plot(xs, [100 * sum(r[key] for r in rows if r["model"] == m and r["F"] == f) / sum(1 for r in rows if r["model"] == m and r["F"] == f) for f in xs], "o-", label=m)
        a_.set_xscale("log"); a_.set_xlabel("number of facts F"); a_.set_title("T4 " + t)
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(RESULTS / "t4_fact_stream.png", dpi=105)


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[300, 1000, 3000])
    p.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--edit-epochs", type=int, default=10)
    a = p.parse_args()
    if a.quick:
        a.sizes, a.seeds, a.epochs, a.edit_epochs = [60], 1, 6, 3
    dev = get_device(a.device)
    for F in a.sizes:
        for s in range(a.seeds):
            run_size(F, s, a.models, a.epochs, a.edit_epochs, dev)
    report()
