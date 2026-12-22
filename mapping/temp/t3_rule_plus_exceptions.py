"""
T3 -- rule + E exception clusters (32-d input, 4 classes).  The memory-heavy task: capacity curve over E.

  data   x ~ N(0, I_32).  RULE: label = argmax(x @ T), T random, non-zero only on the first 4 inputs (28 distractors).
         EXCEPTIONS: E cluster centres ~ N(0, I_32), each with a label that differs from the rule label at the centre;
         50% of the samples are centre + 0.15 * N(0, I).  Train / val / test share the clusters.  n_train = max(6E, 4000).

  plain wide / XL      MLP 32-128-96-4 (17k params) / 32-512-256-4 (149k params)
  kNN-LM               frozen plain-wide + append-only store of all training embeddings; lambda, T tuned on the validation set
  mem dynamic          PARALLEL layout: logits = head(MemoryLayer(z)) + dense(z); soft readout, drift compensation,
                       growth starts after 6 warm-up epochs, no entry cap
  mem fixed-size       same net, same number of entries, chosen at random from the training samples, never grown or pruned
  mem dynamic+support  as 'mem dynamic' but an entry must be needed by >= 2 training samples (shrinks the memory)
  gated                plain MLP + memory tapped at hidden layer 1; memory answers only when cosine confidence >= tau
                       (tau calibrated on the validation set), otherwise the dense net answers; samples answered by the
                       memory do not train the dense net; growth from epoch 0.      'gated (no train gate)' = ablation

usage:  python tasks/t3_rule_plus_exceptions.py [--sizes 100 300 1000 3000] [--seeds 2] [--models ...] [--quick]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, Timer, accuracy, auroc, base_parser, fit, fmt, get_device, load_rows, log_row, make_rule_exceptions, set_seed
from models import GatedMemoryNet, KnnLM, MemoryNet, PlainMLP

OUT = RESULTS / "t3_rule_plus_exceptions.jsonl"
ALL = ["plain wide", "plain XL", "kNN-LM", "mem dynamic", "mem fixed-size", "mem dynamic+support", "gated", "gated (no train gate)"]
D, C = 32, 4


def scores(pred, d):
    ok = pred == d["yte"]
    return dict(all=ok.float().mean().item(), rule=ok[~d["exte"]].float().mean().item(), exc=ok[d["exte"]].float().mean().item())


def run_size(E, seed, models, epochs, batch, dev, quick):
    set_seed(seed)
    d = make_rule_exceptions(seed, E=E, D=D, ncls=C, n_tr=(800 if quick else None), n_te=(800 if quick else 4000), n_val=(400 if quick else 2000), device=dev)
    X, y = d["Xtr"], d["ytr"]
    rows, cache = [], {}

    def record(name, pred, entries, params, dt, **extra):
        row = dict(E=E, seed=seed, model=name, entries=entries, params=params, time=dt, **scores(pred, d), **extra)
        log_row(OUT, row); rows.append(row)
        print(f"E={E:5d} seed {seed} {name:24s} all {row['all']:.3f} rule {row['rule']:.3f} exc {row['exc']:.3f} entries {entries:6d} params {params:8d} {dt:6.1f}s", flush=True)

    def train(name, m, **kw):
        m = m.to(dev)
        with Timer() as t:
            fit(m, X, y, epochs, batch=batch, **kw)
        return m, t.dt

    kw = dict(d_in=D, ncls=C, mode="soft", dense=True, drift=True, ins_start=6)
    for name in models:
        if name == "plain wide":
            m, dt = train(name, PlainMLP([D, 128, 96, C])); cache["wide"] = m; record(name, m.predict(d["Xte"]), 0, m.n_params(), dt)
        elif name == "plain XL":
            m, dt = train(name, PlainMLP([D, 512, 256, C])); record(name, m.predict(d["Xte"]), 0, m.n_params(), dt)
        elif name == "kNN-LM":
            if "wide" not in cache:
                cache["wide"], _ = train(name, PlainMLP([D, 128, 96, C]))
            k = KnnLM(cache["wide"]); k.store(X, y); k.tune(d["Xva"], d["yva"])
            record(name, k.predict(d["Xte"]), k.n_entries(), k.n_params(), 0.0)
        elif name == "mem dynamic":
            m, dt = train(name, MemoryNet(**kw)); cache["dyn"] = m.n_entries(); record(name, m.predict(d["Xte"]), m.n_entries(), m.n_params(), dt)
        elif name == "mem fixed-size":
            n = cache.get("dyn") or max(int(1.5 * E), 20)
            m, dt = train(name, MemoryNet(**{**kw, "grow": False, "init_n": n, "max_entries": n}))
            record(name, m.predict(d["Xte"]), m.n_entries(), m.n_params(), dt)
        elif name == "mem dynamic+support":
            m, dt = train(name, MemoryNet(**kw, min_support=2)); record(name, m.predict(d["Xte"]), m.n_entries(), m.n_params(), dt)
        elif name.startswith("gated"):
            g, dt = train(name, GatedMemoryNet([D, 128, 96, C], tap=1, tau_train=0.92, gate=(name == "gated"), ins_start=0))
            g.calibrate(d["Xva"], d["yva"])
            dp, mp, cf = g.parts(d["Xte"]); routed = cf >= g.tau; ex = d["exte"]
            record(name, torch.where(routed, mp, dp), g.n_entries(), g.n_params(), dt, tau=g.tau,
                   dense_only_rule=accuracy(dp, d["yte"], ~ex), dense_only_exc=accuracy(dp, d["yte"], ex),
                   answered_exc=routed[ex].float().mean().item(), answered_rule=routed[~ex].float().mean().item(),
                   precision=(accuracy(mp, d["yte"], routed) if routed.any() else None), auroc_conf=auroc(cf[ex], cf[~ex]))
    return rows


def report():
    rows = load_rows(OUT)
    sizes = sorted({r["E"] for r in rows}); models = [m for m in ALL if any(r["model"] == m for r in rows)]
    for key, title in (("exc", "exception-sample accuracy %"), ("rule", "rule-sample accuracy %"), ("all", "overall accuracy %")):
        print(f"\n{title}, mean ± std over seeds")
        print(f"{'model':24s}" + "".join(f"{'E=' + str(e):>14s}" for e in sizes) + f"{'entries@max':>13s}{'params@max':>12s}")
        for m in models:
            sel = lambda e: [r for r in rows if r["model"] == m and r["E"] == e]
            last = sel(sizes[-1]) or [dict(entries=float("nan"), params=float("nan"))]
            print(f"{m:24s}" + "".join(f"{fmt(sel(e), key) if sel(e) else '-':>14s}" for e in sizes)
                  + f"{sum(r['entries'] for r in last) / len(last):13.0f}{sum(r['params'] for r in last) / len(last):12.0f}")
    g = [r for r in rows if r["model"] == "gated"]
    if g:
        print("\ngated: memory behaviour on the test set (mean over seeds)")
        for e in sizes:
            s = [r for r in g if r["E"] == e]
            if s:
                f = lambda k: sum(r[k] for r in s if r.get(k) is not None) / len(s)
                print(f"  E={e:5d} answers {100 * f('answered_exc'):5.1f}% of exceptions, {100 * f('answered_rule'):4.1f}% of rule samples; precision {100 * f('precision'):5.1f}%; "
                      f"dense-only rule {100 * f('dense_only_rule'):5.1f}% exc {100 * f('dense_only_exc'):5.1f}%; AUROC {f('auroc_conf'):.2f}; tau {f('tau'):.2f}")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a_, (key, t) in zip(ax, (("exc", "exception samples"), ("rule", "rule samples"), ("all", "overall"))):
        for m in models:
            xs = [e for e in sizes if any(r["model"] == m and r["E"] == e for r in rows)]
            a_.plot(xs, [100 * sum(r[key] for r in rows if r["model"] == m and r["E"] == e) / sum(1 for r in rows if r["model"] == m and r["E"] == e) for e in xs], "o-", label=m)
        a_.set_xscale("log"); a_.set_xlabel("exception clusters E"); a_.set_title(f"T3 test accuracy, {t}")
    ax[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(RESULTS / "t3_rule_plus_exceptions.png", dpi=105)


if __name__ == "__main__":
    p = base_parser(__doc__)
    p.add_argument("--sizes", type=int, nargs="+", default=[100, 300, 1000, 3000])
    p.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    p.add_argument("--epochs", type=int, default=40); p.add_argument("--batch", type=int, default=128)
    a = p.parse_args()
    if a.quick:
        a.sizes, a.seeds, a.epochs = [60], 1, 8
    dev = get_device(a.device)
    for E in a.sizes:
        for s in range(a.seeds):
            run_size(E, s, a.models, a.epochs, a.batch, dev, a.quick)
    report()
