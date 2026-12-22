"""
common.py -- code shared by the task scripts: data generators, the training loop, metrics, logging.

The generators use NumPy's default_rng with the same recipes as the original NumPy implementation (legacy_numpy/),
so the datasets are identical to the ones behind the numbers in the README.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


# ------------------------------------------------------------------------------------------------ misc
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def get_device(name: str | None = None) -> torch.device:
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def tt(a, device=None, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seeds", type=int, default=2, help="number of seeds (0..n-1)")
    p.add_argument("--quick", action="store_true", help="tiny sizes: smoke test only, numbers are meaningless")
    p.add_argument("--device", default=None)
    return p


# ------------------------------------------------------------------------------------------------ data
def make_digits(seed: int, test: float = 0.25, device=None):
    """sklearn digits (8x8 -> 64-d, 10 classes), stratified split, train-mean subtracted"""
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    D = load_digits()
    X, y = D.data / 16.0, D.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test, stratify=y, random_state=seed)
    mu = Xtr.mean(0)
    return (tt(Xtr - mu, device), tt(ytr, device, torch.long), tt(Xte - mu, device), tt(yte, device, torch.long))


def make_rule_exceptions(seed: int, E: int = 300, D: int = 32, ncls: int = 4, n_tr: int | None = None, n_te: int = 4000,
                         frac_exc: float = 0.5, sigma: float = 0.15, k_inf: int = 4, n_val: int = 2000, device=None):
    """
    The rule:       label = argmax(x @ T), T a random matrix that is non-zero only on the first k_inf of the D inputs
                    (the other D - k_inf inputs are distractors).  x ~ N(0, I_D).
    The exceptions: E cluster centres c ~ N(0, I_D); each cluster gets a label that always differs from the rule label at
                    its centre.  An exception sample is centre + sigma * N(0, I_D) with the cluster label.
    A sample is an exception with probability frac_exc; train / val / test come from the same clusters.
    """
    r = np.random.default_rng(seed)
    T = np.zeros((D, ncls)); T[:k_inf] = r.normal(size=(k_inf, ncls))
    rule = lambda x: (x @ T).argmax(1)
    C = r.normal(size=(E, D)); lab = (rule(C) + r.integers(1, ncls, E)) % ncls

    def sample(n):
        ex = r.random(n) < frac_exc
        X = r.normal(size=(n, D)); y = rule(X)
        c = r.integers(0, E, n); X[ex] = C[c][ex] + sigma * r.normal(size=(n, D))[ex]; y[ex] = lab[c][ex]
        return X, y, ex

    n_tr = n_tr or max(6 * E, 4000)
    out = {}
    for name, n in (("tr", n_tr), ("te", n_te), ("va", n_val)):
        X, y, ex = sample(n)
        out["X" + name], out["y" + name], out["ex" + name] = tt(X, device), tt(y, device, torch.long), tt(ex, device, torch.bool)
    return out


def make_facts(seed: int, F: int, D: int = 32, C: int = 8, obs: int = 4, sigma: float = 0.15, edit_frac: float = 0.2, device=None):
    """F random facts (key vector -> one of C labels), each observed `obs` times with noise; then `edit_frac` of the facts get a
    new label, shown twice each (the edit stream).  Test points are fresh noisy observations."""
    r = np.random.default_rng(seed)
    keys, lab = r.normal(size=(F, D)), r.integers(0, C, F)
    noisy = lambda f: keys[f] + sigma * r.normal(size=(len(f), D))
    f = np.repeat(np.arange(F), obs); r.shuffle(f)
    ft = np.tile(np.arange(F), 2)
    ed = r.choice(F, int(edit_frac * F), replace=False)
    new = lab.copy(); new[ed] = (lab[ed] + r.integers(1, C, len(ed))) % C
    fe = np.repeat(ed, 2); r.shuffle(fe)
    is_ed = np.zeros(F, bool); is_ed[ed] = True
    L = torch.long
    return dict(Xtr=tt(noisy(f), device), ytr=tt(lab[f], device, L), Xva=tt(noisy(ft), device), yva=tt(lab[ft], device, L),
                Xte=tt(noisy(ft), device), yte=tt(lab[ft], device, L), Xed=tt(noisy(fe), device), yed=tt(new[fe], device, L),
                Xte2=tt(noisy(ft), device), lab_old=tt(lab[ft], device, L), lab_new=tt(new[ft], device, L),
                ed_mask=tt(is_ed[ft], device, torch.bool), ncls=C)


def make_step_function(seed: int, K: int = 40, n: int = 20000, sigma: float = 0.02, device=None):
    """K random plateaus on [0,1] with noisy labels"""
    r = np.random.default_rng(seed)
    bp, lv = np.sort(r.uniform(0, 1, K - 1)), r.uniform(0, 1, K)
    f = lambda x: lv[np.searchsorted(bp, x)]
    X = r.uniform(0, 1, n)
    return tt(X[:, None], device), tt((f(X) + r.normal(0, sigma, n))[:, None], device), f, bp, lv


# ------------------------------------------------------------------------------------------------ training
def fit(model, X, y, epochs: int, batch: int = 64, lr: float = 2e-3, eval_fn=None, eval_every: int = 1,
        init_memory: bool = True, optimizer=None):
    """one training loop for every Learner (models.py): gradient step, then the model's local rules, then end-of-epoch structure"""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optimizer or (torch.optim.Adam(params, lr=lr) if params else None)
    if init_memory:
        model.init_memory(X, y)
    hist = []
    for ep in range(epochs):
        model.epoch = ep
        model.train()
        perm = torch.randperm(len(X), device=X.device)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            xb, yb = X[b], y[b]
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            loss = model.loss(xb, yb)
            if loss.requires_grad:
                loss.backward()
                if opt is not None:
                    opt.step()
            model.after_backward(xb, yb)
        model.end_epoch(X, y, ep)
        rec = dict(epoch=ep, entries=model.n_entries())
        if eval_fn is not None and ((ep + 1) % eval_every == 0 or ep == epochs - 1):
            rec.update(eval_fn(model))
        hist.append(rec)
    model.eval()
    return hist


@torch.no_grad()
def accuracy(pred, y, mask=None) -> float:
    ok = pred == y
    return ok.float().mean().item() if mask is None else ok[mask].float().mean().item()


@torch.no_grad()
def auroc(pos, neg) -> float:
    """probability that a random positive scores higher than a random negative"""
    a = torch.cat([pos, neg]); r = a.argsort().argsort().float() + 1
    return ((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))).item()


# ------------------------------------------------------------------------------------------------ logging / reporting
def log_row(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def load_rows(path: Path):
    return [json.loads(l) for l in open(path)] if path.exists() else []


def mean_std(rows, key):
    v = np.array([r[key] for r in rows], dtype=float)
    return float(v.mean()), float(v.std())


def fmt(rows, key, pct=True):
    m, s = mean_std(rows, key)
    return f"{100 * m:5.1f} ±{100 * s:3.1f}" if pct else f"{m:.4g} ±{s:.2g}"


class Timer:
    def __enter__(self):
        self.t0 = time.time(); return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t0
