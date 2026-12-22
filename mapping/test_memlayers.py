"""Unit tests for memlayers.py   (run:  pytest tests/ -q)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from memlayers import AdaptiveInterp1D, MemoryLayer, PrototypeTable, calibrate_tau, greedy_remove, route

torch.manual_seed(0)


def filled_layer(readout="soft", n=12, kd=5, vd=3, dtype=torch.float32):
    L = MemoryLayer(kd, vd, readout=readout, k=4, temperature=0.5).to(dtype)
    L.write(torch.randn(n, kd, dtype=dtype), torch.randn(n, vd, dtype=dtype), anchors=torch.randn(n, 7, dtype=dtype))
    return L


def test_interp_exact_on_linear_function_and_input_gradient():
    t = AdaptiveInterp1D(knots=[0.0, 1.0])
    t.y.copy_(torch.tensor([1.0, 3.0]))                      # y = 1 + 2x
    x = torch.tensor([0.1, 0.5, 0.9], requires_grad=True)
    out = t(x)
    assert torch.allclose(out, 1 + 2 * x)
    out.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))   # gradient reaches the input through the interpolation weights


def test_hard_readout_cuts_gradient_soft_and_ste_do_not():
    for readout, expect in (("hard", False), ("soft", True), ("ste", True)):
        L = filled_layer(readout)
        z = torch.randn(6, 5, requires_grad=True)
        L(z).value.sum().backward()
        assert (z.grad is not None and z.grad.abs().sum() > 0) == expect, readout


def test_soft_readout_gradcheck():
    L = filled_layer("soft", dtype=torch.float64)
    z = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda q: L(q).value, (z,), eps=1e-6, atol=1e-5)


def test_value_gradient_updates_winner_only_for_hard_readout():
    L = filled_layer("hard")
    z = L.keys[:1].clone()                                   # query equals key 0
    target = torch.zeros(1, 3)
    before = L.values.clone()
    loss = F.mse_loss(L(z).value, target)
    loss.backward()
    L.apply_value_grads(1)
    changed = (L.values != before).any(1)
    assert changed.sum() == 1 and changed[0]
    assert (L.values[0] - target).abs().sum() < (before[0] - target).abs().sum()


def test_empty_memory_abstains():
    L = MemoryLayer(5, 3)
    out = L(torch.randn(4, 5))
    assert (out.conf == -1).all() and (out.idx == -1).all() and (out.value == 0).all()


def test_state_dict_roundtrip_with_different_size():
    a, b = filled_layer(n=12), filled_layer(n=3)
    b.load_state_dict(a.state_dict())
    assert len(b) == 12 and torch.equal(a.keys, b.keys) and torch.equal(a.anchors, b.anchors)


def test_insert_errors_dedups_respects_cap_and_overwrites():
    L = MemoryLayer(4, 2, readout="hard", max_entries=3, overwrite_sim=0.99)
    z = torch.randn(8, 4); z[1] = z[0] + 1e-4                # a near-duplicate pair
    n = L.insert_errors(z, torch.ones(8, dtype=torch.bool), torch.rand(8), lambda sel: torch.randn(len(sel), 2), anchors=torch.randn(8, 6), max_new=6)
    assert n == 3 and len(L) == 3                           # cap
    k0 = L.keys[0].clone()
    L.insert_errors(L.keys[:1] + 1e-5, torch.ones(1, dtype=torch.bool), torch.zeros(1), lambda sel: torch.full((len(sel), 2), 7.0), anchors=torch.zeros(1, 6))
    assert len(L) == 3 and (L.values[0] == 7.0).all()        # overwrite instead of insert


def test_prune_removes_one_of_two_identical_entries_never_both():
    L = MemoryLayer(4, 2, readout="hard")
    key = torch.randn(1, 4)
    others = torch.randn(30, 4)
    L.write(torch.cat([key, key, others]), torch.cat([torch.ones(2, 2), torch.randn(30, 2)]))
    Z = torch.cat([key.repeat(5, 1), others])                # the duplicate pair owns 5 samples
    y = torch.zeros(len(Z), dtype=torch.long)
    logits_fn = lambda v, sl: v                              # value *is* the logits
    L.values[:2] = torch.tensor([[5.0, 0.0]])                # both duplicates predict class 0 (correct)
    removed = L.prune(Z, y, logits_fn, prune_dead=False, max_frac=1.0)
    ok_cnt = ((L.keys @ key.T).squeeze(1) > 0.999).sum().item()
    assert ok_cnt >= 1 and removed >= 1                      # one of the pair may go, the other must stay


def test_refresh_keys_follows_the_embedding():
    L = filled_layer("hard", n=6, kd=5)
    W = torch.randn(7, 5)
    L.refresh_keys(lambda a: a @ W, mode="replace")
    assert torch.allclose(L.keys, F.normalize(L.anchors @ W, dim=-1), atol=1e-6)


def test_route_and_calibrate():
    conf = torch.tensor([0.99, 0.95, 0.2, 0.1]); mem = torch.tensor([1, 1, 0, 0]); dense = torch.tensor([0, 0, 1, 1]); y = torch.tensor([1, 1, 1, 1])
    assert torch.equal(route(conf, mem, dense, 0.9), torch.tensor([1, 1, 1, 1]))
    assert 0.2 < calibrate_tau(conf, mem, dense, y) <= 0.95


def test_prototype_table_improved_rules_memorise_random_pairs():
    torch.manual_seed(1)
    X, Y = torch.rand(150, 1), torch.rand(150, 1)
    t = PrototypeTable(1, 1)
    t.reset(torch.linspace(0, 1, 8)[:, None], torch.full((8, 1), 0.5))
    for step in range(1, 120):
        b = torch.randint(0, 150, (64,))
        t.improved_step(X[b], Y[b], tau=0.01, lr=0.3 * 0.97 ** step)
        if step % 5 == 0:
            t.prune_redundant(X, Y, 0.009)
    assert ((t(X) - Y).abs() <= 0.011).float().mean() > 0.95


def test_greedy_remove_never_drops_mutual_fallbacks():
    owner = torch.tensor([0, 0, 1, 1]); runner = torch.tensor([1, 1, 0, 0])
    rem = greedy_remove(torch.tensor([True, True]), owner, runner)
    assert rem.sum() == 1
