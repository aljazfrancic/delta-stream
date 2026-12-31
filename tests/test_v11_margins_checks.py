"""Tests for the checks after the ninth review (BB1, BB2): intervals beyond the margins, the state
entering a block as reference, a layer's own codes, ratios of leads, verdict rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from layer_dynamics.clt import PackedResidualWriteCLT
from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics import v11_reference as v
from layer_dynamics.ssm import LowRankSSM, SSMDims

PAIRS = np.array([(s, t) for t in range(1, 12) for s in range(t)])
S, T = PAIRS.T


def test_beyond_distance_removes_distance_and_nothing_else():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal(12)
    far = m.beyond_distance(-1.0 * (T - S), S, T)
    np.testing.assert_allclose(far, 0, atol=1e-12)
    x = -(T - S) + rows[S]
    for d in range(1, 12):
        assert m.beyond_distance(x, S, T)[T - S == d].mean() == pytest.approx(0)
    got = np.array([[m.agreement(*(x + 0.5 * rng.standard_normal((2, len(S)))), S, T, out)
                     for out in (m.beyond_distance, v.beyond_margins)] for _ in range(20)])
    kept, gone = got.mean(0)
    assert kept > 0.6 and abs(gone) < 0.15               # the source layers stay, or go as well


def test_agreement_is_the_statistic_of_the_earlier_checks():
    x, y, s, t = m.synthetic_maps(11, 0.4, False, np.random.default_rng(3))
    old = v.adjusted_correlation(x, y, s, t)
    assert m.agreement(x, y, s, t) == pytest.approx(old["adjusted"])
    lo, hi = m.fixed_interval(x, y, s, t, n_boot=2000)
    assert (lo, hi) == pytest.approx((old["ci_lo"], old["ci_hi"]))


def test_jackknife_of_a_mean_is_the_t_interval():
    x = np.random.default_rng(1).standard_normal(14)
    got = m.jackknife(lambda k: x[k].mean(), np.arange(14))
    lo, hi = stats.t.interval(0.95, 13, x.mean(), stats.sem(x))
    assert got["value"] == pytest.approx(x.mean()) and got["n_units"] == 14
    assert (got["ci_lo"], got["ci_hi"]) == pytest.approx((lo, hi))
    r = m.jackknife(lambda k: 0.99 - 0.02 * k[:3].mean() * x[k].mean(), np.arange(14), bounded=True)
    assert -1 < r["ci_lo"] < r["value"] < r["ci_hi"] < 1


@pytest.mark.parametrize("method", m.METHODS)
def test_every_interval_finds_strong_agreement(method):
    x, y, s, t = m.synthetic_maps(16, 0.95, False, np.random.default_rng(5))
    got = m.interval(x, y, s, t, method=method)
    assert 0.5 < got["ci_lo"] < got["ci_hi"] <= 1 and got["n_pairs"] == 120


def test_intervals_that_refit_the_margins_are_wider():
    r = pd.DataFrame([row for seed in range(8)
                      for row in m.coverage(11, 0.0, False, seed, n_boot=100)])
    width = r.groupby("method")["width"].mean()
    assert width["refit"] > width["fixed"] and width["jackknife"] > width["fixed"]
    assert (r["holds"] == ((r["ci_lo"] <= 0) & (r["ci_hi"] >= 0))).all()


def test_synthetic_maps_hold_the_agreement_that_was_asked_for():
    rng = np.random.default_rng(2)
    for agree in (0.0, 0.8):
        got = [m.agreement(*m.synthetic_maps(23, agree, True, rng)) for _ in range(30)]
        assert np.mean(got) == pytest.approx(agree, abs=0.08)


def test_choose_interval():
    def cells(**kw):
        return pd.DataFrame([{"method": k, "holds": h, "width": w}
                             for k, (hs, w) in kw.items() for h in hs])

    assert m.choose_interval(cells(a=((0.95, 0.93), 2.0), b=((0.94, 0.94), 1.0),
                                   c=((0.99, 0.5), 0.1))) == "b"
    assert m.choose_interval(cells(a=((0.95, 0.90), 2.0), b=((0.99, 0.8), 1.0))) == "a"


def test_nearest_verdict():
    assert m.nearest_verdict({"a": ("ahead", "ahead"), "b": ("level", "level")}) == "same reading"
    assert m.nearest_verdict({"a": ("ahead", "level")}) == "the reading changes"


def test_lead_ratio():
    rng = np.random.default_rng(4)
    base, c = rng.uniform(1, 2, 300), np.arange(300) // 5
    lead = 0.1 + 0.05 * rng.standard_normal(300)
    got = m.lead_ratio(base, base - 0.3 * lead, base, base - lead, c, n_boot=500)
    assert got["value"] == pytest.approx(0.3) and got["ci_lo"] == pytest.approx(0.3)
    got = m.lead_ratio(base, base - 0.03, base, base - lead, c, n_boot=500)
    assert got["ci_lo"] < got["value"] < got["ci_hi"] and got["n_clusters"] == 60


# --- the state entering a block, and a layer's own codes -----------------------------------------
def test_entering_state_as_reference():
    tl = pytest.importorskip("transformer_lens")
    torch.manual_seed(0)
    net = tl.HookedTransformer(tl.HookedTransformerConfig(
        n_layers=4, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=50,
        act_fn="gelu", device="cpu", init_weights=True, seed=0, dtype=torch.float64)).eval()
    a = torch.tensor([[1, 5, 9, 3], [2, 6, 9, 4]])
    b = torch.tensor([[1, 7, 9, 8], [2, 8, 4, 6]])
    e = v.exchange_effects(net, a, b, entering=True)
    plain = v.exchange_effects(net, a, b)
    assert "entering" not in plain
    for k, x in plain.items():
        torch.testing.assert_close(x, e[k])
    i = torch.arange(4)
    torch.testing.assert_close(e["entering"][:, i, i], e["state"])
    assert (e["entering"][:, ~torch.triu(torch.ones(4, 4)).bool()] == 0).all()
    # by hand: block 3 with its last state moved by the difference of the states entering block 1
    xa, xb = v.block_inputs(net, a), v.block_inputs(net, b)
    x = xa[3].clone()
    x[:, -1] += xb[1][:, -1] - xa[1][:, -1]
    want = ((v._write(net, 3, x) - (xa[4] - xa[3])[:, -1]) ** 2).sum(-1) / 2
    torch.testing.assert_close(e["entering"][:, 1, 3], want)


def test_own_codes_complete_the_prediction():
    widths = [3, 5, 4, 5]
    u = torch.randn(6, 4, 5)
    for ell, w in enumerate(widths):
        u[:, ell, w:] = 0
    clt = PackedResidualWriteCLT(4, 7, widths, 2, init_scale=1.0, seed=1)
    ssm = LowRankSSM(SSMDims(4, 7, 5, 3, 2), init_scale=1.0, seed=1)
    for model in (clt, ssm):
        total = torch.zeros(6, 4, 7)
        for s, t, c in v.pair_contributions(model, u, own=True):
            assert s <= t
            total[:, t] += c
        with torch.no_grad():
            rest = model(u) - total                                  # the biases, for every prompt
        torch.testing.assert_close(rest, rest[:1].expand_as(rest), atol=1e-5, rtol=0)


def test_own_shares_are_added_to_the_table():
    clt = PackedResidualWriteCLT(3, 5, [4, 4, 4], 2, init_scale=1.0, seed=0)
    u, d = torch.randn(12, 3, 4), torch.randn(12, 3, 5)
    g = np.repeat(["a", "b"], 6)
    old = v.contribution_shares(clt, u, d, g)
    new = v.contribution_shares(clt, u, d, g, own=True)
    assert len(old) == 3 and len(new) == 6
    both = old.merge(new, on=["source", "target"], suffixes=("", "_new"))
    np.testing.assert_allclose(both["share"], both["share_new"])
