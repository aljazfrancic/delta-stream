"""Tests for the fifth round of v1.1 checks (Z1–Z7): exchanges, interventions, verdict rows."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from layer_dynamics.clt import PackedResidualWriteCLT
from layer_dynamics.diagnostics import v11_reference as v
from layer_dynamics.diagnostics.autoregress import fit_ar_pooled
from layer_dynamics.diagnostics.templates import derange_within, exchange_within, pair_differences
from layer_dynamics.diagnostics.v11_attribution import plant_signal
from layer_dynamics.ssm import LowRankSSM, SSMDims


def _tagged(sizes, depths):
    groups = np.repeat([f"g{i}" for i in range(len(sizes))], sizes)
    x = np.repeat(np.arange(len(groups), dtype=float)[:, None, None], depths, 1)
    return x, groups, np.arange(len(groups))


def test_the_recorded_exchange_leaves_a_group_of_two_intact():
    x, g, rows = _tagged([2], 6)
    y = derange_within(x, g, rows, np.random.default_rng(0))[..., 0]
    np.testing.assert_array_equal(y, np.repeat([[1.0], [0.0]], 6, 1))


@pytest.mark.parametrize("sizes", [[3, 4, 9], [40]])
def test_exchange_never_joins_neighbouring_depths_of_one_prompt(sizes):
    x, g, rows = _tagged(sizes, 12)
    for seed in range(5):
        y = exchange_within(x, g, rows, np.random.default_rng(seed))[..., 0].astype(int)
        assert (y != rows[:, None]).all()                       # nobody keeps a value
        assert (g[y] == g[:, None]).all()                       # all from the group
        assert (y[:, 1:] != y[:, :-1]).all()
        assert (np.sort(y, 0) == rows[:, None]).all()           # every value is used once
    if min(sizes) > 12:
        assert all(len(set(r)) == 12 for r in y)


def test_exchange_refuses_pairs():
    x, g, rows = _tagged([2, 5], 3)
    with pytest.raises(ValueError, match="at least 3"):
        exchange_within(x, g, rows, np.random.default_rng(0))


def test_exchange_and_differences_separate_shared_from_individual_dynamics():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(60).astype(str), 10)
    shared = np.repeat(rng.standard_normal((60, 1, 8)), 5, 1)
    noise = rng.standard_normal((600, 5, 8))
    own = np.repeat(rng.standard_normal((600, 1, 8)), 5, 1)
    tr, te = np.flatnonzero(np.arange(600) % 10 < 7), np.flatnonzero(np.arange(600) % 10 >= 7)
    for part, kept_hi, diff_lo in ((np.repeat(shared, 10, 0), 1.0, 0.0), (own, 0.0, 1.0)):
        x = part * 2 + noise
        y = exchange_within(exchange_within(x, g, tr, rng), g, te, rng)
        real, kept = (fit_ar_pooled(z[tr], z[te], 1).best_r2 for z in (x, y))
        d = [pair_differences(x, g, r, rng) for r in (tr, te)]
        assert d[0].shape[0] == 60 * 3 and d[1].shape[0] == 60
        assert abs(kept / real - kept_hi) < 0.12
        assert (fit_ar_pooled(*d, 1).best_r2 > 0.4) == bool(diff_lo)


def test_planted_signal_can_be_moved_off_the_leading_directions():
    rng = np.random.default_rng(1)
    scale = np.linspace(3, 0.2, 20)
    u = torch.from_numpy(np.maximum(rng.standard_normal((800, 4, 12)), 0).astype(np.float32))
    d = torch.from_numpy((rng.standard_normal((800, 4, 20)) * scale).astype(np.float32))
    tr = np.arange(600)
    s = (plant_signal(u, d, tr, 0.2, k=4, offset=10)[0] - d)[:, 3].numpy()
    x = d[tr, 3].numpy()
    vec = np.linalg.eigh(np.cov(x.T))[1][:, ::-1]
    energy = ((s @ vec) ** 2).sum(0)
    assert energy[10:14].sum() / energy.sum() > 0.999


# --- interventions ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny():
    tl = pytest.importorskip("transformer_lens")
    torch.manual_seed(0)
    cfg = tl.HookedTransformerConfig(
        n_layers=4, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=50,
        act_fn="gelu", device="cpu", init_weights=True, seed=0, dtype=torch.float64)
    return tl.HookedTransformer(cfg).eval()


def test_exchange_effects(tiny):
    a = torch.tensor([[1, 5, 9, 3], [2, 6, 9, 3]])
    b = torch.tensor([[1, 7, 9, 3], [2, 8, 4, 3]])                   # same last token
    e = v.exchange_effects(tiny, a, b)
    assert float(e["rerun"].max()) < 1e-20                            # own input, own output
    # with one last token, all the difference at layer 0 comes from the other positions
    torch.testing.assert_close(e["context"][:, 0], e["pair"][:, 0])
    assert float(e["state"][:, 0].abs().max()) < 1e-20
    up = torch.triu(torch.ones(4, 4), 1).bool()
    for k in (*v.PARTS, "total"):
        assert (e[k][:, ~up] == 0).all() and (e[k][:, up] > 0).all()
    j = torch.arange(3)                                               # nothing lies in between
    torch.testing.assert_close(e["total"][:, j, j + 1], e["query"][:, j, j + 1])
    same = v.exchange_effects(tiny, a, a)
    assert max(float(x.abs().max()) for x in same.values()) < 1e-20


def test_exchanging_everything_that_differs_gives_the_partner(tiny):
    a, b = torch.tensor([[1, 5, 9, 3]]), torch.tensor([[1, 7, 9, 3]])
    xa, xb = v.block_inputs(tiny, a), v.block_inputs(tiny, b)
    assert len(xa) == 5
    torch.testing.assert_close(v._write(tiny, 2, xb[2]), xb[3][:, -1] - xb[2][:, -1])
    torch.testing.assert_close(v._write(tiny, 0, xa[0]), xa[1][:, -1] - xa[0][:, -1])


def test_matched_pairs_share_template_and_length():
    t = np.array(["a"] * 6 + ["b"] * 3 + ["a"] * 5)
    n = np.array([4] * 6 + [4] * 3 + [5] * 5)
    a, b = v.matched_pairs(t, n, cap=5, seed=0)
    assert len(a) == 10 and (a != b).all()
    assert (t[a] == t[b]).all() and (n[a] == n[b]).all() and "b" not in t[a]
    assert sorted(a) == sorted(b)


# --- pair maps -------------------------------------------------------------------------------
def test_pair_contributions_add_up_to_the_prediction():
    widths = [3, 5, 4, 5]
    u = torch.randn(6, 4, 5)
    for ell, w in enumerate(widths):
        u[:, ell, w:] = 0
    clt = PackedResidualWriteCLT(4, 7, widths, 2, init_scale=1.0, seed=1)
    ssm = LowRankSSM(SSMDims(4, 7, 5, 3, 2), init_scale=1.0, seed=1)
    for m in (clt, ssm):
        total = torch.zeros(6, 4, 7)
        for s, t, c in v.pair_contributions(m, u):
            assert s < t
            total[:, t] += c
        with torch.no_grad():
            if m is clt:
                own = torch.stack([m.b[t] + (u[:, t, :w] @ m.V[t][:, 0]) @ m.U[t][t].T
                                   for t, w in enumerate(widths)], 1)
            else:
                own = m(torch.zeros_like(u)) + torch.stack(
                    [(u[:, t] @ m.D2[t]) @ m.D1[t].T for t in range(4)], 1)
            torch.testing.assert_close(total + own, m(u), atol=1e-4, rtol=1e-4)
    g = np.array(["x", "x", "x", "y", "y", ""])
    table = v.contribution_shares(clt, u, torch.randn(6, 4, 7), g)
    assert len(table) == 6 and (table["share"] > 0).all()
    assert v.contribution_shares(LowRankSSM(SSMDims(4, 7, 5, 3, 2), use_state=False), u,
                                 torch.randn(6, 4, 7), g) is None


def test_adjusted_correlation_ignores_margins_and_finds_the_rest():
    pairs = np.array([(s, t) for t in range(1, 24) for s in range(t)])
    s, t = pairs.T
    got = {0.0: [], 1.0: []}
    for seed in range(12):
        rng = np.random.default_rng(seed)
        margins = rng.standard_normal(24)[s] + rng.standard_normal(24)[t] - 0.3 * (t - s)
        for link in got:
            z = margins + link * rng.standard_normal(len(s))
            a, b = (z + 0.3 * rng.standard_normal(len(s)) for _ in range(2))
            got[link].append(v.adjusted_correlation(np.exp(a), b, s, t))
    raw, adj = ({k: np.mean([c[m] for c in x]) for k, x in got.items()}
                for m in ("raw", "adjusted"))
    assert raw[0.0] > 0.9 and abs(adj[0.0]) < 0.15               # 0.55 on plain ranks
    assert adj[1.0] > 0.85
    assert all(c["ci_lo"] < c["adjusted"] < c["ci_hi"] for c in got[1.0])


# --- verdict rows ----------------------------------------------------------------------------
def test_verdict_rows():
    c = {"pooled": 0.05, "largest": 0.4}
    assert v.elsewhere_verdict({"a": c, "b": {"pooled": 0.01, "largest": 0.1}}) == "reads elsewhere"
    assert v.elsewhere_verdict({"a": {"pooled": 0.01, "largest": 0.05}}) == "negligible"
    assert v.tracking(0.7, 0.4) == "tracks" and v.tracking(0.9, 0.2) == "does not track"
    assert v.tracking(0.5, 0.5) == "partial"
    no, yes = "does not track", "tracks"
    assert v.reference_verdict({"a": {"x": no}, "b": {"x": no}}) == "no score shows the routes"
    assert v.reference_verdict({"a": {"x": yes, "y": no}, "b": {"x": yes, "y": no}}) \
        == "a score shows the routes"
    assert v.reference_verdict({"a": {"x": yes}, "b": {"x": no}}) == "partial"
    cell = {"share": 0.15, "frozen_gain": 0.1, "tied_move": 0.0, "untied_move": -0.02}
    assert v.blindness_verdict([cell]) == "blind wherever we planted"
    assert v.blindness_verdict([cell, cell | {"untied_move": 0.05}]) == "it depends on the signal"
    assert v.blindness_verdict([cell | {"frozen_gain": 0.01}]) == "control failed in some cells"
    assert v.sublayer_verdict([1] * 9 + [2], [2, 3, 5]) == "the split survives"
    assert v.sublayer_verdict([3] * 5 + [1] * 5, [2, 3, 5]) == "raw updates only"
    assert v.sublayer_verdict([1] * 7 + [2] * 3, [2, 3, 5]) == "partial"
    assert v.recovered_verdict({"a": 1.4, "b": 0.6}) == "depends on the model"
    assert v.recovered_verdict({"a": 1.4, "b": 0.9}) == "worth as much"
    assert v.granger_verdict({"a": {"within": 1.0, "exchanged": 0.0}}) == "holds within templates"
