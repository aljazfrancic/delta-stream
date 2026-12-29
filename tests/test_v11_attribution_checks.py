"""Tests for the fourth round of v1.1 checks (Y1–Y9): helpers, model options, verdict rows."""

from __future__ import annotations

import numpy as np
import torch

from layer_dynamics import figures
from layer_dynamics.clt import PackedPerLayer
from layer_dynamics.diagnostics import v11_attribution as v
from layer_dynamics.diagnostics.autoregress import fit_ar_pooled, fit_delta_pca
from layer_dynamics.diagnostics.decompose_sanity import top_features, top_latents
from layer_dynamics.diagnostics.stationarity import band_depths, cross_band_r2, fit_band_kernels
from layer_dynamics.ssm import LowRankSSM, SSMDims

WIDTHS = [2, 6, 4]


def test_packed_per_layer_is_the_no_state_model_without_its_empty_slots():
    full = LowRankSSM(SSMDims(3, 10, 6, 2, 2), use_state=False, seed=4)
    pack = PackedPerLayer(3, 10, WIDTHS, 2, seed=4)
    u = torch.randn(7, 3, 6)
    for ell, w in enumerate(WIDTHS):
        u[:, ell, w:] = 0
    torch.testing.assert_close(pack(u), full(u))
    assert pack.n_params() == 2 * (3 * 10 + sum(WIDTHS)) + 30
    dense = PackedPerLayer(3, 10, [6] * 3, 2, seed=4)
    torch.testing.assert_close(dense.operator_fro2(), full.operator_fro2_split()[1])


def test_top_latents_ranks_pairs_and_not_slots():
    u = torch.zeros(4, 3, 5)
    u[:, 0, 1], u[:, 1, 1], u[:, 2, 1] = 2.0, 2.0, 2.0        # three unrelated latents, one slot
    u[:, 2, 3] = 5.0
    assert (top_features(u, 1)[0]["home_layer"], top_features(u, 1)[0]["feature"]) == (0, 1)
    top = [(f["home_layer"], f["feature"]) for f in top_latents(u, 10)]
    assert top == [(2, 3), (0, 1), (1, 1), (2, 1)]            # mass order, no silent latent


def test_ridge_predict_recovers_a_linear_map_and_ignores_empty_blocks():
    rng = np.random.default_rng(0)
    x, other = rng.standard_normal((300, 12)), rng.standard_normal((300, 12))
    y = x @ rng.standard_normal((12, 5)) + 3.0
    tr, te = np.arange(240), np.arange(240, 300)
    tot = ((y[te] - y[te].mean(0)) ** 2).sum()

    def r2(blocks):
        return 1 - ((y[te] - v.ridge_predict(blocks, y, tr, te, 40)) ** 2).sum() / tot

    gx, go, none = v.gram(x, tr), v.gram(other, tr), v.gram(np.zeros((300, 4)), tr)
    assert r2([gx]) > 0.99
    assert r2([gx, none]) == r2([gx])
    assert abs(r2([go])) < 0.2
    assert r2([go, gx]) > 0.8
    np.testing.assert_allclose(v.ridge_predict([none], y, tr, te, 40), y[tr].mean(0)[None]
                               .repeat(60, 0))


def test_planted_signal_has_its_share_and_comes_from_earlier_layers_only():
    rng = np.random.default_rng(1)
    u = torch.from_numpy(np.maximum(rng.standard_normal((900, 5, 20)), 0).astype(np.float32))
    u[:, 0] = 0                                                       # layer 0 has no codes
    d = torch.from_numpy(rng.standard_normal((900, 5, 30)).astype(np.float32))
    tr = np.arange(700)
    new, planted = v.plant_signal(u, d, tr, 0.3)
    assert planted == [2, 3, 4]
    torch.testing.assert_close(new[:, :2], d[:, :2])
    s = (new - d).numpy()
    for ell in planted:
        assert abs(s[tr, ell].var(0).sum() / new.numpy()[tr, ell].var(0).sum() - 0.3) < 0.03
        past = np.concatenate([u.numpy()[:, k] for k in range(1, ell)], 1)
        own = u.numpy()[:, ell]
        for x, lo, hi in ((past, 0.999, 1.01), (own, -0.1, 0.1)):
            a = np.c_[x, np.ones(900)]
            fit = a @ np.linalg.lstsq(a[tr], s[tr, ell], rcond=None)[0]
            e, t = s[700:, ell] - fit[700:], s[700:, ell] - s[700:, ell].mean(0)
            assert lo <= 1 - (e ** 2).sum() / (t ** 2).sum() <= hi


def test_shared_kernel_data_transfers_between_bands_and_layerwise_kernels_do_not():
    rng = np.random.default_rng(2)
    n, n_l, d = 500, 13, 8
    tr, te = np.arange(400), np.arange(400, n)

    def data(shared):
        w = [np.linalg.qr(rng.standard_normal((d, d)))[0] * 0.9 for _ in range(n_l)]
        x = rng.standard_normal((n, n_l, d))
        for ell in range(1, n_l):
            x[:, ell] += x[:, ell - 1] @ w[0 if shared else ell]
        return x.astype(np.float32)

    def off(x, basis):
        k = fit_band_kernels(x[tr], x[te], 1, d, basis, band_depths(n_l, 1))
        t = cross_band_r2(k, x[tr], x[te], 1, basis)
        return [t[a][b] for a in t for b in t if a != b]

    layerwise = data(False)
    basis = fit_delta_pca(layerwise[tr], d)
    assert max(off(layerwise, basis)) < 0
    coef = fit_ar_pooled(data(True)[tr], layerwise[te], 1, ranks=(d,),
                         input_basis=basis).coef_at_rank(d)
    same = v.simulate_shared_kernel(layerwise, coef, 1, basis, [tr, te], 0)
    np.testing.assert_array_equal(same[:, 0], layerwise[:, 0])
    assert min(off(same, fit_delta_pca(same[tr], d))) > 0


def test_verdict_rows():
    assert v.earlier_codes_verdict([0.8, 1.2], [0.1, 0.2]) == "more of the input, not other layers"
    assert v.earlier_codes_verdict([0.2, 0.5], [0.9]) == "other layers add"
    assert v.earlier_codes_verdict([0.7, 1.2], [0.1]) == "partial"
    up, flat, wide = v.t_interval([0.02, 0.021, 0.019]), v.t_interval([0.0, 0.01, 0.002]), \
        v.t_interval([0.0185, 0.0177, -0.0159])
    assert up["ci_lo"] > 0 > wide["ci_lo"]
    assert v.second_look_verdict({"a": flat, "b": flat}).startswith("matched")
    assert v.second_look_verdict({"a": up, "b": up}).startswith("its cross-layer")
    assert v.second_look_verdict({"a": up, "b": flat}) == "partial"
    assert v.equal_size_verdict({"a": up}) == "ahead at equal size"
    assert v.equal_size_verdict({"a": up, "b": wide}) == "not separated"
    assert v.h2_control_verdict({"a": [-1, -0.2]}, [0.1, 0.3]).startswith("the default")
    assert v.h2_control_verdict({"a": [-1, -0.2]}, [0.1, -0.3]) == "test uninformative"
    assert v.h2_control_verdict({"a": [0.3, 0.2]}, [0.1, 0.3]) == "needs training"
    assert v.shared_by_answer_verdict([0.8, 0.9]) == "shared by answer"
    assert v.shared_by_answer_verdict([0.5, 0.2]) == "individual"
    assert v.shared_by_answer_verdict([0.76, 0.9]) == "partial"
    cell = {"share_of_depths": 0.9, "lags_add": 0.01}
    assert v.observation_verdict({"a": cell}) == "a partial view of the state"
    worse = {"a": cell, "b": {**cell, "lags_add": 0.05}}
    assert v.observation_verdict(worse) == "both facts are given"
    assert v.positive_control_verdict(0.05, 0.0, 0.15) == "control failed"
    assert v.positive_control_verdict(0.10, 0.01, 0.15) == "the score is blind"
    assert v.positive_control_verdict(0.10, 0.06, 0.15) == "the score has power"
    assert v.positive_control_verdict(0.10, 0.03, 0.15) == "partial"
    assert v.firing_rate_verdict(1.0, 0.4).startswith("not a matter")
    assert v.firing_rate_verdict(0.7, 0.6).startswith("confounded")
    assert v.varying_screen_verdict([0.01, 0.2]) == "overturned"
    assert v.varying_screen_verdict([0.01, 0.19]).startswith("extends")


def test_cross_band_panels_keep_depth_order():
    bands = ("early", "middle", "late")
    table = {a: {b: 10 * i + j for j, b in enumerate(bands)} for i, a in enumerate(bands)}
    by_name = {a: dict(sorted(table[a].items())) for a in sorted(table)}       # as saved JSON
    fig = figures.cross_band_panels({"one": table, "two": by_name})
    first, second = (ax.images[0].get_array() for ax in fig.axes[:2])
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, [[0, 1, 2], [10, 11, 12], [20, 21, 22]])
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == list(bands)
