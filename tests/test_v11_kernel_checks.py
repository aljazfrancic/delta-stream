"""Tests for the check after the fifteenth review (HH): one autoregressive kernel per target layer
beside one kernel for all layers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics.autoregress import fit_ar_pooled, fit_delta_pca
from layer_dynamics.diagnostics.reduced_rank import svd


def script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def chain(n=600, layers=5, d=12, *, same: bool, noise=0.3, seed=0, scale=None):
    """Updates that follow one map from layer to layer, or a different rotation at every layer."""
    rng = np.random.default_rng(seed)
    maps = [np.linalg.qr(rng.standard_normal((d, d)))[0] for _ in range(layers)]
    x = np.zeros((n, layers, d))
    x[:, 0] = rng.standard_normal((n, d))
    for ell in range(1, layers):
        x[:, ell] = x[:, ell - 1] @ maps[0 if same else ell] + noise * rng.standard_normal((n, d))
    if scale is not None:
        x = x * np.asarray(scale)[None, :, None]
    return x + rng.standard_normal((1, layers, d))         # an intercept per layer


def r2(kernels, x, tr, te, basis=None, **kw):
    res, tot = vk.layer_ss(kernels, x, tr, te, basis, **kw)
    return 1 - res.sum() / tot.sum()


TR, TE = np.arange(450), np.arange(450, 600)


def test_a_low_shared_score_can_mean_different_maps():
    """The point of the check: both chains are equally predictable from layer to layer, and only
    a kernel per layer says so."""
    for same in (True, False):
        x = chain(same=same)
        one = vk.fit_kernels(x, TR, None, [[1, 2, 3, 4]])
        each = vk.fit_kernels(x, TR, None, vk.one_per_layer(5))
        assert r2(each, x, TR, TE) > 0.85
        assert (r2(one, x, TR, TE) > 0.85) == same


def test_sums_reproduce_the_registered_fit():
    x = chain(same=True).astype(np.float32)
    reg = fit_ar_pooled(x[TR], x[TE], 1, ranks=(4, 8), input_pcs=10)
    k = vk.shared(reg.coef_at_rank(reg.best_rank), list(reg.depths))
    assert r2(k, x, TR, TE, reg.basis) == pytest.approx(reg.best_r2, abs=1e-6)
    # and within a subspace the two parts add up to the whole
    q = np.linalg.qr(np.random.default_rng(1).standard_normal((12, 12)))[0].T
    whole, a, b = (vk.layer_ss(k, x, TR, TE, reg.basis, dirs=d) for d in (None, q[:5], q[5:]))
    assert np.allclose(whole[0], a[0] + b[0]) and np.allclose(whole[1], a[1] + b[1])


def test_penalty_and_rank_are_not_chosen_on_the_test_rows():
    """Independent layers: more parameters than rows, and still no score."""
    x = np.random.default_rng(0).standard_normal((120, 4, 100))
    k = vk.fit_kernels(x, np.arange(90), None, vk.one_per_layer(4), ranks=(16, None))
    res, tot = vk.layer_ss(k, x, np.arange(90), np.arange(90, 120), None)
    assert abs(1 - res.sum() / tot.sum()) < 0.03
    assert {c["alpha"] for c in k.chosen} <= set(vk.ALPHAS)
    # changing the test rows changes nothing in the fit
    y = x.copy()
    y[90:] = 7.0
    again = vk.fit_kernels(y, np.arange(90), None, vk.one_per_layer(4), ranks=(16, None))
    assert all(np.array_equal(k.coef[ell], again.coef[ell]) for ell in k.layers)


def test_rank_is_found_and_five_lags_work():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((800, 3, 20))
    low = rng.standard_normal((20, 2)) @ rng.standard_normal((2, 20))
    x[:, 2] = x[:, 1] @ low + 2.0 * rng.standard_normal((800, 20))
    k = vk.fit_kernels(x, np.arange(600), None, [[2]], ranks=(2, 10, None))
    assert k.chosen[0]["rank"] == 2 and np.linalg.matrix_rank(k.coef[2]) == 2
    y = chain(layers=8, same=False)
    five = vk.fit_kernels(y, TR, fit_delta_pca(y[TR], 12), [[5, 6], [7]], k=5)
    assert five.layers == [5, 6, 7] and five.coef[7].shape == (60, 12)
    assert np.array_equal(five.coef[5], five.coef[6])


def test_a_gain_repairs_a_kernel_of_the_wrong_size():
    x = chain(same=True)
    k = vk.fit_kernels(x, TR, None, vk.one_per_layer(5))
    half = vk.Kernels({e: 0.3 * c for e, c in k.coef.items()}, [], 1)
    assert r2(half, x, TR, TE) < 0.6 < 0.85 < r2(half, x, TR, TE, gain=True)


def test_measures_disagree_when_one_layer_holds_the_variance():
    """A network whose last layer is large and predictable is ahead in the pooled score and
    behind when layers count alike."""
    late = np.tile([[1.0, 1.0, 100.0]], (60, 1))
    even = np.ones((60, 3))
    a = (late * [0.1, 0.1, 0.9], late, 2 * late)
    b = (even * 0.5, even, 2 * even)
    who = {"answers": np.arange(60) % 20, "templates": np.arange(60) % 6}
    got = vk.measured([a, b], who, n_boot=200)
    assert got["of its own variance"]["row"] == "above"
    assert got["layers equal"]["row"] == "below"
    assert got["of all variance"]["value"] == pytest.approx(
        0.5 * got["of its own variance"]["value"])
    alone = vk.measured([a], who, n_boot=200)
    assert alone["layers equal"]["value"] == pytest.approx(1.1 / 3)


def test_intervals_follow_the_clusters():
    rng = np.random.default_rng(0)
    who = np.repeat(np.arange(10), 30)
    level = rng.normal(0.5, 0.1, 10)[who]                    # prompts of a cluster move together
    ref = np.ones((300, 2))
    e = np.stack([level, level], 1)
    wide = vk.measured([(e, ref, ref)], {"c": who}, n_boot=2000)["layers equal"]["c"]
    thin = vk.measured([(e, ref, ref)], {"c": np.arange(300)}, n_boot=2000)["layers equal"]["c"]
    assert wide[1] - wide[0] > 3 * (thin[1] - thin[0])


def test_rows():
    assert vk.row([[0.01, 0.04], [-0.04, 0.03]]) == "level"
    assert vk.row([[0.01, 0.04], [-0.02, 0.08]]) == "open"
    assert vk.row([[0.02, 0.09], [0.01, 0.3]]) == "above"
    assert vk.row([[-0.3, -0.02], [-0.2, -0.01]]) == "below"
    assert vk.learned(["above"] * 6) == "learned"
    assert vk.learned(["above", "level"]).startswith("depends")
    assert vk.learned(["below", "level", "open"]) == "not ahead when trained"


def test_svd_falls_back_where_the_fast_routine_fails(monkeypatch):
    a = np.random.default_rng(0).normal(size=(12, 7))
    want = np.linalg.svd(a, full_matrices=False)

    def fail(*args, **kw):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail)
    u, s, vt = svd(a)
    assert np.allclose(s, want[1]) and np.allclose((u * s) @ vt, a)


def test_summary_tells_the_second_estimator_from_the_layer_index(tmp_path):
    """Runs with one kernel for all layers only keep the index of the layer in ``layer``."""
    store = script("v11_kernel_summary").Store
    for name, estimators, column in (("both", ("shared", "layer"), [2.5, 3.5, 4.5, 5.5]),
                                     ("one", ("shared",), [1, 2, 1, 2])):
        tables = tmp_path / name / "tables"
        tables.mkdir(parents=True)
        pd.DataFrame({"removed": 0, "part": "all", "prompt": [7, 7, 9, 9], "layer": column,
                      "tot": [9.0, 8.0, 7.0, 6.0], "shared": [1.0, 2.0, 3.0, 4.0]}).to_csv(
            tables / "sums.csv.gz", index=False)
        (tables / "layer_kernels.json").write_text(json.dumps(
            {"strip": {"0": {"all": {"n": 2, **{e: {} for e in estimators}}}}}))
        s = store(tmp_path / name)
        assert s.estimators == list(estimators) and s.layers == 2
        part = s.part(0, "all")
        assert set(part) == {"tot", "prompt", *estimators}
        assert part["shared"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
        assert part["prompt"].tolist() == [7, 9]
