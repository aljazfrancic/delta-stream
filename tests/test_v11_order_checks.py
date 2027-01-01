"""Tests for the check after the seventeenth review (JJ): ridge fits without a rank cut or with one
in the fitted values, and the order of the dependence on earlier updates read from them."""

from __future__ import annotations

import numpy as np
import pytest

from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics import v11_order as vo
from layer_dynamics.diagnostics.lowrank_ridge import fit_lowrank_ridge
from layer_dynamics.diagnostics.reduced_rank import RidgePath
from layer_dynamics.diagnostics.sae_seed_stability import twin_share

TR, TE = np.arange(500), np.arange(500, 700)


def uneven(n=700, d=30, seed=0):
    """Inputs of very unequal variance: the signal is in the large directions, whose coefficients
    are therefore the small ones."""
    rng = np.random.default_rng(seed)
    scale = np.r_[np.full(3, 30.0), np.ones(d - 3)]
    x = rng.standard_normal((n, d)) * scale
    w = rng.standard_normal((d, d)) * 0.15 / scale[:, None] * np.r_[np.full(3, 20.0),
                                                                    np.ones(d - 3)][:, None]
    return x, x @ w + 0.1 * rng.standard_normal((n, d)), rng


def r2(y, pred, ref):
    return 1 - ((y - pred) ** 2).sum() / ((y - ref) ** 2).sum()


def test_ridge_path_is_the_same_from_rows_and_from_moments():
    rng = np.random.default_rng(1)
    for n, p in ((40, 12), (12, 40)):
        x, y = rng.standard_normal((n, p)), rng.standard_normal((n, 5))
        want = np.linalg.solve(x.T @ x + 0.7 * np.eye(p), x.T @ y)
        for path in (RidgePath.from_rows(x, y), RidgePath.from_moments(x.T @ x, x.T @ y)):
            assert np.allclose(path.coef(0.7), want)
            assert path.at_ranks(0.7, (None,), "fitted values")[None].shape == (p, 5)
    with pytest.raises(ValueError):
        path.at_ranks(0.7, (2,), "somewhere")


def test_cut_in_the_fitted_values_is_the_best_map_of_its_rank():
    """No other map of the same rank has a smaller penalised error, and the cut of the
    coefficients has a much larger one on uneven inputs."""
    x, y, rng = uneven()
    x, y, a = x - x.mean(0), y - y.mean(0), 2.0
    path = RidgePath.from_rows(x, y)

    def loss(w):
        return ((y - x @ w) ** 2).sum() + a * (w ** 2).sum()

    best = path.at_ranks(a, (3,), "fitted values")[3]
    crude = path.at_ranks(a, (3,), "coefficients")[3]
    assert np.linalg.matrix_rank(best) == np.linalg.matrix_rank(crude) == 3
    assert loss(crude) > 1.5 * loss(best)
    u, s, vt = np.linalg.svd(best, full_matrices=False)
    for _ in range(20):
        left = (u[:, :3] * s[:3]) + 1e-3 * rng.standard_normal((30, 3))
        assert loss(left @ (vt[:3] + 1e-2 * rng.standard_normal((3, 30)))) > loss(best)


def test_the_intercept_has_to_follow_the_cut():
    """On inputs with a large mean the recorded low-rank ridge scores far below zero, and the same
    cut with its own intercept does not notice the mean."""
    x, y, _ = uneven()
    shift = np.full(30, 50.0)
    kw = {"ranks": (3, 30), "cut": "coefficients"}
    for cut in ("fitted values", "coefficients"):
        kw["cut"] = cut
        plain = fit_lowrank_ridge(x[TR], y[TR], x[TE], y[TE], **kw)
        moved = fit_lowrank_ridge(x[TR] + shift, y[TR], x[TE] + shift, y[TE], **kw)
        assert moved[3] == pytest.approx(plain[3], abs=1e-6)
        assert moved[30] == pytest.approx(moved["full"], abs=1e-6)
    carried = fit_lowrank_ridge(x[TR] + shift, y[TR], x[TE] + shift, y[TE], intercept="carried",
                                **kw)
    assert carried[3] < 0 < moved[3] and carried["full"] == moved["full"]
    fitted = fit_lowrank_ridge(x[TR], y[TR], x[TE], y[TE], ranks=(3,), cut="fitted values")[3]
    assert fitted > plain[3]
    with pytest.raises(ValueError):
        fit_lowrank_ridge(x[TR], y[TR], x[TE], y[TE], intercept="none")


def second_order(n=900, layers=6, d=24, seed=0):
    """Updates in which the two before matter, on inputs of unequal variance and a large mean."""
    rng = np.random.default_rng(seed)
    scale = np.r_[np.full(4, 20.0), np.ones(d - 4)]
    maps = [np.linalg.qr(rng.standard_normal((d, d)))[0] * 0.7 for _ in range(2)]
    z = np.zeros((n, layers, d))
    z[:, :2] = rng.standard_normal((n, 2, d))
    for ell in range(2, layers):
        z[:, ell] = (z[:, ell - 1] @ maps[0] + z[:, ell - 2] @ maps[1]
                     + 0.3 * rng.standard_normal((n, d)))
    return z * scale + 40.0


def test_a_cut_of_the_coefficients_hides_the_second_lag():
    """The error of the registered sweep: at a rank that one lag does not notice, a second lag looks
    harmful. Uncut, and cut in the fitted values, it helps."""
    x = second_order()
    d = x.shape[2]
    score = {}
    for name, how in {"uncut": {"ranks": (None,)}, "fitted": {"ranks": (d,),
                      "cut": "fitted values"}, "coefficients": {"ranks": (d // 2,)}}.items():
        for k in (1, 2):
            f = vk.fit_kernels(x, TR, None, [[5]], k=k, **how)
            res, tot = vk.layer_ss(f, x, TR, TE, None)
            score[name, k] = 1 - res.sum() / tot.sum()
    assert score["uncut", 2] > score["uncut", 1] + 0.1
    assert score["fitted", 2] > score["fitted", 1] + 0.1
    lost = {k: score["uncut", k] - score["coefficients", k] for k in (1, 2)}
    assert lost[2] > 2 * lost[1]


def test_more_inputs_than_rows_and_another_source():
    x = second_order(n=200, d=40)
    tr, te = np.arange(120), np.arange(120, 200)
    wide = vk.fit_kernels(x, tr, None, [[4], [5]], k=4, ranks=(None,))            # 160 inputs
    assert wide.coef[5].shape == (160, 40) and "held-out error" in wide.chosen[0]
    # one lag of a shifted source is a regression on that source itself
    state = np.cumsum(x, axis=1)
    f = vk.fit_kernels(x, tr, None, [[5]], ranks=(None,), source=state)
    res, tot = vk.layer_ss(f, x, tr, te, None, source=state)
    p, y = state[:, 4] - state[tr, 4].mean(0), x[:, 5] - x[tr, 5].mean(0)
    want = y[te] - p[te] @ np.linalg.solve(p[tr].T @ p[tr] + f.chosen[0]["alpha"] * np.eye(40),
                                           p[tr].T @ y[tr])
    assert np.allclose(res[:, 0], (want ** 2).sum(1))
    assert np.allclose(tot[:, 0], (y[te] ** 2).sum(1))


def sums(gain_at_two: float, layers: int = 10):
    """Per-layer residuals in which one lag explains 0.8 and a second adds ``gain_at_two``."""
    rng = np.random.default_rng(0)
    tot = rng.uniform(0.9, 1.1, (120, layers))
    res = {1: 0.2 * tot, 2: (0.2 - gain_at_two) * tot}
    res[2][:, 0] = np.nan                                          # one update before layer 1
    held = [{1: 0.2}] + [{1: 0.2, 2: 0.2 - gain_at_two}] * (layers - 1)
    return res, tot, held, {"answers": np.arange(120) % 12, "templates": np.arange(120) % 5}


def test_order_rows():
    few = vo.lag_summary(*sums(0.01), n_boot=200)
    assert few["k*"] == [1] * 10 and few["chosen"] == [1] + [2] * 9
    assert few["layers with a choice"] == 9 and vo.order_row(few) == "one lag is enough"
    more = vo.lag_summary(*sums(0.15), n_boot=200)
    assert more["k*"] == [1] + [2] * 9 and vo.order_row(more) == "further lags add"
    assert more["chosen minus one lag"]["layers equal"]["value"] == pytest.approx(0.15)
    # a second lag that overfits is not chosen, and nothing is read off the test score
    res, tot, held, who = sums(-0.1)
    none = vo.lag_summary(res, tot, held, who, n_boot=200)
    assert none["chosen"] == [1] * 10 and vo.order_row(none) == "one lag is enough"
    # the choices of another layer than the sums' must not pass unnoticed
    res[2][:, 1] = np.nan
    with pytest.raises(ValueError, match="no such fit"):
        vo.lag_summary(res | {3: 0.01 * tot}, tot, [{1: 0.2}] + [{1: 0.2, 2: 0.1}] * 9, who,
                       n_boot=10)
    wide = {m: {"value": 0.03, "answers": [-0.01, 0.07], "templates": [0.0, 0.05]}
            for m in vo.MEASURES}
    assert vo.order_row(few | {"chosen minus one lag": wide}) == "open"


def test_input_h2_and_sparsity_rows():
    def cell(lo, hi):
        return {m: {"value": 0, "answers": [lo, hi]} for m in vo.MEASURES}

    assert vo.input_row(cell(0.01, 0.03), 0.5) == "the input is ahead"
    assert vo.input_row(cell(-0.01, 0.03), 0.9) == "the input does as well"
    assert vo.input_row(cell(-0.01, 0.03), 0.7) == "open"
    assert vo.input_row(cell(-0.05, -0.03), 0.9) == "the updates are ahead"
    t = {"a": {"a": 0.8, "b": -0.2}, "b": {"a": 0.1, "b": 0.5}}
    row = vo.h2_row(t)
    assert row["row"] == "not stationary" and not row["every off-diagonal negative"]
    assert row["largest share kept"] == pytest.approx(0.125)
    assert vo.h2_row({"a": {"a": 0.8, "b": 0.49}, "b": {"a": 0.5, "b": 0.5}})["row"] == "stationary"
    assert vo.between((0.01, 0.04), 0.02) == pytest.approx(0.5)
    assert vo.between((0.04, 0.01), 0.02) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        vo.between((0.01, 0.04), 0.05)
    assert vo.sparsity_row([[0.01, 0.02], [0.001, 0.02]]) == "ahead"
    assert vo.sparsity_row([[-0.01, -0.02], [-0.001, 0.02]]) == "no lead shown"


def test_twins_come_from_a_shared_start():
    rng = np.random.default_rng(0)
    start = rng.standard_normal((64, 50))
    a, b = (start + 0.4 * rng.standard_normal((64, 50)) for _ in range(2))
    alive = np.arange(50)
    assert twin_share(a, b, alive, alive) > 0.9
    assert twin_share(a, b, alive, alive[:25]) < 0.55                   # namesake dead: no twin
    assert twin_share(a, b, alive, alive, np.random.default_rng(1)) < 0.1
