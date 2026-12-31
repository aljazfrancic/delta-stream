"""Tests for the checks after the tenth review (CC1, CC2): the sizes of the updates as a baseline,
agreement beyond them, effects split into size and response, kernels at other token positions."""

from __future__ import annotations

import numpy as np
import pytest

from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.v11_alignment import against, against_distance
from layer_dynamics.diagnostics.v11_reference import beyond_margins, normal_scores

PAIRS = np.array([(s, t) for t in range(1, 12) for s in range(t)])
S, T = PAIRS.T


def test_within_variance():
    rng = np.random.default_rng(0)
    g = np.array(["a"] * 40 + ["b"] * 60 + ["alone"])
    x = rng.standard_normal((101, 3, 8)) * np.array([1, 2, 3])[None, :, None]
    x[g == "b"] += 50                                          # a group mean is not variance
    x[-1] = 1e6                                                # nor is a prompt without company
    got = v.within_variance(x, g)
    np.testing.assert_allclose(got, 8 * np.array([1, 4, 9]), rtol=0.15)
    a, b = x[:40], x[40:100]
    want = (((a - a.mean(0)) ** 2).sum((0, 2)) + ((b - b.mean(0)) ** 2).sum((0, 2))) / 98
    np.testing.assert_allclose(got, want)


def test_size_is_the_effect_of_blocks_that_respond_alike():
    """Linear blocks with one gain: the direct effect is the ratio of the variances, exactly."""
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    scale = np.exp(rng.standard_normal(12))
    w = rng.standard_normal((4000, 12, 16)) * scale[None, :, None]
    var = v.within_variance(w, np.repeat(["a"], 4000))
    effect = np.array([(((w[::2, s] - w[1::2, s]) @ (0.7 * q)) ** 2).sum(1).mean() / 2
                       / var[t] for s, t in PAIRS])
    ratio = v.size_ratio(var, S, T)
    np.testing.assert_allclose(v.per_unit(effect, var, S, T), 0.49, rtol=0.1)
    assert np.corrcoef(np.log(effect), np.log(ratio))[0, 1] > 0.999
    np.testing.assert_allclose(v.size_ratio(var, S, T, exchanged=2 * var), 2 * ratio)


def test_within_target_ignores_what_belongs_to_the_target():
    rng = np.random.default_rng(2)
    source, target = rng.standard_normal(12), rng.standard_normal(12)
    effect = np.exp(source[S] + 5 * target[T])
    assert v.within_target(source[S], effect, T) == pytest.approx(1)
    assert v.within_target(source[S] - 3 * rng.standard_normal(12)[T], effect, T) == \
        pytest.approx(1)
    got = v.within_target_lead(source[S], -source[S], effect, T, n_boot=100)
    assert got["difference"] == pytest.approx(2) and got["n_targets"] == 8


def test_fade_finds_the_factor_per_layer():
    level = np.random.default_rng(3).standard_normal(12)
    got = v.fade(np.exp(level[T]) * 0.8 ** (T - S), S, T)
    assert got["value"] == pytest.approx(0.8)
    assert got["ci_lo"] == pytest.approx(0.8) and got["ci_hi"] == pytest.approx(0.8)
    assert v.spread(np.arange(1, 102)) == pytest.approx(91 / 11)


def test_without_size_takes_out_size_and_distance():
    rng = np.random.default_rng(4)
    size = np.cumsum(rng.standard_normal(12))
    out, both = (v.without_size(np.exp(size), distance=d) for d in (False, True))
    x = size[S] - 0.4 * size[T]                               # each side with its own weight
    assert out(x, S, T).std() < 0.12 and both(x, S, T).std() < 0.12
    far = x - 0.5 * (T - S)
    assert both(far, S, T).std() < 0.12
    for d in range(1, 12):
        assert both(far, S, T)[T - S == d].mean() == pytest.approx(0, abs=1e-9)
    noise = rng.standard_normal(len(S))
    assert np.corrcoef(out(x + noise, S, T), noise)[0, 1] > 0.8


@pytest.mark.parametrize("distance", (False, True))
def test_shared_sizes_alone_give_no_agreement(distance):
    rng, got = np.random.default_rng(5), []
    for _ in range(15):
        x, y, s, t, var = v.sized_maps(16, 0.0, 0.0, rng, slope=0.1 * distance)
        assert np.corrcoef(normal_scores(x), normal_scores(y))[0, 1] > 0.7
        got.append(m.agreement(x, y, s, t, v.without_size(var, distance=distance)))
    assert abs(np.mean(got)) < 0.08


def test_a_shared_fall_with_distance_is_not_size():
    """Why "beyond size" alone is not enough: what is left still holds distance."""
    x, y, s, t, var = v.sized_maps(23, 0.0, 0.0, np.random.default_rng(6), slope=0.3)
    left = [m.agreement(x, y, s, t, v.without_size(var, distance=d)) for d in (False, True)]
    assert left[0] > 0.4 and abs(left[1]) < 0.2


def test_two_intervals():
    x, y, s, t, var = v.sized_maps(16, 0.95, 0.5, np.random.default_rng(6))
    out = v.without_size(var, distance=True)
    got = v.two_intervals(x, y, s, t, out)
    lo, hi = m.jackknife_interval(x, y, s, t, out)
    assert (got["ci_lo"], got["ci_hi"]) == pytest.approx((lo, hi))
    assert got["side"] == "above" and got["value"] > 0.6
    zero = {"ci_lo": -0.1, "ci_hi": 0.4}
    up, down = {"ci_lo": 0.1, "ci_hi": 0.4}, {"ci_lo": -0.4, "ci_hi": -0.1}
    assert v.both_sides(up, up) == "above" and v.both_sides(down, down) == "below"
    assert v.both_sides(up, zero) == v.both_sides(zero, zero) == v.both_sides(up, down) == "open"


def test_a_layer_is_left_out_wherever_it_appears():
    seen = []
    m.jackknife(lambda k: seen.append(k) or 0.0, S, T)
    for u, keep in enumerate(seen[1:]):
        np.testing.assert_array_equal(keep, (S != u) & (T != u))


def test_against_is_against_distance():
    rng = np.random.default_rng(7)
    x, y = -(T - S) + rng.standard_normal((2, len(S)))
    a, b = against(x, S - T, y, T, n_boot=200), against_distance(x, y, S, T, n_boot=200)
    assert a["other"] == b["distance"]
    assert all(a[k] == b[k] for k in ("score", "difference", "ci_lo", "ci_hi", "n_pairs"))


def test_rounds_of_the_bend_and_neighbouring_departures():
    x, _, s, t = m.synthetic_maps(11, 0.0, False, np.random.default_rng(8))
    np.testing.assert_array_equal(beyond_margins(x, s, t), beyond_margins(x, s, t, rounds=3))
    assert not np.allclose(beyond_margins(x, s, t), beyond_margins(x, s, t, rounds=1))
    a, b = (m.synthetic_maps(40, 0.0, False, np.random.default_rng(9), neighbours=c)[0]
            for c in (0.0, 0.8))
    s, t = m.synthetic_maps(40, 0.0, False, np.random.default_rng(9))[2:]

    def neighbour(z):
        grid = np.full((40, 40), np.nan)
        grid[s, t] = beyond_margins(z, s, t)
        p, q = grid[:, :-1].ravel(), grid[:, 1:].ravel()
        ok = ~np.isnan(p) & ~np.isnan(q)
        return np.corrcoef(p[ok], q[ok])[0, 1]

    assert abs(neighbour(a)) < 0.12 and neighbour(b) > 0.3


def test_verdicts():
    assert v.beyond_size_verdict({"a": "above", "b": "above"}) == "more than size"
    assert v.beyond_size_verdict({"a": "above", "b": "open"}) == "depends on the network"
    assert v.beyond_size_verdict({"a": "below", "b": "open"}).startswith("nothing")

    def table(own, other):
        return {p: {q: own[q] if p == q else other for q in own} for p in own}

    own = dict.fromkeys("abcd", 0.5)
    assert v.transfer_verdict(table(own, -0.3))["row"] == "no transfer"
    assert v.transfer_verdict(table(own, 0.04))["negative"] == 0
    assert v.transfer_verdict(table(own, 0.4))["row"] == "transfers"
    assert v.transfer_verdict(table(own, 0.1))["row"] == "partial"
    weak = v.transfer_verdict(table(own | {"d": 0.01}, -0.3))
    assert weak["targets"] == ["a", "b", "c"] and weak["transfers"] == 9
    assert v.transfer_verdict(table(own | {"d": 0.01, "c": 0.0}, -0.3))["row"] == "no signal"
