"""Tests for the checks after the eleventh review (DD1, DD2): what a random group removes, sizes of
writes at all positions, and agreement without one layer at a time."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from layer_dynamics.causal import group_random_delta_contribution, random_group_mask
from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.v11_reference import beyond_margins
from layer_dynamics.ssm import LowRankSSM, SSMDims

PAIRS = np.array([(s, t) for t in range(1, 12) for s in range(t)])
S, T = PAIRS.T


@pytest.mark.parametrize("match", ("count", "mass"))
def test_random_group_mask_is_what_the_ablation_removes(match):
    rng = torch.Generator().manual_seed(0)
    u = torch.randn(6, 3, 10, generator=rng) * (torch.rand(6, 3, 10, generator=rng) < 0.6)
    model = LowRankSSM(SSMDims(n_layers=3, d_model=5, d_input=10, d_state=2, rank=2))
    delta, n, mass = group_random_delta_contribution(model, u, 4, seed=3, match=match)
    mask = random_group_mask(u, 4, seed=3, match=match)
    flat = u.reshape(6, -1)
    assert not mask[flat == 0].any()                           # silent features are never drawn
    torch.testing.assert_close(n, mask.sum(1))
    torch.testing.assert_close(mass, (flat.abs() * mask).sum(1))
    with torch.no_grad():
        want = model(u) - model(flat.masked_fill(mask, 0).reshape(u.shape))
    torch.testing.assert_close(delta, want)
    if match == "mass":                                        # just past the co-firing group's
        top = flat.abs().topk(4, dim=1).values.sum(1)
        assert (mass >= top - 1e-6).all()


def test_written_by_position():
    """Blocks that add noise of a known size at each position."""
    rng = np.random.default_rng(0)
    scale = np.array([1.0, 2.0, 0.5])

    def states():
        w = rng.standard_normal((400, 3, 5, 8)) * scale[None, :, None, None]
        w[:, :, -1] *= 3                                       # more at the last position
        x = np.concatenate([np.zeros((400, 1, 5, 8)), np.cumsum(w, 1)], 1)
        return [torch.from_numpy(x[:, i]) for i in range(4)]

    query, others = v.written_by_position(states(), states())
    assert query.shape == others.shape == (400, 3)
    np.testing.assert_allclose(query.mean(0), 8 * 9 * scale ** 2, rtol=0.1)
    np.testing.assert_allclose(others.mean(0), 8 * 4 * scale ** 2, rtol=0.1)


def test_without_sizes_takes_out_every_size():
    rng = np.random.default_rng(1)
    q, o = np.exp(rng.standard_normal((2, 12)))
    x = 0.7 * np.log(q)[S] + 0.4 * np.log(o)[S] - np.log(q)[T] - 0.3 * (T - S)
    one, both = v.without_size(q, distance=True), v.without_sizes([q, o], [q], distance=True)
    assert v.left(x, S, T, both) < 0.02 < v.left(x, S, T, one)
    np.testing.assert_array_equal(one(x, S, T), v.without_sizes([q], [q], distance=True)(x, S, T))


def test_leave_one_layer_out():
    x, y, s, t, _ = v.sized_maps(12, 0.9, 0.0, np.random.default_rng(2))
    got = v.leave_one_layer_out(x, y, s, t, beyond_margins)
    assert set(got) == set(range(12))
    k = (s != 4) & (t != 4)
    assert got[4] == pytest.approx(m.agreement(x[k], y[k], s[k], t[k], beyond_margins))


def test_rows():
    up, zero = {"ci_lo": 0.1, "ci_hi": 0.2}, {"ci_lo": -0.1, "ci_hi": 0.2}
    down = {"ci_lo": -0.2, "ci_hi": -0.1}
    assert v.specific_verdict({"a": up, "b": up}) == "more specific than a random direction"
    assert v.specific_verdict({"a": up, "b": zero}) == "depends on the dictionary: a"
    assert v.specific_verdict({"a": down, "b": zero}) == "not more specific"
    assert v.unseen_prompts_verdict(up, down, 1.0) == "repeats"
    assert v.unseen_prompts_verdict(up, zero, 0.9) == "repeats"
    assert {v.unseen_prompts_verdict(*c) for c in ((zero, down, 1.0), (up, up, 1.0),
                                                   (up, down, 0.5))} == {"differs"}
