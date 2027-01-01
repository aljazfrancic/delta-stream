"""Tests for the 100-step code refit with a stated step size (v1.1 check II)."""

from __future__ import annotations

import pytest
import torch

from layer_dynamics.decompose import infer_inputs
from layer_dynamics.diagnostics import v11_step_rule as s
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.ssm import LowRankSSM, SSMDims

L, D, M, R = 4, 12, 9, 3


def _setup(use_state=True):
    torch.manual_seed(0)
    model = LowRankSSM(SSMDims(L, D, M, R, R), use_state=use_state, init_scale=0.8, seed=0)
    for p in model.parameters():
        p.requires_grad_(False)
    u = torch.randn(7, L, M) * (torch.rand(7, L, M) < 0.5)
    delta = model(u) + 0.3 * torch.randn(7, L, D)
    return model.eval(), u, delta, ReducedLasso(model, torch.ones(L, M, dtype=torch.bool))


@pytest.mark.parametrize("use_state", [True, False])
def test_fixed_step_is_the_recorded_encoder_when_no_bound_fails(use_state):
    """With L at or above L_max backtracking never acts, so the two paths are the same one."""
    model, u, delta, red = _setup(use_state)
    for lip in (red.lipschitz, 4 * red.lipschitz):
        want = infer_inputs(model, u, delta, lambda_l1=0.3, n_steps=5, lipschitz=lip, batch_size=3)
        got = s.fixed_step_codes(red, u, delta, 0.3, lipschitz=lip, n_steps=5, batch_size=3)
        assert torch.allclose(got, want, atol=1e-4)
    default = s.fixed_step_codes(red, u, delta, 0.3, n_steps=5)
    exact = s.fixed_step_codes(red, u, delta, 0.3, n_steps=5, lipschitz=red.lipschitz)
    assert torch.equal(default, exact)


def test_backtracked_codes_repeat_infer_inputs_and_say_where_the_step_ended():
    model, u, delta, red = _setup()
    got, ended = s.backtracked_codes(model, u, delta, 0.3, lipschitz=1.0, n_steps=20, batch_size=3)
    want = infer_inputs(model, u, delta, lambda_l1=0.3, n_steps=20, lipschitz=1.0, batch_size=3)
    assert torch.equal(got, want)
    assert 1.0 < ended < 2 * red.lipschitz and torch.tensor(ended).log2() % 1 == 0


def test_the_step_moves_an_unconverged_score_and_not_a_solved_one():
    """The reason for the check: with few steps the start of L matters, with many it does not."""
    _, u, delta, red = _setup()

    def objective(n, lip):
        c = s.fixed_step_codes(red, u, delta, 0.3, lipschitz=lip, n_steps=n)
        tgt, const = red.targets(delta)
        return float(red.duality_gap(red.compress(c), tgt, const, 0.3)[0].sum())
    few = [objective(3, k * red.lipschitz) for k in (1, 4)]
    many = [objective(4000, k * red.lipschitz) for k in (1, 4)]
    assert abs(few[0] - few[1]) > 3 * abs(many[0] - many[1])


def test_common_lipschitz_is_the_next_power_of_two():
    assert s.common_lipschitz([2680.0, 3106.0]) == 4096
    assert s.common_lipschitz([4096.0]) == 4096
    assert s.common_lipschitz([0.3, 0.2]) == 0.5


def _ci(value, half=0.001):
    return {"value": value, "ci_lo": value - half, "ci_hi": value + half}


@pytest.mark.parametrize("recorded, exact, common, row", [
    ([0.046], [0.044], [0.041], "unchanged"),
    ([0.046], [0.044], [0.030], "smaller"),
    ([0.020], [0.021], [0.030], "larger"),
    ([0.020], [0.010], [0.030], "size not determined"),
    ([0.004], [0.0007], [-0.0017], "sign not determined"),
    ([0.004], [-0.003], [-0.0017], "sign reversed"),
    ([-0.004, -0.004], [-0.004, -0.0005], [-0.004, -0.004], "sign not determined"),
    ([-0.004, -0.004], [-0.004, -0.004], [-0.0042, -0.004], "unchanged"),
])
def test_gap_row(recorded, exact, common, row):
    got = s.gap_row([_ci(x) for x in recorded], {"exact": [_ci(x) for x in exact],
                                                 "common": [_ci(x) for x in common]})
    assert got["row"] == row


def test_claim_row():
    assert s.claim_row({"recorded": True, "exact": True, "common": True}) == "holds under both"
    assert s.claim_row({"recorded": True, "exact": False, "common": True}) \
        == "holds under common only"
    assert s.claim_row({"recorded": True, "exact": False, "common": False}) == "falls under both"
