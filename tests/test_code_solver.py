"""Tests for the certified held-out LASSO solver (v1.1 check E) and the cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.linear_model import Lasso

from layer_dynamics.decompose import AltMinConfig, alternating_minimize, infer_inputs
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci, kish_n, paired_gap_ci
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.ssm import LowRankSSM, SSMDims

L, D, M, R = 4, 12, 9, 3


def _setup(use_state=True, seed=0):
    torch.manual_seed(seed)
    model = LowRankSSM(SSMDims(L, D, M, R, R), use_state=use_state, init_scale=0.8, seed=seed)
    with torch.no_grad():
        model.b.normal_()
        model.z0.normal_()
    alive = torch.ones(L, M, dtype=torch.bool)
    alive[0] = False                # no dictionary at layer 0
    alive[2, 6:] = False            # padding
    u = torch.randn(5, L, M) * alive * (torch.rand(5, L, M) < 0.5)
    delta = model(u).detach() + 0.3 * torch.randn(5, L, D)
    return model.eval(), alive, u, delta


@pytest.mark.parametrize("use_state", [True, False])
def test_reduced_problem_is_the_full_problem(use_state):
    model, alive, u, delta = _setup(use_state)
    red = ReducedLasso(model, alive)
    x = red.compress(u)
    assert torch.allclose(red.expand(x), u)
    tgt, const = red.targets(delta)
    rss = ((tgt - red.apply(x)) ** 2).sum(1) + const
    full = ((delta - model(u)) ** 2).sum((1, 2)).detach()
    assert torch.allclose(rss, full, rtol=1e-4)
    y = torch.randn_like(tgt)
    assert float((red.apply(x) * y).sum()) == pytest.approx(
        float((x * red.adjoint(y)).sum()), rel=1e-4)


@pytest.mark.parametrize("use_state", [True, False])
def test_solution_matches_sklearn_and_certifies_itself(use_state):
    model, alive, _, delta = _setup(use_state)
    red = ReducedLasso(model, alive)
    lam = 0.7
    sol, info = red.solve(torch.zeros(5, L, M), delta, lam, tol=1e-3, max_steps=5_000)
    assert info.rel_duality_gap <= 1e-3
    assert (sol[:, ~alive] == 0).all()
    jac = red.apply(torch.eye(sum(red.sizes))).T.double().numpy()
    tgt, _ = red.targets(delta)
    for i in range(5):
        y = tgt[i].double().numpy()
        ref = Lasso(alpha=lam / (2 * len(y)), fit_intercept=False, tol=1e-10,
                    max_iter=200_000).fit(jac, y).coef_
        got = red.compress(sol[i:i + 1])[0].double().numpy()

        def obj(c, y=y):
            return ((y - jac @ c) ** 2).sum() + lam * np.abs(c).sum()
        assert obj(got) == pytest.approx(obj(ref), rel=2e-3)


def test_fixed_budget_encoder_is_not_the_solution_but_approaches_it():
    model, alive, u, delta = _setup()
    alive = torch.ones_like(alive)      # every slot in play for both solvers
    red = ReducedLasso(model, alive)
    tgt, const = red.targets(delta)

    def objective(codes):
        return float(red.duality_gap(red.compress(codes), tgt, const, 0.7)[0].sum())

    def recorded(n):
        return objective(infer_inputs(model, u, delta, lambda_l1=0.7, n_steps=n, lipschitz=1.0))
    _, info = red.solve(u, delta, 0.7, tol=1e-3, max_steps=5_000)
    # The recorded encoder is not run further than this: its backtracking tolerance is
    # absolute, so near the optimum float32 noise keeps doubling the Lipschitz estimate.
    few, many = recorded(2), recorded(1000)
    assert few > 1.2 * info.objective
    assert info.objective <= many <= 1.02 * info.objective


def test_marks_and_batching():
    model, alive, u, delta = _setup()
    red = ReducedLasso(model, alive)
    seen = {}

    def on_mark(step, rows, codes):
        seen.setdefault(step, []).append((rows.start, codes.shape[0]))
    a, _ = red.solve(u, delta, 0.7, tol=None, max_steps=50, batch_size=2, marks=(0, 10, 50),
                     on_mark=on_mark)
    b, _ = red.solve(u, delta, 0.7, tol=None, max_steps=50, batch_size=5)
    assert torch.allclose(a, b, atol=1e-5)
    assert seen == {s: [(0, 2), (2, 2), (4, 1)] for s in (0, 10, 50)}


def test_alternating_minimize_input_solver_hook():
    model, alive, u, delta = _setup()
    cfg = AltMinConfig(lambda_l1=0.1, outer_iters=2, operator_steps=3, input_steps=3)
    calls = []

    def solver(m, uu, dd):
        calls.append(uu.shape)
        return ReducedLasso(m, alive).solve(uu, dd, 0.1, tol=None, max_steps=20)[0]
    res = alternating_minimize(model.train(), u, delta, cfg, input_solver=solver)
    assert len(calls) == 2
    assert (res.u[:, ~alive] == 0).all()
    assert res.history[-1]["loss"] < res.history[0]["loss"]


def test_cluster_bootstrap():
    rng = np.random.default_rng(0)
    num, den = rng.normal(0.1, 1, 200), np.ones(200)
    own = cluster_ratio_ci(num, den, np.arange(200))
    ref = paired_gap_ci(np.zeros(200), num, den)
    assert own["value"] == pytest.approx(ref["gap"], abs=1e-9)
    assert own["ci_lo"] == pytest.approx(ref["ci_lo"], abs=0.02)
    # perfectly correlated groups of 10: the interval must widen
    shared = np.repeat(rng.normal(0.1, 1, 20), 10)
    groups = np.repeat(np.arange(20), 10)
    wide = cluster_ratio_ci(shared, den, groups)
    naive = cluster_ratio_ci(shared, den, np.arange(200))
    assert wide["ci_hi"] - wide["ci_lo"] > 2 * (naive["ci_hi"] - naive["ci_lo"])
    assert kish_n(groups) == pytest.approx(20)
    with pytest.raises(ValueError, match="share a length"):
        cluster_ratio_ci(num, den, groups[:5])
