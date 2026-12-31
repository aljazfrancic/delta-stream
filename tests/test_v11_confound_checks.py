"""Tests for the third round of v1.1 checks (N–X): helpers, model options, verdict rows."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from layer_dynamics.checkpoint import load_ssm, save_ssm
from layer_dynamics.diagnostics.autoregress import (
    eval_kernel_on_band,
    fit_ar_pooled,
    fit_delta_pca,
)
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.decompose_sanity import shuffle_latents
from layer_dynamics.diagnostics.templates import (
    derange_within,
    group_folds,
    kernel_ss,
    template_means,
    usable_templates,
)
from layer_dynamics.diagnostics.v11_checks import (
    band_template_verdict,
    class_or_template_verdict,
    crossclass_verdict,
    first_order_verdict,
    reach_verdict,
    reference_verdict,
    refit_lead_verdict,
    same_size_verdict,
    state_path_verdict,
    three_way,
    unseen_template_verdict,
    within_template_learned_verdict,
)
from layer_dynamics.ssm import LowRankSSM, SSMDims

DIMS = SSMDims(n_layers=5, d_model=20, d_input=12, d_state=3, rank=3)


def _script(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(**kw):
    return LowRankSSM(DIMS, init_scale=0.5, seed=1, **kw)


def test_tied_output_stays_in_the_feedthrough_image():
    m, u = _model(tie_output=True), torch.randn(40, 5, 12)
    pred = (m(u) - m.b).detach()
    for ell in range(5):
        assert torch.linalg.matrix_rank(pred[:, ell], tol=1e-4) <= DIMS.rank
    assert torch.linalg.matrix_rank((_model()(u) - _model().b)[:, 3].detach(), tol=1e-4) == 6


def test_tied_output_trains_and_counts_one_factor():
    m = _model(tie_output=True)
    n_tied, n_free = (sum(p.numel() for p in x.parameters()) for x in (m, _model()))
    assert n_free - n_tied == 5 * 20 * 3
    before = m.D1.detach().clone()
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    (m(torch.randn(4, 5, 12)) ** 2).sum().backward()
    opt.step()
    assert m.C1 is m.D1 and not torch.equal(before, m.D1)


def test_tied_output_needs_a_state():
    with pytest.raises(ValueError):
        LowRankSSM(DIMS, use_state=False, tie_output=True)


def test_tied_checkpoint_round_trip(tmp_path):
    m, u = _model(tie_output=True), torch.randn(3, 5, 12)
    save_ssm(m, tmp_path / "m.pt")
    back = load_ssm(tmp_path / "m.pt")
    assert back.C1 is back.D1 and torch.equal(back(u), m(u))


def test_solver_accepts_a_tied_model():
    m, u = _model(tie_output=True), torch.randn(6, 5, 12)
    alive = torch.ones(5, 12, dtype=torch.bool)
    with torch.no_grad():
        target = m(u)
    _, info = ReducedLasso(m, alive).solve(torch.zeros_like(u), target, 0.5, tol=1e-3)
    assert info.rel_duality_gap <= 1e-3


def test_shuffle_moves_decoders_together_and_only_alive_ones():
    m, ref = _model(), _model()
    alive = np.ones((5, 12), bool)
    alive[:, 8:] = False
    shuffle_latents(m, alive, seed=3)
    for ell in range(5):
        assert torch.equal(m.D2[ell, 8:], ref.D2[ell, 8:])
        src = [int(torch.nonzero((ref.D2[ell] == row).all(1))[0]) for row in m.D2[ell]]
        assert sorted(src) == list(range(12)) and src != list(range(12))
        if ell < 4:
            assert torch.equal(m.B2[ell], ref.B2[ell][src])


def test_scramble_keeps_each_layers_pairs_and_parts():
    mod = _script("v11_solver_budget")
    u = torch.arange(20.0).reshape(20, 1, 1).expand(20, 3, 1).clone()
    parts = [np.arange(14), np.arange(14, 20)]
    a, b = mod.scramble_depths(u, u * 10, parts, seed=0)
    assert torch.equal(a * 10, b)
    for ell in range(3):
        assert sorted(a[:14, ell, 0].tolist()) == list(range(14))
    assert not torch.equal(a[:, 0], a[:, 1])


def test_derangement_moves_everyone_and_keeps_the_group():
    rng = np.random.default_rng(0)
    g = np.repeat(["a", "b"], 10)
    x = np.arange(20.0)[:, None, None] * np.ones((20, 4, 1))
    y = derange_within(x, g, np.arange(20), rng)
    assert (y != x).all()
    assert ((y[:10] < 10).all()) and ((y[10:] >= 10).all())


def test_template_means_use_train_rows_only():
    g, x = np.array(["a", "a", "b", "a", "c"]), np.arange(5.0)[:, None, None]
    m = template_means(x, g, np.array([0, 1, 2]))
    assert m[3, 0, 0] == 0.5 and m[2, 0, 0] == 2 and np.isnan(m[4, 0, 0])


def test_usable_templates_and_folds():
    g = np.array(["a"] * 30 + ["b"] * 10 + ["c"] * 5)
    assert list(usable_templates(g, np.arange(25), np.arange(25, 45), min_train=20)) == ["a"]
    folds = group_folds(g, 2, seed=0)
    assert sorted(np.concatenate(folds)) == ["a", "b", "c"]
    assert sorted(map(list, folds)) == [["a"], ["b", "c"]]


def test_kernel_ss_agrees_with_the_band_score():
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(80, 6, 10)), axis=1)
    tr, te = np.arange(60), np.arange(60, 80)
    basis = fit_delta_pca(x[tr], 8)
    fit = fit_ar_pooled(x[tr], x[te], 2, ranks=(4,), input_basis=basis)
    coef = fit.coef_at_rank(4)
    res, tot = kernel_ss(coef, x, tr, te, [2, 3, 4, 5], 2, basis)
    assert 1 - res / tot == pytest.approx(
        eval_kernel_on_band(coef, x[tr], x[te], [2, 3, 4, 5], 2, basis))
    shrunk, _ = kernel_ss(coef * 0.01, x, tr, te, [2, 3, 4, 5], 2, basis, gain=True)
    same, _ = kernel_ss(coef, x, tr, te, [2, 3, 4, 5], 2, basis, gain=True)
    assert shrunk == pytest.approx(same)


def test_three_way_rows():
    assert three_way("N1", [0.1, 0.2]) == "output dimension"
    assert three_way("N1", [0.8, 1.0]) == "cross-layer path"
    assert three_way("N1", [0.1, 0.9]) == "partial"
    assert three_way("O", [0.95, 0.9]) == "insensitive to feature identity"
    assert three_way("R", [0.88, 0.96]) == "partial"
    assert three_way("P1", []) == "incomplete"


def test_template_rows():
    assert within_template_learned_verdict(0.3, [0.13, 0.12])["verdict"].endswith("partly learned")
    assert within_template_learned_verdict(0.3, [0.13, 0.27])["verdict"].startswith("not shown")
    assert first_order_verdict([1, 1, 2, 1, 3])["verdict"].startswith("first-order")
    assert first_order_verdict([3, 3, 2, 1, 3])["verdict"].startswith("longer")
    m = {"e": {"e": 0.6, "l": -0.1}, "l": {"e": -0.2, "l": 0.5}}
    assert band_template_verdict(m) == "bands differ within templates too"
    m["e"]["l"] = 0.1
    assert band_template_verdict(m) == "partial"
    m["e"]["l"] = 0.25
    assert band_template_verdict(m) == "partly a template effect"


def test_class_rows():
    assert crossclass_verdict({"a": {"a": 0.8, "b": 0.3}, "b": {"a": 0.4, "b": 0.8}})[
        "verdict"] == "withdrawn"
    assert crossclass_verdict({"a": {"a": 0.8, "b": 0.1}, "b": {"a": -0.4, "b": 0.8}})[
        "verdict"] == "class-specific"
    assert class_or_template_verdict(0.5, 0.4, 0.0)["verdict"] == "class-specific"
    assert class_or_template_verdict(0.5, 0.1, 0.0)["verdict"] == "partial"
    assert class_or_template_verdict(0.5, 0.1, 0.06)["verdict"] == "not class-specific"
    assert class_or_template_verdict(0.5, -0.1, -0.4)["verdict"] == "not class-specific"


def test_remaining_rows():
    assert reference_verdict(0.96, 0.964) == "uninformative"
    assert reference_verdict(0.7, 0.964) == "informative"
    assert reach_verdict([0.01, 0.05], [0.02, 0.21]) == "a single latent is load-bearing"
    assert reach_verdict([0.01, 0.05], [0.02, 0.1]) == "the null extends to the latent itself"
    assert state_path_verdict([0.45], [1.2]) == "decay is a property of the fit"
    assert state_path_verdict([0.45, 0.9], [1.2, 4.0]) == "partial"
    assert state_path_verdict([0.9], [4.0]) == "decay needs the data"
    assert refit_lead_verdict([-0.03, -0.031, -0.029])["verdict"] == "transcoder ahead"
    assert refit_lead_verdict([-0.01, 0.01, -0.012])["verdict"] == "not separated over refits"
    assert same_size_verdict(0.835, 0.84).startswith("matched")
    assert same_size_verdict(0.82, 0.84) == "its cross-layer terms add"


# --- figures of the round ---------------------------------------------------------------------

def test_group_ablation_draws_both_scales_and_the_ceiling():
    from layer_dynamics import figures

    rng = np.random.default_rng(0)
    c = pd.DataFrame([{"fit": f, "size": k, "scale": s, "what": a, "value": y, "ci_lo": y - 0.01,
                       "ci_hi": y + 0.03}
                      for f in ("a", "b") for k in (1, 10, 100) for s in ("drop", "own")
                      for a in ("cofiring", "same_number", "isotropic", "shaped",
                                "same_activation")
                      if a != "same_activation" or k < 100          # too much overlap at 100
                      for y in [rng.uniform(0, 0.3)]])
    fig = figures.group_ablation(c, {"a": "A", "b": "B"}, {"a": 0.3, "b": 0.25})
    assert len(fig.axes) == 4

    def want(fit, scale, arm):
        return c.query("fit == @fit and scale == @scale and what == @arm")["value"]

    for ax, fit, scale in zip(fig.axes, "abab", ("drop", "drop", "own", "own"), strict=True):
        assert np.allclose(ax.lines[0].get_ydata(), want(fit, scale, "cofiring"))
        assert np.allclose(ax.lines[4].get_ydata(), want(fit, scale, "same_activation"))
        assert len(ax.lines[4].get_xdata()) == 2
    levels = [np.unique(ln.get_ydata()) for ln in fig.axes[1].lines[5:]]    # threshold, ceiling
    assert np.allclose(levels, [[0.20], [0.25]])
    assert len(fig.axes[3].lines) == 5                          # neither on the log scale
    figures.plt.close(fig)


def test_output_dimension_figure_marks_untrained_networks_open():
    from layer_dynamics import figures

    cells = {"fit": {"base": 0.83, "tied": 0.828, "ssm": 0.876, "base64": 0.872}}
    points = [{"x": 0.05, "y": 0.046, "sd": 0.003, "trained": True, "label": "t"},
              {"x": 0.13, "y": 0.10, "trained": False, "label": "u"}]
    fig = figures.output_dimension(cells, points)
    left, right = fig.axes
    assert {round(float(ln.get_ydata()[0]), 3) for ln in left.lines} == {0.83, 0.828, 0.876, 0.872}
    assert [c.lines[0].get_markerfacecolor() for c in right.containers] == ["C2", "white"]
    figures.plt.close(fig)


def test_kept_iterate_spots_a_diverged_fit():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parents[1] / "scripts" / "v11_confound_summary.py"
    spec = importlib.util.spec_from_file_location("v11_confound_summary", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    falling = {"train_loss": {"ssm_r32": [9.0, 5.0, 4.0, 3.0]}}
    diverged = {"train_loss": {"ssm_r32": [9.0, 5.0, 4.0, 7.0, float("nan"), float("inf")]}}
    assert mod.kept_iterate(falling) == 3
    assert mod.kept_iterate(diverged) == 2


def test_unseen_template_verdict_needs_both_dictionaries():
    above, across, below = ({"ci_lo": a, "ci_hi": b}
                            for a, b in ((.01, .09), (-.01, .07), (-.09, -.01)))
    assert unseen_template_verdict({"a": above, "b": above}) == "probe result stands"
    assert unseen_template_verdict({"a": across, "b": above}).startswith("scoped")
    assert unseen_template_verdict({"a": below, "b": above}) == "withdrawn"
