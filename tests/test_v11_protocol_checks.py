"""Tests for the second round of v1.1 checks (E–I): verdict rows, alignment, counts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from layer_dynamics.diagnostics.kernel_transfer import procrustes
from layer_dynamics.diagnostics.v11_checks import (
    band_gain_verdict,
    clt_axis_verdicts,
    coverage_verdict,
    depth_growth_verdict,
    fitted_gain_verdict,
    fitted_margin_verdict,
    group_control_verdict,
    seed_control_verdict,
    solver_budget_verdict,
    untrained_share_verdict,
    welch_interval,
)

_SPEC = importlib.util.spec_from_file_location(
    "v11_alive_params", Path(__file__).parents[1] / "scripts" / "v11_alive_params.py")
alive_params = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(alive_params)


def _cell(lo, hi, certified=True):
    return {"ci": {"ci_lo": lo, "ci_hi": hi}, "certified": certified}


def test_solver_budget_rows():
    up, down, cross = _cell(0.01, 0.02), _cell(-0.02, -0.01), _cell(-0.01, 0.01)
    assert solver_budget_verdict({"a": up, "b": up}) == "robust to the step budget"
    assert solver_budget_verdict({"a": down, "b": down}) == "reversed when solved"
    assert solver_budget_verdict({"a": up, "b": cross}) == "depends on the step budget"
    assert solver_budget_verdict({"a": up, "b": down}) == "depends on the step budget"
    assert solver_budget_verdict({"a": up, "b": _cell(1, 2, False)}).startswith("undetermined")
    assert solver_budget_verdict({}).startswith("undetermined")


def test_seed_and_band_rows():
    assert seed_control_verdict(-0.2, 0.05) == "check D is uninformative"
    assert seed_control_verdict(0.6, 0.9) == "check D is informative"
    assert seed_control_verdict(0.6, 0.0) == "partial"
    assert band_gain_verdict([0.0, 0.1, -0.1]) == "not a matter of scale"
    assert band_gain_verdict([0.5, 0.9]) == "a matter of scale"
    assert band_gain_verdict([0.0, 0.3]) == "partly scale"


def test_group_rows():
    ks = [10, 30, 100, 300]
    top = [0.0, 0.05, 0.25, 0.3]
    assert group_control_verdict(ks, top, [0, 0, 0.21, 0.3])["verdict"] == "magnitude-driven"
    assert group_control_verdict(ks, top, [0, 0, 0.10, 0.3])["verdict"] == "direction matters"
    r = group_control_verdict(ks, top, [0, 0, 0.15, 0.3])
    assert (r["verdict"], r["crossing_k"]) == ("partial", 100)
    low = group_control_verdict(ks, [0, 0, 0.1, 0.1], [0, 0, 0.1, 0.1])
    assert (low["verdict"], low["read_at_k"]) == ("no group effect at threshold", 100)


def test_coverage_rows():
    assert coverage_verdict({"ci_lo": 0.01, "ci_hi": 0.02}).startswith("coverage adds")
    assert coverage_verdict({"ci_lo": -0.01, "ci_hi": 0.02}).startswith("no coverage")
    assert coverage_verdict({"ci_lo": -0.02, "ci_hi": -0.01}).startswith("coverage hurts")


def test_procrustes_recovers_a_rotation():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3, 6)) * np.arange(1, 7)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    shift = rng.normal(size=(1, 3, 6))
    r, resid = procrustes(x, 2.0 * x @ q + shift)
    assert np.allclose(r, q, atol=1e-8)
    assert resid == pytest.approx(0, abs=1e-10)
    assert procrustes(x, rng.normal(size=x.shape))[1] > 0.5


def test_alive_counts_match_the_recorded_formula_and_the_module():
    from layer_dynamics.clt import ResidualWriteCLT
    from layer_dynamics.ssm import LowRankSSM, SSMDims

    slots = [4433] * 24
    assert alive_params.decoder_params(slots, 1024, 32, "per_layer") == 4_215_552
    assert round(alive_params.decoder_params(slots, 1024, 32, "ssm") / 1e6, 2) == 8.36
    assert round(alive_params.decoder_params(slots, 1024, 32, "clt_full") / 1e6, 1) == 52.4
    n, d, m, r = 3, 7, 5, 2
    ssm = LowRankSSM(SSMDims(n, d, m, r, r))
    per_ssm = sum(p.numel() for k, p in ssm.named_parameters() if k != "z0")
    assert alive_params.decoder_params([m] * n, d, r, "ssm") == per_ssm
    clt = sum(p.numel() for p in ResidualWriteCLT(n, d, m, r).parameters())
    assert alive_params.decoder_params([m] * n, d, r, "clt_full") == clt
    with pytest.raises(ValueError, match="unknown family"):
        alive_params.decoder_params([m], d, r, "x")


def test_pareto_axis_is_rescaled_to_alive_latents():
    from layer_dynamics import figures

    rows = [{"l0": 0.01, "r2": 0.8}, {"l0": 0.02, "r2": 0.9}]
    js = {"ssm": rows, "baseline_A_perlayer_dict": rows,
          "baseline_B_mlsae_implied_delta": {"l0": 0.005, "r2": -0.2}}
    ax = figures.baseline_pareto(js, slots_per_latent=2.0).axes[0]
    ssm = next(ln for ln in ax.lines if ln.get_label() == "SSM (ours)")
    assert np.allclose(ssm.get_xdata(), [0.02, 0.04])
    assert rows[0]["l0"] == 0.01                      # the table itself is untouched


def test_sweep_figure_marks_points_below_its_axis():
    import pandas as pd

    from layer_dynamics import figures

    df = pd.DataFrame([{"lambda_l1": lam, "arm": a, "codes": c, "r2": r2, "l0_of_alive": 0.1 / lam}
                       for lam, r2 in ((1, 0.8), (30, -0.03))
                       for a in ("ssm_r32", "base_r32") for c in ("recorded", "solved")])
    left, right = figures.sweep_pareto({"x": df}, implied_r2=-0.22).axes
    for ax in (left, right):
        shown = [ln for ln in ax.lines if len(ln.get_xdata()) == 2]
        assert len(shown) == 2 and np.allclose(shown[0].get_ydata(), [0.8, -0.03])
        assert sum(t.get_text() == "-0.03" for t in ax.texts) == 2
    assert any("-0.22" in t.get_text() for t in left.texts)


def test_equal_sparsity_gain_is_zero_on_a_shared_curve():
    import pandas as pd

    spec = importlib.util.spec_from_file_location(
        "v11_equal_sparsity", Path(__file__).parent.parent / "scripts" / "v11_equal_sparsity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # both arms on R² = 0.8 + 0.1 log10 L0, the SSM denser at every penalty: a gap at equal
    # penalty and none at equal sparsity
    lam, l0 = np.array([0.3, 1, 3, 10]), np.array([0.08, 0.04, 0.02, 0.01])
    rows = pd.concat([pd.DataFrame({"arm": a, "lambda_l1": lam, "l0_of_alive": k * l0,
                                    "r2": 0.8 + 0.1 * np.log10(k * l0)})
                      for a, k in (("ssm_r32", 1.5), ("base_r32", 1.0))])
    g = mod.gain_at_equal_l0(rows)
    assert abs(g["gap_at_baseline_l0"]) < 1e-12 and max(abs(g["gap_min"]), g["gap_max"]) < 1e-12
    assert np.allclose(g["l0_range"], [0.015, 0.08])


def test_exact_run_lookup_ignores_longer_names(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "make_paper_figures", Path(__file__).parent.parent / "scripts" / "make_paper_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("2026-01-01-x-fit", "2026-01-01-x-fit-solved"):
        (tmp_path / "runs" / name).mkdir(parents=True)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    assert mod.find_run("x-fit").name.endswith("solved")
    assert mod.find_run("x-fit", exact=True).name == "2026-01-01-x-fit"


def test_solver_budget_figure_plots_the_gaps_it_is_given():
    import pandas as pd

    from layer_dynamics import figures

    path = pd.DataFrame([{"arm": a, "codes": c, "steps": s, "r2": 0.8}
                         for a in ("ssm_r32", "base_r32", "base_r64")
                         for c, s in (("recorded", 100), ("path", 0), ("path", 100),
                                      ("solved", 900))])
    gap = {"answer": {"value": 0.03, "ci_lo": 0.02, "ci_hi": 0.05}}
    gaps = {f"{g}/{s}": gap for g in ("rank_matched", "param_matched")
            for s in ("recorded", "0", "100", "solved")}
    top, bottom = figures.solver_budget({"x": (path, gaps)}).axes
    assert [t.get_text() for t in bottom.get_xticklabels()] == ["0", "100", "solved"]
    assert len(top.lines) == 4                        # three arms and the budget marker


def test_fitted_bias_rows():
    up, cross = {"ci_lo": 0.01, "ci_hi": 0.02}, {"ci_lo": -0.01, "ci_hi": 0.01}
    down = {"ci_lo": -0.02, "ci_hi": -0.01}
    assert fitted_margin_verdict({"a": up, "b": up}) == "margin stands"
    assert fitted_margin_verdict({"a": down, "b": cross}) == "no margin"
    assert fitted_margin_verdict({"a": up, "b": cross}) == "dictionary-dependent"
    assert fitted_margin_verdict({"a": up}) == "incomplete"
    assert fitted_gain_verdict({"a": up, "b": up}) == "gain stands, corrected"
    assert fitted_gain_verdict({"a": up, "b": cross}) == "gain falls"
    grow = {6: [0.010, 0.011, 0.012], 12: [0.020, 0.021, 0.022], 24: [0.050, 0.051, 0.052]}
    assert depth_growth_verdict(grow)["verdict"] == "growth stands"
    assert depth_growth_verdict({**grow, 12: [0.005, 0.02, 0.04]})["verdict"] == "growth falls"
    assert depth_growth_verdict({6: grow[6], 24: grow[24]})["verdict"] == "growth falls"
    share = untrained_share_verdict({1.0: 0.04, 3.0: 0.02}, {1.0: 0.02, 3.0: 0.01})
    assert (share["share"], share["verdict"]) == (0.5, "part of the gain is learned")
    assert untrained_share_verdict({1.0: 0.01}, {1.0: 0.009})["verdict"].startswith("not shown")
    clt = clt_axis_verdicts(down, up, down, 0.82, 0.81, 0.005, -0.002)
    assert set(clt.values()) == {"stands"}
    clt = clt_axis_verdicts(up, cross, down, 0.80, 0.81, 0.02, 0.0)
    assert list(clt.values()) == ["reversed", "withdrawn", "withdrawn", "restated"]


def test_welch_interval_matches_scipy():
    from scipy import stats

    a, b = [0.1, 0.2, 0.15], [0.3, 0.5, 0.45]
    ref = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
    got = welch_interval(a, b)
    assert (got["ci_lo"], got["ci_hi"]) == pytest.approx((ref.low, ref.high))
