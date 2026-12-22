"""Tests for the second round of v1.1 checks (E–I): verdict rows, alignment, counts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from layer_dynamics.diagnostics.kernel_transfer import procrustes
from layer_dynamics.diagnostics.v11_checks import (
    band_gain_verdict,
    coverage_verdict,
    group_control_verdict,
    seed_control_verdict,
    solver_budget_verdict,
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
