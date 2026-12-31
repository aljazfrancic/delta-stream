"""Tests for the checks after the twelfth review (EE1, EE2): removed vectors at equal length, leads
of one predictor over another, and the state's probe beside other arms."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import stats

from layer_dynamics.causal import removed_length, with_length_of
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.v11_alignment import against
from layer_dynamics.ssm import LowRankSSM, SSMDims


def script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_with_length_of():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 4, 6, generator=g), 3 * torch.randn(5, 4, 6, generator=g)
    a[2] = 0                                                   # nothing removed: stays nothing
    a[3, 1] = 0
    whole, layered = with_length_of(a, b), with_length_of(a, b, per_layer=True)
    live = torch.tensor([0, 1, 3, 4])
    torch.testing.assert_close(removed_length(whole)[live], removed_length(b)[live])
    factor = whole[0] / a[0]                                   # one factor per example
    torch.testing.assert_close(factor, factor[0, 0].expand_as(factor))
    torch.testing.assert_close(layered[0].norm(dim=-1), b[0].norm(dim=-1))
    torch.testing.assert_close(torch.cosine_similarity(layered[0], a[0], dim=-1), torch.ones(4))
    assert not whole[2].any() and not layered[2].any() and not layered[3, 1].any()


def test_removed_vectors_have_the_lengths_they_should():
    g = torch.Generator().manual_seed(1)
    u = torch.randn(6, 3, 12, generator=g) * (torch.rand(6, 3, 12, generator=g) < 0.7)
    model = LowRankSSM(SSMDims(n_layers=3, d_model=5, d_input=12, d_state=2, rank=2))
    x = script("v11_equal_length").removed_vectors(model, u, 4, seed=3)
    n = {k: removed_length(d) for k, d in x.items()}
    for k in ("isotropic", "mass_shortened", "mass_equal_per_layer"):
        torch.testing.assert_close(n[k], n["cofiring"])
    for k in ("cofiring_lengthened", "isotropic_of_mass_length"):
        torch.testing.assert_close(n[k], n["mass"])


def test_lead_is_the_bootstrap_with_a_jackknife_beside_it():
    rng = np.random.default_rng(0)
    t = np.repeat(np.arange(1, 13), np.arange(1, 13))
    y = rng.standard_normal(len(t))
    good, bad = y + 0.3 * rng.standard_normal(len(t)), rng.standard_normal(len(t))
    got = v.lead(good, bad, y, t)
    assert {k: got[k] for k in ("difference", "ci_lo", "ci_hi")} == {
        k: x for k, x in against(good, bad, y, t).items() if k in ("difference", "ci_lo", "ci_hi")}
    assert got["difference"] == pytest.approx(
        stats.spearmanr(good, y)[0] - stats.spearmanr(bad, y)[0])
    assert got["side"] == got["side_jackknife"] == "ahead"
    assert got["jackknife"][0] < got["difference"] < got["jackknife"][1]


def test_equal_length_summary():
    def after(mass_own):
        x = {n: {"drop": 0.1, "own": 1.0, "other": 0.5, "length": 1.0}
             for n in ("cofiring", "isotropic", "cofiring_lengthened", "mass_equal_per_layer",
                       "isotropic_of_mass_length")}
        return x | {"mass": {"drop": 0.3, "own": mass_own, "other": 0.0, "length": 1.2},
                    "mass_shortened": {"drop": 0.2, "own": mass_own, "other": 0.0, "length": 1.0}}

    got = script("v11_length_summary").equal_length(
        {"largest_difference": 0.0, "candidates": [{"after": after(o)} for o in (2.0, 2.2, 2.4)]})
    assert got["share_of_difference_left"]["shortened"] == pytest.approx(0.5)
    assert got["difference"]["specificity"]["shortened"]["mean"] == pytest.approx(1.7)
    assert got["difference"]["drop"]["as drawn"]["positive"] == 3


def test_readouts_summary(tmp_path, monkeypatch):
    """R² and accuracies read off the kept outcomes of single prompts."""
    rng = np.random.default_rng(0)
    mod, n, layers = script("v11_length_summary"), 40, 3
    (tmp_path / "runs/x/tables").mkdir(parents=True)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    tot = rng.random(n) + 0.5
    arms = {"state_causal": 0.8, "prefix_pca_causal": 0.5, "feed_prev_causal": 0.5}
    kept = {f"{q}_{a}": (rng.random((n, layers)) < p).astype(float)
            for q in ("top1", "top5", "relation") for a, p in arms.items()}
    kept |= {f"confidence_res_{a}": np.outer(tot, np.ones(layers)) * p for a, p in arms.items()}
    np.savez(tmp_path / "runs/x/tables/readouts.npz", confidence_tot=tot, layers=np.arange(layers),
             answers=np.repeat(np.arange(10), 4).astype(str), **kept)
    (tmp_path / "runs/x/tables/readouts.json").write_text(json.dumps({"n_test": n}))
    got = mod.readouts("x")
    c = got["state - prefix_pca_causal"]
    assert c["confidence"]["value"] == pytest.approx(-0.3)     # R² of 0.2 against 0.5
    assert c["confidence"]["ci_hi"] < 0
    assert c["top1"]["value"] == pytest.approx(
        kept["top1_state_causal"].mean() - kept["top1_prefix_pca_causal"].mean())
    assert got["n_test"] == n


def test_rows():
    up, zero = {"ci_lo": 0.1, "ci_hi": 0.2}, {"ci_lo": -0.1, "ci_hi": 0.2}
    down = {"ci_lo": -0.2, "ci_hi": -0.1}
    assert v.equal_length_verdict(up) == "more specific at equal length"
    assert v.equal_length_verdict(zero) == "not separated at equal length"
    assert v.equal_length_verdict(down) == "less specific at equal length"
    assert v.first_ranks_verdict({"a": up, "b": up}) == "holds among the first five"
    assert v.first_ranks_verdict({"a": up, "b": zero}) == "first rank only"
    assert v.readout_verdict({"a": down, "b": down}) == "reads it worse"
    assert v.readout_verdict({"a": down, "b": zero}) == "not separated"
