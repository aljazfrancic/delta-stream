"""Tests for the check after the fourteenth review (GG1): group ablations over a grid of sizes and
on two scales."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from layer_dynamics.causal import random_group_mask
from layer_dynamics.diagnostics import v11_groups as gr
from layer_dynamics.diagnostics.v11_prompts import over_prompts


def script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_share_held():
    u = torch.tensor([[[4.0, 0.0], [3.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]])
    assert gr.share_held(u, 1).tolist() == [0.5, 0.25]
    assert gr.share_held(u, 2).tolist() == [0.875, 0.5]
    assert gr.share_held(u, 99).tolist() == [1.0, 1.0]


def test_share_of_strongest():
    u = torch.tensor([[[4.0, 0.0], [3.0, 1.0]]])
    assert gr.share_of_strongest(u, 2, torch.tensor([[True, False, False, True]])) == [0.5]
    # a draw of the same activation takes more of the strongest features the more these hold
    v = torch.rand(40, 3, 50, generator=torch.Generator().manual_seed(0)) ** 4
    got = [gr.share_of_strongest(v, k, random_group_mask(v, k, seed=1, match="mass")).mean()
           for k in (5, 20, 60)]
    assert got == sorted(got) and got[0] < gr.MAX_OVERLAP < got[-1]


def test_compare_gives_difference_and_ratio():
    rng = np.random.default_rng(0)
    group = 0.3 + 0.02 * rng.standard_normal(200)
    c = gr.compare(group, 0.8 * group, np.arange(200) % 40, np.arange(200) % 20)
    assert c["side"] == "above" and c["value"] == pytest.approx(0.2 * group.mean())
    assert c["ratio"] == pytest.approx(0.8) and c["ratio_lo"] == pytest.approx(0.8)
    alone = over_prompts(0.2 * group, np.arange(200) % 40, np.arange(200) % 20)
    assert c["ci_lo"] == pytest.approx(alone["ci_lo"])


def test_a_ceiling_pushes_the_ratio_of_drops_to_one():
    """Why two scales: a control that costs half the nats loses nearly the whole probability."""
    clean = np.full(50, 0.3)
    drop = {n: clean * (1 - np.exp(-x)) for n, x in (("group", 6.0), ("control", 3.0))}
    who = np.arange(50) % 10
    assert gr.compare(drop["group"], drop["control"], who, who)["ratio"] > 0.95
    assert gr.compare(np.full(50, 6.0), np.full(50, 3.0), who, who)["ratio"] == 0.5


def test_passes_from():
    assert gr.passes_from({1: 0.1, 10: 0.21, 30: 0.25}) == 10
    assert gr.passes_from({1: 0.1, 10: 0.21, 30: 0.19, 100: 0.3}) == 100       # not from 10 on
    assert gr.passes_from({1: 0.1, 10: 0.19}) is None


def test_rows():
    assert gr.groups_verdict({"a": 10, "b": 300}) == "large enough groups pass"
    assert gr.groups_verdict({"a": 10, "b": None}) == "not in every fit"
    assert gr.direction_verdict({"a 1": 0.2, "b 1": 0.3}) == "passes as well"
    assert gr.direction_verdict({"a 1": 0.16, "b 1": 0.3}) == "comes close or passes"
    assert gr.direction_verdict({"a 1": 0.14, "b 1": 0.3}) == "falls short in some cells"
    assert gr.everywhere({"a": "above", "b": "above"})["row"] == "holds everywhere"
    got = gr.everywhere({"a": "above", "b": "open", "c": "below"})
    assert (got["row"], got["not_above"], got["below"]) == ("depends", ["b", "c"], ["c"])


def test_summary_reads_every_cell():
    """Two fits, two sizes: the rows look at passing sizes, and at sizes where a draw is allowed."""
    rng, n = np.random.default_rng(0), 60
    who = pd.DataFrame({"object": np.arange(n) % 20, "relation_template": np.arange(n) % 12})
    s = script("v11_group_summary")

    def fit(iso_at_100: float) -> pd.DataFrame:
        p = {"prompt": np.arange(n), "clean": np.full(n, 0.3)}
        for k, group in ((10, 0.05), (100, 0.25)):
            levels = {"cofiring": group, "same_number": 0.01, "shaped": 0.01,
                      "isotropic": iso_at_100 if k == 100 else 0.10,
                      "same_activation": 0.20, "same_activation_shortened": 0.15,
                      "cofiring_lengthened": 0.10}
            for a, x in levels.items():
                p |= {f"{a}_{k}_drop": x + 0.001 * rng.standard_normal(n),
                      f"{a}_{k}_own": 10 * x + 0.01 * rng.standard_normal(n),
                      f"{a}_{k}_other": np.zeros(n)}
        return pd.DataFrame(p)

    meta = {"sizes": [10, 100], "same_activation_allowed": {"10": True, "100": False}}
    c = pd.DataFrame(s.cells("x", fit(0.17), meta, who) + s.cells("y", fit(0.27), meta, who))
    got = s.rows(c)
    assert got["a"]["passes_from"] == {"x": 100, "y": 100}
    assert got["b"]["row"] == "comes close or passes" and got["b"]["below_threshold"] == ["x 100"]
    assert got["c"]["cofiring - isotropic, own"]["below"] == ["y 100"]
    assert got["c"]["cofiring - same_number, drop"] == {
        "row": "holds everywhere", "cells": 2, "not_above": [], "below": []}
    same = got["c"]["same_activation_lengthened - cofiring, drop"]
    assert same["row"] == "holds everywhere" and same["cells"] == 2               # size 10 only
    one = c[(c["fit"] == "x") & (c["size"] == 100) & (c["scale"] == "drop")]
    assert set(one["what"]) == {"cofiring", "same_number", "isotropic", "shaped",
                                "cofiring - same_number", "cofiring - isotropic",
                                "cofiring - shaped"}


def test_grid_controls():
    """Every random arm at one size: names, and lengths where they are made equal."""
    from layer_dynamics.causal import group_delta_contribution, removed_length
    from layer_dynamics.ssm import LowRankSSM, SSMDims

    torch.manual_seed(0)
    ssm = LowRankSSM(SSMDims(n_layers=3, d_model=8, d_input=12, d_state=2, rank=2))
    u = torch.rand(5, 3, 12)
    top = group_delta_contribution(ssm, u, 4)
    controls = script("v11_group_grid").controls
    got = dict(controls(ssm, u, top, 4, 0, True))
    assert list(got) == ["same_number", "isotropic", "shaped", "same_activation",
                         "same_activation_shortened", "cofiring_lengthened"]
    assert [n for n, _ in controls(ssm, u, top, 4, 0, False)] == list(got)[:3]
    have = {n: removed_length(e) for n, e in got.items()}
    for n in ("isotropic", "shaped", "same_activation_shortened"):
        assert torch.allclose(have[n], removed_length(top), rtol=1e-4)
    assert torch.allclose(have["cofiring_lengthened"], have["same_activation"], rtol=1e-4)
