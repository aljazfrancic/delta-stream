"""Tests for the check after the thirteenth review (FF1): group ablations over distinct prompts,
what a template gives, and a weight for the token positions other than the last."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from layer_dynamics.diagnostics import v11_prompts as pr
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci


def script(name: str):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_distinct_prompts_count_once():
    ids, a, b = pr.distinct_prompts(np.array([7, 3, 7, 5]), np.array([1.0, 2.0, 3.0, 4.0]),
                                    np.array([0.0, 1.0, 0.0, 0.0]))
    assert ids.tolist() == [3, 5, 7]
    assert a.tolist() == [2.0, 4.0, 2.0] and b.tolist() == [1.0, 0.0, 0.0]


def test_over_prompts_needs_both_resamplings():
    rng = np.random.default_rng(0)
    answers = np.repeat(np.arange(40), 5)
    x = 0.1 + 0.02 * rng.standard_normal(200)
    even = pr.over_prompts(x, answers, np.tile(np.arange(20), 10))
    assert even["side"] == "above" and even["value"] == pytest.approx(x.mean())
    a = cluster_ratio_ci(x, np.ones(200), answers.astype(str))
    assert (even["ci_lo"], even["ci_hi"]) == (a["ci_lo"], a["ci_hi"])
    assert pr.over_prompts(-x, answers, answers)["side"] == "below"
    # the whole effect sits in one of four templates: answers cannot see it, templates do
    template = np.tile([0, 1, 2, 3], 50)
    lop = pr.over_prompts(np.where(template == 0, 0.4, -0.02), answers, template)
    assert lop["ci_lo"] > 0 > lop["template_lo"] and lop["side"] == "open"


def test_repeating_prompts_does_not_narrow_an_interval():
    """What went wrong: the same prompts under another candidate are no new evidence."""
    rng = np.random.default_rng(1)
    prompt, x = np.arange(60), rng.standard_normal(60)
    many = np.tile(prompt, 8)
    ids, got = pr.distinct_prompts(many, np.tile(x, 8))
    once, again = (pr.over_prompts(v, i, i) for v, i in ((x, prompt), (got, ids)))
    for k in ("value", "ci_lo", "ci_hi", "template_lo", "template_hi"):
        assert once[k] == pytest.approx(again[k])


def test_first_size():
    assert pr.first_size([1, 10, 100], [0.1, 0.2, 0.3]) == 10
    assert pr.first_size([1, 10], [0.1, 0.19]) is None


def test_rank_in_template():
    train_t = ["a"] * 5 + ["b"] * 2
    train_y = ["x", "x", "y", "w", "w", "z", "x"]
    got = pr.rank_in_template(train_t, train_y, ["a", "a", "a", "a", "b", "c"],
                              ["w", "x", "y", "z", "z", "x"])
    assert got.tolist() == [1, 2, 3, np.inf, 2, np.inf]        # ties in alphabetical order


def test_weight_elsewhere():
    size = np.array([1.0, 2.0, 4.0])
    assert pr.weight_elsewhere(0.5 * size, size, 0.01 * 30 * size, 30 * size) == pytest.approx(0.02)


def test_equal_length_row():
    up, zero = {"side": "above"}, {"side": "open"}
    assert pr.equal_length_drop_verdict(up, up) == "more at equal length"
    assert pr.equal_length_drop_verdict(up, zero) == "not separated at equal length"


def test_other_answers_leave_out_the_own_class_and_the_own_answer():
    logp = torch.log_softmax(torch.arange(12.0).reshape(2, 6), -1)
    gold = {"a": {0, 1}, "b": {2, 3}, "c": {3, 4}}
    got = script("v11_group_prompts").other_answers(logp, ["a", "b"], [3, 0], gold)
    assert got[0] == pytest.approx(float(logp[0, [2, 4]].mean()))
    assert got[1] == pytest.approx(float(logp[1, [1, 3, 4]].mean()))


def test_groups_summary():
    """Differences, first size and specificity from a table with one row per prompt."""
    rng = np.random.default_rng(0)
    n, vectors = 90, ("cofiring", "mass", "isotropic", "mass_shortened", "cofiring_lengthened",
                      "mass_equal_per_layer", "isotropic_of_mass_length")
    who = pd.DataFrame({"object": np.arange(n) % 30, "relation_template": np.arange(n) % 18})
    p = {"prompt": np.arange(n), "times": np.ones(n, int), "clean": np.full(n, 0.3)}
    for a, level in (("cofiring", (0.05, 0.25)), ("random", (0.0, 0.02)), ("shaped", (0.1, 0.1)),
                     ("isotropic", (0.1, 0.2))):
        p |= {f"{a}_{k}": y + 0.01 * rng.standard_normal(n) for k, y in zip((10, 100), level,
                                                                          strict=True)}
    for a in vectors:
        p |= {f"{a}_drop": np.full(n, 0.2 if a.startswith("mass") else 0.1),
              f"{a}_own": np.full(n, 3.0 if a.startswith("mass") else 1.0),
              f"{a}_other": np.full(n, 0.5), f"{a}_length": np.full(n, 2.0)}
    p["cofiring_own"][:10] = 3.5                                     # the first candidate's prompts
    meta = {"sizes": [10, 100], "size": 100, "largest_difference": {},
            "candidates": [{"feature": 7, "prompts": [*range(10)]},
                           {"feature": 8, "prompts": [*range(5, 15)]}]}
    got = script("v11_prompt_summary").groups(pd.DataFrame(p), meta, who)
    assert got["first_size"] == 100
    assert got["isotropic_over_cofiring"] == pytest.approx(0.8, abs=0.02)
    iso = got["cofiring_minus"]["isotropic"]
    assert (iso[10]["side"], iso[100]["side"]) == ("below", "above")
    assert got["same_activation_minus_cofiring"]["shortened"]["drop"]["value"] == pytest.approx(0.1)
    assert got["same_activation_minus_cofiring"]["as drawn"]["specificity"]["value"] == (
        pytest.approx(2.0 - 2.5 * 10 / 90))
    assert {k: c["cofiring"] for k, c in got["specificity_by_candidate"].items()} == {
        "7": 3.0, "8": 1.75}
    assert got["share_of_difference_left"]["shortened"] == pytest.approx(1.0)


def test_overlap():
    who = pd.DataFrame({"object": list("aabbc"), "relation_template": list("xxxyy")})
    got = script("v11_prompt_summary").overlap([[0, 1, 2], [1, 2, 4]], who)
    assert got["shared"] == [[3, 2], [2, 3]] and got["distinct"] == 4 and got["rows"] == 6
    assert got["answers"][0] == 3 and got["templates"][0] == 2
