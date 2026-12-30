"""Tests for the sixth round of v1.1 checks (AA1–AA6): alignment, refits, shares, verdict rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from layer_dynamics.diagnostics import v11_alignment as a

PAIRS = np.array([(s, t) for t in range(1, 16) for s in range(t)])
S, T = PAIRS.T


def test_align_moves_codes_to_the_write_they_can_see():
    t = pd.DataFrame({"source": [0, 0, 1, 2], "target": [1, 2, 2, 3], "share": [9.0, 9, 5, 7]})
    got = a.align(t)
    assert got["source"].tolist() == [0, 1] and got["target"].tolist() == [2, 3]
    assert got["share"].tolist() == [5, 7]
    assert t["source"].tolist() == [0, 0, 1, 2]                       # the input is left alone


def test_against_distance_has_the_right_sign():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal(16)
    effect = -0.3 * (T - S) + rows[S]
    good = a.against_distance(effect + 0.01 * rng.standard_normal(len(S)), effect, S, T, n_boot=400)
    assert good["score"] > 0.99 > good["distance"] and a.side(good) == "ahead"
    same = a.against_distance(S - T, effect, S, T, n_boot=400)
    assert same["difference"] == pytest.approx(0) and a.side(same) == "level"
    noise = a.against_distance(rng.standard_normal(len(S)), (S - T).astype(float), S, T, n_boot=400)
    assert noise["distance"] == pytest.approx(1) and a.side(noise) == "behind"


def test_reproducibility_sees_through_shared_margins():
    rng = np.random.default_rng(1)
    margins = -0.3 * (T - S) + rng.standard_normal(16)[S]
    own = rng.standard_normal(len(S))
    noisy = [margins + rng.standard_normal(len(S)) * 0.3 for _ in range(3)]
    fixed = [margins + own + rng.standard_normal(len(S)) * 0.1 for _ in range(3)]
    n, f = a.reproducibility(noisy, S, T), a.reproducibility(fixed, S, T)
    assert n["raw"] > 0.8 and abs(n["adjusted"]) < 0.3
    assert f["adjusted"] > 0.9 and len(f["adjusted_pairs"]) == 3


def test_recovered_share():
    rng = np.random.default_rng(2)
    one = rng.uniform(1, 2, 200)
    c = np.arange(200) // 4
    got = a.recovered_share(one, one - 0.06, one - 0.1, c, n_boot=500)
    assert got["value"] == pytest.approx(0.6) and got["ci_lo"] == pytest.approx(0.6)
    lead = 0.1 + 0.05 * rng.standard_normal(200)
    got = a.recovered_share(one, one - 0.06, one - lead, c, n_boot=500)
    assert got["ci_lo"] < 0.6 < got["ci_hi"]


def test_layer_lead_counts_layers_alike():
    n = 120
    tot = np.repeat([[1.0, 1.0, 1.0, 97.0]], n, 0)
    behind = 0.5 * tot
    ahead = behind - np.array([0.0, 0.0, 0.0, 9.7])                   # only the heavy layer leads
    got = a.layer_lead(ahead, behind, tot, np.arange(n), n_boot=300)
    assert got["pooled"] == pytest.approx(0.097) and got["mean"] == pytest.approx(0.025)
    assert got["positive"] == 0.25 and got["of_pooled"] == pytest.approx([0, 0, 0, 1])
    assert got["weight"] == pytest.approx([0.01, 0.01, 0.01, 0.97])


def test_verdict_rows():
    up, no, down = ({"ci_lo": x, "ci_hi": y} for x, y in ((0.1, 0.2), (-0.1, 0.2), (-0.2, -0.1)))
    assert a.distance_verdict({"a": up, "b": up}) == "more than distance"
    assert a.distance_verdict({"a": up, "b": down}) == "depends on the network"
    assert a.distance_verdict({"a": no, "b": down}) == "no more than distance"
    assert a.beyond_verdict({"a": 0.4, "b": 0.5}) == "finds the routes"
    assert a.beyond_verdict({"a": -0.3, "b": 0.2}) == "nothing beyond distance"
    assert a.beyond_verdict({"a": 0.1, "b": 0.3}) == "partial"
    assert a.reproducible_verdict({"a": 0.6, "b": 0.9}) == "pinned down"
    assert a.reproducible_verdict({"a": 0.1, "b": 0.3}) == "not pinned down"
    assert a.reproducible_verdict({"a": 0.1, "b": 0.9}) == "partial"
    assert a.every_verdict([up, up], "y", "n") == "y" and a.every_verdict([up, no], "y", "n") == "n"
    assert a.order_verdict({"a": (1.3, 1.0), "b": (0.6, 0.7)}) == "the model"
    assert a.order_verdict({"a": (1.3, 1.0), "b": (0.6, 1.5)}) == "the order of the dictionaries"
    assert a.order_verdict({"a": (0.5, 0.7), "b": (0.6, 0.6)}) == "neither"
    assert a.enriched_verdict({"a": 0.5, "b": 0.2}) == "the same information"
    assert a.enriched_verdict({"a": 0.8, "b": 1.2}) == "other information"
    assert a.enriched_verdict({"a": 0.4, "b": 0.9}) == "partial"
    good, few = up | {"positive": 0.8}, up | {"positive": 0.5}
    assert a.layers_verdict([good, good]) == "throughout the stack"
    assert a.layers_verdict([good, few]) == "partial"
    assert a.layers_verdict([good, no | {"positive": 1.0}]) == "carried by high-variance layers"
