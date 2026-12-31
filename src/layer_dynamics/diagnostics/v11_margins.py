"""Agreement of two maps over pairs of layers: intervals that know about the margins, and the
statistics added after the ninth review (``runs/v11-margins-checks/memo.md``).

Two maps are compared after effects of source, target and distance have been taken out of both.
Those effects are estimated from the same pairs. On a network of 12 layers they are about 29
numbers from 55 pairs, and an interval that treats them as known is far too narrow. This module
has three ways of making the interval, a test of all of them on synthetic maps whose agreement is
known, and the rule that picks one by that test. The functions are pure: the scripts and the
tests both call them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.diagnostics.v11_alignment import _by_cluster, _draws
from layer_dynamics.diagnostics.v11_reference import beyond_margins, normal_scores

CI = (2.5, 97.5)
METHODS = ("fixed", "refit", "jackknife")


# --- the statistic ---------------------------------------------------------------------------
def beyond_distance(x: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Normal scores of a map minus their mean at each distance. What a layer weighs over all its
    pairs is still in it, in contrast to :func:`v11_reference.beyond_margins`."""
    y = normal_scores(x)
    lag = np.unique(target - source, return_inverse=True)[1]
    return y - (np.bincount(lag, y) / np.bincount(lag))[lag]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / d) if d > 1e-9 else np.nan


def agreement(x, y, source, target, out: Callable = beyond_margins) -> float:
    """Correlation of what two maps hold once ``out`` has taken its effects out of each."""
    return _corr(out(x, source, target), out(y, source, target))


# --- three intervals, target layers as the units ------------------------------------------------
def _resampled(target: np.ndarray, n_boot: int, seed: int):
    layers, rng = np.unique(target), np.random.default_rng(seed)
    rows = {t: np.flatnonzero(target == t) for t in layers}
    for _ in range(n_boot):
        yield np.concatenate([rows[t] for t in rng.choice(layers, len(layers))])


def fixed_interval(x, y, source, target, out: Callable = beyond_margins, *, n_boot: int = 1000,
                   seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap of the residuals. The effects are taken out once and never again:
    what the paper gave before the ninth review."""
    a, b = out(x, source, target), out(y, source, target)
    lo, hi = np.nanpercentile([_corr(a[i], b[i]) for i in _resampled(target, n_boot, seed)], CI)
    return float(lo), float(hi)


def refit_interval(x, y, source, target, out: Callable = beyond_margins, *, n_boot: int = 1000,
                   seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap that takes the effects out again in every resample. A target layer
    drawn twice brings no new pairs, so a resample has about a third fewer pairs to estimate the
    source and distance effects from than the map has."""
    got = [agreement(x[i], y[i], source[i], target[i], out)
           for i in _resampled(target, n_boot, seed)]
    lo, hi = np.nanpercentile(got, CI)
    return float(lo), float(hi)


def jackknife(stat: Callable[[np.ndarray], float], units: np.ndarray, *other: np.ndarray,
              bounded: bool = False) -> dict:
    """``stat`` of a mask over the rows, with a leave-one-unit-out interval (t quantile).

    Every unit is left out once and everything is estimated again from the rest. ``other``: more
    labels in which a unit can appear; it is then left out wherever it does (a layer both as
    source and as target). ``bounded``: for a correlation, computed on Fisher's scale, so that
    the interval stays inside (−1, 1).
    """
    labels = (units, *other)
    names = np.unique(np.concatenate(labels))
    n = len(names)
    f = (lambda r: np.arctanh(np.clip(r, -0.999999, 0.999999))) if bounded else np.asarray
    value = stat(np.ones(len(units), bool))
    left = f(np.array([stat(np.all([v != u for v in labels], axis=0)) for u in names]))
    half = stats.t.ppf(0.975, n - 1) * np.sqrt((n - 1) / n * ((left - left.mean()) ** 2).sum())
    ends = np.array([f(value) - half, f(value) + half])
    lo, hi = np.tanh(ends) if bounded else ends
    return {"value": float(value), "ci_lo": float(lo), "ci_hi": float(hi), "n_units": n}


def jackknife_interval(x, y, source, target, out: Callable = beyond_margins
                       ) -> tuple[float, float]:
    """Leave out one target layer at a time and take the effects out again of what remains."""
    got = jackknife(lambda k: agreement(x[k], y[k], source[k], target[k], out), target,
                    bounded=True)
    return got["ci_lo"], got["ci_hi"]


INTERVALS = {"fixed": fixed_interval, "refit": refit_interval, "jackknife": jackknife_interval}


def interval(x, y, source, target, *, method: str, out: Callable = beyond_margins) -> dict:
    """Agreement of two maps with the interval of ``method``."""
    x, y, source, target = (np.asarray(v) for v in (x, y, source, target))
    lo, hi = INTERVALS[method](x, y, source, target, out)
    return {"value": agreement(x, y, source, target, out), "ci_lo": lo, "ci_hi": hi,
            "n_pairs": len(x), "method": method}


# --- which interval holds (BB1) ---------------------------------------------------------------
def synthetic_maps(n_nodes: int, agree: float, uneven: bool, rng: np.random.Generator, *,
                   neighbours: float = 0.0):
    """Two maps over all pairs of ``n_nodes`` layers with one set of margins and a known agreement
    beyond them.

    Source and target effects (sd 1) and a slope of −0.3 per layer of distance are common to both.
    What is left of a pair has correlation ``agree`` between the maps, and sd 0.2 in the first
    (about 1% of the variance, as in the measured effects) and 0.4 in the second. ``uneven``: its
    size differs between target layers, by a log-normal factor of sd 0.5. ``neighbours``: what is
    left of two pairs with one source and neighbouring targets has this correlation, in each map.
    """
    s, t = np.array([(s, t) for t in range(1, n_nodes) for s in range(t)]).T
    margins = rng.standard_normal(n_nodes)[s] + rng.standard_normal(n_nodes)[t] - 0.3 * (t - s)
    size = np.exp(0.5 * rng.standard_normal(n_nodes) * uneven)[t]
    rest = rng.standard_normal((2, len(s)))
    if neighbours:
        at = np.zeros((n_nodes, n_nodes), int)
        at[s, t] = np.arange(len(s))
        for j in range(n_nodes):
            for k in range(j + 2, n_nodes):
                rest[:, at[j, k]] = (neighbours * rest[:, at[j, k - 1]]
                                     + np.sqrt(1 - neighbours ** 2) * rest[:, at[j, k]])
    a, b = rest
    b = agree * a + np.sqrt(1 - agree ** 2) * b
    return margins + 0.2 * size * a, margins + 0.4 * size * b, s, t


def coverage(n_nodes: int, agree: float, uneven: bool, seed: int, *, n_boot: int = 300
             ) -> list[dict]:
    """One pair of synthetic maps: does each interval hold the agreement that was put in?"""
    x, y, s, t = synthetic_maps(n_nodes, agree, uneven, np.random.default_rng(
        [n_nodes, int(100 * agree), int(uneven), seed]))
    rows = []
    for m in METHODS:
        lo, hi = INTERVALS[m](x, y, s, t, **({} if m == "jackknife" else {"n_boot": n_boot}))
        rows.append({"n_nodes": n_nodes, "agreement": agree, "uneven": uneven, "seed": seed,
                     "method": m, "value": agreement(x, y, s, t), "ci_lo": lo, "ci_hi": hi,
                     "holds": lo <= agree <= hi, "width": hi - lo, "above_0": lo > 0})
    return rows


def choose_interval(cells: pd.DataFrame, *, floor: float = 0.92) -> str:
    """BB1. ``cells``: per method and synthetic cell, ``holds`` (coverage) and ``width`` (mean).
    The narrowest method that reaches ``floor`` in every cell; if none does, the one whose worst
    cell is best."""
    t = cells.groupby("method").agg(worst=("holds", "min"), width=("width", "mean"))
    good = t[t["worst"] >= floor]
    return str(good["width"].idxmin() if len(good) else t["worst"].idxmax())


# --- the nearest pairs (BB2) --------------------------------------------------------------------
def nearest_verdict(sides: dict[str, tuple[str, str]]) -> str:
    """``sides[score, network]``: where the score lies against distance without and with the
    pairs of neighbouring blocks."""
    return "same reading" if all(a == b for a, b in sides.values()) else "the reading changes"


# --- ratios of two leads ------------------------------------------------------------------------
def lead_ratio(behind, ahead, behind_ref, ahead_ref, clusters, *, n_boot: int = 10_000,
               seed: int = 0) -> dict:
    """``(behind − ahead) / (behind_ref − ahead_ref)`` from per-example residual sums on one test
    split, clusters resampled: how much of one lead another one is."""
    inv, w = _draws(clusters, n_boot, seed)
    s = _by_cluster(np.stack([np.asarray(behind, float) - ahead,
                              np.asarray(behind_ref, float) - ahead_ref], 1), inv)
    b, t = w @ s, s.sum(0)
    lo, hi = np.percentile(b[:, 0] / b[:, 1], CI)
    return {"value": float(t[0] / t[1]), "ci_lo": float(lo), "ci_hi": float(hi),
            "n_clusters": len(s)}
