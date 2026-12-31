"""How much each block writes, as a baseline for maps over pairs of layers, and what a score knows
beyond it (``runs/v11-size-checks/memo.md``, added after the tenth review).

The direct effect of block ``j`` on block ``ℓ`` is what happens to the write of ``ℓ`` when the
write of ``j`` is exchanged between two prompts, in units of the variance of what ``ℓ`` writes. It
is therefore the ratio of two variances, that of the write of ``j`` over that of the write of
``ℓ``, times how strongly block ``ℓ`` responds per unit of variance written. The ratio needs no
model that relates two layers. The functions here compute it, take it out of a map, and split an
effect into size and response. They are pure: the scripts and the tests both call them.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics.v11_alignment import against, side
from layer_dynamics.diagnostics.v11_reference import dummies, normal_scores, take_out

CI = (2.5, 97.5)


# --- the baseline ----------------------------------------------------------------------------
def within_variance(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Variance within groups of ``x [N, L, D]``, summed over ``D``: one number per layer. A group
    of one says nothing about it and drops out."""
    groups = np.asarray(groups).astype(str)
    names, count = np.unique(groups, return_counts=True)
    names = names[count > 1]
    ss = np.zeros(x.shape[1])
    for g in names:
        y = x[groups == g].astype(np.float64)
        ss += ((y - y.mean(0)) ** 2).sum((0, 2))
    return ss / (count[count > 1].sum() - len(names))


def size_ratio(var: np.ndarray, source: np.ndarray, target: np.ndarray,
               exchanged: np.ndarray | None = None) -> np.ndarray:
    """Variance of what the source writes over that of the target's update, for every pair.
    ``exchanged``: the variance per source of what the reference exchanges, if it is not the
    write alone (the whole state)."""
    return (var if exchanged is None else exchanged)[source] / var[target]


def written_by_position(a: list, b: list) -> tuple[np.ndarray, np.ndarray]:
    """Half the squared difference of what every block writes on two batches of prompts, at the
    last position and summed over all others, ``[N, L]`` each. ``a`` and ``b`` hold the states of
    :func:`v11_reference.block_inputs`, ``L + 1`` tensors ``[N, T, D]``. Averaged over exchanged
    prompts these are the variances of what the all-positions exchange replaces."""
    query, others = [], []
    for j in range(len(a) - 1):
        d = ((b[j + 1] - b[j]) - (a[j + 1] - a[j])).double().pow(2).sum(2).cpu().numpy() / 2
        query.append(d[:, -1])
        others.append(d[:, :-1].sum(1))
    return np.stack(query, 1), np.stack(others, 1)


def per_unit(effect: np.ndarray, var: np.ndarray, source: np.ndarray, target: np.ndarray
             ) -> np.ndarray:
    """What is left of an effect once the ratio is divided out: the squared change of the target's
    write per unit of variance written by the source."""
    return effect / size_ratio(var, source, target)


def lead(x, other, effect, target) -> dict:
    """:func:`v11_alignment.against`, one predictor's rank correlation with the effects minus
    another's, with a jackknife interval of the same difference beside the bootstrap."""
    x, other, effect, target = (np.asarray(k) for k in (x, other, effect, target))
    got = against(x, other, effect, target)
    jack = m.jackknife(lambda k: stats.spearmanr(x[k], effect[k])[0]
                       - stats.spearmanr(other[k], effect[k])[0], target)
    return got | {"side": side(got), "jackknife": [jack["ci_lo"], jack["ci_hi"]],
                  "side_jackknife": side(jack)}


# --- the same comparison inside one target layer ---------------------------------------------
def _within(score, effect, target, least: int) -> tuple[np.ndarray, np.ndarray]:
    rows = [np.flatnonzero(target == t) for t in np.unique(target)]
    rows = [r for r in rows if len(r) >= least]
    return (np.array([stats.spearmanr(score[r], effect[r])[0] for r in rows]),
            np.array([len(r) for r in rows], float))


def within_target(score, effect, target, *, least: int = 4) -> float:
    """Rank correlation over the sources of one target, averaged over targets with at least
    ``least`` sources, each weighted by its number of sources. Nothing that belongs to the target
    alone, its variance among them, can raise or lower it."""
    r, n = _within(*(np.asarray(v) for v in (score, effect, target)), least)
    return float(np.average(r, weights=n))


def within_target_lead(score, other, effect, target, *, least: int = 4, n_boot: int = 4000,
                       seed: int = 0) -> dict:
    """:func:`within_target` of one score minus that of another, targets resampled."""
    score, other, effect, target = (np.asarray(v) for v in (score, other, effect, target))
    a, n = _within(score, effect, target, least)
    b, _ = _within(other, effect, target, least)
    i = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    draws = ((a - b)[i] * n[i]).sum(1) / n[i].sum(1)
    lo, hi = np.percentile(draws, CI)
    return {"score": float(np.average(a, weights=n)), "other": float(np.average(b, weights=n)),
            "difference": float(np.average(a - b, weights=n)), "ci_lo": float(lo),
            "ci_hi": float(hi), "n_targets": len(n)}


# --- how an effect changes with distance -----------------------------------------------------
def fade(effect, source, target) -> dict:
    """Factor by which an effect changes with every layer of distance, among the sources of one
    target (least squares on its logarithm, one level per target), with a jackknife over targets."""
    source, target = np.asarray(source), np.asarray(target)
    y, lag = np.log(np.asarray(effect, float)), (target - source).astype(float)

    def slope(keep):
        t = np.unique(target[keep], return_inverse=True)[1]
        n = np.bincount(t)
        a, b = (v[keep] - (np.bincount(t, v[keep]) / n)[t] for v in (y, lag))
        return float((a * b).sum() / (b * b).sum())

    got = m.jackknife(slope, target)
    return {k: float(np.exp(got[k])) for k in ("value", "ci_lo", "ci_hi")}


def spread(x: np.ndarray) -> float:
    """Factor between the 10th and the 90th percentile."""
    lo, hi = np.percentile(np.asarray(x, float), [10, 90])
    return float(hi / lo)


# --- agreement beyond size -------------------------------------------------------------------
def without_size(var: np.ndarray, *, distance: bool, exchanged: np.ndarray | None = None
                 ) -> Callable:
    """Takes the size of the source's write and that of the target's update out of a map.

    Both enter as logarithms with a weight of their own, so a map may lean on one of them more
    than their ratio does. ``distance`` takes out an effect of every distance as well. The result
    has the signature of :func:`v11_reference.beyond_margins` and goes where that goes.
    """
    return without_sizes([var if exchanged is None else exchanged], [var], distance=distance)


def without_sizes(of_source: list[np.ndarray], of_target: list[np.ndarray], *, distance: bool
                  ) -> Callable:
    """:func:`without_size` for several sizes per layer (at the last position and at the others,
    say). Each enters as a logarithm with a weight of its own."""
    a, b = ([np.log(x) for x in side] for side in (of_source, of_target))

    def out(x, source, target):
        rest = dummies(target - source) if distance else np.ones((len(x), 1))
        return take_out(x, np.column_stack([rest, *(v[source] for v in a),
                                            *(v[target] for v in b)]))

    return out


def left(y, source, target, out: Callable) -> float:
    """Share of the variance of a map's normal scores that ``out`` leaves."""
    return float(out(np.asarray(y), source, target).var() / normal_scores(np.asarray(y)).var())


def leave_one_layer_out(x, y, source, target, out: Callable) -> dict[int, float]:
    """Agreement after ``out`` without one layer at a time, wherever it appears."""
    x, y, source, target = (np.asarray(v) for v in (x, y, source, target))
    keep = {int(u): (source != u) & (target != u) for u in np.unique([source, target])}
    return {u: m.agreement(x[k], y[k], source[k], target[k], out) for u, k in keep.items()}


def two_intervals(x, y, source, target, out: Callable) -> dict:
    """Agreement of two maps after ``out``, with the interval of check BB1 (one target layer left
    out at a time) and one that leaves out a layer both as source and as target.

    What a map holds beyond size can belong to whole layers. The second interval counts that a
    layer is one draw on either side, which the first does for targets only.
    """
    x, y, source, target = (np.asarray(v) for v in (x, y, source, target))

    def stat(k):
        return m.agreement(x[k], y[k], source[k], target[k], out)

    a, b = m.jackknife(stat, target, bounded=True), m.jackknife(stat, source, target, bounded=True)
    return {"value": a["value"], "ci_lo": a["ci_lo"], "ci_hi": a["ci_hi"],
            "layer_lo": b["ci_lo"], "layer_hi": b["ci_hi"], "n_pairs": len(x),
            "side": both_sides(a, b)}


def both_sides(a: dict, b: dict) -> str:
    """Above or below zero only if both intervals say so."""
    s = {side(a), side(b)}
    return {"ahead": "above", "behind": "below"}.get(s.pop(), "open") if len(s) == 1 else "open"


# --- synthetic maps --------------------------------------------------------------------------
def sized_maps(n_nodes: int, agree: float, by_layer: float, rng: np.random.Generator, *,
               slope: float = 0.1):
    """Two maps over all pairs of ``n_nodes`` layers that share the sizes of the layers and a fall
    with distance (``slope`` per layer), and agree beyond them by a known amount.

    What is left of a pair has correlation ``agree`` between the maps. A share ``by_layer`` of its
    variance belongs to the source and the target layer, the rest to the pair. It makes up about
    4% of the first map's variance and 20% of the second's.
    """
    s, t = np.array([(s, t) for t in range(1, n_nodes) for s in range(t)]).T
    size = 0.15 * np.arange(n_nodes) + 0.5 * rng.standard_normal(n_nodes)

    def departure():
        ends = (rng.standard_normal(n_nodes)[s] + rng.standard_normal(n_nodes)[t]) / np.sqrt(2)
        return np.sqrt(1 - by_layer) * rng.standard_normal(len(s)) + np.sqrt(by_layer) * ends

    common = size[s] - size[t] - slope * (t - s)
    common = (common - common.mean()) / common.std()
    a, b = departure(), departure()
    b = agree * a + np.sqrt(1 - agree ** 2) * b
    return common + 0.2 * a, common + 0.5 * b, s, t, np.exp(size)


def sized_coverage(n_nodes: int, agree: float, by_layer: float, seed: int) -> list[dict]:
    """One pair of such maps: which interval holds the agreement that was put in, and does a cell
    count as above zero? Where distance stays in, the maps share no fall with it; the agreement
    left would otherwise be more than was put in."""
    rows = []
    for distance in (False, True):
        x, y, s, t, var = sized_maps(n_nodes, agree, by_layer, np.random.default_rng(
            [n_nodes, int(100 * agree), int(100 * by_layer), seed]), slope=0.1 * distance)
        g = two_intervals(x, y, s, t, without_size(var, distance=distance))
        rows.append({"n_nodes": n_nodes, "agreement": agree, "by_layer": by_layer, "seed": seed,
                     "distance_out": distance, "value": g["value"],
                     "target_holds": g["ci_lo"] <= agree <= g["ci_hi"],
                     "layer_holds": g["layer_lo"] <= agree <= g["layer_hi"],
                     "target_above_0": g["ci_lo"] > 0, "counts_above_0": g["side"] == "above"})
    return rows


# --- verdict rows ----------------------------------------------------------------------------
def specific_verdict(lead: dict[str, dict]) -> str:
    """DD1 (a), t interval of a group's specificity minus a random direction's, per dictionary."""
    above = [d for d, c in lead.items() if c["ci_lo"] > 0]
    if len(above) == len(lead):
        return "more specific than a random direction"
    return f"depends on the dictionary: {', '.join(above)}" if above else "not more specific"


def unseen_prompts_verdict(equal_rank: dict, equal_size: dict, match: float) -> str:
    """DD2: the two gaps (answers resampled) and the refits over a dictionary that has not seen
    the test prompts."""
    return ("repeats" if equal_rank["ci_lo"] > 0 and equal_size["ci_lo"] <= 0 and match >= 0.9
            else "differs")


def equal_length_verdict(c: dict) -> str:
    """EE1, t interval of the specificity of one group minus another's, lengths equal."""
    return {"ahead": "more specific at equal length", "behind": "less specific at equal length",
            "level": "not separated at equal length"}[side(c)]


def first_ranks_verdict(leads: dict[str, dict]) -> str:
    """EE2 (a): is the state's lead there among the five most likely answers, per dictionary?"""
    return ("holds among the first five" if all(side(c) == "ahead" for c in leads.values())
            else "first rank only")


def readout_verdict(leads: dict[str, dict]) -> str:
    """EE2 (b) to (d): a readout of the state minus that of another arm, per dictionary."""
    return ("reads it worse" if all(side(c) == "behind" for c in leads.values())
            else "not separated")


def beyond_size_verdict(sides: dict[str, str]) -> str:
    """CC1, one score and one statistic over the trained networks (:func:`two_intervals`)."""
    s = list(sides.values())
    if all(x == "above" for x in s):
        return "more than size"
    return "depends on the network" if "above" in s else "nothing beyond size that we can detect"


def transfer_verdict(table: dict[str, dict[str, float]], *, signal: float = 0.05) -> dict:
    """CC2: kernels fit at one token position and scored at another, ``table[fit][scored]``.

    ``kept``: the score of a foreign kernel over that of the position's own. A position whose own
    kernel scores less than ``signal`` has nothing to lose and is left out as a target.
    """
    names = list(table)
    own = {p: table[p][p] for p in names}
    targets = [q for q in names if own[q] >= signal]
    cells = {f"{p}->{q}": table[p][q] for q in targets for p in names if p != q}
    cell = {"own": own, "targets": targets, "cells": cells}
    if len(targets) < 3:
        return cell | {"row": "no signal"}
    kept = [v / own[k.split("->")[1]] for k, v in cells.items()]
    cell |= {"mean_kept": float(np.mean(kept)), "largest_kept": max(kept),
             "lowest": min(cells.values()), "highest": max(cells.values()),
             "negative": int(sum(v < 0 for v in cells.values())), "transfers": len(cells)}
    if max(kept) <= 0.1:
        return cell | {"row": "no transfer"}
    return cell | {"row": "transfers" if np.mean(kept) >= 0.5 else "partial"}
