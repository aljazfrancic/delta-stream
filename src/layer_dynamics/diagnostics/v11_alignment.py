"""Statistics and verdict rows of the v1.1 checks AA1–AA6 (``runs/v11-alignment-checks/memo.md``).

The round before set scores that relate two layers beside effects measured in the network. The
codes of layer ``j`` describe the state *before* block ``j`` writes, so what a decoder takes from
them is here compared with the last write they can see, that of block ``j − 1``. The rest asks how
far the numbers around the transcoder depend on one fit, one split, one order of the two
dictionaries, one way of counting layers. Thresholds are fixed in the memo, committed before the
runs. The functions are pure: the summary script and the tests both call them.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.diagnostics.v11_reference import adjusted_correlation

CI = (2.5, 97.5)


# --- maps over pairs of layers (AA1, AA2) ---------------------------------------------------
def align(contributions: pd.DataFrame) -> pd.DataFrame:
    """Give what the codes of layer ``j`` contribute to the write they can last see, block j − 1.

    Codes of layer 0 see no block and drop out.
    """
    t = contributions.assign(source=contributions["source"] - 1)
    return t[t["source"] >= 0].reset_index(drop=True)


def against(score, other, effect, target, *, n_boot: int = 4000, seed: int = 0) -> dict:
    """Rank correlation of a score with the measured effects, minus that of another predictor on
    the same pairs. The interval resamples target layers."""
    score, other, effect, target = (np.asarray(v) for v in (score, other, effect, target))

    def both(i):
        r = stats.rankdata(effect[i])
        return [np.corrcoef(stats.rankdata(x[i]), r)[0, 1] for x in (score, other)]

    layers, rng = np.unique(target), np.random.default_rng(seed)
    rows = {t: np.flatnonzero(target == t) for t in layers}
    draws = []
    for _ in range(n_boot):
        i = np.concatenate([rows[t] for t in rng.choice(layers, len(layers))])
        if np.ptp(other[i]) and np.ptp(score[i]):
            a, b = both(i)
            draws.append(a - b)
    a, b = both(np.arange(len(score)))
    lo, hi = np.percentile(draws, CI)
    return {"score": float(a), "other": float(b), "difference": float(a - b),
            "ci_lo": float(lo), "ci_hi": float(hi), "n_pairs": len(score)}


def against_distance(score, effect, source, target, *, n_boot: int = 4000, seed: int = 0) -> dict:
    """:func:`against` with nearness, ``−(target − source)``, as the other predictor."""
    got = against(score, np.asarray(source) - np.asarray(target), effect, target, n_boot=n_boot,
                  seed=seed)
    return {"distance" if k == "other" else k: v for k, v in got.items()}


def reproducibility(maps: list[np.ndarray], source, target) -> dict:
    """Agreement of one score's map between refits, averaged over the pairs of refits: rank
    correlation, and beyond the effects of source, target and distance."""
    got = [adjusted_correlation(a, b, source, target) for a, b in combinations(maps, 2)]
    return {k: float(np.mean([g[k] for g in got])) for k in ("raw", "adjusted")} | {
        "adjusted_pairs": [g["adjusted"] for g in got]}


# --- fits (AA3 to AA6) ----------------------------------------------------------------------
def _draws(clusters, n_boot: int, seed: int):
    names, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    idx = np.random.default_rng(seed).integers(0, len(names), (n_boot, len(names)))
    return inv, np.stack([np.bincount(i, minlength=len(names)) for i in idx]).astype(float)


def _by_cluster(x: np.ndarray, inv: np.ndarray) -> np.ndarray:
    out = np.zeros((inv.max() + 1, *x.shape[1:]))
    np.add.at(out, inv, x)
    return out


def recovered_share(one, two, clt, clusters, *, n_boot: int = 10_000, seed: int = 0) -> dict:
    """``(two − one) / (clt − one)`` in R², from per-example residual sums, clusters resampled."""
    inv, w = _draws(clusters, n_boot, seed)
    s = _by_cluster(np.stack([one, two, clt], 1).astype(float), inv)
    b, t = w @ s, s.sum(0)
    lo, hi = np.percentile((b[:, 0] - b[:, 1]) / (b[:, 0] - b[:, 2]), CI)
    return {"value": float((t[0] - t[1]) / (t[0] - t[2])), "ci_lo": float(lo), "ci_hi": float(hi)}


def layer_lead(ahead, behind, tot, clusters, *, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Lead of one decoder over another when every layer counts the same.

    ``[N, L]`` sums of squares; pass only layers for which some arm has codes. ``layers``: the lead
    in each layer's own R²; ``mean``: their average, clusters resampled; ``weight``: each layer's
    share of the pooled score; ``of_pooled``: its share of the pooled lead.
    """
    gap, tot = np.asarray(behind, float) - np.asarray(ahead, float), np.asarray(tot, float)
    inv, w = _draws(clusters, n_boot, seed)
    g, t = _by_cluster(gap, inv), _by_cluster(tot, inv)
    lo, hi = np.percentile(((w @ g) / (w @ t)).mean(1), CI)
    lead = gap.sum(0) / tot.sum(0)
    return {"mean": float(lead.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "positive": float((lead > 0).mean()), "pooled": float(gap.sum() / tot.sum()),
            "layers": lead.tolist(), "weight": (tot.sum(0) / tot.sum()).tolist(),
            "of_pooled": (gap.sum(0) / gap.sum()).tolist()}


# --- verdict rows ---------------------------------------------------------------------------
def side(c: dict) -> str:
    """Where an interval lies relative to zero."""
    return "ahead" if c["ci_lo"] > 0 else "behind" if c["ci_hi"] < 0 else "level"


def distance_verdict(cells: dict[str, dict]) -> str:
    """AA1, one score over the trained networks."""
    s = [side(c) for c in cells.values()]
    if all(x == "ahead" for x in s):
        return "more than distance"
    return "depends on the network" if "ahead" in s else "no more than distance"


def beyond_verdict(adjusted: dict[str, float]) -> str:
    """AA1, second part: agreement beyond source, target and distance."""
    a = list(adjusted.values())
    return ("finds the routes" if min(a) >= 0.4 else "nothing beyond distance" if max(a) <= 0.2
            else "partial")


def reproducible_verdict(adjusted: dict[str, float]) -> str:
    """AA2, one score over the trained networks."""
    a = list(adjusted.values())
    return ("pinned down" if min(a) >= 0.6 else "not pinned down" if max(a) <= 0.3 else "partial")


def every_verdict(cells: list[dict], yes: str, no: str) -> str:
    """AA3, AA5: does every interval lie above zero?"""
    return yes if all(side(c) == "ahead" for c in cells) else no


def order_verdict(shares: dict[str, tuple[float, float]]) -> str:
    """AA4: recovered share per model, for the two orders of the same pair of dictionaries."""
    (a, b) = sorted(shares.values(), key=min)
    if min(b) > max(a):
        return "the model"
    return ("the order of the dictionaries" if any(min(s) < 0.8 <= max(s) for s in shares.values())
            else "neither")


def enriched_verdict(kept: dict[str, float]) -> str:
    """AA4: the transcoder's lead when both arms read two dictionaries, over its lead with one."""
    k = list(kept.values())
    return ("the same information" if max(k) <= 0.5 else "other information" if min(k) >= 0.8
            else "partial")


def layers_verdict(cells: list[dict]) -> str:
    """AA6: is the lead there when every layer counts the same?"""
    if any(side(c) != "ahead" for c in cells):
        return "carried by high-variance layers"
    return "throughout the stack" if all(c["positive"] >= 0.75 for c in cells) else "partial"
