"""Statistics and verdict rows of the v1.1 check JJ (``runs/v11-order-checks/memo.md``).

How many earlier updates a regression for the next one needs, when no rank cut favours the fit with
fewer of them; whether the layer's own input does as well; and the margin of two decoders at equal
sparsity. Every threshold is fixed in the memo, committed before the runs. All functions are pure:
the summary script and the tests both call them.
"""

from __future__ import annotations

import numpy as np

from layer_dynamics.diagnostics.effective_depth import kstar_from_curve
from layer_dynamics.diagnostics.v11_kernels import resample

SMALL = 0.02                            # a difference in R² that the memo calls small
MEASURES = ("pooled", "layers equal")


def gain(a: np.ndarray, b: np.ndarray, tot: np.ndarray, clusters: dict[str, np.ndarray], *,
         n_boot: int = 10_000) -> dict:
    """R² of the fit with residuals ``b`` minus that of ``a`` (``[test row, layer]``), with the
    layers' variance pooled and with layers counted alike, and 95% intervals per clustering."""
    def both(d, t):
        return d.sum(-1) / t.sum(-1), (d / t).mean(-1)

    out = {m: {"value": float(v)} for m, v in zip(MEASURES, both((a - b).sum(0), tot.sum(0)),
                                                   strict=True)}
    for name, labels in clusters.items():
        sums = resample(labels, n_boot=n_boot)
        for m, v in zip(MEASURES, both(sums(a - b), sums(tot)), strict=True):
            out[m][name] = np.quantile(v, [0.025, 0.975]).tolist()
    return out


def bounds(cell: dict) -> tuple[float, float]:
    """Smallest lower and largest upper end over both measures and every clustering."""
    ends = [v for m in MEASURES for k, v in cell[m].items() if k != "value"]
    return min(e[0] for e in ends), max(e[1] for e in ends)


def lag_summary(res: dict[int, np.ndarray], tot: np.ndarray, held_out: list[dict[int, float]],
                clusters: dict[str, np.ndarray], *, n_boot: int = 10_000) -> dict:
    """One set of per-layer fits. ``res[k]`` is ``[test row, layer]`` with NaN where a layer has
    fewer than ``k`` layers before it, ``held_out`` the error of every ``k`` on held-out training
    rows, per layer. The number of lags that is compared with one is chosen on the latter.
    """
    total, n = tot.sum(0), tot.shape[1]
    curves = [{k: float(1 - r[:, i].sum() / total[i]) for k, r in sorted(res.items())
               if not np.isnan(r[0, i])} for i in range(n)]
    chosen = [min(h, key=h.get) for h in held_out]
    multi = [i for i in range(n) if len(curves[i]) > 1]        # layers with a choice
    picked = np.stack([res[chosen[i]][:, i] for i in multi], 1)
    if np.isnan(picked).any():
        raise ValueError("a number of lags was chosen for a layer that has no such fit")
    out = {"k*": [kstar_from_curve(c) for c in curves], "chosen": chosen,
           "one lag": [c[1] for c in curves], "best": [max(c.values()) for c in curves],
           "longest": [c[max(c)] for c in curves]}
    best, one = np.array(out["best"])[multi], np.array(out["one lag"])[multi]
    ks = np.array(out["k*"])[multi]
    return out | {
        "median k*": float(np.median(out["k*"])), "k* of 1": int((ks == 1).sum()),
        "layers with a choice": len(multi),
        "first lag's share, median": float(np.median(one / best)),
        "best minus one lag": {"median": float(np.median(best - one)),
                               "max": float((best - one).max())},
        "chosen minus one lag": gain(res[1][:, multi], picked, tot[:, multi], clusters,
                                     n_boot=n_boot)}


def order_row(s: dict) -> str:
    """JJ1: is one lag enough on these updates?"""
    lo, hi = bounds(s["chosen minus one lag"])
    if hi <= SMALL and s["k* of 1"] >= 0.9 * s["layers with a choice"]:
        return "one lag is enough"
    return "further lags add" if lo > 0 else "open"


def input_row(state_minus_lags: dict, share_reached: float) -> str:
    """JJ2: does a regression on the layer's input do as well as one on any number of updates?"""
    lo, hi = bounds(state_minus_lags)
    if lo > 0:
        return "the input is ahead"
    if lo >= -SMALL and share_reached >= 0.8:
        return "the input does as well"
    return "the updates are ahead" if hi < 0 else "open"


def h2_row(table: dict[str, dict[str, float]]) -> dict:
    """JJ4 on a ``{fitted on: {scored on: R²}}`` table: the registered tolerance (a foreign kernel
    keeps 90% of the band's own score), and the sign pattern the paper reports."""
    off = {(a, b): table[a][b] for a in table for b in table if a != b}
    kept = max(v / table[b][b] for (a, b), v in off.items())
    return {"largest off-diagonal": max(off.values()), "smallest off-diagonal": min(off.values()),
            "largest share kept": float(kept), "every off-diagonal negative": max(off.values()) < 0,
            "every off-diagonal positive": min(off.values()) > 0,
            "row": "not stationary" if kept < 0.9 else "stationary"}


def between(l0: tuple[float, float], at: float) -> float:
    """Weight of the second of two fits for a linear interpolation in log L0 at ``at``."""
    lo, hi = sorted(l0)
    if not lo <= at <= hi:
        raise ValueError(f"L0 {at:.4f} is not between {lo:.4f} and {hi:.4f}")
    return float(np.log(at / l0[0]) / np.log(l0[1] / l0[0]))


def sparsity_row(cells: list[list[float]]) -> str:
    """JJ7: the margin at equal sparsity, from its intervals at the one and the other arm's L0."""
    if all(c[0] > 0 for c in cells):
        return "ahead"
    return "behind" if all(c[1] < 0 for c in cells) else "no lead shown"
