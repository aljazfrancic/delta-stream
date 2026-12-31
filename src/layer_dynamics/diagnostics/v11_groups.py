"""Group ablations over a fine grid of sizes, read on two scales (check GG1,
``runs/v11-group-checks/memo.md``).

Four reviews in a row found a sentence about these ablations that had been generalised from one
group size, one fit or one scale. A drop in probability cannot exceed the clean probability, so
near that ceiling a random direction looks almost as effective as the features whatever these do
beyond it; the fall of the log-probability has no such ceiling. A statement about groups and their
controls is therefore read here in every cell (fit, size, scale) at once. All functions are pure:
the scripts and the tests both call them.
"""

from __future__ import annotations

import numpy as np
from torch import Tensor

from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_prompts import over_prompts

SIZES = (1, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 100, 130, 170, 200, 250, 300, 500, 1000)
THRESHOLD = 0.20        # the registered effect: mean drop in the answer's probability
NEAR = 0.15             # a random direction "comes close" from here on
MAX_OVERLAP = 0.5       # a draw with more of the strongest features in it is no control


# --- codes -----------------------------------------------------------------------------------
def share_held(u: Tensor, k: int) -> np.ndarray:
    """Share of each example's total activation that its ``k`` strongest features hold."""
    a = u.reshape(len(u), -1).cpu().abs()
    return (a.topk(min(k, a.shape[1]), dim=1).values.sum(1) / a.sum(1)).numpy()


def share_of_strongest(u: Tensor, k: int, drawn: Tensor) -> np.ndarray:
    """Share of each example's ``k`` strongest features that a draw ``[N, L·M]`` contains."""
    top = u.reshape(len(u), -1).cpu().abs().topk(k, dim=1).indices
    return drawn.cpu().gather(1, top).float().mean(1).numpy()


# --- one cell --------------------------------------------------------------------------------
def compare(group: np.ndarray, control: np.ndarray, answers, templates) -> dict:
    """Group minus control over prompts (:func:`v11_prompts.over_prompts`), and the control's mean
    as a share of the group's with an interval over answers."""
    r = cluster_ratio_ci(control, group, np.asarray(answers).astype(str))
    return over_prompts(np.asarray(group) - control, answers, templates) | {
        "ratio": r["value"], "ratio_lo": r["ci_lo"], "ratio_hi": r["ci_hi"]}


def passes_from(drops: dict[int, float], threshold: float = THRESHOLD) -> int | None:
    """Smallest size from which on every size of the grid has a mean drop of the threshold."""
    ks = sorted(drops)
    ok = [k for i, k in enumerate(ks) if all(drops[j] >= threshold for j in ks[i:])]
    return ok[0] if ok else None


# --- verdict rows ----------------------------------------------------------------------------
def groups_verdict(start: dict[str, int | None]) -> str:
    """GG1 (a): :func:`passes_from` per fit."""
    return ("large enough groups pass" if all(k is not None for k in start.values())
            else "not in every fit")


def direction_verdict(drops: dict[str, float], threshold: float = THRESHOLD, near: float = NEAR
                      ) -> str:
    """GG1 (b): mean drop for the random direction in every cell in which the group passes."""
    v = drops.values()
    return ("passes as well" if min(v) >= threshold else
            "comes close or passes" if min(v) >= near else "falls short in some cells")


def everywhere(sides: dict[str, str]) -> dict:
    """GG1 (c): a statement holds only if its difference is above zero in every cell. Otherwise the
    cells that do not say so are listed, and which of them say the opposite."""
    no = [k for k, s in sides.items() if s != "above"]
    return {"row": "depends" if no else "holds everywhere", "cells": len(sides), "not_above": no,
            "below": [k for k in no if sides[k] == "below"]}
