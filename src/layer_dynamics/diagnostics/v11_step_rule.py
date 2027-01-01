"""The 100-step code refit with a stated step size (v1.1 post-hoc check II).

:func:`layer_dynamics.decompose.infer_inputs` finds its step ``1/L`` by backtracking: ``L``
starts at the value the fit ended its own training with, doubles when the quadratic bound
fails, and never comes down. So ``L`` is a power of two times the start, and two arms of one
comparison can refit their test codes with different steps. 100 steps are far from a
solution, so the step moves the score.

Here every arm gets its step by one rule:

* ``exact`` — ``1/L_max`` of its own operators, which :class:`ReducedLasso` computes;
* ``common`` — one number for all arms of a family of comparisons, ``1/L_c`` with ``L_c`` the
  smallest power of two that is not below any arm's ``L_max``.

The functions that turn rescored gaps into rows are here too; the rows and the tolerance are
fixed in ``runs/v11-step-checks/memo.md``, committed before the runs.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import torch
from torch import Tensor

from layer_dynamics.decompose import _fista
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.ssm import LowRankSSM

RULES = ("exact", "common")
SIZE_TOL = 0.2                  # a gap within 20% of the recorded one counts as unchanged


def backtracked_codes(model: LowRankSSM, u0: Tensor, delta: Tensor, lam: float, *,
                      lipschitz: float, n_steps: int = 100, batch_size: int = 128
                      ) -> tuple[Tensor, float]:
    """``infer_inputs`` as recorded, with the ``L`` it ends on. Operators must be frozen."""
    dev, lip, out = model.b.device, lipschitz, []
    for i in range(0, len(u0), batch_size):
        codes, lip = _fista(model, u0[i:i + batch_size].to(dev), delta[i:i + batch_size].to(dev),
                            lambda_l1=lam, n_steps=n_steps, lipschitz=lip)
        out.append(codes.cpu())
    return torch.cat(out), lip


def fixed_step_codes(red: ReducedLasso, u0: Tensor, delta: Tensor, lam: float, *,
                     lipschitz: float | None = None, n_steps: int = 100, batch_size: int = 128
                     ) -> Tensor:
    """``n_steps`` from ``u0`` with the step ``1/lipschitz`` throughout (default: exact)."""
    return red.solve(u0, delta, lam, tol=None, max_steps=n_steps, lipschitz=lipschitz,
                     batch_size=batch_size)[0]


def common_lipschitz(values: Iterable[float]) -> float:
    """Smallest power of two that is not below any of ``values``."""
    return 2.0 ** math.ceil(math.log2(max(values)))


def side(ci: dict) -> int:
    """+1 or −1 if the interval lies on one side of zero, else 0."""
    return int(ci["ci_lo"] > 0) - int(ci["ci_hi"] < 0)


def gap_row(recorded: list[dict], rescored: dict[str, list[dict]]) -> dict:
    """The row of one comparison. Each list holds one interval per fit, same order.

    The sign counts as determined if the interval of every fit lies on the same side of zero
    under every step rule. Sizes compare the means over the fits.
    """
    sides = {side(c) for cis in rescored.values() for c in cis}
    before = float(np.mean([c["value"] for c in recorded]))
    ratio = {r: float(np.mean([c["value"] for c in cis])) / before for r, cis in rescored.items()}
    if len(sides) != 1 or 0 in sides:
        row = "sign not determined"
    elif min(ratio.values()) < 0:
        row = "sign reversed"
    else:
        low = any(x < 1 - SIZE_TOL for x in ratio.values())
        high = any(x > 1 + SIZE_TOL for x in ratio.values())
        row = {(False, False): "unchanged", (True, False): "smaller", (False, True): "larger",
               (True, True): "size not determined"}[low, high]
    return {"row": row, "ratio_to_recorded": ratio}


def claim_row(holds: dict[str, bool]) -> str:
    """Does a sentence of the paper hold under the recorded and under both stated steps?"""
    new = [holds[r] for r in RULES]
    if all(new):
        return "holds under both"
    return f"holds under {RULES[new.index(True)]} only" if any(new) else "falls under both"
