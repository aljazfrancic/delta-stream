#!/usr/bin/env python3
"""v1.1 check J, addendum L — the matched-rank gain at equal sparsity, both versions of the codes.

Reads the ``sweep_solved.csv`` tables of ``v11_sweep_solved.py`` and compares the two arms'
R² where their λ sweeps overlap in L0, by interpolation in log L0. Pure post-processing.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.runlog import init_run

SWEEPS = {"mlsae": ("mlsae-s0", "mlsae", (0.3, 1, 3, 10, 30)),
          "l1": ("l1-s0", "l1", (0.3, 1, 3, 10)),
          "untrained-l1": ("untrained-l1", "untrained-l1", (0.3, 1, 3, 10))}


def gain_at_equal_l0(rows: pd.DataFrame, n_grid: int = 21) -> dict:
    """SSM − per-layer R² over the L0 range both sweeps cover, and at the baseline's λ = 1."""
    ssm, base = (rows[rows["arm"] == a].sort_values("l0_of_alive") for a in ("ssm_r32", "base_r32"))
    (xs, ys), (xb, yb) = ((np.log(d["l0_of_alive"].to_numpy()), d["r2"].to_numpy())
                          for d in (ssm, base))
    lo, hi = max(xs[0], xb[0]), min(xs[-1], xb[-1])

    def gap(x):
        return np.interp(x, xs, ys) - np.interp(x, xb, yb)
    grid = np.linspace(lo, hi, n_grid)
    at = base.loc[base["lambda_l1"] == 1, "l0_of_alive"].item()
    inside = bool(lo <= np.log(at) <= hi)
    return {"l0_range": [float(np.exp(lo)), float(np.exp(hi))],
            "gap_min": float(gap(grid).min()), "gap_max": float(gap(grid).max()),
            "grid": [[float(np.exp(x)), float(gap(x))] for x in grid],
            "baseline_l0_at_lambda_1": float(at),
            "gap_at_baseline_l0": float(gap(np.log(at))) if inside else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--runs", type=str, required=True, help="run-directory prefix")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    out = {}
    for key, (one, stem, lams) in SWEEPS.items():
        rows = pd.concat([pd.read_csv(
            f"{args.runs}{one if lam == 1 else f'{stem}-lam{lam:g}'}-solved/tables/sweep_solved.csv"
        ).assign(lambda_l1=lam) for lam in lams])
        out[key] = {c: gain_at_equal_l0(rows[rows["codes"] == c]) for c in ("recorded", "solved")}
        for c, g in out[key].items():
            at, (lo, hi) = g["gap_at_baseline_l0"], g["l0_range"]
            print(f"{key:13s} {c:8s} L0 {100 * lo:.1f}-{100 * hi:.1f}%  "
                  f"gap {g['gap_min']:+.3f}..{g['gap_max']:+.3f}  at the baseline's own L0: "
                  + ("outside" if at is None else f"{at:+.4f}"))
    run.save_json("tables/equal_sparsity.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
