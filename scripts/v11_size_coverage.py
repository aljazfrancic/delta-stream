#!/usr/bin/env python3
"""v1.1 check CC1, its gate — do the intervals hold when what is left belongs to whole layers?

Two simulations on synthetic maps over pairs of layers; no map of a network is read.

* ``size`` — maps that share the sizes of the layers and a fall with distance and agree beyond them
  by a known amount, with all of what is left belonging to pairs or half of it to layers. How often
  do the interval of check BB1 and the one over whole layers hold the known value, and how often
  does a cell count as above zero?
* ``neighbours`` — the maps of check BB1, with departures that neighbouring targets share.

CPU, a few minutes on 12 threads. Design: ``runs/v11-size-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.runlog import init_run

NODES = (23, 11)                        # 253 and 55 pairs, as in the maps of 24 and 12 layers
AGREEMENT = (0.0, 0.4, 0.8)
BY_LAYER = (0.0, 0.5)
NEIGHBOURS = (0.0, 0.5)


def sized(job: tuple) -> list[dict]:
    with threadpool_limits(1):
        return v.sized_coverage(*job)


def neighbouring(job: tuple) -> dict:
    n, agree, near, seed = job
    with threadpool_limits(1):
        x, y, s, t = m.synthetic_maps(n, agree, False, np.random.default_rng(
            [n, int(100 * agree), int(100 * near), seed, 1]), neighbours=near)
        g = m.interval(x, y, s, t, method="jackknife")
    return {"n_nodes": n, "agreement": agree, "neighbours": near, "value": g["value"],
            "holds": g["ci_lo"] <= agree <= g["ci_hi"], "above_0": g["ci_lo"] > 0}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--maps", type=int, default=500, help="Pairs of maps per cell.")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    with ProcessPoolExecutor(args.jobs) as pool:
        a = pd.DataFrame([r for part in pool.map(sized, product(
            NODES, AGREEMENT, BY_LAYER, range(args.maps)), chunksize=4) for r in part])
        b = pd.DataFrame(pool.map(neighbouring, product(
            NODES, AGREEMENT, NEIGHBOURS, range(args.maps)), chunksize=4))
    for name, t, keys in (("size", a, ["n_nodes", "agreement", "by_layer", "distance_out"]),
                          ("neighbours", b, ["n_nodes", "agreement", "neighbours"])):
        rest = [c for c in t if c not in (*keys, "seed")]
        cells = t.groupby(keys, as_index=False)[rest].mean()
        cells.to_csv(run.path(f"tables/{name}.csv"), index=False)
    run.log(f"{args.maps} pairs of maps per cell")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
