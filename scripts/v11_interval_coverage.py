#!/usr/bin/env python3
"""v1.1 check BB1 — which interval for the agreement beyond the margins holds what it promises?

Draws synthetic maps over pairs of layers whose agreement beyond source, target and distance is
known, computes three intervals for each, and counts how often they hold the true value. The rule
that picks one was committed first (``runs/v11-margins-checks/memo.md``); no recorded map of a
network is read. CPU, about 10 minutes on 12 threads.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import pandas as pd
from threadpoolctl import threadpool_limits

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_margins as v
from layer_dynamics.runlog import init_run

NODES = (23, 11)                        # 253 and 55 pairs, as in the maps of 24 and 12 layers
AGREEMENT = (0.0, 0.4, 0.8)


def one(job: tuple) -> list[dict]:
    with threadpool_limits(1):
        return v.coverage(*job)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--maps", type=int, default=500, help="Pairs of maps per cell.")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    jobs = list(product(NODES, AGREEMENT, (False, True), range(args.maps)))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [r for part in pool.map(one, jobs, chunksize=4) for r in part]
    keys = ["n_nodes", "agreement", "uneven", "method"]
    t = pd.DataFrame(rows)
    cells = t.groupby(keys, as_index=False).agg(
        n_maps=("holds", "size"), holds=("holds", "mean"), width=("width", "mean"),
        above_0=("above_0", "mean"), mean=("value", "mean"), sd=("value", "std"))
    cells.to_csv(run.path("tables/coverage.csv"), index=False)
    chosen = v.choose_interval(cells)
    worst = cells.groupby("method")["holds"].min().to_dict()
    run.save_json("tables/coverage.json", {"chosen": chosen, "worst_cell": worst,
                                           "maps_per_cell": args.maps})
    run.log(f"chosen: {chosen}; worst cell per method: {worst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
