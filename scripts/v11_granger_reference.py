#!/usr/bin/env python3
"""v1.1 check S — what does a Granger-map correlation of 0.964 mean?

Null 2 perturbs a neutral preamble and finds the (depth, lag) maps of −log10 p correlating
at 0.964. This script gives that number a scale: the same statistic between networks that
share nothing but the prompts and the architecture (trained against untrained, and two
untrained initialisations), on the same number of prompts. It also repeats the grid with
template means removed. CPU only. Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import granger_lag_grid
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.templates import template_means, usable_templates
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--stores", nargs="+", required=True, metavar="NAME=H5")
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--n", type=int, default=863, help="Prompts, as in Null 2.")
    parser.add_argument("--reference", type=float, default=0.9640782151016625)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    maps, counts = {}, {}
    for spec in args.stores:
        name, path = spec.split("=")
        x = deltas(load_residual_stream(Path(path))[0])
        tr, te = train_test_split_idx(len(x), test_frac=0.2, seed=args.seed)
        a = tr[np.isin(tmpl[tr], usable_templates(tmpl, tr, te))]
        for tag, y in ((name, x[tr[:args.n]]),
                       (f"{name}, template means removed", (x - template_means(x, tmpl, a))[a])):
            g = granger_lag_grid(y)["neg_log10_p"]
            cells = np.isfinite(g)
            counts[tag] = {"n_prompts": len(y), "cells": int(cells.sum()), "significant": int(
                (g[cells] > -np.log10(0.05 / cells.sum())).sum())}
            run.log(f"{tag}: {counts[tag]}")
            if tag == name:
                maps[name] = g[cells]
    corr = {f"{p} / {q}": float(np.corrcoef(maps[p], maps[q])[0, 1])
            for p, q in combinations(maps, 2)}
    run.log(f"map correlations: {corr} (Null 2: {args.reference:.3f})")
    run.save_json("tables/granger_reference.json",
                  {"correlations": corr, "null2": args.reference, "counts": counts})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
