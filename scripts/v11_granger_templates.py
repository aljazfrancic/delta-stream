#!/usr/bin/env python3
"""v1.1 check Z7 — the Granger grid with templates controlled for.

The scrambled null exchanges prompts at large, so it cannot say whether the grid follows a prompt
or its template. Here prompts are exchanged within templates only: on the updates as they are, and
after template means are removed and every template is scaled to the same variance at every depth
(the F-test assumes one variance; templates of different sizes break it). CPU, under a minute.
Criteria: ``runs/v11-reference-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import granger_lag_grid
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream
from layer_dynamics.diagnostics.templates import exchange_within, template_means
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--min-prompts", type=int, default=30)
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    d = deltas(load_residual_stream(args.h5)[0])
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    names, counts = np.unique(tmpl, return_counts=True)
    keep = np.isin(tmpl, names[counts >= args.min_prompts])
    d, tmpl = d[keep], tmpl[keep]
    rows = np.arange(len(d))
    lags = tuple(run.config["diagnostics"]["ar_lags"])
    centred = d - template_means(d, tmpl, rows)
    scaled = centred.copy()
    for t in np.unique(tmpl):
        m = tmpl == t
        scaled[m] /= np.sqrt((scaled[m] ** 2).sum(2).mean(0))[None, :, None]

    def count(x):
        g = granger_lag_grid(x, lags=lags)["neg_log10_p"]
        cells = np.isfinite(g)
        return int((g[cells] > -np.log10(0.05 / cells.sum())).sum()), int(cells.sum())

    out = {"h5": str(args.h5), "n_prompts": len(d), "n_templates": int(len(np.unique(tmpl)))}
    for tag, x in (("raw", d), ("centred", centred), ("scaled", scaled)):
        n, out["cells"] = count(x)
        out[tag] = {"real": n, "exchanged": [
            count(exchange_within(x, tmpl, rows, np.random.default_rng([args.seed, s])))[0]
            for s in range(args.draws)]}
        run.log(f"{tag}: {out[tag]} of {out['cells']}")
    run.save_json("tables/granger_templates.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
