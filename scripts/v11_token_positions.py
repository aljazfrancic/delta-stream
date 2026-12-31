#!/usr/bin/env python3
"""v1.1 check CC2 — kernels at four token positions, with the controls the first test lacked.

The recorded test (``scripts/step3_tokenpos.py``) fits an AR(1) kernel at each of four token
positions and scores it at the others, intercepts refit there. Here the same table is made once
more (it has to equal the recorded one on the trained network), and again after every template's
mean update has been removed at each position, on the templates check P5 uses. Run on the trained
network's store and on an untrained copy's. CPU, about five minutes per store.
Criteria: ``runs/v11-size-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import feasible_depths
from layer_dynamics.diagnostics.dataset import deltas, train_test_split_idx
from layer_dynamics.diagnostics.templates import template_means, usable_templates
from layer_dynamics.diagnostics.token_position import (
    cross_position_r2,
    fit_position_kernels,
    shared_position_basis,
)
from layer_dynamics.diagnostics.v11_size import transfer_verdict
from layer_dynamics.runlog import init_run
from layer_dynamics.token_positions import POSITION_NAMES

K, INPUT_PCS = 1, 256                                   # as in the recorded test


def transfers(d: dict[str, np.ndarray], tr: np.ndarray, te: np.ndarray, rank: int) -> dict:
    """``{fitted at: {scored at: R²}}`` over the token positions of ``d``."""
    depths = feasible_depths(next(iter(d.values())).shape[1], K)
    basis = shared_position_basis(d, tr, INPUT_PCS)
    kernels = fit_position_kernels(d, tr, te, K, rank, basis, depths)
    return cross_position_r2(kernels, d, tr, te, K, basis, depths)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True, help="Of collect_multipos.py.")
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=256)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    with h5py.File(args.h5, "r") as f:
        names = list(f.attrs["position_names"])
        rows = np.flatnonzero(f["multi_token_subject"][:] & f["valid"][:].all(1))
        d = {p: deltas(f["residual_stream"][:, names.index(p)].astype(np.float32)[rows])
             for p in POSITION_NAMES}
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()[rows]
    tr, te = train_test_split_idx(len(rows), seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    out: dict = {"h5": str(args.h5), "n": len(rows), "n_train": len(tr), "n_test": len(te),
                 "templates": len(keep), "n_train_templates": len(a), "n_test_templates": len(b)}
    rest = {p: x - template_means(x, tmpl, a) for p, x in d.items()}
    for name, x, fit, score in (("raw", d, tr, te), ("within templates", rest, a, b)):
        table = transfers(x, fit, score, args.rank)
        pd.DataFrame(table).T.to_csv(run.path(f"tables/{name.replace(' ', '_')}.csv"))
        out[name] = transfer_verdict(table)
    run.save_json("tables/token_positions.json", out)
    run.log(f"{args.h5}: {len(rows)} prompts, {len(keep)} templates with {len(a)}/{len(b)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
