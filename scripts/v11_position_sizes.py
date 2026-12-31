#!/usr/bin/env python3
"""v1.1, after the eleventh review: how much each block writes at the query token and elsewhere.

The effects with the write exchanged at all positions were compared with sizes measured at the
query token. This measures both on the prompt pairs of those effects (``v11_path_effects.py``,
same pairs, same cap): the mean of half the squared difference of what a block writes on the two
prompts, at the last position and summed over all others. The first must equal the recorded one.
A forward pass per prompt, under a minute per network. ``runs/v11-scope-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.v11_reference import block_inputs, matched_pairs
from layer_dynamics.diagnostics.v11_size import written_by_position
from layer_dynamics.modeling import load_model
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True,
                        help="tables/layers.csv of the network's effects.")
    parser.add_argument("--cap", type=int, default=24, help="Prompts per template and length.")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--tol", type=float, default=1e-4)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    name = run.config["model"]["name"]
    recorded = pd.read_csv(args.recorded)
    n_l = len(recorded)
    model = load_model(name)
    dev = next(model.parameters()).device
    df = pd.read_parquet(args.triples)
    ids = [model.to_tokens(p, prepend_bos=True)[0].cpu() for p in df["prompt"]]
    length = np.array([len(i) for i in ids])
    a, b = matched_pairs(df["relation_template"].astype(str).to_numpy(), length, cap=args.cap,
                         seed=args.seed)
    query, others = np.zeros(n_l), np.zeros(n_l)
    with torch.no_grad():
        for n in np.unique(length[a]):
            rows = np.flatnonzero(length[a] == n)
            for i in range(0, len(rows), args.batch_size):
                xa, xb = (block_inputs(model, torch.stack([ids[k] for k in x[rows][
                    i:i + args.batch_size]]).to(dev))[: n_l + 1] for x in (a, b))
                q, o = written_by_position(xa, xb)
                query += q.sum(0)
                others += o.sum(0)
    query, others = query / len(a), others / len(a)
    off = float(np.abs(query / recorded["pair"].to_numpy() - 1).max())
    run.log(f"{name}: {len(a)} prompts, {n_l} layers, query-token sizes repeat to {off:.1e}")
    if off > args.tol:
        raise SystemExit("the sizes at the query token do not repeat the recorded ones")
    pd.DataFrame({"layer": np.arange(n_l), "query": query, "others": others}).to_csv(
        run.path("tables/sizes.csv"), index=False)
    run.save_json("tables/sizes.json", {
        "n_prompts": len(a), "largest_relative_difference": off,
        "others_over_query": {"min": float((others / query).min()),
                              "median": float(np.median(others / query)),
                              "max": float((others / query).max())}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
