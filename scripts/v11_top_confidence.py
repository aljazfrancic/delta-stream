#!/usr/bin/env python3
"""Rebuild the six-layer lane's prompt set: the top 1,000 candidates by confidence.

Pythia-70m passes almost no candidate at the usual threshold, so its recorded dataset is
the 1,000 candidates with the highest top-1 probability, right or wrong (``progress.md``,
Phase 3 Step 2). That step was done by hand; this is it as a script, reading the scored
candidates ``build_dataset.py`` caches and writing the parquet ``collect_activations.py``
reads. Whether it reproduces the recorded rows is gated downstream on the recorded fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.runlog import init_run

COLS = ["subject", "relation", "relation_template", "object", "prompt", "top1_token",
        "top1_prob", "relation_class"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    root = Path("data") / run.config["model"]["name"]
    scored = pd.read_parquet(root / "scored_candidates_counterfact.parquet")
    top = scored.sort_values("top1_prob", ascending=False).head(args.n).reset_index(drop=True)
    top[COLS].to_parquet(root / "filtered_triples.parquet", index=False)
    run.save_json("tables/stats.json", {
        "n_candidates": len(scored), "n_kept": len(top), "n_correct": int(top["correct"].sum()),
        "min_prob": float(top["top1_prob"].min()),
        "n_distinct_objects": int(top["object"].nunique())})
    run.log(f"kept {len(top)} of {len(scored)}, {int(top['correct'].sum())} correct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
