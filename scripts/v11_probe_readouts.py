#!/usr/bin/env python3
"""v1.1 check EE2: what the state's probe reads beside the answer, kept per test prompt.

The recorded probes (``v11_probe_causal.py``) saved for every test prompt whether the answer and
the relation class were right, but not whether the answer was among the five most likely, nor how
well the model's confidence was read. This repeats them at mid-depth for the arms on depth-causal
codes and saves both. The recorded layer values must repeat.
Rows: ``runs/v11-length-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.runlog import init_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_state_probe import _classifier, _ridge, _standardize  # noqa: E402

ARMS = {"state_causal": "z_causal", "prefix_pca_causal": "prefix_pca",
        "feed_prev_causal": "feed_prev"}
FIELDS = {"top1": "object_top1_acc", "top5": "object_top5_acc", "relation": "relation_acc"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--causal-dir", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True,
                        help="tables/state_probe_causal.json of the run to repeat.")
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(8, 16)))
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    old = json.loads(args.recorded.read_text())
    with np.load(args.checkpoint_dir / "checkpoints" / "split.npz") as s:
        train, test = s["train_idx"], s["test_idx"]
    with np.load(args.causal_dir / "checkpoints" / "features_causal.npz") as f:
        x = {a: f[k].astype(np.float64) for a, k in ARMS.items()}
    df = pd.read_parquet(Path("data") / run.config["model"]["name"] / "filtered_triples.parquet")
    if len(df) != len(x["state_causal"]):
        raise SystemExit("prompt table and codes differ in length")
    p = df["top1_prob"].to_numpy().clip(1e-6, 1 - 1e-6)
    y = {"object": df["object"].to_numpy(), "relation": df["relation_class"].to_numpy(),
         "confidence": np.log(p / (1 - p)).astype(np.float64)}
    perm = np.random.default_rng(args.seed).permutation(len(train))   # the recorded inner split
    n_val = int(round(len(train) * args.val_frac))
    val, fit = train[perm[:n_val]], train[perm[n_val:]]

    kept = {f"{q}_{a}": np.zeros((len(test), len(args.layers)))
            for q in (*FIELDS, "confidence_res") for a in ARMS}
    total, off = None, 0.0
    for i, layer in enumerate(args.layers):
        for a, feat in x.items():
            z = feat[:, layer]
            z_fit, z_test = _standardize(z[fit], z[test])
            _, z_val = _standardize(z[fit], z[val])

            def probe(fn, target, z=(z_fit, z_val, z_test), **grid):
                t = y[target]
                return fn(z[0], t[fit], z[1], t[val], z[2], t[test], seed=args.seed, **grid)

            one, five, _ = probe(_classifier, "object", c_grid=old["c_grid"])
            rel = probe(_classifier, "relation", c_grid=old["c_grid"])[0]
            res, total, _ = probe(_ridge, "confidence", alpha_grid=old["alpha_grid"])
            for q, v in (("top1", one), ("top5", five), ("relation", rel)):
                kept[f"{q}_{a}"][:, i] = v
                off = max(off, abs(v.mean() - old[FIELDS[q]][a][layer]))
            kept[f"confidence_res_{a}"][:, i] = res
            off = max(off, abs(1 - res.sum() / total.sum() - old["conf_logit_r2"][a][layer]))
        run.log(f"  layer {layer}: recorded values repeat to {off:.1e}")
    if off > args.tol:
        raise SystemExit("the recorded probes do not repeat")
    np.savez_compressed(run.path("tables/readouts.npz"), test_idx=test, layers=args.layers,
                        confidence_tot=total, answers=y["object"][test].astype(str), **kept)
    run.save_json("tables/readouts.json", {
        "layers": args.layers, "n_test": len(test), "largest_difference": off,
        "mean": {k: float(v.mean()) for k, v in kept.items() if "confidence" not in k}
        | {f"confidence_{a}": float(1 - kept[f"confidence_res_{a}"].sum()
                                    / (len(args.layers) * total.sum())) for a in ARMS}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
