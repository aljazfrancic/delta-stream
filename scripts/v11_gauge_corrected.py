#!/usr/bin/env python3
"""Per-feature refit stability on the corrected fits, from saved checkpoints (fig. 11).

``phase4_gauge_stability.py`` refits the SSM; three corrected refits on one split are already
on disk (check J's first and the two of addendum A), so this only compares them: raw write
directions, gauge-invariant per-feature contributions, and the overlap of the top-100
subspaces, over the 200 features with the most activation mass on the corrected seed-0 codes.
Descriptive, no verdict. CPU, under a minute. ``--rank-by latents`` ranks (layer, latent) pairs
(v1.1 check Y8; fig. 11); ``slots`` is the ranking of the earlier runs, which adds up the mass of
unrelated latents that share a slot index.

    uv run python scripts/v11_gauge_corrected.py --config configs/pythia-410m-deduped.yaml \
        --desc v11h-gauge-fixedsplit
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.decompose_sanity import (
    decoder_directions,
    direction_cosines,
    feature_impulse_responses,
    match_rate,
    subspace_overlap,
    top_features,
    top_latents,
)
from layer_dynamics.runlog import init_run

# three initialisations on one train/test split; v11e-mlsae-s1 and -s2 have a split of their own
CKPTS = [Path(f"runs/{d}/checkpoints/ssm_r32.pt") for d in (
    "2026-12-22-v11e-mlsae-s0", "2026-12-29-v11h-fixedsplit-mlsae-s1",
    "2026-12-29-v11h-fixedsplit-mlsae-s2")]
CODES = Path("runs/2026-12-22-v11f-checkpoint-mlsae/checkpoints/u_infer_full.npy")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--checkpoints", type=Path, nargs="+", default=CKPTS)
    ap.add_argument("--codes", type=Path, default=CODES)
    ap.add_argument("--rank-by", choices=["slots", "latents"], default="slots")
    ap.add_argument("--top-n", type=int, default=200)
    ap.add_argument("--top-k-subspace", type=int, default=100)
    args = ap.parse_args(argv)

    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rank = top_latents if args.rank_by == "latents" else top_features
    feats = rank(torch.from_numpy(np.load(args.codes)), top_n=args.top_n)
    fidx, flayer = [f["feature"] for f in feats], [f["home_layer"] for f in feats]
    raw, imp = [], []
    for p in args.checkpoints:
        model = load_ssm(p, device="cpu")
        raw.append(decoder_directions(model, fidx, flayer))
        g = feature_impulse_responses(model, fidx, flayer)
        imp.append(g.reshape(g.shape[0], -1))

    k = args.top_k_subspace
    pairs = [(a, b) for a in range(len(raw)) for b in range(a + 1, len(raw))]
    cos = {name: np.concatenate([direction_cosines(x[a], x[b]) for a, b in pairs])
           for name, x in (("raw_D", raw), ("impulse", imp))}
    summary = {"n_features": len(fidx), "n_refits": len(raw)}
    for name, x in (("raw_D", raw), ("impulse", imp)):
        summary[f"{name}_match@0.7"] = float(match_rate(cos[name], 0.7))
        summary[f"{name}_mean_cos"] = float(cos[name].mean())
        summary[f"{name}_subspace_overlap_mean"] = float(
            np.mean([subspace_overlap(x[a][:k], x[b][:k]) for a, b in pairs]))
    run.save_json("tables/gauge_stability.json",
                  {"checkpoints": [str(p) for p in args.checkpoints], "summary": summary})
    pd.DataFrame({"raw_D_cos": cos["raw_D"], "impulse_cos": cos["impulse"]}).to_csv(
        run.path("tables/gauge_perfeature_cos.csv"), index=False)
    run.log(str(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
