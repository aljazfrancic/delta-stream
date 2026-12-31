#!/usr/bin/env python3
"""v1.1 check HH, a description — references for two of the registered sanity checks (paper §5.4).

The checks report that the 20 heaviest latents are pure in relation class and that the 100 heaviest
agree between two halves of the prompts. This gives what they have to be read against: the purity
of latents drawn at random and of prompts drawn at random, and the agreement of the dictionary's
codes with no state-space model fitted. Heaviest means both the recorded ranking, which adds a slot
number up over layers, and the ranking of latents. Also how many members of the causal screen's
candidate pool a ranking of latents would have picked, and the norms of operators and bias.
CPU, a minute. No row: ``runs/v11-kernel-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import train_test_split_idx
from layer_dynamics.diagnostics.decompose_sanity import (
    feature_mass,
    feature_overlap,
    top_features,
    top_latents,
)
from layer_dynamics.runlog import init_run

TOP, HALF_TOP, RANDOM, PROMPTS = 20, 100, 400, 10
RANKINGS = {"slot": top_features, "latent": top_latents}


def purity(u: torch.Tensor, latents: list[tuple[int, int]], cls: np.ndarray) -> list[float]:
    """Share of the commonest class among the ten prompts on which each latent is strongest."""
    out = []
    for layer, j in latents:
        top = torch.argsort(u[:, layer, j].abs(), descending=True)[:PROMPTS].numpy()
        out.append(float(np.unique(cls[top], return_counts=True)[1].max() / len(top)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--codes", type=Path, required=True, help="The dictionary's codes.")
    parser.add_argument("--triples", type=Path, required=True)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    cls = pd.read_parquet(args.triples)["relation_class"].astype(str).to_numpy()
    u = torch.from_numpy(np.load(args.checkpoint_dir / "checkpoints/u_infer_full.npy"))
    mass = feature_mass(u)
    out: dict = {"checkpoint": str(args.checkpoint_dir), "purity": {}, "fires on": {}}
    for name, rank in RANKINGS.items():
        top = [(f["home_layer"], f["feature"]) for f in rank(u, TOP)]
        out["purity"][f"heaviest {TOP}, {name}"] = float(np.mean(purity(u, top, cls)))
        out["fires on"][name] = sorted(float((u[:, a, b] != 0).float().mean()) for a, b in top)
    alive = np.argwhere(((u != 0).sum(0) >= PROMPTS).numpy())
    drawn = alive[rng.choice(len(alive), RANDOM, replace=False)]
    out["purity"][f"{RANDOM} random latents"] = float(np.mean(
        purity(u, [tuple(map(int, r)) for r in drawn], cls)))
    out["purity"]["random prompts"] = float(np.mean([
        np.unique(cls[rng.choice(len(cls), PROMPTS, replace=False)],
                  return_counts=True)[1].max() / PROMPTS for _ in range(2000)]))

    codes = torch.from_numpy(np.abs(np.load(args.codes)["u"]))
    tr, _ = train_test_split_idx(len(codes), seed=args.seed)
    half = len(tr) // 2
    out["agreement of halves, codes alone"] = {}
    for name, rank in RANKINGS.items():
        a, b = ([(f["home_layer"] if name == "latent" else 0, f["feature"])
                 for f in rank(codes[torch.from_numpy(r)], HALF_TOP)]
                for r in (tr[:half], tr[half:2 * half]))
        out["agreement of halves, codes alone"][name] = feature_overlap(a, b)["jaccard"]

    pool = json.loads((args.checkpoint_dir / "tables/candidate_pool.json").read_text())
    pool = [(f["home_layer"], f["feature"]) for f in pool["candidate_pool"]]
    best = [(f["home_layer"], f["feature"]) for f in top_latents(u, len(pool))]
    place = {k: i + 1 for i, k in enumerate(
        (f["home_layer"], f["feature"]) for f in top_latents(u, int((mass > 0).sum())))}
    out["candidate pool"] = {"size": len(pool), "also among as many heaviest latents":
                             len(set(pool) & set(best)), "places": sorted(place[p] for p in pool)}
    model = load_ssm(args.checkpoint_dir / "checkpoints/ssm_seed0.pt")
    each = model.operator_norms()
    out["norms"] = {"bias": float(model.b.detach().norm()), "operators":
                    float(np.sqrt(sum(v ** 2 for v in each.values()))), "each": each}
    run.save_json("tables/sanity_references.json", out)
    run.log(json.dumps({k: v for k, v in out.items() if k not in ("fires on", "candidate pool")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
