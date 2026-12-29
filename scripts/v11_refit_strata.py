#!/usr/bin/env python3
"""v1.1 checks Y8 and Y9 — refit stability by firing rate, and candidates that vary.

Three initialisations of the rank-32 SSM over one dictionary and one split. For every latent that
fires, the cosine of its write direction between refits; summarised for the heaviest latents,
ranked as (layer, latent) pairs, and by the share of prompts a latent is active on (source codes).

``--pool-from`` (a ``phase4_checkpoint.py`` run dir) also writes a candidate pool for
``phase4_causal.py --pool``: refit-stable latents that fire on 100 prompts to half of them.
CPU, seconds. Criteria: ``runs/v11-attribution-checks/memo.md``.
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
    feature_top_examples,
    top_features,
    top_latents,
)
from layer_dynamics.runlog import init_run

STRATA = ((0.0, 0.02), (0.02, 0.6), (0.6, 0.9), (0.9, 1.01))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoints", type=Path, nargs=3, required=True)
    parser.add_argument("--sources-npz", type=Path, required=True)
    parser.add_argument("--codes", type=Path, default=None,
                        help="Re-inferred codes to rank by (default: the source codes).")
    parser.add_argument("--pool-from", type=Path, default=None)
    parser.add_argument("--top-prompts", type=int, default=100)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    src = torch.from_numpy(np.load(args.sources_npz)["u"])
    codes = src if args.codes is None else torch.from_numpy(np.load(args.codes))
    models = [load_ssm(p, device="cpu") for p in args.checkpoints]
    pairs = ((0, 1), (0, 2), (1, 2))

    def cosines(js, ls) -> np.ndarray:                                     # [latent, pair]
        w = [decoder_directions(m, js, ls) for m in models]
        return np.stack([direction_cosines(w[a], w[b]) for a, b in pairs], 1)

    fires = (src != 0).float().mean(0).numpy()                             # [L, M]
    ls, js = np.nonzero(fires > 0)
    cos = cosines(js.tolist(), ls.tolist())
    lat = pd.DataFrame({"layer": ls, "feature": js, "fires": fires[ls, js],
                        "mass": codes.abs().sum(0).numpy()[ls, js], "min_cos": cos.min(1),
                        "match": (cos >= 0.7).mean(1)})
    lat = lat.sort_values("mass", ascending=False, kind="stable").reset_index(drop=True)
    out: dict = {"checkpoints": [str(p) for p in args.checkpoints], "n_latents": len(lat),
                 "ranked_by": str(args.codes or args.sources_npz), "top": {}, "strata": {}}
    for n in (100, 200, 1000, 3000):
        old = top_features(codes, n)
        slot = {(f["home_layer"], f["feature"]) for f in old}
        new = {(f["home_layer"], f["feature"]) for f in top_latents(codes, n)}
        head = lat.head(n)
        out["top"][str(n)] = {
            "match": float(head["match"].mean()), "fires_median": float(head["fires"].median()),
            "always_on_share": float((head["fires"] >= 0.99).mean()),
            "match_slot_ranking": float((cosines([f["feature"] for f in old],
                                                 [f["home_layer"] for f in old]) >= 0.7).mean()),
            "shared_with_slot_ranking": len(slot & new) / len(new)}
    for lo, hi in STRATA:
        s = lat[(lat["fires"] >= lo) & (lat["fires"] < hi)]
        out["strata"][f"{lo:g}-{min(hi, 1):g}"] = {
            "n": len(s), "match": float(s["match"].mean()) if len(s) else None,
            "match_top100": float(s.head(100)["match"].mean()) if len(s) else None}
    run.log(str(out["top"]) + "\n" + str(out["strata"]))
    if args.pool_from is not None:
        name = run.config["model"]["name"]
        meta = pd.read_parquet(Path("data") / name / "filtered_triples.parquet")
        active = (codes != 0).float().mean(0).numpy()
        pool = []
        for r in lat[lat["min_cos"] >= 0.7].itertuples():
            share = float(active[r.layer, r.feature])
            if not args.top_prompts / len(codes) <= share <= 0.5:
                continue
            ex = feature_top_examples(codes, r.feature, r.layer, top_e=args.top_prompts)
            cls = meta["relation_class"].iloc[ex].tolist()
            top = max(sorted(set(cls)), key=cls.count)
            pool.append({"feature": int(r.feature), "home_layer": int(r.layer),
                         "mass": float(r.mass), "seed_min_cos": float(r.min_cos), "stable": True,
                         "active_share": share, "top_class": top,
                         "purity": cls.count(top) / len(cls)})
        out["n_varying_candidates"] = len(pool)
        run.save_json("tables/candidate_pool.json",
                      {"checkpoint_dir": str(args.pool_from), "n_stable": len(pool),
                       "candidate_pool": pool})
        run.log(f"{len(pool)} refit-stable latents fire on {args.top_prompts} prompts to half")
    run.save_json("tables/refit_strata.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
