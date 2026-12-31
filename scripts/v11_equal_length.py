#!/usr/bin/env python3
"""v1.1 check EE1: a co-firing group and random features of the same activation at equal length.

The recorded control (``phase4_distributed.py``) removes random active features until their summed
activation reaches that of an example's strongest hundred. The vector it removes is longer. This
runs both once more with the same candidates, examples, seeds and precision, as they are and
rescaled to each other's length, and records for every removed vector the drop of the answer's
probability and the fall of the log-probability of the own answer and of the other classes'
answers. The recorded vectors must repeat. Rows: ``runs/v11-length-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.causal import (
    answer_probs,
    group_delta_contribution,
    group_random_delta_contribution,
    norm_matched_random_delta,
    removed_length,
    run_prompts_with_resid_edit,
    single_token_ids,
    token_logprobs,
    top_and_control_examples,
    with_length_of,
)
from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.device import describe, resolve_device
from layer_dynamics.modeling import load_model
from layer_dynamics.runlog import init_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_distributed import _select_stable  # noqa: E402  (the recorded choice of candidates)

RECORDED = ("cofiring", "mass", "isotropic")


def removed_vectors(ssm, u: torch.Tensor, k: int, seed: int) -> dict[str, torch.Tensor]:
    """The three recorded vectors and the four rescaled ones, ``[N, L, D]`` each."""
    top = group_delta_contribution(ssm, u, k)
    mass = group_random_delta_contribution(ssm, u, k, seed=seed, match="mass")[0]
    return {"cofiring": top, "mass": mass,
            "isotropic": norm_matched_random_delta(top, seed=seed),
            "mass_shortened": with_length_of(mass, top),
            "cofiring_lengthened": with_length_of(top, mass),
            "mass_equal_per_layer": with_length_of(mass, top, per_layer=True),
            "isotropic_of_mass_length": norm_matched_random_delta(mass, seed=seed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True,
                        help="tables/distributed_control.json of the run to repeat.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-batch", type=int, default=4)
    parser.add_argument("--tol", type=float, default=2e-3)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    mcfg = run.config["model"]
    device = resolve_device(args.device or mcfg.get("device", "auto"))
    old = json.loads(args.recorded.read_text())
    k, before = old["mass_match_k"], old["per_candidate"]
    ck = args.checkpoint_dir
    u_full = np.load(ck / "checkpoints" / "u_infer_full.npy", mmap_mode="r")
    ssm = load_ssm(ck / "checkpoints" / "ssm_seed0.pt", device=device)
    pool = json.loads((ck / "tables" / "candidate_pool.json").read_text())["candidate_pool"]
    chosen = _select_stable(pool, len(before))
    if [c["feature"] for c in chosen] != [c["feature"] for c in before]:
        raise SystemExit("the candidates are not the recorded ones")
    triples = pd.read_parquet(Path("data") / mcfg["name"] / "filtered_triples.parquet")
    prompts = triples["prompt"].tolist()
    model = load_model(mcfg["name"], device=device, dtype=mcfg.get("dtype", "float32"))
    run.log(f"device {describe(device)}; {len(chosen)} candidates, size {k}")
    gold = {str(c): set(single_token_ids(model, g["top1_token"].tolist())[0])
            for c, g in triples.groupby("relation_class")}

    rows, off = [], 0.0
    for i, (c, was) in enumerate(zip(chosen, before, strict=True)):
        idx = top_and_control_examples(np.asarray(u_full[:, c["home_layer"], c["feature"]]),
                                       n=old["n_examples"])[0]
        u, pr = torch.from_numpy(np.array(u_full[idx])), [prompts[j] for j in idx]
        others = sorted(set().union(*(g for n, g in gold.items() if n != str(c["top_class"]))))
        clean = run_prompts_with_resid_edit(model, pr, batch_size=args.model_batch)
        ans, at = clean.argmax(-1).numpy(), np.arange(len(pr))
        p, own = answer_probs(clean, ans), torch.log_softmax(clean, -1)[at, ans]
        after = {}
        for name, edit in removed_vectors(ssm, u, k, old["control_seed"] + i).items():
            x = run_prompts_with_resid_edit(model, pr, edit=edit, batch_size=args.model_batch)
            after[name] = {
                "drop": float((p - answer_probs(x, ans)).mean()),
                "own": float((own - torch.log_softmax(x, -1)[at, ans]).mean()),
                "other": float((token_logprobs(clean, others) - token_logprobs(x, others)).mean()),
                "length": float(removed_length(edit).mean())}
        off = max(off, *(abs(after[a][q] - was["after"][a][q]) for a in RECORDED
                         for q in ("drop", "own", "other")))
        rows.append({"feature": c["feature"], "home_layer": c["home_layer"],
                     "top_class": c["top_class"], "clean_prob": float(p.mean()),
                     "share_of_cofiring_in_draw": was["massmatched_share_of_top"], "after": after})
        run.log(f"  [{i + 1}/{len(chosen)}] {c['feature']}@L{c['home_layer']}: " + ", ".join(
            f"{n} {a['drop']:+.3f}" for n, a in after.items()))
    run.log(f"recorded values repeat to {off:.1e}")
    if off > args.tol:
        raise SystemExit("the recorded ablations do not repeat")
    run.save_json("tables/equal_length.json", {
        "size": k, "n_examples": old["n_examples"], "largest_difference": off,
        "candidates": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
