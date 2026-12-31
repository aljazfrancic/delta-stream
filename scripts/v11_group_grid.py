#!/usr/bin/env python3
"""v1.1 check GG1: the group ablations of one SSM fit over a fine grid of group sizes.

Takes the distinct prompts of check FF1. For every size it removes each prompt's strongest
features, as many random features, an isotropic and a shaped random direction of the same length,
and, where a draw holds at most half of the strongest features, random features with the same total
activation (as drawn, and with either vector rescaled to the length of the other). Random arms are
drawn ``--draws`` times and averaged per prompt. Kept for every prompt: the drop of the answer's
probability, the fall of the log-probability of the own answer and of the answers of the classes
other than the prompt's own, the length of the removed vector, the share of the activation that is
removed and the clean probability. The group's own numbers must repeat those of FF1. Rows:
``runs/v11-group-checks/memo.md``.
"""

from __future__ import annotations

import argparse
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
    random_group_mask,
    removed_length,
    run_prompts_with_resid_edit,
    single_token_ids,
    with_length_of,
)
from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.device import describe, resolve_device
from layer_dynamics.diagnostics import v11_groups as gr
from layer_dynamics.modeling import load_model
from layer_dynamics.runlog import init_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v11_group_prompts import other_answers  # noqa: E402  (the baskets of check FF1)


def controls(ssm, u: torch.Tensor, top: torch.Tensor, k: int, seed: int, same_activation: bool):
    """The random arms of one draw at size ``k``, one ``(name, [N, L, D])`` at a time."""
    yield "same_number", group_random_delta_contribution(ssm, u, k, seed=seed)[0]
    yield "isotropic", norm_matched_random_delta(top, seed=seed)
    yield "shaped", norm_matched_random_delta(top, seed=seed, dist="shaped")
    if same_activation:
        draw = group_random_delta_contribution(ssm, u, k, seed=seed, match="mass")[0]
        yield "same_activation", draw
        yield "same_activation_shortened", with_length_of(draw, top)
        yield "cofiring_lengthened", with_length_of(top, draw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, required=True, help="Run of check FF1.")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(gr.SIZES))
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-batch", type=int, default=16)
    parser.add_argument("--tol", type=float, default=2e-3, help="Drop of any prompt.")
    parser.add_argument("--tol-nats", type=float, default=2e-2)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    mcfg = run.config["model"]
    device = resolve_device(args.device or mcfg.get("device", "auto"))
    was = pd.read_csv(args.recorded / "tables" / "prompts.csv")
    idx = was["prompt"].to_numpy()
    ck = args.checkpoint_dir / "checkpoints"
    u = torch.from_numpy(np.load(ck / "u_infer_full.npy", mmap_mode="r")[idx])
    ssm = load_ssm(ck / "ssm_seed0.pt", device=device)
    triples = pd.read_parquet(Path("data") / mcfg["name"] / "filtered_triples.parquet")
    pr = triples["prompt"].iloc[idx].tolist()
    classes = triples["relation_class"].astype(str).to_numpy()[idx]
    model = load_model(mcfg["name"], device=device, dtype=mcfg.get("dtype", "float32"))
    gold = {str(c): set(single_token_ids(model, g["top1_token"].tolist())[0])
            for c, g in triples.groupby("relation_class")}
    run.log(f"device {describe(device)}; {len(idx)} prompts, sizes {args.sizes}, "
            f"{args.draws} draws")

    def forward(edit=None) -> torch.Tensor:
        return run_prompts_with_resid_edit(model, pr, edit=edit, batch_size=args.model_batch)

    clean = forward()
    ans, at = clean.argmax(-1).numpy(), np.arange(len(idx))
    p, clean_lp = answer_probs(clean, ans), torch.log_softmax(clean, -1)
    own, other = clean_lp[at, ans].numpy(), other_answers(clean_lp, classes, ans, gold)
    table = {"prompt": idx, "clean": p,
             "active": (u != 0).sum((1, 2)).numpy()}

    def add(name: str, edit: torch.Tensor, weight: float = 1.0) -> None:
        x = forward(edit)
        lp = torch.log_softmax(x, -1)
        got = {"drop": p - answer_probs(x, ans), "own": own - lp[at, ans].numpy(),
               "other": other - other_answers(lp, classes, ans, gold),
               "length": removed_length(edit).cpu().numpy()}
        for q, v in got.items():
            table[f"{name}_{q}"] = table.get(f"{name}_{q}", 0) + weight * v

    allowed = {}
    for k in args.sizes:
        seeds = [args.seed + 1000 * d for d in range(args.draws)]
        table[f"share_{k}"] = gr.share_held(u, k)
        table[f"overlap_{k}"] = np.mean([gr.share_of_strongest(
            u, k, random_group_mask(u, k, seed=s, match="mass")) for s in seeds], axis=0)
        allowed[k] = bool(table[f"overlap_{k}"].mean() <= gr.MAX_OVERLAP)
        top = group_delta_contribution(ssm, u, k)
        add(f"cofiring_{k}", top)
        for s in seeds:
            for name, edit in controls(ssm, u, top, k, s, allowed[k]):
                add(f"{name}_{k}", edit, 1 / args.draws)
        run.log(f"  {k}: share {table[f'share_{k}'].mean():.2f}, overlap "
                f"{table[f'overlap_{k}'].mean():.2f}, " + ", ".join(
                    f"{n[:-len(f'_{k}_drop')]} {v.mean():+.3f}" for n, v in table.items()
                    if n.endswith(f"_{k}_drop")))
    out = pd.DataFrame(table)

    # the group's own ablation has no random part, so every prompt must repeat
    off = {"clean": float(np.abs(p - was["clean"]).max())}
    both = [k for k in args.sizes if f"cofiring_{k}" in was]
    for k in both:
        off[f"drop {k}"] = float(np.abs(out[f"cofiring_{k}_drop"] - was[f"cofiring_{k}"]).max())
    nats = {q: float(np.abs(out[f"cofiring_100_{q}"] - was[f"cofiring_{q}"]).max())
            for q in ("own", "other")} if 100 in both else {}
    moved = {f"{n} {k}": float(out[f"{n}_{k}_drop"].mean() - was[f"{r}_{k}"].mean())
             for n, r in (("same_number", "random"), ("isotropic", "isotropic"),
                          ("shaped", "shaped")) for k in both}
    # lengths only where a comparison turns on them
    out = out[[c for c in out if not c.endswith("_length") or c.startswith(
        ("cofiring_", "same_activation_")) and "ened" not in c]]
    out.to_csv(run.path("tables/prompts.csv"), index=False, float_format="%.5g")
    run.save_json("tables/grid.json", {
        "sizes": args.sizes, "draws": args.draws, "same_activation_allowed": allowed,
        "largest_difference": off, "largest_difference_nats": nats,
        "random_arms_moved_by": moved, "recorded": str(args.recorded)})
    run.log(f"FF1 repeats to {max(off.values()):.1e} (nats {max(nats.values(), default=0):.1e}); "
            f"means of the random arms moved by at most {max(map(abs, moved.values())):.3f}")
    if max(off.values()) > args.tol or max(nats.values(), default=0) > args.tol_nats:
        raise SystemExit("the recorded ablations do not repeat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
