#!/usr/bin/env python3
"""v1.1 check FF1: the group ablations of one SSM fit, with the drop of every prompt kept.

The recorded runs (``phase4_distributed.py``, ``v11_equal_length.py``) saved one mean per
candidate feature. A candidate only chooses the hundred prompts, and the choices overlap. This
repeats the same ablations with the same candidates, prompts, seeds and precision, and saves for
every distinct prompt the mean over the times it came up. The candidates' means must repeat.

Own answer against other classes' answers: the recorded basket held the answers of the classes
other than the *candidate's*, which for a prompt of another class contains its own. It is
recomputed here to check that the run repeats, and what is saved per prompt uses the classes other
than the prompt's own, without its own answer. Rows: ``runs/v11-prompt-checks/memo.md``.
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
    top_and_control_examples,
)
from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.device import describe, resolve_device
from layer_dynamics.diagnostics.v11_prompts import distinct_prompts
from layer_dynamics.modeling import load_model
from layer_dynamics.runlog import init_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_distributed import _select_stable  # noqa: E402  (the recorded choice of candidates)
from v11_equal_length import removed_vectors  # noqa: E402

# name here -> field of the recorded per-candidate table
LADDER = {"cofiring": "drop_top", "random": "drop_random", "isotropic": "drop_normrand_iso",
          "shaped": "drop_normrand_shaped"}


def other_answers(logp: torch.Tensor, classes, answers, gold: dict[str, set[int]]) -> np.ndarray:
    """Mean log-probability of the answers of the classes other than ``classes[i]``, per prompt,
    without the token ``answers[i]``."""
    out = np.empty(len(logp))
    for i, (c, a) in enumerate(zip(classes, answers, strict=True)):
        basket = sorted(set().union(*(g for n, g in gold.items() if n != str(c))) - {int(a)})
        out[i] = float(logp[i, basket].mean())
    return out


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
    ks, size, before = old["ks"], old["mass_match_k"], old["per_candidate"]
    ck = args.checkpoint_dir
    u_full = np.load(ck / "checkpoints" / "u_infer_full.npy", mmap_mode="r")
    ssm = load_ssm(ck / "checkpoints" / "ssm_seed0.pt", device=device)
    pool = json.loads((ck / "tables" / "candidate_pool.json").read_text())["candidate_pool"]
    chosen = _select_stable(pool, len(before))
    if [(c["feature"], c["home_layer"]) for c in chosen] != [
            (c["feature"], c["home_layer"]) for c in before]:
        raise SystemExit("the candidates are not the recorded ones")
    triples = pd.read_parquet(Path("data") / mcfg["name"] / "filtered_triples.parquet")
    prompts, classes = triples["prompt"].tolist(), triples["relation_class"].astype(str).to_numpy()
    model = load_model(mcfg["name"], device=device, dtype=mcfg.get("dtype", "float32"))
    run.log(f"device {describe(device)}; {len(chosen)} candidates, sizes {ks}")
    gold = {str(c): set(single_token_ids(model, g["top1_token"].tolist())[0])
            for c, g in triples.groupby("relation_class")}

    rows, summary, off = [], [], {}
    for i, (c, was) in enumerate(zip(chosen, before, strict=True)):
        idx = top_and_control_examples(np.asarray(u_full[:, c["home_layer"], c["feature"]]),
                                       n=old["n_examples"])[0]
        u, pr = torch.from_numpy(np.array(u_full[idx])), [prompts[j] for j in idx]
        clean = run_prompts_with_resid_edit(model, pr, batch_size=args.model_batch)
        ans, at, seed = clean.argmax(-1).numpy(), np.arange(len(pr)), old["control_seed"] + i
        p, clean_lp = answer_probs(clean, ans), torch.log_softmax(clean, -1)
        clean_other = other_answers(clean_lp, classes[idx], ans, gold)
        as_recorded = sorted(set().union(*(g for n, g in gold.items() if n != str(c["top_class"]))))
        table = {"prompt": idx, "clean": p}

        def drop(edit, pr=pr, ans=ans, p=p):
            x = run_prompts_with_resid_edit(model, pr, edit=edit, batch_size=args.model_batch)
            return p - answer_probs(x, ans), torch.log_softmax(x, -1)

        for k in ks:
            top = group_delta_contribution(ssm, u, k)
            edits = {"cofiring": top,
                     "random": group_random_delta_contribution(ssm, u, k, seed=seed)[0],
                     "isotropic": norm_matched_random_delta(top, seed=seed),
                     "shaped": norm_matched_random_delta(top, seed=seed, dist="shaped")}
            for name, edit in edits.items():
                table[f"{name}_{k}"] = drop(edit)[0]
        for name, edit in removed_vectors(ssm, u, size, seed).items():
            table[f"{name}_drop"], lp = drop(edit)
            table[f"{name}_own"] = (clean_lp[at, ans] - lp[at, ans]).numpy()
            table[f"{name}_other"] = clean_other - other_answers(lp, classes[idx], ans, gold)
            table[f"{name}_length"] = removed_length(edit).cpu().numpy()
            if name in was.get("after", {}):
                other = float((clean_lp[:, as_recorded] - lp[:, as_recorded]).mean())
                off[f"{name} own"] = max(off.get(f"{name} own", 0), abs(
                    float(table[f"{name}_own"].mean()) - was["after"][name]["own"]))
                off[f"{name} other"] = max(off.get(f"{name} other", 0), abs(
                    other - was["after"][name]["other"]))
        for name, field in LADDER.items():
            off[name] = max(off.get(name, 0), *(abs(float(table[f"{name}_{k}"].mean()) - r)
                                                for k, r in zip(ks, was[field], strict=True)))
        off["mass"] = max(off.get("mass", 0),
                          abs(float(table["mass_drop"].mean()) - was["drop_massmatched"]))
        rows.append(pd.DataFrame(table))
        summary.append({"feature": c["feature"], "home_layer": c["home_layer"],
                        "top_class": c["top_class"], "prompts": [int(j) for j in idx],
                        "of_other_class": int((classes[idx] != str(c["top_class"])).sum())})
        run.log(f"  [{i + 1}/{len(chosen)}] {c['feature']}@L{c['home_layer']}: "
                + ", ".join(f"{k} {v:.0e}" for k, v in off.items()))
    # what each prompt lost, one row per distinct prompt
    r = pd.concat(rows, ignore_index=True)
    names = [n for n in r.columns if n != "prompt"]
    got = distinct_prompts(r["prompt"].to_numpy(), *(r[n].to_numpy() for n in names))
    out = pd.DataFrame(dict(zip(["prompt", *names], got, strict=True)))
    out.insert(1, "times", np.unique(r["prompt"], return_counts=True)[1])
    out.to_csv(run.path("tables/prompts.csv"), index=False, float_format="%.6g")
    run.save_json("tables/groups.json", {
        "sizes": ks, "size": size, "n_examples": old["n_examples"], "largest_difference": off,
        "repeats": {k: bool(v <= args.tol) for k, v in off.items()}, "candidates": summary})
    run.log(f"{len(out)} distinct prompts of {len(r)}")
    failed = [k for k, v in off.items() if v > args.tol]
    if failed:
        raise SystemExit(f"these recorded values do not repeat: {failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
