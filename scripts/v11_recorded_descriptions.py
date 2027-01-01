#!/usr/bin/env python3
"""v1.1, descriptions added after the sixteenth review — numbers that were on record or stored.

No rule was set for any of them, and a review had seen them before this script did. One table per
question, so that the paper can quote a repository run:

* ``individual`` — how much of the within-template variance the update before explains when two
  prompts of a template-answer cell are subtracted, on every model
  (``v11_kernel_summary.py``; the paper had two of five);
* ``persistent`` — R² of AR(1) inside the 50 most persistent directions, which is the recorded
  share of all variance over the variance these directions hold;
* ``registered_question`` — is an update better predicted from earlier updates than from the
  layer's input (Phase 1, Step 5)? The ridge on the input against the best lag fit per depth of
  the recorded k* sweep (number of lags with the best test score), and against AR(1);
* ``reach`` — how fast what a layer's codes contribute through the state falls with distance, in
  the frozen-code fits and, by the same measure, in the re-inference fits.

Runs on the CPU. Memo: ``runs/v11-step-checks/memo.md``, "Descriptions".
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
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream
from layer_dynamics.diagnostics.operator_spectrum import contribution_reach
from layer_dynamics.diagnostics.templates import usable_templates
from layer_dynamics.diagnostics.v11_reference import contribution_shares
from layer_dynamics.diagnostics.v11_step_rule import fixed_step_codes
from layer_dynamics.runlog import init_run

RUNS = Path("runs")
KERNELS = "2026-12-31-v11r"
MODELS = ("410", "410-untrained", "410-untrained-s1", "gpt2", "gpt2-untrained", "qwen", "p160",
          "p70")
FROZEN = {"410, MLSAE": "2026-12-31-v11l-own-410-ssm",
          "410 untrained, L1": "2026-12-31-v11m-pairs-410-untrained-ssm",
          "160m, MLSAE": "2026-12-31-v11l-own-p160-ssm", "GPT-2-small, res-jb":
          "2026-12-31-v11l-own-gpt2-ssm", "Qwen2 prefix, L1": "2026-12-31-v11l-own-qwen-ssm"}
REFIT = {"410, MLSAE": "2026-12-22-v11e-mlsae-s0", "410, L1": "2026-12-22-v11e-l1-s0",
         "410 untrained, L1": "2026-12-22-v11e-untrained-l1"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    nets = json.loads((RUNS / f"{KERNELS}-summary/tables/summary.json").read_text())["networks"]
    out: dict = {"individual": {}, "persistent": {}, "registered_question": {}, "reach": {}}

    # --- what follows the individual prompt, every model -----------------------------------------
    for m in MODELS:
        out["individual"][m] = {
            kernel: {measure: nets[m]["cell3 pairs, 0 removed"][kernel][measure]
                     for measure in ("of its own variance", "of all variance")}
            | {"within templates": nets[m]["within, 0 removed"][kernel]["of its own variance"][
                "value"]} for kernel in ("shared", "layer")}

    # --- inside the 50 persistent directions -----------------------------------------------------
    for m in MODELS:
        s = json.loads((RUNS / f"{KERNELS}-kernels-{m}/tables/layer_kernels.json"
                        ).read_text())["sweep"]["50"]
        held = 1 - s["variance_left"]
        out["persistent"][m] = {"variance_held": held, **{
            k: {"of all variance": s["split"][k]["persistent"],
                "inside": s["split"][k]["persistent"] / held} for k in ("shared", "layer")}}

    # --- the update from earlier updates, or from the layer's input ------------------------------
    ridge = json.loads((RUNS / "2026-12-29-v11h-output-dimension/tables/output_dimension.json"
                        ).read_text())["ridge"]["per_layer"]
    ar = nets["410"]["all, 0 removed"]
    lags = pd.read_csv(RUNS / "2026-06-22-ph2-step2-410md/tables/per_depth_kstar.csv"
                       ).set_index("depth")["best_r2"]
    full = pd.Series({x["layer"]: x["full"] for x in ridge})
    out["registered_question"] = {
        "ridge on the input, layer average": float(full.mean()),
        "the same at the depths with a lag fit": float(full[lags.index].mean()),
        "best lag fit per depth, layer average": float(lags.mean()),
        "depths": len(lags), "depths where the best lag fit is ahead":
        int((lags > full[lags.index]).sum()),
        **{f"AR(1), {k} kernel, layer average": ar[k]["layers equal"]["value"]
           for k in ("shared", "layer")}}

    # --- reach of the state path -----------------------------------------------------------------
    for name, stem in FROZEN.items():
        fits = [contribution_reach(pd.read_csv(RUNS / f"{stem}-i{i}/tables/pair_contributions.csv"))
                for i in range(3)]
        out["reach"][f"frozen codes: {name}"] = {
            "fits": fits, "tau": [f["tau"] for f in fits],
            "ratio_to_gap1": np.mean([f["ratio_to_gap1"] for f in fits], axis=0).tolist()}
    table = pd.read_parquet("data/pythia-410m-deduped/filtered_triples.parquet")
    template = table["relation_template"].astype(str).to_numpy()
    for name, fit in REFIT.items():
        rec = json.loads((RUNS / fit / "tables/solver_budget.json").read_text())
        te = np.load(RUNS / fit / "tables/ss_by_layer.npz", allow_pickle=True)["test_idx"]
        tr = np.setdiff1d(np.arange(len(template)), te)
        with np.load(rec["sources"]) as z:
            u = torch.from_numpy(z["u"][te])
        h5 = next(p / "residual_stream.h5" for p in Path(rec["sources"]).parents
                  if (p / "residual_stream.h5").exists())
        d = torch.from_numpy(deltas(load_residual_stream(h5)[0])[te])
        model = load_ssm(RUNS / fit / "checkpoints/ssm_r32.pt").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        red = ReducedLasso(model, torch.ones(u.shape[1:], dtype=torch.bool))
        group = np.where(np.isin(template, usable_templates(template, tr, te)), template, "")[te]
        for codes, c in (("the dictionary's", u), ("100 exact steps",
                                                   fixed_step_codes(red, u, d, rec["lambda_l1"]))):
            r = contribution_reach(contribution_shares(model, c, d, group))
            out["reach"][f"re-inference fit: {name}, codes: {codes}"] = r
            run.log(f"{name}, {codes}: {np.round(r['ratio_to_gap1'][:5], 3)} τ {r['tau']:.2f}")
    run.save_json("tables/recorded_descriptions.json", out)
    for m, x in out["individual"].items():
        print(m, {k: (round(y["of its own variance"]["value"], 3),
                      np.round(y["of its own variance"]["templates"], 2).tolist(),
                      round(y["of all variance"]["value"], 3),
                      round(y["within templates"], 3)) for k, y in x.items()})
    for m, x in out["persistent"].items():
        print(m, round(x["variance_held"], 3), {k: round(x[k]["inside"], 3)
                                                for k in ("shared", "layer")})
    print(out["registered_question"])
    for k, x in out["reach"].items():
        print(f"{k:60s} {np.round(x['ratio_to_gap1'][:5], 2)} τ {np.round(x['tau'], 2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
