#!/usr/bin/env python3
"""v1.1 checks E–I — verdict rows and answer-clustered intervals from the finished runs.

Reads the run directories ``<--runs><name>`` written by ``run_v11_protocol_checks.sh`` and
the per-example arrays of the first round (check A's probes). Pure post-processing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_checks import (
    coverage_verdict,
    group_control_verdict,
    solver_budget_verdict,
)
from layer_dynamics.runlog import init_run

MLSAE_GROUP = Path("runs/2026-06-29-ph4-e1-distributed-410md/tables/distributed_control.json")
PROBES = {d: Path(f"runs/2026-11-17-v11c-probe-causal-{d}-410md/tables/probe_correct_test.npz")
          for d in ("mlsae", "l1")}
CONTRASTS = (("state", "code_prefix_pca"), ("state_causal", "prefix_pca_causal"),
             ("state", "state_causal"), ("state", "feed_image"),
             ("state_causal", "feed_prev_causal"), ("state_causal", "resid_pca"))


def t_interval(x: np.ndarray) -> dict:
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return {"mean": float(x.mean()), "ci_lo": float(x.mean()) - half,
            "ci_hi": float(x.mean()) + half, "n": len(x)}


def group_summary(path: Path) -> dict:
    o = json.loads(path.read_text())
    i = o["ks"].index(o["mass_match_k"])
    top = np.array([c["drop_top"][i] for c in o["per_candidate"]])

    def arm(key):
        return np.array([c[key][i] if isinstance(c[key], list) else c[key]
                         for c in o["per_candidate"]])
    return {**group_control_verdict(o["ks"], o["top_drop_mean"], o["normrand_iso_drop_mean"]),
            "ks": o["ks"], "top_curve": o["top_drop_mean"],
            "isotropic_curve": o["normrand_iso_drop_mean"],
            "shaped_curve": o["normrand_shaped_drop_mean"], "count_curve": o["random_drop_mean"],
            "at_k100": {"top": t_interval(top), "above_threshold": int((top >= 0.2).sum()),
                        "mass_matched": t_interval(arm("drop_massmatched")),
                        "top_minus_isotropic": t_interval(top - arm("drop_normrand_iso")),
                        "top_minus_shaped": t_interval(top - arm("drop_normrand_shaped")),
                        "top_minus_mass": t_interval(top - arm("drop_massmatched")),
                        "own_answer_nats": o["offtarget_on_dlogprob_mean"],
                        "other_class_nats": o["offtarget_off_dlogprob_mean"]}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--runs", type=str, required=True, help="run-directory prefix")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    def table(name, file):
        p = Path(f"{args.runs}{name}") / "tables" / file
        return p if p.exists() else None

    out: dict = {}
    # E
    cells: dict = {"param_matched": {}, "rank_matched": {}}
    for name in ("solver-mlsae", "solver-l1", "deep-mlsae", "deep-l1"):
        p = table(name, "solver_budget.json")
        if p is None:
            continue
        o = json.loads(p.read_text())
        for g in cells:
            cells[g][name] = {"ci": o["gaps"][f"{g}/solved"]["answer"],
                              "certified": all(s["certified"] for s in o["solves"].values()),
                              "recorded_answer_ci": o["gaps"].get(f"{g}/recorded", {}).get(
                                  "answer")}
    out["E_solver_budget"] = {
        g: {"cells": c, "verdict": solver_budget_verdict(c) if len(c) == 4 else "incomplete"}
        for g, c in cells.items()}
    # F, G
    for key, name, file in (("F_seed_control", "seed-transfer", "seed_transfer.json"),
                            ("G_band_gain", "band-gain", "band_gain.json")):
        p = table(name, file)
        o = json.loads(p.read_text()) if p else {"primary": "not run"}
        out[key] = o.get("primary", o)
    # H
    p = table("group-l1", "distributed_control.json")
    out["H_group_controls"] = {"mlsae": group_summary(MLSAE_GROUP),
                               "l1": group_summary(p) if p else "not run"}
    # I
    full, pre = table("solver-mlsae", "ss_by_layer.npz"), table("coverage-12l", "ss_by_layer.npz")
    if full and pre:
        a, b = np.load(full, allow_pickle=True), np.load(pre, allow_pickle=True)
        n = b["ss_tot"].shape[1]
        assert np.array_equal(a["test_idx"], b["test_idx"])
        assert np.allclose(a["ss_tot"][:, :n], b["ss_tot"])
        tot = b["ss_tot"].sum(1)
        cov = {"layers": n, "variance_share_in_full": float(tot.sum() / a["ss_tot"].sum())}
        for g, base in (("rank_matched", "base_r32"), ("param_matched", "base_r64")):
            ga, gb = ((z[f"{base}__recorded"] - z["ssm_r32__recorded"])[:, :n].sum(1)
                      for z in (a, b))
            diff = cluster_ratio_ci(ga - gb, tot, b["answers"])
            cov[g] = {"fit_24": cluster_ratio_ci(ga, tot, b["answers"]),
                      "fit_12": cluster_ratio_ci(gb, tot, b["answers"]),
                      "difference": diff, "verdict": coverage_verdict(diff)}
        out["I_coverage"] = cov
    # probe contrasts, layers 8–15, answers resampled
    answers = pd.read_parquet("data/pythia-410m-deduped/filtered_triples.parquet")["object"]
    out["probe_answer_clustered"] = {}
    for d, path in PROBES.items():
        z = np.load(path)
        cl = answers.astype(str).to_numpy()[z["test_idx"]]
        for x, y in CONTRASTS:
            diff = (z[f"obj_{x}"][:, 8:16].mean(1) - z[f"obj_{y}"][:, 8:16].mean(1))
            out["probe_answer_clustered"][f"{d}/{x}-{y}"] = cluster_ratio_ci(
                diff, np.ones(len(diff)), cl)
    run.save_json("tables/protocol_summary.json", out)
    for g, c in out["E_solver_budget"].items():
        print(f"E {g}: {c['verdict']}")
    print("F", out["F_seed_control"])
    print("G", out["G_band_gain"])
    print("H l1", {k: v for k, v in out["H_group_controls"]["l1"].items()
                   if k in ("verdict", "ratio", "crossing_k")}
          if isinstance(out["H_group_controls"]["l1"], dict) else "not run")
    print("I", {g: out.get("I_coverage", {}).get(g, {}).get("verdict")
                for g in ("rank_matched", "param_matched")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
