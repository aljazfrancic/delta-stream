#!/usr/bin/env python3
"""v1.1 check J — verdict rows and corrected numbers from the fitted-bias refits.

Reads the run directories ``<--runs><name>`` written by ``run_v11_fitted_bias.sh`` and the
recorded tables they correct. Pure post-processing; missing runs are listed, not guessed.
Criteria: addendum J of ``runs/v11-protocol-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_checks import (
    clt_axis_verdicts,
    coverage_verdict,
    depth_growth_verdict,
    fitted_gain_verdict,
    fitted_margin_verdict,
    solver_budget_verdict,
    untrained_share_verdict,
)
from layer_dynamics.runlog import init_run

SWEEP = (0.3, 1.0, 3.0, 10.0, 30.0)
BASE = {"rank_matched": "base_r32", "param_matched": "base_r64"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--runs", type=str, required=True, help="run-directory prefix")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []

    def load(name: str, file: str = "solver_budget.json"):
        p = Path(f"{args.runs}{name}") / "tables" / file
        if not p.exists():
            missing.append(name)
            return None
        return json.loads(p.read_text()) if p.suffix == ".json" else (
            pd.read_csv(p) if p.suffix == ".csv" else np.load(p, allow_pickle=True))

    def gap(name: str, which: str, codes: str = "recorded"):
        """Point estimate with example- and answer-resampled intervals."""
        o = load(name)
        g = (o or {}).get("gaps", {}).get(f"{which}/{codes}")
        return None if g is None else {"gap": g["answer"]["value"], **g["answer"], "example_ci": [
            g["example"]["ci_lo"], g["example"]["ci_hi"]]}

    def arms(name: str):
        t = load(name, "solver_path.csv")
        if t is None:
            return None
        t = t[t["codes"] == "recorded"].set_index("arm")
        return {a: {k: float(t.loc[a, k]) for k in ("r2", "l0_of_alive", "l0_of_slots",
                                                    "active_per_example")} for a in t.index}

    out: dict = {"arms": {}}
    two = {"mlsae": "mlsae-s0", "l1": "l1-s0"}

    # J1, J2: the headline cells, with the share of the gap each layer contributes
    for key, which, rule in (("J1_param_matched", "param_matched", fitted_margin_verdict),
                             ("J2_rank_matched", "rank_matched", fitted_gain_verdict)):
        cis = {d: gap(n, which) for d, n in two.items()}
        out[key] = {"cells": cis, "verdict": rule({d: c for d, c in cis.items() if c})}
        cells = {n: {"ci": gap(n, which, "solved"),
                     "certified": all(s["certified"] for s in load(n)["solves"].values())}
                 for n in ("mlsae-s0", "l1-s0", "mlsae-deep", "l1-deep") if load(n)}
        out[key]["solved_cells"] = cells
        out[key]["step_budget_verdict"] = (
            solver_budget_verdict(cells) if len(cells) == 4 else "incomplete")
        out[key]["other_fits"] = {n: gap(n, which) for n in (
            "mlsae-s1", "mlsae-s2", "topk-s0", "mlsae-objsplit", "mlsae-long", "l1-long",
            "untrained-l1", "gpt2-l1-lam1", "gpt2-untrained-l1-lam1")}
        seeds = [out[key]["other_fits"][n] for n in ("mlsae-s1", "mlsae-s2")]
        if cis["mlsae"] and all(seeds):
            v = [cis["mlsae"]["gap"], *(s["gap"] for s in seeds)]
            out[key]["three_refits"] = {"gaps": v, "mean": float(np.mean(v)),
                                        "sd": float(np.std(v, ddof=1))}

    # λ sweep, with the baseline interpolated to the SSM's L0
    out["sweep"] = {}
    for d, stem in (("mlsae", "mlsae"), ("l1", "l1"), ("untrained-l1", "untrained-l1"),
                    ("gpt2-l1", "gpt2-l1"), ("gpt2-untrained-l1", "gpt2-untrained-l1")):
        one = {"mlsae": "mlsae-s0", "l1": "l1-s0", "untrained-l1": "untrained-l1"}.get(
            stem, f"{stem}-lam1")
        pts = {}
        for lam in SWEEP:
            if lam == 30 and d != "mlsae":
                continue
            a = arms(one if lam == 1 else f"{stem}-lam{lam:g}")
            if a:
                pts[lam] = a
        base = sorted((p["base_r32"]["l0_of_slots"], p["base_r32"]["r2"]) for p in pts.values())
        out["sweep"][d] = {}
        for lam, p in pts.items():
            s, b = p["ssm_r32"], p["base_r32"]
            inside = len(base) > 1 and base[0][0] <= s["l0_of_slots"] <= base[-1][0]
            out["sweep"][d][lam] = {
                "ssm": s, "baseline": b, "gap": s["r2"] - b["r2"],
                "gap_at_ssm_l0": s["r2"] - float(np.interp(s["l0_of_slots"], *zip(
                    *base, strict=True))) if inside else None}

    # J3: depth, three seeds per model
    def seed_series(which: str) -> dict:
        got: dict = {}
        for m, names in (("p160", [f"p160-s{s}" for s in range(3)]),
                         ("p410", ["mlsae-s0", "mlsae-s1", "mlsae-s2"]),
                         ("gpt2", [f"gpt2-s{s}" for s in range(3)]),
                         ("qwen", [f"qwen-s{s}" for s in range(3)])):
            v = [gap(n, which) for n in names]
            if all(v):
                got[m] = [x["gap"] for x in v]
        six = []
        for s in range(3):
            o = load(f"p70-s{s}", "gate3_pareto.json")
            w = o if which == "rank_matched" else load(f"p70-r64-s{s}", "gate3_pareto.json")
            if o and w:
                r2 = {r["variant"]: r["test_r2"] for r in o["rows"]}
                b = {r["variant"]: r["test_r2"] for r in w["rows"]}
                six.append(r2["ssm"] - b["baseline"])
        if len(six) == 3:
            got["p70"] = six
        return got
    series = {w: seed_series(w) for w in BASE}
    out["J3_depth"] = {w: {m: {"gaps": v, "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))}
                           for m, v in s.items()} for w, s in series.items()}
    py = {n: series["rank_matched"].get(m) for n, m in ((6, "p70"), (12, "p160"), (24, "p410"))}
    out["J3_depth"]["verdict"] = (depth_growth_verdict(py) if all(py.values())
                                  else {"verdict": "incomplete"})

    # J4: untrained share
    out["J4_untrained_share"] = {}
    for net, a, b in (("p410", "l1", "untrained-l1"), ("gpt2", "gpt2-l1", "gpt2-untrained-l1")):
        t, u = ({lam: p["gap"] for lam, p in out["sweep"][k].items()} for k in (a, b))
        if len(t) == len(u) == 4:
            out["J4_untrained_share"][net] = {"trained": t, "untrained": u,
                                              **untrained_share_verdict(t, u)}

    # J5: the frozen-source family, answers resampled where the parquet is at hand
    answers = pd.read_parquet("data/pythia-410m-deduped/filtered_triples.parquet")["object"]
    answers = answers.astype(str).to_numpy()
    clt: dict = {}
    for n in ("clt-410-r32-val", "clt-410-r32", "clt-410-n300", "clt-410-n600", "clt-410-r16",
              "clt-410-pl128", "clt-410-r64", "clt-p160", "clt-p70", "clt-gpt2", "clt-qwen"):
        o, z = load(n, "baseline_clt.json"), load(n, "per_example_ss.npz")
        if o is None or z is None:
            continue
        row = {"r2": {r["model"]: r["test_r2"] for r in o["rows"]},
               "lambda_reg": {r["model"]: r["lambda_reg"] for r in o["rows"]},
               "n_train": o["n_train"], "gaps": {}}
        for x, y in (("ssm", "clt_full"), ("ssm", "per_layer"), ("clt_full", "per_layer")):
            if x in row["r2"] and y in row["r2"]:
                ci = o["paired_bootstrap_cis"][f"{x}_minus_{y}"]
                row["gaps"][f"{x}-{y}"] = {"gap": ci["gap"], "example_ci": [ci["ci_lo"],
                                                                            ci["ci_hi"]]}
                if n.startswith("clt-410"):
                    row["gaps"][f"{x}-{y}"].update(cluster_ratio_ci(
                        z[f"ss_res_{y}"] - z[f"ss_res_{x}"], z["ss_tot"],
                        answers[z["test_idx"]]))
        clt[n] = row
    out["J5_clt"] = clt
    need = ("clt-410-r32-val", "clt-410-r32", "clt-410-n300", "clt-410-r64", "clt-410-pl128")
    if all(n in clt for n in need):
        r64 = clt["clt-410-r64"]["r2"]
        out["J5_verdicts"] = clt_axis_verdicts(
            clt["clt-410-r32-val"]["gaps"]["ssm-clt_full"],
            clt["clt-410-n300"]["gaps"]["ssm-clt_full"],
            clt["clt-410-r32"]["gaps"]["ssm-clt_full"],
            r64["ssm"], clt["clt-410-r32"]["r2"]["clt_full"],
            r64["per_layer"] - clt["clt-410-r32"]["r2"]["ssm"],
            clt["clt-410-pl128"]["r2"]["per_layer"] - r64["ssm"])

    # check I with the fitted bias: same targets, 24- against 12-layer fits
    a, b = load("mlsae-s0", "ss_by_layer.npz"), load("mlsae-12l", "ss_by_layer.npz")
    if a is not None and b is not None:
        tot = b["ss_tot"].sum(1)
        out["I_fitted"] = {}
        for g, base in BASE.items():
            ga, gb = ((z[f"{base}__recorded"] - z["ssm_r32__recorded"])[:, :12].sum(1)
                      for z in (a, b))
            diff = cluster_ratio_ci(ga - gb, tot, b["answers"])
            out["I_fitted"][g] = {"fit_24": cluster_ratio_ci(ga, tot, b["answers"]),
                                  "fit_12": cluster_ratio_ci(gb, tot, b["answers"]),
                                  "difference": diff, "verdict": coverage_verdict(diff)}
    # gates on the rebuilt stores
    six, rec = load("gate-p70", "gate3_pareto.json"), json.loads(Path(
        "runs/2026-06-24-ph3-gate3-70md/tables/gate3_pareto.json").read_text())
    pick = [next(r["test_r2"] for r in o["rows"] if r["variant"] == "baseline"
                 and r["lambda_l1"] == 1) for o in (six, rec) if o]
    out["gates"] = {"p70": {"r2": pick[0], "recorded_r2": pick[-1],
                            "ok": len(pick) == 2 and abs(pick[0] - pick[1]) <= 2e-3}}
    for m in ("gpt2", "qwen"):
        o = load(f"gate-{m}") or load(f"gate-{m}", "gate_failed.json")
        out["gates"][m] = (o or {}).get("gates", o or {}).get("base_r32")
    for n in (*two.values(), "untrained-l1", "topk-s0", "mlsae-objsplit", "mlsae-long",
              "l1-long", "p160-s0", "gpt2-s0", "qwen-s0", "gpt2-l1-lam1"):
        out["arms"][n] = arms(n)
    out["missing"] = sorted(set(missing))
    run.save_json("tables/fitted_bias_summary.json", out)
    for k in ("J1_param_matched", "J2_rank_matched"):
        print(k, out[k]["verdict"], "| step budget:", out[k]["step_budget_verdict"])
        for d, c in out[k]["cells"].items():
            if c:
                print(f"   {d:6s} {c['gap']:+.4f} [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]")
    print("J3", out["J3_depth"]["verdict"]["verdict"])
    print("J4", {n: (round(s["share"], 3), s["verdict"])
                 for n, s in out["J4_untrained_share"].items()})
    print("J5", out.get("J5_verdicts", "incomplete"))
    print("gates", out["gates"])
    print("missing", out["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
