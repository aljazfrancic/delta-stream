#!/usr/bin/env python3
"""v1.1 checks Y1–Y9, summary — read every run of the round and apply the frozen verdict rows.

Reads only saved tables. Missing runs are listed, not guessed; a row whose cells are not all
there gets no verdict. Rows and thresholds: ``runs/v11-attribution-checks/memo.md`` and
``layer_dynamics.diagnostics.v11_attribution``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_attribution as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci, paired_gap_ci
from layer_dynamics.diagnostics.dataset import train_test_split_idx
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent / "runs"
CLT_410 = ("2026-12-22-v11g-clt-r32-decay", "2026-12-29-v11h-clt-410-decay-clt_full-i1",
           "2026-12-29-v11h-clt-410-decay-clt_full-i2")
CLT_410_CONSTANT = ("2026-12-22-v11e-clt-410-r32", "2026-12-29-v11h-clt-410-i1",
                    "2026-12-29-v11h-clt-410-i2")
TRIPLES = {"410": "data/pythia-410m-deduped/filtered_triples.parquet",
           "gpt2": "data/gpt2/filtered_triples.parquet"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []

    def folder(name: str) -> Path:
        return ROOT / (name if name[:4].isdigit() else f"{args.date}-v11i-{name}")

    def js(name: str, table: str) -> dict | None:
        p = folder(name) / "tables" / table
        if not p.exists():
            missing.append(f"{p.parent.parent.name}/{table}")
            return None
        return json.loads(p.read_text())

    out: dict = {}

    # --- Y1: ridge ceilings ---------------------------------------------------------------------
    y1, shares, given = {}, [], []
    for cell in ("410-mlsae", "410-l1", "410-untrained", "gpt2-resjb", "gpt2-l1", "gpt2-untrained",
                 "p160", "qwen", "p70"):
        t = js(f"codes-{cell}", "layer_codes.json")
        if t is None:
            continue
        y1[cell] = {k: t[k] for k in ("r2", "gain", "same_layer_share", "given_state_share",
                                      "r2_within_template", "fits")}
        shares += t["same_layer_share"].values()
        given.append(t["given_state_share"])
    out["Y1"] = {"cells": y1}
    if len(y1) == 9:
        out["Y1"]["verdict"] = v.earlier_codes_verdict(shares, given)

    # --- Y2, Y3: the transcoder at equal size ---------------------------------------------------
    def fit(name: str, arm: str) -> dict | None:
        p = folder(name) / "tables/per_example_ss.npz"
        if not p.exists():
            missing.append(f"{p.parent.parent.name}/per_example_ss.npz")
            return None
        with np.load(p) as z:
            res, tot = z[f"ss_res_{arm}"].astype(float), z["ss_tot"].astype(float)
            return {"res": res, "tot": tot, "idx": z["test_idx"],
                    "r2": float(1 - res.sum() / tot.sum())}

    def compare(a: list, b: list, answers: str | None = None) -> dict | None:
        """``a − b`` per fit, with paired intervals over test prompts (and answers)."""
        if any(x is None for x in a + b):
            return None
        obj = (pd.read_parquet(ROOT.parent / answers)["object"].astype(str).to_numpy()
               if answers else None)
        rows = []
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x["idx"], y["idx"])
            np.testing.assert_allclose(x["tot"], y["tot"], rtol=1e-4)
            r = {"a": x["r2"], "b": y["r2"], "gap": x["r2"] - y["r2"]}
            ci = paired_gap_ci(x["res"], y["res"], x["tot"])
            r["example_ci"] = [ci["ci_lo"], ci["ci_hi"]]
            if obj is not None:
                c = cluster_ratio_ci(y["res"] - x["res"], x["tot"], obj[x["idx"]])
                r["answer_ci"] = [c["ci_lo"], c["ci_hi"]]
            rows.append(r)
        res = {"fits": rows}
        return res | v.t_interval([r["gap"] for r in rows]) if len(rows) > 1 else res

    clt = {"410": [fit(n, "clt_full") for n in CLT_410],
           "gpt2": [fit(f"clt-gpt2-i{s}", "clt_full") for s in range(3)]}
    small = "per_layer_packed"
    for key, stem, verdict in (("Y2", "two", v.second_look_verdict),
                               ("Y3", "one", v.equal_size_verdict)):
        cells = {m: compare(clt[m], [fit(f"{stem}-{m}-i{s}", small) for s in range(3)], TRIPLES[m])
                 for m in ("410", "gpt2")}
        out[key] = {"cells": cells}
        if all(cells.values()):
            out[key]["verdict"] = verdict(cells)
    out["Y3"]["constant_rate_410"] = compare(
        [fit(n, "clt_full") for n in CLT_410_CONSTANT],
        [fit(f"one-410-constant-i{s}", small) for s in range(3)])
    out["Y3"]["template_disjoint"] = {
        b: compare([fit("tmpl-clt", "clt_full")], [fit(f"tmpl-{b}", small)], TRIPLES["410"])
        for b in ("one", "two")}
    out["Y3"]["l1_dictionaries"] = {
        a: compare([fit(f"{a}-clt", "clt_full")], [fit(f"{a}-one", small)], TRIPLES["410"])
        for a in ("l1", "untrained")}

    # --- Y4: H2's controls ----------------------------------------------------------------------
    h2 = {c: js(f"h2-{c}", "h2_controls.json") for c in
          ("410", "410-untrained", "410-untrained-s1", "410-planted", "gpt2", "gpt2-untrained",
           "gpt2-planted")}
    keep = ("cross_band", "off_diagonal", "pooled_over_own")
    out["Y4"] = {"cells": {c: t and {k: t[k] for k in keep} for c, t in h2.items()}}
    if all(h2.values()):
        out["Y4"]["verdict"] = v.h2_control_verdict(
            {c: t["off_diagonal"] for c, t in h2.items() if "untrained" in c},
            [x for c, t in h2.items() if "planted" in c for x in t["off_diagonal"]])

    # --- Y5, Y6: within templates ---------------------------------------------------------------
    wt = {c: js(f"within-{c}", "within_template.json") for c in
          ("410", "410-untrained", "410-untrained-s1", "gpt2", "gpt2-untrained", "qwen")}
    out["Y5"] = {"cells": {c: t and t["answer"] for c, t in wt.items()}}
    out["Y6"] = {"cells": {c: wt[c] and wt[c]["state"] for c in ("410", "gpt2")}}
    if wt["410"] and wt["gpt2"]:
        out["Y5"]["verdict"] = v.shared_by_answer_verdict(
            [wt[c]["answer"]["retention"] for c in ("410", "gpt2")])
        out["Y6"]["verdict"] = v.observation_verdict(out["Y6"]["cells"])

    # --- Y7: positive control -------------------------------------------------------------------
    share, y7 = 0.15, {}
    re = {"planted": js("planted-l1", "solver_budget.json"),
          "scrambled": js("2026-12-29-v11h-scrambled-l1", "solver_budget.json"),
          "scrambled tied": js("scrambled-tied-l1", "solver_budget.json")}
    if all(re.values()):
        y7["reinferred"] = {"planted": re["planted"]["arms"],
                            "no signal": re["scrambled"]["arms"] | re["scrambled tied"]["arms"]}
    fr = {k: js(f"frozen-planted-{q}", "baseline_clt.json") for k, q in (("planted", "0.15"),
                                                                       ("no signal", "0"))}
    if all(fr.values()):
        y7["frozen"] = {k: {r["model"]: r["test_r2"] for r in t["rows"]} for k, t in fr.items()}
    if len(y7) == 2:
        f, r = y7["frozen"]["planted"], y7["reinferred"]["planted"]
        y7["frozen_gain"] = f["ssm_tied"] - f[small]
        y7["reinferred_gain"] = r["ssm_r32_tied"] - r["base_r32"]
        y7["verdict"] = v.positive_control_verdict(y7["frozen_gain"], y7["reinferred_gain"], share)
    out["Y7"] = y7

    # --- Y8: stability by firing rate -----------------------------------------------------------
    st = {d: js(f"strata-{d}", "refit_strata.json") for d in ("l1", "topk", "mlsae")}
    out["Y8"] = {"cells": {d: t and {k: t[k] for k in ("top", "strata", "n_latents")}
                           for d, t in st.items()}}
    if st["l1"] and st["topk"]:
        mid = {}
        for d in ("l1", "topk"):
            rows = [s for k, s in st[d]["strata"].items()
                    if float(k.split("-")[0]) >= 0.02 and float(k.split("-")[1]) <= 0.6 and s["n"]]
            mid[d] = sum(s["n"] * s["match"] for s in rows) / sum(s["n"] for s in rows)
        out["Y8"] |= {"match_2_to_60": mid, "verdict": v.firing_rate_verdict(**mid)}

    # --- Y9: features that differ between prompts -----------------------------------------------
    y9 = {}
    for d in ("mlsae", "l1"):
        c = js(f"causal-varying-{d}", "causal_screen.json")
        r = js(f"reach-varying-{d}", "causal_reach.json")
        if c is None:
            continue
        pool = json.loads((folder(f"strata-{d}") / "tables/candidate_pool.json").read_text())
        y9[d] = {"n_pool": pool["n_stable"],
                 "update_drops": [x["ablate_drop_top_mean"] for x in c["results"]],
                 "clean": [x["clean_prob_top_mean"] for x in c["results"]],
                 "purity": [x["purity"] for x in c["results"]],
                 "passes": {k: sum(bool(x.get(k)) for x in c["results"])
                            for k in ("pass_effect", "pass_control", "pass_random")},
                 "candidates": [[x["home_layer"], x["feature"]] for x in c["results"]]}
        if r is not None:
            y9[d]["latent"] = r["rows"]
    out["Y9"] = {"cells": y9}
    if len(y9) == 2:
        out["Y9"]["verdict"] = v.varying_screen_verdict(
            [x for c in y9.values() for x in c["update_drops"]])

    n_te = len(train_test_split_idx(1555, test_frac=0.2, seed=0)[1])
    out["missing"], out["n_test_410"] = sorted(set(missing)), n_te
    run.save_json("tables/summary.json", out)
    for k, t in out.items():
        if isinstance(t, dict):
            run.log(f"{k}: {t.get('verdict', '(incomplete)')}")
    run.log(f"missing: {out['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
