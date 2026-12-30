#!/usr/bin/env python3
"""v1.1 checks Z1–Z7, summary — read every run of the round and apply the frozen verdict rows.

Reads only saved tables. Missing runs are listed, not guessed; a row whose cells are not all
there gets no verdict. Rows and thresholds: ``runs/v11-reference-checks/memo.md`` and
``layer_dynamics.diagnostics.v11_reference``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_reference as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_attribution import shared_by_answer_verdict
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent / "runs"
Y = "2026-12-29-v11i-"
CLT = {"410": "2026-12-22-v11g-clt-r32-decay", "gpt2": f"{Y}clt-gpt2-i0", "tmpl": f"{Y}tmpl-clt"}
ONE = {"410": f"{Y}one-410-i0", "gpt2": f"{Y}one-gpt2-i0", "tmpl": f"{Y}tmpl-one"}
RECORDED_TWO = {"410": f"{Y}two-410-i0", "gpt2": f"{Y}two-gpt2-i0", "tmpl": f"{Y}tmpl-two"}
TRIPLES = {"410": "data/pythia-410m-deduped/filtered_triples.parquet",
           "gpt2": "data/gpt2/filtered_triples.parquet",
           "tmpl": "data/pythia-410m-deduped/filtered_triples.parquet"}
NETWORKS = ("410", "gpt2", "410-untrained")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []

    def path(name: str, table: str) -> Path | None:
        p = ROOT / (name if name[:4] == "2026" else f"{args.date}-v11j-{name}") / "tables" / table
        if not p.exists():
            missing.append(f"{p.parent.parent.name}/{table}")
            return None
        return p

    def js(name: str, table: str) -> dict | None:
        p = path(name, table)
        return p and json.loads(p.read_text())

    out: dict = {}

    # --- Z1: what the last position's state leaves out ------------------------------------------
    eff = {n: js(f"effects-{n}", "path_effects.json") for n in NETWORKS}
    out["Z1"] = {"cells": eff, "regression": {n: js(f"subject-{n}", "subject_state.json")
                                              for n in ("410", "gpt2")}}
    if eff["410"] and eff["gpt2"]:
        out["Z1"]["verdict"] = v.elsewhere_verdict(
            {n: eff[n]["context_of_total"] for n in ("410", "gpt2")})

    # --- Z2: the exchange within template and answer, repaired ----------------------------------
    stores = ("410", "gpt2", "qwen", "410-untrained", "410-untrained-s1", "gpt2-untrained")
    ans = {m: {n: js(f"answer{m}-{n}", "within_template.json") for n in stores} for m in (3, 5)}
    tmpl = {n: js(f"template-{n}", "template_confound.json") for n in (*stores, "p160", "p70")}
    out["Z2"] = {"cells": {f"cells of {m}": {n: t and t["answer"] for n, t in c.items()}
                           for m, c in ans.items()},
                 "template": {n: t and {k: t["strip"]["0"][k] for k in
                                        ("ar_real", "ar_deranged", "retention")}
                              for n, t in tmpl.items()}}
    if ans[3]["410"] and ans[3]["gpt2"]:
        out["Z2"]["verdict"] = shared_by_answer_verdict(
            [ans[3][n]["answer"]["retention"] for n in ("410", "gpt2")])

    # --- Z3: scores against direct effects ------------------------------------------------------
    z3 = {}
    for n in NETWORKS:
        e, s = path(f"effects-{n}", "pairs.csv"), path(f"scores-{n}", "pair_scores.csv")
        if e is None or s is None:
            continue
        e, var = pd.read_csv(e), pd.read_csv(e.parent / "layers.csv")["pair"].to_numpy()
        for k in ("query", "all", "others", "total", "query_half0", "query_half1"):
            e[k] /= var[e["target"]]
        t = e.merge(pd.read_csv(s), on=["source", "target"], validate="1:1")
        for name in {"410": ("pairs-410", "pairs-410-ssm"), "gpt2": ("pairs-gpt2",),
                     "410-untrained": ("pairs-410-untrained",)}[n]:
            p = path(name, "pair_contributions.csv")
            for m, c in (() if p is None else pd.read_csv(p).groupby("model")):
                c = c.rename(columns={"share": m.replace("_full", "")}).drop(columns="model")
                t = t.merge(c, on=["source", "target"], validate="1:1")
                # the codes at j describe the state before block j: also against block j − 1
                t = t.merge(c.assign(source=c["source"] - 1).rename(
                    columns={m.replace("_full", ""): m.replace("_full", "") + "_shifted"}),
                    on=["source", "target"], how="left", validate="1:1")
        t["distance"] = t["source"] - t["target"]
        t.to_csv(run.path(f"tables/pairs_{n}.csv"), index=False)
        scores = [c for c in ("lag", "unique", "clt", "ssm") if c in t]
        cell = {"shifted": {c: v.adjusted_correlation(*(t.loc[ok, k] for k in (
                                f"{c}_shifted", "query", "source", "target")))
                            for c in ("clt", "ssm") if c in t
                            for ok in [t[f"{c}_shifted"].notna()]}}
        for ref in ("query", "total", "all"):
            cell[ref] = {c: v.adjusted_correlation(t[c], t[ref], t["source"], t["target"])
                         for c in (*scores, "size", "distance")}
        cell["halves"] = v.adjusted_correlation(t["query_half0"], t["query_half1"], t["source"],
                                                t["target"])
        cell["rows"] = {c: v.tracking(cell["query"][c]["raw"], cell["query"][c]["adjusted"])
                        for c in scores}
        z3[n] = cell
    out["Z3"] = {"cells": z3}
    if {"410", "gpt2"} <= set(z3) and all(len(z3[n]["rows"]) == 4 for n in ("410", "gpt2")):
        noisy = min(z3[n]["halves"]["adjusted"] for n in ("410", "gpt2")) < 0.6
        out["Z3"]["verdict"] = "reference too noisy" if noisy else v.reference_verdict(
            {n: z3[n]["rows"] for n in ("410", "gpt2")})

    # --- Z4: where the score is blind -----------------------------------------------------------
    def arms(name, table="solver_budget.json"):
        t = js(name, table)
        return t and t["arms"]

    def frozen(name):
        t = js(name, "baseline_clt.json")
        return t and {r["model"]: r["test_r2"] for r in t["rows"]}

    s0, s1 = arms("2026-12-29-v11h-scrambled-l1"), arms(f"{Y}scrambled-tied-l1")
    none = {"l1": s0 and s1 and s0 | s1, "topk": arms("plant-topk-none")}
    z4 = []
    for name, codes, share, offset, r, f in (
            ("recorded", "l1", 0.15, 0, f"{Y}planted-l1", f"{Y}frozen-planted-0.15"),
            *((k, c, q, o, f"plant-{k}", f"plant-frozen-{k}") for k, c, q, o in (
                ("l1-32-15", "l1", 0.15, 32), ("l1-0-05", "l1", 0.05, 0),
                ("topk-0-15", "topk", 0.15, 0), ("topk-32-15", "topk", 0.15, 32)))):
        a, b, z = arms(r), frozen(f), none[codes]
        if not (a and b and z):
            continue
        gap = {k: (x["ssm_r32_tied"] - x["base_r32"], x["ssm_r32"] - x["base_r32"])
               for k, x in (("planted", a), ("none", z))}
        z4.append({"cell": name, "codes": codes, "share": share, "offset": offset,
                   "frozen_gain": b["ssm_tied"] - b["per_layer_packed"],
                   "tied": gap["planted"][0], "tied_none": gap["none"][0],
                   "untied": gap["planted"][1], "untied_none": gap["none"][1],
                   "tied_move": gap["planted"][0] - gap["none"][0],
                   "untied_move": gap["planted"][1] - gap["none"][1]})
    out["Z4"] = {"cells": z4}
    if len(z4) == 5:
        out["Z4"]["verdict"] = v.blindness_verdict(z4)

    # --- Z5: attention and MLP within templates -------------------------------------------------
    z5 = {}
    for n in ("attn", "mlp", "attn-untrained", "mlp-untrained"):
        t, p = js(f"order-{n}", "kstar.json"), path(f"order-{n}", "kstar.csv")
        if t and p:
            k = pd.read_csv(p)
            z5[n] = {"ar1": t["ar1"], **{c: k[f"kstar_{c}"].tolist()
                                         for c in ("raw", "template_residual")}}
    out["Z5"] = {"cells": z5}
    if {"attn", "mlp"} <= set(z5):
        out["Z5"]["verdict"] = v.sublayer_verdict(z5["mlp"]["template_residual"],
                                                  z5["attn"]["template_residual"])

    # --- Z6: second dictionaries that have not seen the test prompts ----------------------------
    def fit(name: str, arm: str) -> dict | None:
        p = path(name, "per_example_ss.npz")
        if p is None:
            return None
        with np.load(p) as z:
            return {"res": z[f"ss_res_{arm}"].astype(float), "tot": z["ss_tot"].astype(float),
                    "idx": z["test_idx"]}

    z6, small = {}, "per_layer_packed"
    for m, new in (("410", "two-410"), ("gpt2", "two-gpt2"), ("tmpl", "two-410-tmpl")):
        f = {"clt": fit(CLT[m], "clt_full"), "one": fit(ONE[m], small),
             "two": fit(new, small), "two_recorded": fit(RECORDED_TWO[m], small)}
        if any(x is None for x in f.values()):
            continue
        for x in f.values():
            np.testing.assert_array_equal(x["idx"], f["clt"]["idx"])
        r2 = {k: float(1 - x["res"].sum() / x["tot"].sum()) for k, x in f.items()}
        obj = pd.read_parquet(ROOT.parent / TRIPLES[m])["object"].astype(str).to_numpy()
        ci = cluster_ratio_ci(f["two"]["res"] - f["clt"]["res"], f["clt"]["tot"],
                              obj[f["clt"]["idx"]])
        z6[m] = {"r2": r2, "clt_minus_two": {k: ci[k] for k in ("value", "ci_lo", "ci_hi")},
                 "recovered": {k: (r2[k] - r2["one"]) / (r2["clt"] - r2["one"])
                               for k in ("two", "two_recorded")}}
    codes = {m: js(f"codes-{m}", "layer_codes.json") for m in ("410", "gpt2")}
    out["Z6"] = {"cells": z6, "linear": {m: t and {k: t[k] for k in ("r2", "gain",
                                                                     "same_layer_share")}
                                         for m, t in codes.items()}}
    if {"410", "gpt2"} <= set(z6):
        out["Z6"]["verdict"] = v.recovered_verdict({m: z6[m]["recovered"]["two"]
                                                    for m in ("410", "gpt2")})
    if "tmpl" in z6:
        out["Z6"]["new_templates"] = ("stands" if z6["tmpl"]["clt_minus_two"]["ci_hi"] < 0
                                      else "withdrawn")

    # --- Z7: the Granger grid -------------------------------------------------------------------
    gr = {n: js(f"granger-{n}", "granger_templates.json") for n in NETWORKS}
    out["Z7"] = {"cells": gr}
    if all(gr.values()):
        out["Z7"]["verdict"] = v.granger_verdict(
            {n: {"within": t["scaled"]["real"] / t["cells"],
                 "exchanged": max(t["scaled"]["exchanged"]) / t["cells"]} for n, t in gr.items()})

    out["missing"] = sorted(set(missing))
    run.save_json("tables/summary.json", out)
    for k, t in out.items():
        if isinstance(t, dict):
            run.log(f"{k}: {t.get('verdict', '(incomplete)')}")
    run.log(f"missing: {out['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
