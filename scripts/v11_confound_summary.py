#!/usr/bin/env python3
"""v1.1 checks N–X, summary — read every run of the round and apply the frozen verdict rows.

Reads only saved tables and checkpoints (the state-path kernels are recomputed from the
operators). Missing runs are listed, not guessed. Rows and thresholds:
``runs/v11-confound-checks/memo.md`` and ``layer_dynamics.diagnostics.v11_checks``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_checks as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci, paired_gap_ci
from layer_dynamics.diagnostics.operator_spectrum import state_path_decay, state_path_tau
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent / "runs"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--fit-date", default="2026-12-22")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []

    def new(name):
        return ROOT / f"{args.date}-v11h-{name}"

    def old(name):
        return ROOT / f"{args.fit_date}-v11e-{name}"

    def js(path: Path) -> dict | None:
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))
            return None
        return json.loads(path.read_text())

    out: dict = {}

    # --- N: output dimension --------------------------------------------------------------
    def ss(folder: Path, arm: str):
        p = folder / "tables/ss_by_layer.npz"
        if not p.exists():
            missing.append(str(p.relative_to(ROOT)))
            return None
        with np.load(p, allow_pickle=True) as z:
            return z[f"{arm}__recorded"].sum(1), z["ss_tot"].sum(1), z["answers"]

    cells = {}
    for new_name, old_name in {**{f"tied-mlsae-s{s}": f"mlsae-s{s}" for s in range(3)},
                               "tied-l1-s0": "l1-s0"}.items():
        t, s, b = (ss(new(new_name), "ssm_r32_tied"), ss(old(old_name), "ssm_r32"),
                   ss(old(old_name), "base_r32"))
        if t is None or s is None or b is None:
            continue
        assert np.allclose(t[1], s[1], rtol=1e-5)                       # same test prompts
        tot = b[1].sum()
        r2 = {k: 1 - float(a[0].sum() / tot) for k, a in (("tied", t), ("ssm", s), ("base", b))}
        cells[old_name] = {**r2, "share_left": (r2["tied"] - r2["base"]) / (r2["ssm"] - r2["base"]),
                           "tied_minus_base": paired_gap_ci(t[0], b[0], b[1]),
                           "tied_minus_base_answers": cluster_ratio_ci(b[0] - t[0], b[1], b[2])}
    frozen = js(new("frozen-tied") / "tables/baseline_clt.json")
    base = js(old("clt-410-r32") / "tables/baseline_clt.json")
    out["N1"] = {"cells": cells, "verdict": v.three_way(
        "N1", [c["share_left"] for c in cells.values()]) if len(cells) == 4 else "incomplete"}
    if frozen and base:
        r2 = {r["model"]: r["test_r2"] for r in base["rows"] + frozen["rows"]}
        share = (r2["ssm_tied"] - r2["per_layer"]) / (r2["ssm"] - r2["per_layer"])
        out["N1_frozen"] = {**r2, "share_left": share, "verdict": v.three_way("N1", [share])}
    ratios = {}
    for d in ("mlsae", "l1"):
        s, r = js(new(f"scrambled-{d}") / "tables/solver_budget.json"), js(
            old(f"{d}-s0") / "tables/solver_budget.json")
        if s and r:
            g_s, g_r = (j["gaps"]["rank_matched/recorded"]["example"]["gap"] for j in (s, r))
            ratios[d] = {"scrambled": g_s, "real": g_r, "ratio": g_s / g_r}
    out["N2"] = {"cells": ratios, "verdict": v.three_way(
        "N2", [c["ratio"] for c in ratios.values()]) if len(ratios) == 2 else "incomplete"}
    out["N_pca"] = js(new("output-dimension") / "tables/output_dimension.json")
    if out["N_pca"] and "ridge" in out["N_pca"]:
        out["N_pca"]["ridge"].pop("per_layer")

    # --- O: feature identity ----------------------------------------------------------------
    ret, sparse = {}, {}
    for d in ("mlsae", "l1"):
        j = js(new(f"shuffled-{d}") / "tables/shuffled_latents.json")
        if not j:
            continue
        ret |= {f"{d}/{a}": r for a, r in j["retention"].items()}
        t = pd.DataFrame(j["rows"])
        for arm, g in t[t["codes"] == "solved"].groupby("arm"):
            fit, shuf = (g[g["shuffle"] == s].sort_values("l0_of_alive") for s in (-1, 0))
            at = fit[fit["lambda_l1"] == 1.0].iloc[0]
            inside = shuf["l0_of_alive"].min() <= at["l0_of_alive"] <= shuf["l0_of_alive"].max()
            r2 = float(np.interp(np.log(at["l0_of_alive"]), np.log(shuf["l0_of_alive"]),
                                 shuf["r2"])) if inside else None
            sparse[f"{d}/{arm}"] = {"active": float(at["l0_of_alive"]), "fitted": float(at["r2"]),
                                    "shuffled_at_equal_sparsity": r2}
    out["O"] = {"retention": ret, "equal_sparsity": sparse, "verdict": v.three_way(
        "O", list(ret.values())) if len(ret) == 6 else "incomplete"}

    # --- P: templates -----------------------------------------------------------------------
    names = ["p410", "p160", "p70", "gpt2", "qwen", "p410-untrained", "p410-untrained-s1",
             "gpt2-untrained"]
    tm = {n: j for n in names if (j := js(new(f"template-{n}") / "tables/template_confound.json"))}
    trained = [n for n in names[:5] if n in tm]
    out["P1"] = {n: {**tm[n]["strip"]["0"], "verdict": v.three_way(
        "P1", [tm[n]["strip"]["0"]["retention"]])} for n in tm}
    if all(n in tm for n in names):
        for m in ("0", "50"):
            r = {n: tm[n]["strip"][m]["ar_residual"] for n in tm}
            out[f"P2_strip{m}"] = {
                "pythia-410m": v.within_template_learned_verdict(
                    r["p410"], [r["p410-untrained"], r["p410-untrained-s1"]]),
                "gpt2-small": v.within_template_learned_verdict(r["gpt2"], [r["gpt2-untrained"]])}
    for m in ("0", "50"):
        r = {n: tm[n]["strip"][m] for n in trained}
        out[f"P3_strip{m}"] = {n: {"seen": x["fold_r2_seen"], "disjoint": x["fold_r2_disjoint"],
                                   "verdict": v.three_way("P3", [x["fold_retention"]])}
                               for n, x in r.items()}
    share = js(new("sharing") / "tables/kernel_sharing.json")
    if share:
        k = pd.read_csv(new("sharing") / "tables/kstar.csv")
        out["P4"] = {"kstar_raw": k["kstar_raw"].tolist(),
                     "kstar_residual": k["kstar_template_residual"].tolist(),
                     **v.first_order_verdict(k["kstar_template_residual"].tolist())}
        out["P5"] = {"matrix": share["cross_band"]["template_residual"], "verdict":
                     v.band_template_verdict(share["cross_band"]["template_residual"])}
    probes = {}
    for d in ("mlsae", "l1"):
        j = js(new(f"probe-templates-{d}") / "tables/probe_templates.json")
        if j:
            probes[d] = j
    key = "state_causal−prefix_pca_causal"
    out["P6"] = {"probes": probes, "verdict": v.probe_overall(
        {d: v.probe_verdict(j["contrasts"]["template_disjoint"][key]) for d, j in probes.items()})
        if len(probes) == 2 else "incomplete"}
    out["P7"] = {d: {k: g for k, g in j["gaps"].items() if k.endswith("/recorded")}
                 | {"arms": j["arms"]} for d in ("mlsae", "l1")
                 if (j := js(new(f"tmplsplit-{d}") / "tables/solver_budget.json"))}

    # --- Q, R, S ------------------------------------------------------------------------------
    cc = js(new("crossclass") / "tables/crossclass.json")
    if cc:
        out["Q1"] = {t: v.crossclass_verdict(cc[k]) | {"matrix": cc[k]} for t, k in (
            ("training intercept", "matrix"), ("intercept refit", "matrix_bias_refit"),
            ("intercept refit, latents shuffled", "matrix_bias_refit_shuffled"))}
    if share:
        t = share["class_transfer"]
        order = ("same class, all templates", "same class, other templates", "other class")
        out["Q2"] = {tag: {"cells": {k: t[k][tag] for k in order}}
                     | v.class_or_template_verdict(*(t[k][tag] for k in order))
                     for tag in ("r2", "r2_gain")}
        out["R"] = {}
        for x, s in share["sharing"].items():
            for tag in ("r256", "full"):
                r = {b: c[tag]["ratio"] for b, c in s["bands"].items()}
                out["R"][f"{x}/{tag}"] = {"ratios": r, "pooled": s["pooled_all_depths"][tag],
                                          "verdict": v.three_way("R", list(r.values()))}
    g = js(new("granger-reference") / "tables/granger_reference.json")
    if g:
        low = min(c for k, c in g["correlations"].items() if k.startswith("trained"))
        out["S"] = {**g, "verdict": v.reference_verdict(low, g["null2"])}

    # --- T, V, X ------------------------------------------------------------------------------
    reach = {d: j["rows"] for d in ("mlsae", "l1")
             if (j := js(new(f"reach-{d}") / "tables/causal_reach.json"))}
    rows = [r for rs in reach.values() for r in rs]
    out["T"] = {"rows": reach, "verdict": v.reach_verdict(
        [r["latent_drop"] for r in rows], [r["latent_drop_confident"] for r in rows
                                           if np.isfinite(r["latent_drop_confident"])])
                if len(reach) == 2 else "incomplete"}
    fits = {"mlsae": old("mlsae-s0"), "l1": old("l1-s0"), "untrained-l1": old("untrained-l1"),
            "gpt2-l1": old("gpt2-l1-lam1"), "gpt2-untrained-l1": old("gpt2-untrained-l1-lam1"),
            "scrambled-mlsae": new("scrambled-mlsae"), "scrambled-l1": new("scrambled-l1")}
    path = {}
    for n, folder in fits.items():
        ck = folder / "checkpoints/ssm_r32.pt"
        if not ck.exists():
            missing.append(str(ck.relative_to(ROOT)))
            continue
        m = load_ssm(ck)
        d = state_path_decay(m)
        path[n] = {"gap2_ratio": d["decay_gap2_over_gap1"], "tau": state_path_tau(d),
                   "gap1_norm": float(d["mean_fro"][0]),
                   "feedthrough_norm": m.operator_norms()["D"] / m.dims.n_layers ** 0.5}
    out["V"] = {"fits": path}
    if {"scrambled-mlsae", "scrambled-l1"} <= set(path):
        s = [path["scrambled-mlsae"], path["scrambled-l1"]]
        out["V"]["verdict"] = v.state_path_verdict([p["gap2_ratio"] for p in s],
                                                   [p["tau"] for p in s])
    lead = {}
    for n in ("p70", "p160", "gpt2", "qwen", "410"):
        first = old("clt-410-r32" if n == "410" else f"clt-{n}")
        f = js(first / "tables/baseline_clt.json")
        refits = [js(new(f"clt-{n}-i{s}") / "tables/baseline_clt.json") for s in (1, 2)]
        if not f or None in refits:
            continue
        lam = {r["model"]: r["lambda_reg"] for r in f["rows"]}
        gaps = [f["ssm_vs_clt_test_r2_gap"]]
        for s in (1, 2):                      # each family at the penalty its first fit chose
            grid = pd.read_csv(new(f"clt-{n}-i{s}") / "tables/lambda_grid.csv")
            r2 = {m: float(grid[(grid["model"] == m) & np.isclose(grid["lambda_reg"], lam[m])]
                           ["test_r2"].iloc[0]) for m in ("ssm", "clt_full")}
            gaps.append(r2["ssm"] - r2["clt_full"])
        lead[n] = {"gaps": gaps, **v.refit_lead_verdict(gaps)}
    out["X1"] = lead
    wide = js(new("per-layer-r312") / "tables/baseline_clt.json")
    if wide and base:
        a, b = wide["rows"][0]["test_r2"], next(r["test_r2"] for r in base["rows"]
                                                if r["model"] == "clt_full")
        out["X2"] = {"per_layer_r312": a, "lambda_reg": wide["rows"][0]["lambda_reg"],
                     "clt_r32": b, "verdict": v.same_size_verdict(a, b)}
    out["missing"] = sorted(set(missing))
    run.save_json("tables/summary.json", out)
    for k, o in out.items():
        if isinstance(o, dict):
            sub = {n: x["verdict"] for n, x in o.items() if isinstance(x, dict) and "verdict" in x}
            print(f"{k:12s} {o.get('verdict', '')} {sub or ''}")
    print("missing:", *(out["missing"] or ["nothing"]), sep="\n  ")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
