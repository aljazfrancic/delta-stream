#!/usr/bin/env python3
"""v1.1 checks AA1–AA6, summary — read every run of the round and apply the frozen verdict rows.

Reads only saved tables. Missing runs are listed, not guessed; a row whose cells are not all there
gets no verdict. Rows and thresholds: ``runs/v11-alignment-checks/memo.md`` and
``layer_dynamics.diagnostics.v11_alignment``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_alignment as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_reference import adjusted_correlation, beyond_margins
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
Y, Z = "2026-12-29-v11i-", "2026-12-30-v11j-"
DATA = {"410": "pythia-410m-deduped", "gpt2": "gpt2"}
TRAINED = ("410", "gpt2", "p160", "qwen")
NEW = ("p160", "qwen")                                     # networks not measured before this round
SCORES = ("clt", "ssm")
# refits of recorded fits: (new run, recorded run, arm, penalty)
GATES = (("clt-410-s0", f"{Z}pairs-410", "clt_full", 3.0),
         ("one-410-s0", f"{Y}one-410-i1", "per_layer_packed", 1.0),
         ("two-410-s0", f"{Z}two-410", "per_layer_packed", 1.0),
         ("clt-gpt2-s0", f"{Z}pairs-gpt2", "clt_full", 3.0),
         ("one-gpt2-s0", f"{Y}one-gpt2-i1", "per_layer_packed", 3.0),
         ("two-gpt2-s0", f"{Z}two-gpt2", "per_layer_packed", 3.0))


def find(name: str, table: str, prefix: str) -> Path | None:
    p = ROOT / "runs" / (name if name[:4] == "2026" else prefix + name) / "tables" / table
    return p if p.exists() else None


def maps(net: str, prefix: str) -> tuple[pd.DataFrame, dict, dict] | None:
    """Every comparison of one network's maps (AA1, AA2, AA7); one process per network."""
    runs = {("410", "clt"): (f"{Z}pairs-410", "pairs-410-clt-i1", "pairs-410-clt-i2"),
            ("410", "ssm"): (f"{Z}pairs-410-ssm", "pairs-410-ssm-i1", "pairs-410-ssm-i2"),
            **{("gpt2", m): (f"{Z}pairs-gpt2", "pairs-gpt2-i1", "pairs-gpt2-i2") for m in SCORES},
            **{("qwen", m): tuple(f"pairs-qwen-i{i}" for i in range(3)) for m in SCORES},
            **{("p160", m): tuple(f"pairs-p160-{m}-i{i}" for i in range(3)) for m in SCORES}}

    def path(name: str, table: str) -> Path | None:
        return find(name, table, prefix)

    pre = "" if net in NEW else Z
    e, s = path(f"{pre}effects-{net}", "pairs.csv"), path(f"{pre}scores-{net}",
                                                          "pair_scores.csv")
    if e is None or s is None:
        return None
    layers = pd.read_csv(e.parent / "layers.csv")
    t, pair = pd.read_csv(e), layers["pair"].to_numpy()
    refs = ("query", "total", "all", "query_half0", "query_half1")
    for k in refs:
        t[k] /= pair[t["target"]]
    t = t.merge(pd.read_csv(s)[["source", "target", "lag", "unique"]], on=["source", "target"],
                validate="1:1")
    for m in SCORES:
        tabs = [path(r, "pair_contributions.csv") for r in runs[net, m]]
        if any(p is None for p in tabs):
            return None
        fits = [pd.read_csv(p).query(f"model == '{'clt_full' if m == 'clt' else m}'")
                [["source", "target", "share"]] for p in tabs]
        for i, f in enumerate(fits):
            t = t.merge(f.rename(columns={"share": f"{m}_raw{i}"}), on=["source", "target"],
                        how="left", validate="1:1")
            t = t.merge(v.align(f).rename(columns={"share": f"{m}{i}"}),
                        on=["source", "target"], how="left", validate="1:1")
        t[m] = t[[f"{m}{i}" for i in range(3)]].mean(axis=1, skipna=False)
        t[f"{m}_unaligned"] = t[[f"{m}_raw{i}" for i in range(3)]].mean(axis=1, skipna=False)
    a = t[t["clt"].notna()]
    cell: dict = {"n_pairs": len(a), "aligned": {}, "beyond": {}, "single_fits": {}}
    for m in SCORES:
        cell["aligned"][m] = {r: v.against_distance(a[m], a[r], a["source"], a["target"])
                              for r in ("query", "total", "all")}
        cell["beyond"][m] = {r: adjusted_correlation(a[m], a[r], a["source"], a["target"])
                             for r in ("query", "total", "all")}
        cell["single_fits"][m] = [v.against_distance(a[f"{m}{i}"], a["query"], a["source"],
                                                     a["target"], n_boot=500)["difference"]
                                  for i in range(3)]
    cell["unaligned"] = {m: v.against_distance(t[f"{m}_unaligned"], t["query"], t["source"],
                                               t["target"]) for m in SCORES}
    w = t[t["source"] > 0]
    cell["unaligned_without_source_0"] = {
        m: v.against_distance(w[f"{m}_unaligned"], w["query"], w["source"], w["target"])
        for m in SCORES}
    cell["regressions"] = {m: v.against_distance(t[m], t["query"], t["source"], t["target"])
                           for m in ("lag", "unique")}
    cell["regressions_beyond"] = {m: {r: adjusted_correlation(t[m], t[r], t["source"], t["target"])
                                      for r in ("query", "total", "all")}
                                  for m in ("lag", "unique")}
    # what source, target and distance leave of the ranked map, and its medians by distance
    ranks = stats.norm.ppf((stats.rankdata(t["query"]) - 0.5) / len(t))
    cell["left_beyond_margins"] = float(np.var(beyond_margins(
        *(t[k].to_numpy() for k in ("query", "source", "target")))) / np.var(ranks))
    by_lag = t.groupby(t["target"] - t["source"])["query"].median()
    cell["median_by_distance"] = {int(k): float(x) for k, x in by_lag.items()}
    cell["halves"] = adjusted_correlation(a["query_half0"], a["query_half1"], a["source"],
                                          a["target"])
    total = t.groupby("target")["query"].sum()             # AA7: no share of a variance
    state = (layers["state"] / layers["pair"]).to_numpy()
    cell["sum_over_sources"] = {
        "largest": float(total.max()), "at": int(total.idxmax()),
        "above_1": int((total > 1).sum()), "targets": len(total),
        "whole_state_there": float(state[total.idxmax()])}
    repro = {m: v.reproducibility([a[f"{m}{i}"].to_numpy() for i in range(3)], a["source"],
                                  a["target"]) for m in SCORES}
    return t, cell, repro


def untrained() -> dict | None:
    """The recorded transcoder fit of the untrained 410m, aligned as in AA1 (one fit, no row)."""
    e = find(f"{Z}effects-410-untrained", "pairs.csv", "")
    p = find(f"{Z}pairs-410-untrained", "pair_contributions.csv", "")
    if e is None or p is None:
        return None
    t, pair = pd.read_csv(e), pd.read_csv(e.parent / "layers.csv")["pair"].to_numpy()
    t["query"] /= pair[t["target"]]
    f = v.align(pd.read_csv(p).query("model == 'clt_full'")[["source", "target", "share"]])
    a = t.merge(f, on=["source", "target"], validate="1:1")
    return {"aligned": v.against_distance(a["share"], a["query"], a["source"], a["target"]),
            "beyond": adjusted_correlation(a["share"], a["query"], a["source"], a["target"])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11k")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []
    prefix = f"{args.date}-{args.tag}-"

    def path(name: str, table: str) -> Path | None:
        p = find(name, table, prefix)
        if p is None:
            missing.append(f"{name}/{table}")
        return p

    def fit(name: str) -> dict | None:
        p, j = path(name, "per_example_ss.npz"), path(name, "baseline_clt.json")
        if p is None or j is None:
            return None
        row, = json.loads(j.read_text())["rows"]
        with np.load(p) as z:
            arm = row["model"]
            got = {"res": z[f"ss_res_{arm}"].astype(float), "tot": z["ss_tot"].astype(float),
                   "idx": z["test_idx"], "r2": row["test_r2"], "penalty": row["lambda_reg"],
                   "n_params": row["n_params"]}
            if f"layer_ss_{arm}" in z:
                got |= {"layers": z[f"layer_ss_{arm}"], "layers_tot": z["layer_ss_tot"]}
        return got

    def groups(net: str, column: str, idx) -> np.ndarray:
        t = pd.read_parquet(ROOT / "data" / DATA[net] / "filtered_triples.parquet")
        return t[column].astype(str).to_numpy()[idx]

    def lead(a: dict, b: dict, g) -> dict:                     # R² of a minus R² of b
        np.testing.assert_array_equal(a["idx"], b["idx"])
        c = cluster_ratio_ci(b["res"] - a["res"], a["tot"], g)
        return {k: c[k] for k in ("value", "ci_lo", "ci_hi", "n_clusters", "kish_n")}

    out: dict = {}

    # --- refits against what was recorded -------------------------------------------------------
    gates = {}
    for name, rec, arm, lam in GATES:
        f, p = fit(name), path(rec, "baseline_clt.json")
        if f and p:
            old = next(r for r in json.loads(p.read_text())["rows"] if r["model"] == arm)
            gates[name] = {"penalty": f["penalty"], "recorded_penalty": lam, "r2": f["r2"],
                           "recorded_r2": old["test_r2"],
                           "ok": f["penalty"] != lam or abs(f["r2"] - old["test_r2"]) <= 2e-3}
    out["gates"] = gates

    # --- AA1, AA2: the maps -----------------------------------------------------------------------
    aa1: dict = {"cells": {}}
    aa2: dict = {"cells": {}}
    with ProcessPoolExecutor(len(TRAINED)) as pool:
        for net, got in zip(TRAINED, pool.map(maps, TRAINED, [prefix] * len(TRAINED)), strict=True):
            if got is None:
                missing.append(f"maps, scores or effects of {net}")
                continue
            t, aa1["cells"][net], aa2["cells"][net] = got
            t.to_csv(run.path(f"tables/pairs_{net}.csv"), index=False)
    if set(aa1["cells"]) == set(TRAINED):
        c = aa1["cells"]
        aa1["verdict"] = {m: v.distance_verdict({n: c[n]["aligned"][m]["query"] for n in TRAINED})
                          for m in SCORES}
        aa1["verdict_beyond"] = {m: v.beyond_verdict({n: c[n]["beyond"][m]["query"]["adjusted"]
                                                      for n in TRAINED}) for m in SCORES}
        aa2["verdict"] = {m: v.reproducible_verdict({n: aa2["cells"][n][m]["adjusted"]
                                                     for n in TRAINED}) for m in SCORES}
    aa1["untrained_410"] = untrained()
    out["AA1"], out["AA2"] = aa1, aa2

    # --- AA3, AA4, AA6: the transcoder at equal size --------------------------------------------
    aa3: dict = {"cells": {}, "share": {}}
    aa4: dict = {"cells": {}}
    aa6: dict = {"cells": {}}
    for net in DATA:
        f = {k: fit(k.replace("NET", net)) for k in (
            "clt-NET-s0", "one-NET-s0", "two-NET-s0", "clt-NET-s1", "one-NET-s1", "two-NET-s1",
            "clt-NET-s2", "one-NET-s2", "clt-NET-swap", "one-NET-swap", "clt-NET-both",
            "one-NET-both")}
        f = {k.replace("-NET", ""): x for k, x in f.items()}

        def ans(x, net=net):
            return groups(net, "object", x["idx"])

        splits = [(f[f"clt-s{s}"], f[f"one-s{s}"]) for s in range(3)]
        if all(a and b for a, b in splits):
            aa3["cells"][net] = [lead(a, b, ans(a)) | {"clt": a["r2"], "one": b["r2"]}
                                 for a, b in splits]
        for s in (0, 1):
            c, o, w = (f[f"{k}-s{s}"] for k in ("clt", "one", "two"))
            if c and o and w:
                aa3["share"].setdefault(net, {})[f"split {s}"] = v.recovered_share(
                    o["res"], w["res"], c["res"], ans(c)) | {
                        "two": w["r2"], "clt_minus_two": lead(c, w, ans(c))}
        c, o, w = f["clt-s0"], f["one-s0"], f["two-s0"]
        cs, os, cb, ob = f["clt-swap"], f["one-swap"], f["clt-both"], f["one-both"]
        if all((c, o, w, cs, os, cb, ob)):
            g = ans(c)
            aa4["cells"][net] = {
                "share": v.recovered_share(o["res"], w["res"], c["res"], g),
                "share_swapped": v.recovered_share(os["res"], w["res"], cs["res"], g),
                "lead": lead(c, o, g), "lead_swapped": lead(cs, os, g),
                "lead_both": lead(cb, ob, g), "clt_minus_two": lead(c, w, g),
                "clt_swapped_minus_two": lead(cs, w, g),
                **{q: {k: x[q] for k, x in f.items() if x} for q in ("r2", "penalty", "n_params")}}
        if c and o and w:
            keep = slice(1, None) if net == "410" else slice(None)       # no codes at layer 0
            aa6["cells"][net] = {
                k: v.layer_lead(*(x[:, keep] for x in (a["layers"], b["layers"], c["layers_tot"])),
                                ans(c))
                for k, (a, b) in {"clt over one": (c, o), "two over one": (w, o),
                                  "clt over two": (c, w)}.items()}
            for t in aa6["cells"][net].values():               # where the pooled lead comes from
                t["last_layers"] = float(sum(t["of_pooled"][-(7 if net == "410" else 2):]))
    if len(aa3["cells"]) == 2:
        aa3["verdict"] = v.every_verdict([c for t in aa3["cells"].values() for c in t],
                                         "holds over splits", "not over splits")
    if len(aa4["cells"]) == 2:
        c = aa4["cells"]
        aa4["verdict"] = v.order_verdict(
            {n: (c[n]["share"]["value"], c[n]["share_swapped"]["value"]) for n in c})
        aa4["kept"] = {n: c[n]["lead_both"]["value"] / c[n]["lead"]["value"] for n in c}
        aa4["verdict_both"] = v.enriched_verdict(aa4["kept"])
    if len(aa6["cells"]) == 2:
        aa6["verdict"] = v.layers_verdict([c["clt over one"] for c in aa6["cells"].values()])
    out |= {"AA3": aa3, "AA4": aa4}

    # --- AA5: templates resampled ---------------------------------------------------------------
    aa5: dict = {}
    two = fit(f"{Z}two-410-tmpl")
    cells = [(fit(f"{Y}tmpl-clt"), fit(f"{Y}tmpl-one")),
             *((fit(f"tmpl-clt-s{s}"), fit(f"tmpl-one-s{s}")) for s in (1, 2))]
    if two and all(a and b for a, b in cells):
        clt = cells[0][0]
        aa5["splits"] = [lead(a, b, groups("410", "relation_template", a["idx"])) for a, b in cells]
        # a template can be held out in more than one split, so it is the unit over all three
        every = {k: np.concatenate([a[k] for a, _ in cells]) for k in ("tot", "idx")}
        c = cluster_ratio_ci(np.concatenate([b["res"] - a["res"] for a, b in cells]), every["tot"],
                             groups("410", "relation_template", every["idx"]))
        aa5["pooled"] = {k: c[k] for k in ("value", "ci_lo", "ci_hi", "n_clusters", "kish_n")}
        aa5["clt_minus_two"] = {k: lead(clt, two, groups("410", col, clt["idx"]))
                                for k, col in (("templates", "relation_template"),
                                               ("answers", "object"))}
        aa5["verdict"] = v.every_verdict([aa5["pooled"]], "holds on new templates",
                                         "not shown on new templates")
        aa5["verdict_two"] = ("stands" if v.side(aa5["clt_minus_two"]["templates"]) == "behind"
                              else "withdrawn")
    # every other interval the paper gives on a template-disjoint split, templates resampled
    aa5["rank_32_and_64"] = {}
    for d in ("mlsae", "l1"):
        p = path(f"2026-12-29-v11h-tmplsplit-{d}", "ss_by_layer.npz")
        if p:
            with np.load(p, allow_pickle=True) as z:
                g, tot = groups("410", "relation_template", z["test_idx"]), z["ss_tot"].sum(1)
                ssm = z["ssm_r32__recorded"].sum(1)
                aa5["rank_32_and_64"][d] = {b: cluster_ratio_ci(
                    z[f"{b}__recorded"].sum(1) - ssm, tot, g) for b in ("base_r32", "base_r64")}
    aa5["probe"] = {}
    for d in ("mlsae", "l1"):
        p = path(f"probe-templates-{d}", "probe_templates.json")
        if p:
            aa5["probe"][d] = json.loads(p.read_text())["by_template"]["template_disjoint"]
    out |= {"AA5": aa5, "AA6": aa6, "missing": sorted(set(missing))}

    run.save_json("tables/summary.json", out)
    for k, t in out.items():
        if isinstance(t, dict) and k != "gates":
            rows = {x: y for x, y in t.items() if x.startswith("verdict")}
            run.log(f"{k}: {rows or 'incomplete'}")
    run.log(f"gates: { {k: g['ok'] for k, g in gates.items()} }")
    run.log(f"missing: {out['missing']}")
    return 0 if all(g["ok"] for g in gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
