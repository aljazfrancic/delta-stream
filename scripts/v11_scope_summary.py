#!/usr/bin/env python3
"""v1.1, after the eleventh review: applies the frozen rows DD1 and DD2 and computes the rest.

* DD1: how specific a co-firing group is beside a random direction, and what the random group of
  the same total activation removes.
* DD2: the L1 results over a dictionary that has not seen the test prompts.
* Not under a rule: the writes exchanged at all positions, against sizes measured there and beyond
  source, target and distance; what the state's probe says about confidence; what counts as a
  correct answer in each network's prompts.

Rows, and what had been seen before: ``runs/v11-scope-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.v11_attribution import t_interval
from layer_dynamics.diagnostics.v11_margins import beyond_distance
from layer_dynamics.diagnostics.v11_reference import beyond_margins
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
GROUPS, L, M = "2026-12-22-v11f-group-", "2026-12-31-v11l-", "2026-12-31-v11m-summary"
SEEN = "2026-12-22-v11e-l1-s0"
STORES = {"410": "pythia-410m-deduped", "gpt2": "gpt2", "p160": "pythia-160m-deduped",
          "qwen": "Qwen/Qwen2-0.5B", "p70": "pythia-70m-deduped"}
NETS = ("410", "gpt2", "p160", "qwen")
SCORES = ("clt", "ssm", "lag", "unique")
ARMS = ("cofiring", "mass", "isotropic")


def js(run: str, name: str):
    return json.loads((ROOT / "runs" / run / "tables" / name).read_text())


def csv(run: str, name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "runs" / run / "tables" / name)


# --- DD1 -------------------------------------------------------------------------------------
def groups(new: dict, old: dict) -> dict:
    """One dictionary: the repeat against the recorded table, and the three arms at one size."""
    c, before = new["per_candidate"], old["per_candidate"]
    assert [x["feature"] for x in c] == [x["feature"] for x in before]
    keys = ("drop_top", "drop_random", "drop_normrand_iso", "drop_normrand_shaped",
            "drop_massmatched")
    i = new["ks"].index(new["mass_match_k"])

    def arm(name, key):
        return np.array([x["after"][name][key] for x in c])

    drop = {k: arm(k, "drop") for k in ARMS} | {"count": np.array([x["drop_random"][i]
                                                                   for x in c])}
    s = {k: arm(k, "own") - arm(k, "other") for k in ARMS}
    length = {k: arm("mass", k) / arm("cofiring", k) for k in ("length", "length_in_last_state")}
    return {
        "repeats": float(max(np.abs(np.subtract(x[k], y[k])).max() for k in keys
                             for x, y in zip(c, before, strict=True))),
        "size": new["mass_match_k"], "clean": float(np.mean([x["clean_prob"] for x in c])),
        "drop": {k: t_interval(x) for k, x in drop.items()},
        "mass_minus_cofiring": t_interval(drop["mass"] - drop["cofiring"])
        | {"positive": int((drop["mass"] > drop["cofiring"]).sum())},
        "n_features": {"mass": float(np.mean([x["massmatched_n_features"] for x in c])),
                       "active": float(np.mean([x["n_active"] for x in c]))},
        "share_of_cofiring_in_draw": float(np.mean([x["massmatched_share_of_top"] for x in c])),
        "cofiring_share_of_activation": dict(zip(map(str, new["ks"]), np.mean(
            [x["top_share_of_mass"] for x in c], 0).tolist(), strict=True)),
        "length_ratio": {k: t_interval(x) for k, x in length.items()},
        "own": {k: t_interval(arm(k, "own")) for k in ARMS},
        "other": {k: t_interval(arm(k, "other")) for k in ARMS},
        "specificity": {k: t_interval(x) for k, x in s.items()},
        "cofiring_minus_isotropic": t_interval(s["cofiring"] - s["isotropic"]),
        "cofiring_minus_mass": t_interval(s["cofiring"] - s["mass"]),
        "candidates": [{"feature": x["feature"], "class": x["top_class"],
                        **{f"{k}_{a}": x["after"][a][k] for a in ARMS
                           for k in ("drop", "own", "other")}} for x in c]}


# --- DD2 -------------------------------------------------------------------------------------
def unseen(prefix: str) -> dict:
    gaps, match = {}, {}
    for name, run in (("all prompts", SEEN), ("training prompts", f"{prefix}l1-unseen-s0")):
        o = js(run, "solver_budget.json")
        gaps[name] = {g: o["gaps"][f"{g}/recorded"]["answer"] for g in ("rank_matched",
                                                                       "param_matched")}
        ex = o["gaps"]
        gaps[name]["r2"] = {"ssm": ex["rank_matched/recorded"]["example"]["r2_a"],
                            "rank_32": ex["rank_matched/recorded"]["example"]["r2_b"],
                            "rank_64": ex["param_matched/recorded"]["example"]["r2_b"]}
    match = js(f"{prefix}l1-unseen-gauge", "gauge_stability.json")["summary"]
    g = gaps["training prompts"]
    return {"gaps": gaps, "refits": match, "row": v.unseen_prompts_verdict(
        g["rank_matched"], g["param_matched"], match["raw_D_match@0.7"])}


# --- writes exchanged at all positions -------------------------------------------------------
def all_positions(net: str, prefix: str) -> dict:
    t = csv(M, f"pairs_{net}.csv")
    var = csv(M, f"layers_{net}.csv")["write"].to_numpy()
    layers = csv(f"{L}effects-{net}", "layers.csv")
    size = csv(f"{prefix}positions-{net}", "sizes.csv")
    q, o = size["query"].to_numpy(), size["others"].to_numpy()
    elsewhere = (layers["context"] / layers["pair"]).to_numpy()
    ways = {"sizes at the query token": v.without_size(var, distance=True),
            "source at the query and elsewhere": v.without_sizes([q, o], [q], distance=True),
            "source summed": v.without_sizes([q + o], [q], distance=True),
            "source and target at the query and elsewhere": v.without_sizes(
                [q, o], [q, o], distance=True),
            "source at both, target and what it reads elsewhere": v.without_sizes(
                [q, o], [q, elsewhere], distance=True),
            "source, target and distance": beyond_margins}
    out: dict = {"others_over_query": [float(x) for x in np.percentile(o / q, [0, 50, 100])],
                 "scores": {}}
    for k in SCORES:
        a = t[t[k].notna()]
        s, g, y = (a[c].to_numpy() for c in ("source", "target", "all"))
        out["scores"][k] = {w: v.two_intervals(a[k], y, s, g, f) for w, f in ways.items()}
    a = t[t["clt"].notna()]
    s, g, y = (a[c].to_numpy() for c in ("source", "target", "all"))
    ratio = {"query token": var[s] / var[g], "summed": (q + o)[s] / q[g], "distance": s - g}
    out["agreement"] = {k: float(stats.spearmanr(x, y)[0]) for k, x in ratio.items()}
    out["variance_left"] = {ref: {w: v.left(a[ref], s, g, ways[w]) for w in (
        "sizes at the query token", "source at the query and elsewhere",
        "source, target and distance")} for ref in ("query", "all")}
    return out


def beyond(net: str) -> dict:
    """Both intervals for the statistics that had been given with one: distance alone taken out,
    and source, target and distance, for every reference."""
    t = csv(M, f"pairs_{net}.csv")
    var, state = (csv(M, f"layers_{net}.csv")[k].to_numpy() for k in ("write", "state"))
    out: dict = {}
    for name, f in (("distance", beyond_distance), ("source, target and distance",
                                                    beyond_margins)):
        for ref in ("query", "entering", "all", "total"):
            cell = out.setdefault(name, {}).setdefault(ref, {})
            for k in SCORES:
                a = t[t[k].notna()]
                cell[k] = v.two_intervals(a[k], a[ref], a["source"], a["target"], f)
            a = t[t["clt"].notna()]
            s, g = a["source"].to_numpy(), a["target"].to_numpy()
            size = (state if ref == "entering" else var)[s] / var[g]
            if name == "distance":                             # margins take the ratio out
                cell["ratio of sizes"] = v.two_intervals(size, a[ref], s, g, f)
    return out


def one_lag(run_name: str = M) -> dict:
    """The regressions beyond source, target and distance on Pythia-410m: what they rest on."""
    t = csv(run_name, "pairs_410.csv")
    s, g = t["source"].to_numpy(), t["target"].to_numpy()
    subsets = {"without source 0": s > 0, "at least 2 apart": g - s >= 2,
               "at least 3 apart": g - s >= 3, "without targets 15 to 18": (g < 15) | (g > 18),
               "targets below 17": g < 17}
    out = {}
    for k in ("lag", "unique"):
        x, y = t[k].to_numpy(), t["all"].to_numpy()
        without = v.leave_one_layer_out(x, y, s, g, beyond_margins)
        out[k] = {"without_one_layer": {"min": min(without.values()), "at": min(
            without, key=without.get), "max": max(without.values())},
            **{n: v.two_intervals(x[i], y[i], s[i], g[i], beyond_margins)
               for n, i in subsets.items()}}
    un = csv(run_name, "pairs_410-untrained.csv")
    out["untrained"] = {}
    for k in SCORES:
        a = un[un[k].notna()]
        out["untrained"][k] = v.two_intervals(a[k], a["all"], a["source"], a["target"],
                                              beyond_margins)
    return out


def confidence() -> dict:
    """R² of the log-odds of the model's top token, read off the recorded probes of the corrected
    fits: mean over layers 8 to 15. Version 1.0 mentioned this, v1.1 had stopped to."""
    arms = ("state_causal", "prefix_pca_causal", "feed_prev_causal", "resid_pca")
    out = {}
    for d in ("mlsae", "l1"):
        r = js(f"2026-12-22-v11f-probe-{d}", "state_probe_causal.json")["conf_logit_r2"]
        out[d] = {a: float(np.mean(r[a][8:16])) for a in arms}
    return out


# --- prompts ---------------------------------------------------------------------------------
def prompts(net: str) -> dict:
    """A prompt is kept if the first token of its object is the top-1 token. How often is that the
    whole object, and how many candidates does the network answer at all?"""
    d = ROOT / "data" / STORES[net]
    kept, asked = (pd.read_parquet(d / f) for f in ("filtered_triples.parquet",
                                                    "scored_candidates_counterfact.parquet"))
    right = asked["correct"].to_numpy()
    key = ["prompt", "object"]
    ok = kept.merge(asked[[*key, "correct"]].drop_duplicates(key), on=key, how="left")["correct"]
    part = (kept["top1_token"] != kept["object"]).to_numpy()
    return {"kept": len(kept), "answered_correctly": int(ok.sum()),
            "first_piece_only": int((part & ok.to_numpy(bool)).sum()),
            "candidates": len(asked), "correct": int(right.sum()),
            "correct_above": {str(p): int((right & (asked["top1_prob"] > p)).sum())
                              for p in (0.1, 0.3)},
            "classes": kept["relation_class"].value_counts().to_dict(),
            "commonest_tokens": kept["top1_token"].value_counts().head(4).to_dict()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11n")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    prefix = f"{args.date}-{args.tag}-"
    name = "distributed_control.json"
    dd1 = {d: groups(js(f"{prefix}group-{d}", name), js(f"{GROUPS}{d}", name))
           for d in ("mlsae", "l1")}
    row = v.specific_verdict({d: c["cofiring_minus_isotropic"] for d, c in dd1.items()})
    longer = {d: c["length_ratio"]["length"]["mean"] > 1.1 for d, c in dd1.items()}
    out = {"DD1": {"row": row, "mass_group_is_longer": longer, **dd1}, "DD2": unseen(prefix),
           "all_positions": {n: all_positions(n, prefix) for n in NETS}, "one_lag": one_lag(),
           "probe_of_confidence": confidence(), "beyond": {n: beyond(n) for n in NETS},
           "prompts": {n: prompts(n) for n in STORES}}
    run.save_json("tables/summary.json", out)
    run.log(f"DD1: {row}; same activation, longer vector: {longer}; recorded drops repeat to "
            f"{max(c['repeats'] for c in dd1.values()):.1e}")
    run.log(f"DD2: {out['DD2']['row']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
