#!/usr/bin/env python3
"""v1.1, after the twelfth review: applies the frozen rows EE1 and EE2 and computes the rest.

* EE1: random features of the same activation beside a co-firing group, lengths made equal.
* EE2: the state's probe beside PCA of its codes and the per-layer projection, for the five most
  likely answers, the model's confidence and the relation class.
* Not under a rule: how well the sizes of the writes predict the effects when the write is
  exchanged at all positions, or at the other positions only.

Rows, and what had been seen before: ``runs/v11-length-checks/memo.md``.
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
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_attribution import t_interval
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
L, M, N = "2026-12-31-v11l-", "2026-12-31-v11m-summary", "2026-12-31-v11n-"
NETS = ("410", "gpt2", "p160", "qwen")
SCORES = ("clt", "ssm", "lag", "unique")
DICTIONARIES = ("mlsae", "l1")
# (rescaled or recorded vector, the group it is compared with)
PAIRS = {"as drawn": ("mass", "cofiring"), "shortened": ("mass_shortened", "cofiring"),
         "lengthened": ("mass", "cofiring_lengthened"),
         "equal per layer": ("mass_equal_per_layer", "cofiring"),
         "isotropic": ("isotropic", "cofiring"),
         "isotropic of the longer length": ("isotropic_of_mass_length", "mass")}


def path(run: str, name: str) -> Path:
    return ROOT / "runs" / run / "tables" / name


def csv(run: str, name: str) -> pd.DataFrame:
    return pd.read_csv(path(run, name))


# --- EE1 -------------------------------------------------------------------------------------
def equal_length(o: dict) -> dict:
    c = o["candidates"]

    def arm(name: str, key: str) -> np.ndarray:
        a = [x["after"][name] for x in c]
        return np.array([x["own"] - x["other"] if key == "specificity" else x[key] for x in a])

    keys = ("drop", "own", "other", "specificity", "length")
    differ = {q: {n: t_interval(arm(a, q) - arm(b, q))
                  | {"positive": int((arm(a, q) > arm(b, q)).sum())}
                  for n, (a, b) in PAIRS.items()} for q in ("drop", "specificity")}
    left = {n: differ["drop"][n]["mean"] / differ["drop"]["as drawn"]["mean"]
            for n in ("shortened", "lengthened", "equal per layer")}
    return {"recorded_repeat_to": o["largest_difference"], "difference": differ,
            "share_of_difference_left": left,
            "vectors": {n: {q: t_interval(arm(n, q)) for q in keys} for n in c[0]["after"]}}


# --- EE2 -------------------------------------------------------------------------------------
def readouts(run: str) -> dict:
    """State minus each other arm, mean over the probed layers, answers resampled."""
    out: dict = {}
    with np.load(path(run, "readouts.npz")) as z:
        who, one = z["answers"], np.ones(len(z["answers"]))
        n_layers = len(z["layers"])
        for other in ("prefix_pca_causal", "feed_prev_causal"):
            cell = out[f"state - {other}"] = {}
            for q in ("top1", "top5", "relation"):
                d = z[f"{q}_state_causal"].mean(1) - z[f"{q}_{other}"].mean(1)
                cell[q] = cluster_ratio_ci(d, one, who)
            less = (z[f"confidence_res_{other}"] - z["confidence_res_state_causal"]).sum(1)
            cell["confidence"] = cluster_ratio_ci(less, n_layers * z["confidence_tot"], who)
    return out | json.loads(path(run, "readouts.json").read_text())


def raw_stream(dictionary: str) -> dict:
    """Depth-causal state minus PCA of the raw stream, off the recorded probes, layers 8 to 15.
    The paper gave these two with prompts resampled, and everything beside them with answers."""
    who = pd.read_parquet(ROOT / "data/pythia-410m-deduped/filtered_triples.parquet")["object"]
    with np.load(path(f"2026-12-22-v11f-probe-{dictionary}", "probe_correct_test.npz")) as z:
        d = (z["obj_state_causal"].astype(float) - z["obj_resid_pca"])[:, 8:16].mean(1)
        return cluster_ratio_ci(d, np.ones(len(d)), who.astype(str).to_numpy()[z["test_idx"]])


# --- writes exchanged at all positions -------------------------------------------------------
def positions(net: str) -> dict:
    """What ranks the effects of a write exchanged at the query token, at the other positions, and
    at all of them. Sizes are those of the write there, over that of the target's update."""
    t, size = csv(M, f"pairs_{net}.csv"), csv(f"{N}positions-{net}", "sizes.csv")
    raw, pair = csv(f"{L}effects-{net}", "pairs.csv"), csv(f"{L}effects-{net}", "layers.csv")[
        "pair"].to_numpy()
    raw = raw.assign(elsewhere=raw["others"] / pair[raw["target"]])
    t = t.merge(raw[["source", "target", "elsewhere"]], on=["source", "target"], validate="1:1")
    q, o = size["query"].to_numpy(), size["others"].to_numpy()
    a = t[t["clt"].notna()]
    s, g = a["source"].to_numpy(), a["target"].to_numpy()
    base = {"query": v.size_ratio(q, s, g), "elsewhere": v.size_ratio(q, s, g, o),
            "summed": v.size_ratio(q, s, g, q + o), "distance": (s - g).astype(float)}
    named = base | {k: a[k].to_numpy() for k in ("clt", "ssm")}
    of = {"query": "query", "elsewhere": "elsewhere", "all": "summed"}      # size that belongs
    effects: dict = {}
    for ref, own in of.items():
        y = a[ref].to_numpy()
        cell = {"median": float(np.median(y)),
                "agreement": {k: float(stats.spearmanr(x, y)[0]) for k, x in named.items()},
                "within_target": {k: v.within_target(x, y, g) for k, x in named.items()},
                "response_spread": v.spread(y / base[own])}
        cell["agreement"] |= {k: float(stats.spearmanr(t[k], t[ref])[0]) for k in SCORES[2:]}
        effects[ref] = cell
    y = a["all"].to_numpy()
    leads = {f"{x} - {z}": v.lead(named[x], named[z], y, g)
             for x, z in (("summed", "distance"), ("summed", "query"), ("query", "distance"),
                          ("clt", "summed"), ("ssm", "summed"), ("clt", "query"))}
    ts, tg = t["source"].to_numpy(), t["target"].to_numpy()
    whole = v.size_ratio(q, ts, tg, q + o)
    leads |= {f"{k} - summed": v.lead(t[k], whole, t["all"], tg) for k in SCORES[2:]}
    return {"n_pairs": len(a), "effects": effects, "leads_at_all_positions": leads,
            "elsewhere_over_query_effect": float(np.median(a["elsewhere"] / a["query"])),
            "sum_over_all": float(np.median((a["elsewhere"] + a["query"]) / a["all"]))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11o")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    prefix = f"{args.date}-{args.tag}-"
    ee1 = {d: equal_length(json.loads(path(f"{prefix}length-{d}", "equal_length.json").read_text()))
           for d in DICTIONARIES}
    ee2 = {d: readouts(f"{prefix}readouts-{d}") for d in DICTIONARIES}

    def leads(other: str, q: str) -> dict:
        return {d: c[f"state - {other}"][q] for d, c in ee2.items()}

    pca, projection = "prefix_pca_causal", "feed_prev_causal"
    rows = {"EE1": v.equal_length_verdict(ee1["mlsae"]["difference"]["specificity"]["shortened"]),
            "EE2a five most likely": v.first_ranks_verdict(leads(pca, "top5")),
            "EE2b confidence, PCA": v.readout_verdict(leads(pca, "confidence")),
            "EE2c confidence, projection": v.readout_verdict(leads(projection, "confidence")),
            "EE2d relation class, PCA": v.readout_verdict(leads(pca, "relation"))}
    run.save_json("tables/summary.json", {"rows": rows, "EE1": ee1, "EE2": ee2,
                                          "state - raw stream": {d: raw_stream(d)
                                                                 for d in DICTIONARIES},
                                          "positions": {n: positions(n) for n in NETS}})
    for k, r in rows.items():
        run.log(f"{k}: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
