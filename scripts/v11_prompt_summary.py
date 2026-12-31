#!/usr/bin/env python3
"""v1.1, after the thirteenth review: applies the frozen rows of check FF1 and computes the rest.

* FF1: the group ablations of four SSM fits over distinct prompts, answers and templates resampled.
* Not under a rule, seen by the review before: the state's lead over PCA of its codes, split by
  what the prompt's template gives; the sizes of writes exchanged at all positions, with one weight
  per network for the positions other than the query token.
* Not under a rule: how many distinct prompts stand behind the candidates of the two screens.

Rows, and what had been seen before: ``runs/v11-prompt-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.causal import top_and_control_examples
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_prompts as pr
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.bootstrap import kish_n
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
L, M, N = "2026-12-31-v11l-", "2026-12-31-v11m-summary", "2026-12-31-v11n-"
PROBES = "2026-12-31-v11o-readouts-"
NETS = ("410", "gpt2", "p160", "qwen")
SCORES = ("clt", "ssm", "lag", "unique")
DICTIONARIES = ("mlsae", "l1")
FITS = ("mlsae", "l1", "mlsae-v10", "l1-v10")
SCREENS = {"always on": "2026-12-22-v11f-causal-", "varying": "2026-12-29-v11i-causal-varying-"}


def path(run: str, name: str) -> Path:
    return ROOT / "runs" / run / "tables" / name


def csv(run: str, name: str) -> pd.DataFrame:
    return pd.read_csv(path(run, name))


def triples() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data/pythia-410m-deduped/filtered_triples.parquet")


# --- FF1 -------------------------------------------------------------------------------------
def groups(p: pd.DataFrame, meta: dict, who: pd.DataFrame) -> dict:
    """Everything the paper says about one fit's groups. ``p``: a row per distinct prompt."""
    a, t = (who[k].astype(str).to_numpy()[p["prompt"]] for k in ("object", "relation_template"))

    def over(x) -> dict:
        return pr.over_prompts(np.asarray(x, float), a, t)

    ks = meta["sizes"]
    arms = ("cofiring", "random", "isotropic", "shaped")
    drop = {n: {k: over(p[f"{n}_{k}"]) for k in ks} for n in arms}
    first = pr.first_size(ks, [drop["cofiring"][k]["value"] for k in ks])
    minus = {n: {k: over(p[f"cofiring_{k}"] - p[f"{n}_{k}"]) for k in ks} for n in arms[1:]}
    vectors = [c[:-5] for c in p.columns if c.endswith("_drop")]
    special = {n: p[f"{n}_own"] - p[f"{n}_other"] for n in vectors}
    pairs = {"as drawn": ("mass", "cofiring"), "shortened": ("mass_shortened", "cofiring"),
             "lengthened": ("mass", "cofiring_lengthened"),
             "equal per layer": ("mass_equal_per_layer", "cofiring"),
             "isotropic of its length": ("isotropic_of_mass_length", "mass")}
    alike = {k: {"drop": over(p[f"{x}_drop"] - p[f"{y}_drop"]),
                 "specificity": over(special[x] - special[y])} for k, (x, y) in pairs.items()}
    return {
        "n_prompts": len(p), "n_rows": int(p["times"].sum()), "clean": over(p["clean"]),
        "largest_difference": meta["largest_difference"], "drop": drop, "first_size": first,
        "cofiring_minus": minus,
        "isotropic_over_cofiring": drop["isotropic"][first]["value"]
        / drop["cofiring"][first]["value"] if first else None,
        "vectors": {n: {"drop": over(p[f"{n}_drop"]), "own": over(p[f"{n}_own"]),
                        "other": over(p[f"{n}_other"]), "specificity": over(special[n]),
                        "length": float(p[f"{n}_length"].mean())} for n in vectors},
        "length_ratio": over(p["mass_length"] / p["cofiring_length"]),
        "same_activation_minus_cofiring": alike,
        "share_of_difference_left": {k: alike[k]["drop"]["value"] / alike["as drawn"]["drop"][
            "value"] for k in ("shortened", "lengthened", "equal per layer")},
        "cofiring_minus_isotropic_specificity": over(special["cofiring"] - special["isotropic"]),
        # described only: the prompts of one candidate at a time
        "specificity_by_candidate": {str(c["feature"]): {
            n: float(x[p["prompt"].isin(c["prompts"])].mean()) for n, x in special.items()}
            for c in meta["candidates"]}}


def overlap(prompts: list[list[int]], who: pd.DataFrame) -> dict:
    """How far choices of a hundred prompts are the same prompts."""
    s = [set(x) for x in prompts]
    n = np.array([[len(x & y) for y in s] for x in s])
    ids = sorted(set().union(*s))
    label = {k: who[c].astype(str).to_numpy()[ids]
             for k, c in (("answers", "object"), ("templates", "relation_template"))}
    return {"shared": n.tolist(), "distinct": len(ids), "rows": int(sum(map(len, s))),
            **{k: [len(set(x)), kish_n(x)] for k, x in label.items()}}


def screens(who: pd.DataFrame) -> dict:
    """The hundred prompts of every candidate of the two single-feature screens."""
    out: dict = {}
    for d in DICTIONARIES:
        u = np.load(ROOT / f"runs/2026-12-22-v11f-checkpoint-{d}/checkpoints/u_infer_full.npy",
                    mmap_mode="r")
        for name, run in SCREENS.items():
            c = json.loads(path(f"{run}{d}", "causal_screen.json").read_text())["results"]
            tops = [top_and_control_examples(np.asarray(u[:, x["home_layer"], x["feature"]]))[0]
                    .tolist() for x in c]
            out.setdefault(d, {})[name] = overlap(tops, who)
    return out


# --- the probe, by what the template gives ---------------------------------------------------
def readouts(d: str, who: pd.DataFrame) -> dict:
    """State minus PCA of its codes and minus the per-layer projection, layers 8 to 15, over all
    test prompts, those whose answer is among the ``cut`` most frequent training answers of their
    template, and the others."""
    with np.load(path(f"{PROBES}{d}", "readouts.npz")) as z:
        test = z["test_idx"]
        ok = {k: z[k].mean(1) for k in z.files if k.startswith(("top1_", "top5_"))}
    train = np.setdiff1d(np.arange(len(who)), test)
    a, t = (who[k].astype(str).to_numpy() for k in ("object", "relation_template"))
    rank = pr.rank_in_template(t[train], a[train], t[test], a[test])
    sets = {"all": np.ones(len(test), bool)}
    for cut in (5, 1, 3, 10):
        sets |= {f"among the {cut}": rank <= cut, f"not among the {cut}": rank > cut}
    sets["never"] = np.isinf(rank)
    arms = {"PCA": "prefix_pca_causal", "projection": "feed_prev_causal"}
    out: dict = {"n": {n: int(m.sum()) for n, m in sets.items()},
                 "templates": {n: len(set(t[test][m])) for n, m in sets.items()}}
    for q in ("top1", "top5"):
        state = ok[f"{q}_state_causal"]
        out[q] = {n: {"state": float(state[m].mean())} | {k: float(ok[f"{q}_{x}"][m].mean())
                                                          for k, x in arms.items()}
                  | {f"state - {k}": pr.over_prompts((state - ok[f"{q}_{x}"])[m], a[test][m],
                                                     t[test][m]) for k, x in arms.items()}
                  for n, m in sets.items()}
    return out


# --- writes exchanged at all positions -------------------------------------------------------
def positions(net: str) -> dict:
    """The sizes at all positions with one weight for those other than the query token: the ratio
    of the median responses, and 0.01 for every network."""
    t, size = csv(M, f"pairs_{net}.csv"), csv(f"{N}positions-{net}", "sizes.csv")
    raw, pair = csv(f"{L}effects-{net}", "pairs.csv"), csv(f"{L}effects-{net}", "layers.csv")[
        "pair"].to_numpy()
    raw = raw.assign(elsewhere=raw["others"] / pair[raw["target"]])
    t = t.merge(raw[["source", "target", "elsewhere"]], on=["source", "target"], validate="1:1")
    q, o = size["query"].to_numpy(), size["others"].to_numpy()
    a = t[t["clt"].notna()]
    s, g, y = (a[c].to_numpy() for c in ("source", "target", "all"))
    w = pr.weight_elsewhere(a["query"].to_numpy(), v.size_ratio(q, s, g),
                            a["elsewhere"].to_numpy(), v.size_ratio(q, s, g, o))
    out: dict = {"weight": w}
    for name, k in (("ratio of median responses", w), ("0.01", 0.01), ("1", 1.0)):
        x = v.size_ratio(q, s, g, q + k * o)
        f = v.without_sizes([q + k * o], [q], distance=True)
        beyond = {}
        for c in SCORES:
            b = t[t[c].notna()]
            beyond[c] = v.two_intervals(b[c], b["all"], b["source"], b["target"], f)
        out[name] = {"agreement": float(stats.spearmanr(x, y)[0]),
                     "within_target": v.within_target(x, y, g), "response_spread": v.spread(y / x),
                     "minus distance": v.lead(x, (s - g).astype(float), y, g),
                     "minus CLT": v.lead(x, a["clt"], y, g),
                     "minus SSM": v.lead(x, a["ssm"], y, g),
                     "beyond it and distance": beyond, "variance_left": v.left(y, s, g, f)}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11p")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    who = triples()
    ff1, shared = {}, {}
    for f in FITS:
        r = f"{args.date}-{args.tag}-group-{f}"
        meta = json.loads(path(r, "groups.json").read_text())
        ff1[f] = groups(csv(r, "prompts.csv"), meta, who)
        shared[f] = overlap([c["prompts"] for c in meta["candidates"]], who) | {
            "of_other_class": [c["of_other_class"] for c in meta["candidates"]]}
    same = ff1["mlsae"]["same_activation_minus_cofiring"]

    def as_interval(c: dict) -> dict:             # the older rows, read with both intervals
        return {"ci_lo": min(c["ci_lo"], c["template_lo"]),
                "ci_hi": max(c["ci_hi"], c["template_hi"])}

    rows = {"FF1b equal length, drop": pr.equal_length_drop_verdict(same["shortened"]["drop"],
                                                                    same["lengthened"]["drop"]),
            "FF1c DD1 again": v.specific_verdict({d: as_interval(
                ff1[d]["cofiring_minus_isotropic_specificity"]) for d in DICTIONARIES}),
            "FF1d EE1 again": v.equal_length_verdict(as_interval(
                same["shortened"]["specificity"]))}
    for d in FITS:
        rows[f"FF1a isotropic, {d}"] = {k: {"above": "group does more", "below": "direction does "
                                            "more", "open": "open"}[c["side"]]
                                        for k, c in ff1[d]["cofiring_minus"]["isotropic"].items()}
    run.save_json("tables/summary.json", {
        "rows": rows, "FF1": ff1, "overlap": shared, "screens": screens(who),
        "readouts": {d: readouts(d, who) for d in DICTIONARIES},
        "positions": {n: positions(n) for n in NETS}})
    for k, r in rows.items():
        run.log(f"{k}: {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
