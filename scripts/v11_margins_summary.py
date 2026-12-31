#!/usr/bin/env python3
"""v1.1, after the ninth review: the scores against the measured effects once more.

Applies the two frozen rows (BB1 the interval beyond the margins, BB2 the pairs of neighbouring
blocks) and computes what the review asked to have reported: the same comparison with other
references, agreement once distance alone is taken out, and intervals and shares elsewhere in
the paper that had none. Reads saved tables only. Rows, and what had been seen before:
``runs/v11-margins-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_margins as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_alignment import against_distance, align, side
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
E, H, Z, K = ("2026-12-22-v11e-", "2026-12-29-v11h-", "2026-12-30-v11j-", "2026-12-30-v11k-")
DATA = {"410": "pythia-410m-deduped", "gpt2": "gpt2"}
NETS = ("410", "gpt2", "p160", "qwen")
CODES, WRITES = ("clt", "ssm"), ("lag", "unique")          # scores from codes, and from updates
REFS = ("query", "entering", "all", "total")
FITS = 3
# rows of the table of gaps: (run, codes of the test prompts) on the recorded split, then others
GAP_ROWS = {"MLSAE": ("mlsae-s0", "recorded"), "MLSAE, 30 iterations": ("mlsae-long", "recorded"),
            "MLSAE, solved": ("mlsae-s0", "solved"), "L1": ("l1-s0", "recorded"),
            "L1, 30 iterations": ("l1-long", "recorded"), "L1, solved": ("l1-s0", "solved"),
            "TopK": ("topk-s0", "recorded"), "untrained": ("untrained-l1", "recorded"),
            "MLSAE, new objects": ("mlsae-objsplit", "recorded")}


def table(run: str, name: str) -> Path:
    return ROOT / "runs" / run / "tables" / name


def js(run: str, name: str):
    return json.loads(table(run, name).read_text())


def minus_distance(a: pd.DataFrame, score: str, ref: str) -> dict:
    """As in AA1, with a jackknife interval of the same difference beside it."""
    got = against_distance(a[score], a[ref], a["source"], a["target"])
    x, y, near, t = (a[score].to_numpy(), a[ref].to_numpy(),
                     (a["source"] - a["target"]).to_numpy(), a["target"].to_numpy())
    jack = v.jackknife(lambda k: stats.spearmanr(x[k], y[k])[0] - stats.spearmanr(near[k], y[k])[0],
                       t)
    return got | {"side": side(got), "jackknife": {k: jack[k] for k in ("ci_lo", "ci_hi")},
                  "side_jackknife": side(jack)}


def compare(a: pd.DataFrame, scores, refs, method: str) -> dict:
    """Every comparison of some scores with some references, on the pairs of ``a``."""
    out: dict = {}
    for s in scores:
        for r in refs:
            m = a[[s, r, "source", "target"]].to_numpy().T
            out.setdefault(s, {})[r] = {
                "minus_distance": minus_distance(a, s, r),
                "after_distance": v.interval(*m, method=method, out=v.beyond_distance),
                "beyond": v.interval(*m, method=method)}
    return out


def left(x: np.ndarray, source, target, out) -> float:
    """Share of the variance of a ranked map that is left once ``out`` took its effects out."""
    y = stats.norm.ppf((stats.rankdata(x) - 0.5) / len(x))
    return float(out(x, source, target).var() / y.var())


def network(net: str, prefix: str, method: str, run) -> dict:
    """All maps of one network, recorded and new."""
    t = pd.read_csv(table(f"{K}summary", f"pairs_{net}.csv"))
    new = pd.read_csv(table(f"{prefix}effects-{net}", "pairs.csv"))
    layers = pd.read_csv(table(f"{prefix}effects-{net}", "layers.csv"))
    pair, state = layers["pair"].to_numpy(), (layers["state"] / layers["pair"]).to_numpy()
    for k in ("query", "all", "total", "entering"):
        new[k] /= pair[new["target"]]
    m = t.merge(new, on=["source", "target"], validate="1:1", suffixes=("", "_new"))
    cell: dict = {"effects_repeat": float(max(
        (m[k] - m[f"{k}_new"]).abs().max() for k in ("query", "all", "total")))}
    # the codes of layer j describe the state entering block j: indexed by the last write in it
    enter = align(new[["source", "target", "entering"]])
    own = pd.DataFrame({"source": np.arange(len(pair) - 1), "target": np.arange(1, len(pair)),
                        "entering": state[1:]})
    t = t.merge(pd.concat([enter, own]), on=["source", "target"], how="left", validate="1:1")
    a = t[t["clt"].notna()]
    cell |= {"pairs": {"codes": len(a), "writes": len(t)},
             "codes": compare(a, CODES, REFS, method),
             "writes": compare(t, WRITES, ("query", "all", "total"), method)}
    cell["state_against_last_write"] = float(stats.spearmanr(a["entering"], a["query"])[0])
    cell["left"] = {k: left(*(a[c].to_numpy() for c in ("query", "source", "target")), f)
                    for k, f in (("after_distance", v.beyond_distance),
                                 ("beyond", v.beyond_margins))}
    cell["other_intervals"] = {
        f"{s}/{r}": {k: v.interval(*x[[s, r, "source", "target"]].to_numpy().T, method=k)
                     for k in v.METHODS if k != method}
        for x, s, r in ((a, "clt", "query"), (a, "ssm", "query"), (t, "lag", "all"),
                        (t, "unique", "all"))}

    # --- BB2: the layer's own codes, beside the block just before --------------------------------
    near: dict = {}
    for s in CODES:
        fits = []
        for i in range(FITS):
            name = f"{prefix}own-{net}-{s}-i{i}"
            f = pd.read_csv(table(name, "pair_contributions.csv"))
            f = f[f["model"] == ("clt_full" if s == "clt" else s)][["source", "target", "share"]]
            fits.append(align(f).rename(columns={"share": f"{s}{i}_new"}))
        f = fits[0]
        for g in fits[1:]:
            f = f.merge(g, on=["source", "target"], validate="1:1")
        f[f"{s}_near"] = f[[f"{s}{i}_new" for i in range(FITS)]].mean(axis=1)
        t = t.merge(f, on=["source", "target"], how="left", validate="1:1")
        same = t[s].notna()
        near[s] = {"repeat": [float(stats.spearmanr(t.loc[same, f"{s}{i}"],
                                                    t.loc[same, f"{s}{i}_new"])[0])
                              for i in range(FITS)],
                   "median_own": float(t.loc[~same, f"{s}_near"].median())}
    b = t[t["clt_near"].notna()].drop(columns=list(CODES)).rename(
        columns={f"{s}_near": s for s in CODES})
    cell["near_pairs"] = len(b)
    cell["near"] = {s: near[s] | compare(b, (s,), ("query", "entering"), method)[s] for s in CODES}
    t.to_csv(run.path(f"tables/pairs_{net}.csv"), index=False)
    return cell


def recorded_maps(method: str) -> dict:
    """Intervals of App. L and of the untrained network, whose maps are single fits."""
    out: dict = {"seventh_review": {}}
    for net in ("410", "gpt2", "410-untrained"):
        t = pd.read_csv(table(f"{Z}summary", f"pairs_{net}.csv"))
        out["seventh_review"][net] = {
            s: {r: v.interval(*t[[s, r, "source", "target"]].to_numpy().T, method=method)
                for r in ("query", "all", "total")} for s in (*CODES, *WRITES) if s in t}
        if net == "410-untrained":
            f = pd.read_csv(table(f"{Z}pairs-410-untrained", "pair_contributions.csv"))
            f = align(f[f["model"] == "clt_full"][["source", "target", "share"]])
            a = t.drop(columns=["clt"]).merge(f.rename(columns={"share": "clt"}),
                                              on=["source", "target"], validate="1:1")
            out["untrained"] = compare(a, ("clt",), ("query",), method)["clt"]["query"]
    return out


def groups(net: str, column: str, idx) -> np.ndarray:
    t = pd.read_parquet(ROOT / "data" / DATA[net] / "filtered_triples.parquet")
    return t[column].astype(str).to_numpy()[idx]


def kept() -> dict:
    """The transcoder's lead when both arms read two dictionaries, over its lead with one."""
    out = {}
    for net in DATA:
        z = {k: np.load(table(f"{K}{k.split()[0]}-{net}-{k.split()[1]}", "per_example_ss.npz"))
             for k in ("clt both", "one both", "clt s0", "one s0")}
        idx = z["clt both"]["test_idx"]
        for x in z.values():
            np.testing.assert_array_equal(x["test_idx"], idx)
        res = [z[k][f"ss_res_{'clt_full' if k[0] == 'c' else 'per_layer_packed'}"]
               for k in ("one both", "clt both", "one s0", "clt s0")]
        out[net] = {k: v.lead_ratio(*res, groups(net, c, idx))
                    for k, c in (("answers", "object"), ("templates", "relation_template"))}
    return out


def gaps() -> dict:
    """The gaps of §6.1 with answers and with templates resampled, and the tied model by layer."""
    rows: dict = {}
    for name, (r, codes) in GAP_ROWS.items():
        with np.load(table(E + r, "ss_by_layer.npz"), allow_pickle=True) as z:
            tot, idx = z["ss_tot"].sum(1), z["test_idx"]
            for b in ("base_r32", "base_r64"):
                g = (z[f"{b}__{codes}"] - z[f"ssm_r32__{codes}"]).sum(1)
                rows[f"{name} / {b}"] = _both(g, tot, z["answers"], idx)
    tied = {}
    for d in ("mlsae-s0", "mlsae-s1", "mlsae-s2", "l1-s0"):
        with (np.load(table(f"{H}tied-{d}", "ss_by_layer.npz"), allow_pickle=True) as z,
              np.load(table(E + d, "ss_by_layer.npz"), allow_pickle=True) as y):
            np.testing.assert_array_equal(z["test_idx"], y["test_idx"])
            g = y["base_r32__recorded"] - z["ssm_r32_tied__recorded"]
            lead = (g.sum(0) / z["ss_tot"].sum(0))[1:]                     # layer 0 has no codes
            tied[d] = {"largest_lead": float(lead.max()), "layers_ahead": int((lead > 0).sum()),
                       "layers": len(lead)}
            if d.endswith("s0"):
                rows[f"{d}, tied / base_r32"] = _both(g.sum(1), z["ss_tot"].sum(1), z["answers"],
                                                      z["test_idx"])
    fixed = [r["change"] for k, r in rows.items() if "new objects" not in k]
    return {"rows": rows, "largest_change_recorded_split": max(fixed), "tied_by_layer": tied}


def _both(num, den, answers, idx) -> dict:
    a, t = (cluster_ratio_ci(num, den, g) for g in (
        answers, groups("410", "relation_template", idx)))
    return {"value": a["value"], **{k: [c["ci_lo"], c["ci_hi"]] for k, c in (
        ("answers", a), ("templates", t))},
        "change": max(abs(a[e] - t[e]) for e in ("ci_lo", "ci_hi"))}


def ssm_share() -> dict:
    """The part of the transcoder's gain over the rank-32 per-layer decoder that the state-space
    model reaches, in every recorded run that fits all three."""
    out = {}
    for name in ("r32", "r32-val", "r32-bs256", "n600", "n300", "v11g"):
        r = "2026-12-22-v11g-clt-r32-decay" if name == "v11g" else f"{E}clt-410-{name}"
        f = {x["model"]: x["test_r2"] for x in js(r, "baseline_clt.json")["rows"]}
        out[name] = (f["ssm"] - f["per_layer"]) / (f["clt_full"] - f["per_layer"])
    return out


def active() -> dict:
    """Active latents of the state-space model over the per-layer decoder's, codes solved."""
    out = {}
    for d in ("mlsae-s0", "l1-s0"):
        t = pd.read_csv(table(E + d, "solver_path.csv")).query("codes == 'solved'")
        x = t.groupby("arm")["l0_of_alive"].mean()
        out[d] = {"ssm": x["ssm_r32"], "per_layer": x["base_r32"],
                  "ratio": x["ssm_r32"] / x["base_r32"]}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11l")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    prefix = f"{args.date}-{args.tag}-"
    method = js(f"{prefix}coverage", "coverage.json")["chosen"]
    out: dict = {"interval": method, "networks": {n: network(n, prefix, method, run) for n in NETS}}
    cells = out["networks"]
    out["BB2"] = {"sides": {f"{s}/{n}": [
        cells[n][k][s]["query"]["minus_distance"]["side"] for k in ("codes", "near")]
        for s in CODES for n in NETS}}
    out["BB2"]["verdict"] = v.nearest_verdict(out["BB2"]["sides"])
    out |= recorded_maps(method) | {"kept": kept(), "gaps": gaps(), "ssm_share": ssm_share(),
                                    "active_solved": active()}
    run.save_json("tables/summary.json", out)
    run.log(f"BB1: {method}; BB2: {out['BB2']}")
    run.log(f"effects repeat to { {n: c['effects_repeat'] for n, c in cells.items()} }")
    run.log(f"maps repeat (rank correlation) "
            f"{ {(n, s): c['near'][s]['repeat'] for n, c in cells.items() for s in CODES} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
