#!/usr/bin/env python3
"""v1.1, after the tenth review: the sizes of the updates as a baseline for the measured effects.

Applies the two frozen rows (CC1 what the scores know beyond size, CC2 kernels at other token
positions) and computes what the review asked to have reported: the ratio of two variances beside
distance and the scores, for every reference and network; how an effect splits into size and
response; and a few numbers elsewhere in the paper. Reads saved tables and the stored updates.
Rows, and what had been seen before: ``runs/v11-size-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_margins as m
from layer_dynamics.diagnostics import v11_size as v
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream
from layer_dynamics.diagnostics.v11_alignment import against, align, side
from layer_dynamics.diagnostics.v11_reference import beyond_margins, normal_scores
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
Z, L = "2026-12-30-v11j-", "2026-12-31-v11l-"
P410 = "pythia-410m-deduped"
STORES = {"410": P410, "gpt2": "gpt2", "p160": "pythia-160m-deduped", "qwen": "Qwen/Qwen2-0.5B",
          "410-untrained": f"{P410}-untrained", "410-untrained-s1": f"{P410}-untrained-seed1",
          "gpt2-untrained": "gpt2-untrained"}
TRAINED = ("410", "gpt2", "p160", "qwen")
CODES, WRITES = ("clt", "ssm"), ("lag", "unique")          # scores from codes, and from updates
REFS = ("query", "entering", "all", "total")
FITS = 3
LAGS = range(1, 9)
FAR = 6                                 # targets with at least this many sources, for medians


def table(run: str, name: str) -> Path:
    return ROOT / "runs" / run / "tables" / name


def js(run: str, name: str):
    return json.loads(table(run, name).read_text())


# --- maps ------------------------------------------------------------------------------------
def sizes(net: str, n_layers: int) -> dict[str, np.ndarray]:
    """Per layer, from the stored trajectories: variance within templates of the update and of the
    state after it, and the mean squared norm of the state before it."""
    rs = load_residual_stream(ROOT / "data" / STORES[net] / "residual_stream.h5")[0]
    prompts = STORES[net].split("-untrained")[0]
    tmpl = pd.read_parquet(ROOT / "data" / prompts / "filtered_triples.parquet")[
        "relation_template"].astype(str).to_numpy()
    if len(tmpl) != len(rs):
        raise SystemExit(f"{net}: prompt table and store differ in length")
    rs = rs[:, : n_layers + 1]
    return {"write": v.within_variance(deltas(rs), tmpl),
            "state": v.within_variance(rs[:, 1:], tmpl),
            "norm2": (rs[:, :-1].astype(np.float64) ** 2).sum(2).mean(0)}


def untrained_pairs(net: str, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Effects of an untrained copy, and for the first copy of Pythia-410m the four scores."""
    layers = pd.read_csv(table(f"{prefix}effects-{net}", "layers.csv"))
    t = pd.read_csv(table(f"{prefix}effects-{net}", "pairs.csv"))
    pair, state = layers["pair"].to_numpy(), (layers["state"] / layers["pair"]).to_numpy()
    for k in (*REFS, "query_half0", "query_half1"):
        t[k] /= pair[t["target"]]
    # as in the round before: indexed by the last write in the state that is exchanged
    enter = align(t[["source", "target", "entering"]])
    own = pd.DataFrame({"source": np.arange(len(pair) - 1), "target": np.arange(1, len(pair)),
                        "entering": state[1:]})
    t = t.drop(columns="entering").merge(pd.concat([enter, own]), on=["source", "target"],
                                         validate="1:1")
    if net != "410-untrained":
        return t, layers
    lags = pd.read_csv(table(f"{Z}scores-{net}", "pair_scores.csv"))
    t = t.merge(lags[["source", "target", *WRITES]], on=["source", "target"], validate="1:1")
    for s in CODES:
        fits = []
        for i in range(FITS):
            f = pd.read_csv(table(f"{prefix}pairs-{net}-{s}-i{i}", "pair_contributions.csv"))
            f = f[f["model"] == ("clt_full" if s == "clt" else s)][["source", "target", "share"]]
            fits.append(align(f).set_index(["source", "target"])["share"])
        t = t.merge(pd.concat(fits, axis=1).mean(axis=1).rename(s).reset_index(),
                    on=["source", "target"], how="left", validate="1:1")
    return t, layers


def untrained_repeats(prefix: str) -> float:
    """Largest difference between the effects of the first untrained copy and the recorded ones, in
    units of the target's variance."""
    run = "effects-410-untrained"
    a, b = (pd.read_csv(table(f"{p}{run}", "pairs.csv")) for p in (prefix, Z))
    pair = pd.read_csv(table(f"{Z}{run}", "layers.csv"))["pair"].to_numpy()
    if not a[["source", "target"]].equals(b[["source", "target"]]):
        raise SystemExit("untrained effects: the pairs differ")
    return float(max((abs(a[k] - b[k]) / pair[a["target"]]).max()
                     for k in ("query", "all", "total")))


# --- one network -----------------------------------------------------------------------------
def compare(a: pd.DataFrame, ref: str, scores, var: np.ndarray, exchanged: np.ndarray | None
            ) -> dict:
    """One reference against distance, the sizes and some scores, on the pairs of ``a``."""
    s, t, y = (a[k].to_numpy() for k in ("source", "target", ref))
    x = var if exchanged is None else exchanged
    base = {"distance": -(t - s).astype(float), "size": v.size_ratio(var, s, t, exchanged),
            "source": x[s], "target": 1 / var[t]}
    out: dict = {"n_pairs": len(a),
                 "agreement": {k: float(stats.spearmanr(b, y)[0]) for k, b in base.items()},
                 "size_minus_distance": lead(base["size"], base["distance"], y, t)}
    out["after_distance"] = {k: m.interval(base[k], y, s, t, method="jackknife",
                                           out=m.beyond_distance)
                             for k in ("size", "source", "target")}
    out["within_target"] = {"size": v.within_target_lead(base["size"], base["distance"], y, t)}
    out["left"] = {name: float(f(y, s, t).var() / normal_scores(y).var()) for name, f in (
        ("size", v.without_size(var, distance=False, exchanged=exchanged)),
        ("size and distance", v.without_size(var, distance=True, exchanged=exchanged)))}
    out["scores"] = {}
    for k in scores:
        z = a[k].to_numpy()
        out["scores"][k] = {
            "agreement": float(stats.spearmanr(z, y)[0]),
            "with_size": float(stats.spearmanr(z, base["size"])[0]),
            "minus_size": lead(z, base["size"], y, t),
            "within_target": v.within_target_lead(z, base["distance"], y, t),
            "within_target_minus_size": v.within_target_lead(z, base["size"], y, t),
            "beyond_size": v.two_intervals(z, y, s, t, v.without_size(
                var, distance=False, exchanged=exchanged)),
            "beyond_size_and_distance": v.two_intervals(z, y, s, t, v.without_size(
                var, distance=True, exchanged=exchanged))}
    return out


def lead(x, other, y, t) -> dict:
    """:func:`against`, with a jackknife interval of the same difference beside it."""
    got = against(x, other, y, t)
    jack = m.jackknife(lambda k: stats.spearmanr(x[k], y[k])[0]
                       - stats.spearmanr(other[k], y[k])[0], t)
    return got | {"side": side(got), "jackknife": [jack["ci_lo"], jack["ci_hi"]],
                  "side_jackknife": side(jack)}


def response(t: pd.DataFrame, ref: str, var: np.ndarray, norm2: np.ndarray) -> dict:
    """An effect as size times response per unit of variance written, over all pairs."""
    s, g, y = (t[k].to_numpy() for k in ("source", "target", ref))
    unit = v.per_unit(y, var, s, g)
    far = t.assign(unit=unit, lag=g - s)[g >= FAR]
    medians = {}
    for k in (ref, "unit"):
        rel = far[k] / far.groupby("target")[k].transform("mean")
        medians[k] = [float(rel[far["lag"] == d].median()) for d in LAGS]
    per_target = pd.Series(unit).groupby(g).median()
    fades = {k: v.fade(x, s, g) for k, x in (("effect", y), ("unit", unit))}
    return {"effect_per_layer": fades["effect"], "unit_per_layer": fades["unit"],
            "fall_that_is_not_size": float(np.log(fades["unit"]["value"])
                                           / np.log(fades["effect"]["value"])),
            "by_distance": {"effect": medians[ref], "unit": medians["unit"]},
            "spread": {"write": float(var.max() / var.min()),
                       "size": v.spread(v.size_ratio(var, s, g)), "unit": v.spread(unit),
                       "unit_per_target": float(per_target.max() / per_target.min())},
            "response_per_target": per_target.tolist(),
            "response_with_inverse_norm2": float(stats.spearmanr(
                per_target, 1 / norm2[per_target.index])[0]),
            "write_over_state_entered": float(stats.spearmanr(var[s] / norm2[g], y)[0]),
            "median_effect": {str(d): float(np.median(y[g - s == d])) for d in LAGS}}


def network(net: str, prefix: str, run) -> dict:
    if net in TRAINED:
        t = pd.read_csv(table(f"{L}summary", f"pairs_{net}.csv"))
        layers = pd.read_csv(table(f"{L}effects-{net}", "layers.csv"))
    else:
        t, layers = untrained_pairs(net, prefix)
    z = sizes(net, len(layers))
    var, pair = z["write"], layers["pair"].to_numpy()
    codes, writes = (tuple(k for k in kind if k in t) for kind in (CODES, WRITES))
    a = t[t[codes[0]].notna()] if codes else t[t["target"] - t["source"] > 1]
    cell: dict = {"n_layers": len(layers), "codes": {}, "writes": {}}
    for ref in REFS:
        x = z["state"] if ref == "entering" else None
        cell["codes"][ref] = compare(a, ref, codes, var, x)
        cell["writes"][ref] = compare(t, ref, writes, var, x)
    # the whole state exchanged, but its size left at that of the last write
    cell["entering_by_last_write"] = float(stats.spearmanr(
        v.size_ratio(var, a["source"], a["target"]), a["entering"])[0])
    # the variances between the very prompts that were exchanged, instead of the stored ones
    s, g = a["source"].to_numpy(), a["target"].to_numpy()
    cell["size_from_exchanged_prompts"] = float(stats.spearmanr(pair[s] / pair[g], a["query"])[0])
    cell["halves_beyond_size"] = v.two_intervals(
        a["query_half0"], a["query_half1"], s, g, v.without_size(var, distance=True))
    cell["response"] = {ref: response(t, ref, var, z["norm2"]) for ref in ("query", "total")}
    pd.DataFrame({"layer": layers["layer"], **z, "pair": pair}).to_csv(
        run.path(f"tables/layers_{net}.csv"), index=False)
    t.assign(size=v.size_ratio(var, t["source"], t["target"])).to_csv(
        run.path(f"tables/pairs_{net}.csv"), index=False)
    if net in TRAINED:
        cell["rounds"], cell["neighbours"] = rounds(a, t), neighbours(a, t)
        old = js(f"{L}summary", "summary.json")["networks"][net]
        cell["repeats"] = float(max(
            abs(m.agreement(*x[[k, r, "source", "target"]].to_numpy().T)
                - old[kind][k][r]["beyond"]["value"])
            for kind, x, ks in (("codes", a, codes), ("writes", t, writes)) for k in ks
            for r in ("query", "all", "total")))
    return cell


# --- the older statistic beyond source, target and distance ----------------------------------
def rounds(a: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Agreement beyond the margins by the number of rounds in which the bend is fitted, each with
    the interval of BB1 made with the same number."""
    return {k: {str(n): m.interval(*x[[k, "query", "source", "target"]].to_numpy().T,
                                   method="jackknife",
                                   out=lambda *q, n=n: beyond_margins(*q, rounds=n))
                for n in (1, 2, 3, 5, 10)}
            for x, ks in ((a, CODES), (t, WRITES)) for k in ks}


def neighbours(a: pd.DataFrame, t: pd.DataFrame) -> dict:
    """Correlation, over pairs with one source and neighbouring targets, of what a map holds beyond
    its margins."""
    out = {}
    for x, cols in ((a, ("query", "all", "total", *CODES)), (t, WRITES)):
        s, g = x["source"].to_numpy(), x["target"].to_numpy()
        for k in cols:
            grid = np.full((g.max() + 1, g.max() + 1), np.nan)
            grid[s, g] = beyond_margins(x[k].to_numpy(), s, g)
            p, q = grid[:, :-1].ravel(), grid[:, 1:].ravel()
            ok = ~np.isnan(p) & ~np.isnan(q)
            out[k] = float(np.corrcoef(p[ok], q[ok])[0, 1])
    return out


# --- numbers elsewhere in the paper ----------------------------------------------------------
def sublayer_energy() -> dict:
    """The MLP's part of the squared norm of the two sublayer writes of Pythia-410m."""
    a, b = ((deltas(load_residual_stream(ROOT / "data" / f"{P410}-{k}stream" /
                                         "residual_stream.h5")[0]).astype(np.float64) ** 2
             ).sum((0, 2)) for k in ("attn", "mlp"))
    share = b / (a + b)
    return {"median_layer": float(np.median(share)), "mean_layer": float(share.mean()),
            "pooled": float(b.sum() / (a + b).sum())}


def band_separation() -> dict:
    """H2's bootstrap, from its recorded tables: how far the distance between two bands' kernels
    lies above the 95th percentile of the distances within the wider band."""
    out = {}
    for name, r in (("factual", "2026-06-22-ph2-step1-410md"),
                    ("generic", "2026-06-30-ph4-e7-stationarity-general")):
        t = pd.read_csv(table(r, "bootstrap.csv")).set_index("pair")
        sd = t["between"] / t["z_between_over_within_sd"]
        top = t[["within_a_p95", "within_b_p95"]].max(axis=1)
        out[name] = {p: {"between": float(t["between"][p]), "within_p95": float(top[p]),
                         "sd": float((t["between"][p] - top[p]) / sd[p]),
                         "separated": bool(t["separated"][p])} for p in t.index}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11m")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    prefix = f"{args.date}-{args.tag}-"
    nets = {n: network(n, prefix, run) for n in STORES}
    out: dict = {"networks": nets, "CC1": {}}
    for kind, ks in (("codes", CODES), ("writes", WRITES)):
        for k in ks:
            for stat in ("beyond_size", "beyond_size_and_distance"):
                sides = {n: nets[n][kind]["query"]["scores"][k][stat]["side"] for n in TRAINED}
                out["CC1"][f"{k}/{stat}"] = {"sides": sides, "row": v.beyond_size_verdict(sides)}
    out["CC2"] = {n: js(f"{prefix}tokens-{n}", "token_positions.json")
                  for n in ("410", "410-untrained")}
    out |= {"sublayer_energy": sublayer_energy(), "band_separation": band_separation(),
            "untrained_effects_repeat": untrained_repeats(prefix)}
    run.save_json("tables/summary.json", out)
    run.log(f"CC1: { {k: c['row'] for k, c in out['CC1'].items()} }")
    kinds = ("raw", "within templates")
    run.log(f"CC2: { {n: [c[k]['row'] for k in kinds] for n, c in out['CC2'].items()} }")
    run.log(f"older values repeat to {max(nets[n]['repeats'] for n in TRAINED):.1e}, the untrained "
            f"copy's effects to {out['untrained_effects_repeat']:.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
