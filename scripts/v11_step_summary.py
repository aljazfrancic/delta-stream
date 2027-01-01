#!/usr/bin/env python3
"""v1.1 check II, summary — every re-inference comparison under three step rules, and the claims.

Reads the runs of ``scripts/v11_step_rule.py`` (``<--runs>step-*`` and ``<--runs>solved-*``),
the shuffled-decoder and class-transfer runs of the same round, and recorded tables of earlier
rounds for the numbers that have no code refit in them. Rows and claims:
``runs/v11-step-checks/memo.md``. Missing runs are listed, not guessed.

``tables/comparisons.csv`` has one line per comparison and step rule, ``tables/claims.csv`` one
per sentence of the paper, ``tables/summary.json`` everything.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_checks as v
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.v11_reference import blindness_verdict
from layer_dynamics.diagnostics.v11_step_rule import RULES, claim_row, gap_row, side
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent / "runs"
E, H, Y, Z, N, S = ("2026-12-22-v11e-", "2026-12-29-v11h-", "2026-12-29-v11i-",
                    "2026-12-30-v11j-", "2026-12-31-v11n-", "{runs}")
CODES = ("recorded", *RULES, "solved")
SSM, TIED, R32, R64 = "ssm_r32", "ssm_r32_tied", "base_r32", "base_r64"

# label -> (fits, seen by the review before this check)
THREE_ARMS = {
    "Pythia-410m, MLSAE, three fits": ([f"{E}mlsae-s{s}" for s in range(3)], True),
    "Pythia-410m, MLSAE, three initialisations": (
        [f"{E}mlsae-s0", f"{H}fixedsplit-mlsae-s1", f"{H}fixedsplit-mlsae-s2"], True),
    "Pythia-410m, MLSAE, object-disjoint split": ([f"{E}mlsae-objsplit"], False),
    "Pythia-410m, MLSAE, template-disjoint split": ([f"{H}tmplsplit-mlsae"], False),
    "Pythia-410m, MLSAE, 30 outer iterations": ([f"{E}mlsae-long"], False),
    "Pythia-410m, L1": ([f"{E}l1-s0"], True),
    "Pythia-410m, L1, trained without the test prompts": ([f"{N}l1-unseen-s0"], False),
    "Pythia-410m, L1, template-disjoint split": ([f"{H}tmplsplit-l1"], False),
    "Pythia-410m, L1, 30 outer iterations": ([f"{E}l1-long"], False),
    "Pythia-410m, TopK": ([f"{E}topk-s0"], True),
    "untrained Pythia-410m, L1": ([f"{E}untrained-l1"], False),
    "Pythia-70m, three fits": ([f"{S}fit-p70-s{s}" for s in range(3)], False),
    "Pythia-160m, three fits": ([f"{E}p160-s{s}" for s in range(3)], False),
    "GPT-2-small, res-jb, three fits": ([f"{E}gpt2-s{s}" for s in range(3)], False),
    "Qwen2 prefix, three fits": ([f"{E}qwen-s{s}" for s in range(3)], False),
    "GPT-2-small, L1": ([f"{E}gpt2-l1-lam1"], False),
    "untrained GPT-2-small, L1": ([f"{E}gpt2-untrained-l1-lam1"], False),
}
SWEEPS = {"mlsae": (f"{E}mlsae", f"{E}mlsae-s0", (0.3, 1, 3, 10, 30)),
          "l1": (f"{E}l1", f"{E}l1-s0", (0.3, 1, 3, 10)),
          "untrained-l1": (f"{E}untrained-l1", f"{E}untrained-l1", (0.3, 1, 3, 10)),
          "gpt2-l1": (f"{E}gpt2-l1", f"{E}gpt2-l1-lam1", (0.3, 1, 3, 10)),
          "gpt2-untrained-l1": (f"{E}gpt2-untrained-l1", f"{E}gpt2-untrained-l1-lam1",
                                (0.3, 1, 3, 10))}
TIED_FITS = {f"mlsae-s{s}": (f"{H}tied-mlsae-s{s}", f"{E}mlsae-s{s}") for s in range(3)} | {
    "l1-s0": (f"{H}tied-l1-s0", f"{E}l1-s0")}
SCRAMBLED = {  # scrambled fit, real fit the share is over (check N2), real fit with the same
    # initial weights, and that one stopped where the scrambled fit is read
    "mlsae": (f"{H}scrambled-mlsae-best", f"{E}mlsae-s0", f"{E}mlsae-s0", f"{H}real-mlsae-it6"),
    "mlsae, second fit": (f"{H}scrambled-mlsae-best-i1", f"{E}mlsae-s0",
                          f"{H}fixedsplit-mlsae-s1", f"{H}real-mlsae-i1-it5"),
    "l1": (f"{H}scrambled-l1", f"{E}l1-s0", f"{E}l1-s0", None)}
PLANTED = {  # fit, its no-signal fits (SSM and per-layer, tied), share, offset, codes, frozen run
    "L1, 0.15, 1-8": (f"{Y}planted-l1", 0.15, 0, "l1", f"{Y}frozen-planted-0.15"),
    "L1, 0.15, 33-40": (f"{Z}plant-l1-32-15", 0.15, 32, "l1", f"{Z}plant-frozen-l1-32-15"),
    "L1, 0.05, 1-8": (f"{Z}plant-l1-0-05", 0.05, 0, "l1", f"{Z}plant-frozen-l1-0-05"),
    "TopK, 0.15, 1-8": (f"{Z}plant-topk-0-15", 0.15, 0, "topk", f"{Z}plant-frozen-topk-0-15"),
    "TopK, 0.15, 33-40": (f"{Z}plant-topk-32-15", 0.15, 32, "topk",
                          f"{Z}plant-frozen-topk-32-15")}
NO_SIGNAL = {"l1": (f"{H}scrambled-l1", f"{Y}scrambled-tied-l1"),
             "topk": (f"{Z}plant-topk-none", f"{Z}plant-topk-none")}
MODELS = {"p70": "Pythia-70m, three fits", "p160": "Pythia-160m, three fits",
          "p410": "Pythia-410m, MLSAE, three fits", "gpt2": "GPT-2-small, res-jb, three fits",
          "qwen": "Qwen2 prefix, three fits"}
RIDGE = {"Pythia-410m": 0.921, "GPT-2-small": 0.899}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--runs", required=True, help="prefix of this round's run names")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    missing: list[str] = []

    def name(fit: str) -> str:
        return fit.replace("{runs}", args.runs)

    # --- load -----------------------------------------------------------------------------------
    arms, layers = [], {}
    for d in sorted(ROOT.glob(f"{args.runs}step-*")) + sorted(ROOT.glob(f"{args.runs}solved-*")):
        if not (d / "tables/step_rule.json").exists():
            missing.append(d.name)
            continue
        arms.append(pd.read_csv(d / "tables/arms.csv"))
        with np.load(d / "tables/ss_by_layer.npz", allow_pickle=True) as z:
            layers |= {k: z[k] for k in z.files}
    for fit in (f"{E}mlsae-s0", f"{E}l1-s0"):       # solved by their own runs (check E)
        with np.load(ROOT / fit / "tables/ss_by_layer.npz", allow_pickle=True) as z:
            layers |= {f"{fit}|{a}|solved": z[f"{a}__solved"] for a in (SSM, R32, R64)}
    arms = pd.concat(arms).drop_duplicates(["fit", "arm", "codes"]).set_index(
        ["fit", "arm", "codes"])

    def have(fit: str, arm: str, codes: str) -> bool:
        ok = f"{name(fit)}|{arm}|{codes}" in layers
        if not ok:
            missing.append(f"{name(fit)}/{arm}/{codes}")
        return ok

    def ss(fit: str, arm: str, codes: str) -> np.ndarray:
        return layers[f"{name(fit)}|{arm}|{codes}"]

    def gap(a: tuple[str, str], b: tuple[str, str], codes: str, cut: int | None = None,
            clusters: str | None = None) -> dict | None:
        """R² of ``a`` minus ``b`` on the same test prompts, whole clusters resampled."""
        if not (have(*a, codes) and have(*b, codes)):
            return None
        fit = name(b[0])
        by = clusters or ("template" if "tmplsplit" in fit else "answer")
        return cluster_ratio_ci((ss(*b, codes) - ss(*a, codes))[:, :cut].sum(1),
                                layers[f"{fit}|ss_tot"][:, :cut].sum(1), layers[f"{fit}|{by}"])

    def r2(fit: str, arm: str, codes: str) -> float:
        return float(1 - ss(fit, arm, codes).sum() / layers[f"{name(fit)}|ss_tot"].sum())

    # --- the comparisons ------------------------------------------------------------------------
    table, gaps = [], {}

    def compare(label: str, pairs: list, seen: bool) -> None:
        cis = {c: [gap(a, b, c) for a, b in pairs] for c in CODES}
        if any(x is None for c in ("recorded", *RULES) for x in cis[c]):
            return
        row = gap_row(cis["recorded"], {r: cis[r] for r in RULES})
        gaps[label] = {"intervals": cis, "seen": seen, **row}
        for c, ci in cis.items():
            if None in ci:
                continue
            x = [g["value"] for g in ci]
            table.append({"comparison": label, "codes": c, "fits": len(x),
                          "gap": float(np.mean(x)),
                          "sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
                          "ci_lo": ci[0]["ci_lo"] if len(x) == 1 else np.nan,
                          "ci_hi": ci[0]["ci_hi"] if len(x) == 1 else np.nan,
                          "each_fit": " ".join(f"{g['value']:+.4f}[{g['ci_lo']:+.4f},"
                                               f"{g['ci_hi']:+.4f}]" for g in ci),
                          "sides": " ".join(f"{side(g):+d}" for g in ci),
                          "seen_before": seen, "row": row["row"]})

    for label, (fits, seen) in THREE_ARMS.items():
        compare(f"{label}: equal rank", [((f, SSM), (f, R32)) for f in fits], seen)
        compare(f"{label}: equal size", [((f, SSM), (f, R64)) for f in fits], seen)
    for key, (stem, _, lams) in SWEEPS.items():
        for lam in lams:
            if lam != 1:
                f = f"{stem}-lam{lam:g}"
                compare(f"penalty {lam:g}, {key}: equal rank", [((f, SSM), (f, R32))], False)
    for key, (tied, full) in TIED_FITS.items():
        compare(f"tied output, {key}: equal rank", [((tied, TIED), (full, R32))], False)
    for key, (scrambled, _, _, stopped) in SCRAMBLED.items():
        compare(f"scrambled, {key}: equal rank", [((scrambled, SSM), (scrambled, R32))], False)
        if stopped:
            compare(f"stopped early, {key}: equal rank", [((stopped, SSM), (stopped, R32))], False)
    for key, (fit, *_) in PLANTED.items():
        compare(f"planted {key}, tied: equal rank", [((fit, TIED), (fit, R32))], False)
        compare(f"planted {key}: equal rank", [((fit, SSM), (fit, R32))], False)
    for key, (plain, tied) in NO_SIGNAL.items():
        compare(f"planted none, {key}, tied: equal rank", [((tied, TIED), (plain, R32))], False)
        if key == "topk":               # over L1 it is the scrambled fit above
            compare(f"planted none, {key}: equal rank", [((plain, SSM), (plain, R32))], False)
    pd.DataFrame(table).to_csv(run.path("tables/comparisons.csv"), index=False)

    def point(label: str, c: str) -> float:
        return float(np.mean([g["value"] for g in gaps[label]["intervals"][c]]))

    # --- the claims, each evaluated under every kind of codes -----------------------------------
    claims: dict[str, dict] = {}

    def claim(key: str, text: str, evaluate) -> None:
        cells = {}
        for c in CODES:
            try:
                ok, number = evaluate(c)
            except (KeyError, TypeError) as err:
                missing.append(f"{key}/{c}: {err!r}")
                continue
            cells[c] = {"holds": bool(ok), "value": number}
        row = (claim_row({c: x["holds"] for c, x in cells.items()})
               if set(RULES) <= set(cells) else "incomplete")
        claims[key] = {"claim": text, "row": row, "cells": cells}

    def cis(label: str, c: str) -> list[dict]:
        out = gaps[label]["intervals"][c]
        if None in out:
            raise KeyError(label)
        return out

    rank = [f"{k}: equal rank" for k in THREE_ARMS]
    size = [f"{k}: equal size" for k in THREE_ARMS]
    claim("II1", "at lambda 1 the SSM is ahead of a per-layer decoder of its rank in every fit",
          lambda c: (all(g["ci_lo"] > 0 for k in rank for g in cis(k, c)),
                     min(g["value"] for k in rank for g in cis(k, c))))
    claim("II2", "at equal size no mean over three splits is above zero on any model",
          lambda c: (all(point(f"{k}: equal size", c) <= 0 for k in MODELS.values()),
                     {m: point(f"{k}: equal size", c) for m, k in MODELS.items()}))
    l1 = [k for k in size if "L1" in k]
    claim("II3", "over the L1 dictionaries the per-layer decoder of the SSM's size is ahead",
          lambda c: (all(g["ci_hi"] < 0 for k in l1 for g in cis(k, c)),
                     {k: point(k, c) for k in l1}))
    claim("II4", "on Pythia-160m it is ahead in all three fits",
          lambda c: (all(g["ci_hi"] < 0 for g in cis("Pythia-160m, three fits: equal size", c)),
                     point("Pythia-160m, three fits: equal size", c)))
    claim("II5", "over the TopK dictionary it is slightly behind",
          lambda c: (cis("Pythia-410m, TopK: equal size", c)[0]["ci_lo"] > 0,
                     point("Pythia-410m, TopK: equal size", c)))
    claim("II6", "no equal-size margin reaches a third of the equal-rank gain",
          lambda c: (all(abs(point(f"{k}: equal size", c)) < point(f"{k}: equal rank", c) / 3
                         for k in THREE_ARMS if "GPT-2" not in k and "70m" not in k),
                     {k: point(f"{k}: equal size", c) / point(f"{k}: equal rank", c)
                      for k in THREE_ARMS}))
    long = [k for k in size if "30 outer" in k]
    claim("II7", "after 30 outer iterations the equal-size margin is within 0.002 of zero",
          lambda c: (all(abs(point(k, c)) <= 0.002 for k in long), {k: point(k, c) for k in long}))

    def swept(key: str, lam: float) -> str:
        label = {"mlsae": "Pythia-410m, MLSAE, seed 0", "l1": "Pythia-410m, L1",
                 "untrained-l1": "untrained Pythia-410m, L1", "gpt2-l1": "GPT-2-small, L1",
                 "gpt2-untrained-l1": "untrained GPT-2-small, L1"}[key]
        return f"{label}: equal rank" if lam == 1 else f"penalty {lam:g}, {key}: equal rank"
    gaps["Pythia-410m, MLSAE, seed 0: equal rank"] = {"intervals": {
        c: [gap((f"{E}mlsae-s0", SSM), (f"{E}mlsae-s0", R32), c)] for c in CODES}}
    claim("II8", "on Pythia-410m the SSM is ahead at penalties 0.3, 1 and 3 (both dictionaries)",
          lambda c: (all(cis(swept(d, x), c)[0]["ci_lo"] > 0 for d in ("mlsae", "l1")
                         for x in (0.3, 1, 3)),
                     {d: {x: point(swept(d, x), c) for x in (0.3, 1, 3)} for d in ("mlsae", "l1")}))
    claim("II9", "at penalty 10 it falls behind (both dictionaries)",
          lambda c: (all(cis(swept(d, 10), c)[0]["ci_hi"] < 0 for d in ("mlsae", "l1")),
                     {d: point(swept(d, 10), c) for d in ("mlsae", "l1")}))
    claim("II10", "at penalty 30, 100 steps give no usable codes (SSM below 0.5 held out)",
          lambda c: (r2(f"{E}mlsae-lam30", SSM, c) < 0.5,
                     {a: r2(f"{E}mlsae-lam30", a, c) for a in (SSM, R32)}))

    def at_ssm_sparsity(key: str, c: str) -> dict[float, float]:
        """Gap with the per-layer decoder's sweep interpolated to the SSM's L0."""
        stem, one, lams = SWEEPS[key]
        fits = {x: name(one if x == 1 else f"{stem}-lam{x:g}") for x in lams}
        get = {(x, a): arms.loc[(f, a, c)] for x, f in fits.items() for a in (SSM, R32)}
        base = sorted((get[x, R32]["l0_of_slots"], get[x, R32]["r2"]) for x in lams)
        xs, ys = zip(*base, strict=True)
        return {x: float(get[x, SSM]["r2"] - np.interp(get[x, SSM]["l0_of_slots"], xs, ys))
                for x in lams if xs[0] <= get[x, SSM]["l0_of_slots"] <= xs[-1]}
    claim("II11", "the SSM's higher L0 is not what makes the gain (at least 80% of it is left "
          "against the per-layer sweep at the SSM's L0)",
          lambda c: (at_ssm_sparsity("mlsae", c)[1] >= 0.8 * point(swept("mlsae", 1), c),
                     {d: at_ssm_sparsity(d, c) for d in SWEEPS}))

    def tied(c: str):
        cells = {}
        for key, (t, f) in TIED_FITS.items():
            b = ss(f, R32, c)
            a, s, tot = ss(t, TIED, c), ss(f, SSM, c), layers[f"{name(f)}|ss_tot"]
            cells[key] = {"tied": r2(t, TIED, c), "per_layer": r2(f, R32, c), "ssm": r2(f, SSM, c),
                          "share": float((b - a).sum() / (b - s).sum()),
                          "largest_layer": float(((b - a).sum(0) / tot.sum(0)).max())}
        return v.three_way("N1", [x["share"] for x in cells.values()]) == "output dimension", cells
    claim("II12", "with one output factor for state and feedthrough at most 20% of the gain is "
          "left (rule of check N1)", tied)

    def blind(c: str):
        cells = []
        for key, (fit, share, offset, codes, frozen) in PLANTED.items():
            plain, t0 = NO_SIGNAL[codes]
            fr = {r["model"]: r["test_r2"] for r in json.loads(
                (ROOT / frozen / "tables/baseline_clt.json").read_text())["rows"]}
            small = "per_layer_packed" if "per_layer_packed" in fr else "per_layer"
            g = {"tied": r2(fit, TIED, c) - r2(fit, R32, c),
                 "tied_none": r2(t0, TIED, c) - r2(plain, R32, c),
                 "untied": r2(fit, SSM, c) - r2(fit, R32, c),
                 "untied_none": r2(plain, SSM, c) - r2(plain, R32, c)}
            cells.append({"cell": key, "share": share, "offset": offset,
                          "frozen_gain": fr["ssm_tied"] - fr[small], **g,
                          "tied_move": g["tied"] - g["tied_none"],
                          "untied_move": g["untied"] - g["untied_none"]})
        strong = [x for x in cells if x["share"] == 0.15]
        return blindness_verdict(strong) == "blind wherever we planted", cells
    claim("II13", "planting a cross-layer signal moves the refit scores by at most 20% of what "
          "frozen codes credit (rule of check Z4, the four strong plantings)", blind)
    claim("II14", "the SSM's gain is smaller with the signal than without in three of four",
          lambda c: (sum(x["untied_move"] < 0 for x in blind(c)[1] if x["share"] == 0.15) >= 3,
                     {x["cell"]: x["untied_move"] for x in blind(c)[1]}))

    def scrambled(c: str):
        out = {}
        for key, (s, full, twin, stopped) in SCRAMBLED.items():
            g = r2(s, SSM, c) - r2(s, R32, c)
            real = r2(full, SSM, c) - r2(full, R32, c)
            out[key] = {"gain": g, "real": real, "share": g / real}
            if stopped:
                out[key] |= {"share_both_stopped": g / (r2(stopped, SSM, c) - r2(stopped, R32, c)),
                             "share_ssm_stopped": g / (r2(stopped, SSM, c) - r2(twin, R32, c))}
        rows = [out["mlsae"]["share"], out["mlsae"]["share_both_stopped"], out["l1"]["share"]]
        half = all(x["share"] >= 0.49 for x in out.values())
        return v.three_way("N2", rows) == "partial" and half, out
    claim("II15", "with nothing between the layers about half to all of the gain is left (row "
          "'partial' of check N2, no share below the recorded 49%)", scrambled)

    pca = json.loads((ROOT / f"{H}output-dimension/tables/output_dimension.json"
                      ).read_text())["pca"]
    nets = MODELS | {"p410-untrained": "untrained Pythia-410m, L1",
                     "gpt2-untrained": "untrained GPT-2-small, L1"}
    claim("II16", "the gain stays below what 32 more principal components are worth, in all "
          "seven networks",
          lambda c: (all(point(f"{k}: equal rank", c) < pca[m]["r64_minus_r32"]
                         for m, k in nets.items()),
                     {m: point(f"{k}: equal rank", c) / pca[m]["r64_minus_r32"]
                      for m, k in nets.items()}))

    def series(c: str, kind: str = "rank") -> dict[str, list[float]]:
        return {m: [g["value"] for g in cis(f"{k}: equal {kind}", c)] for m, k in MODELS.items()}

    def growth(c: str):
        s = series(c)
        out = v.depth_growth_verdict({6: s["p70"], 12: s["p160"], 24: s["p410"]})
        return out["verdict"] == "growth stands", out["steps"]
    claim("II17", "the equal-rank gain grows with depth within Pythia (rule of check J3)", growth)
    claim("II18", "GPT-2-small and the Qwen2 prefix gain as much with 12 layers as Pythia with 24, "
          "and more than twice what Pythia gains with 12",
          lambda c: ((s := {m: float(np.mean(x)) for m, x in series(c).items()})
                     and min(s["gpt2"], s["qwen"]) >= max(s["p410"], 2 * s["p160"]), s))

    def untrained(c: str):
        out = {}
        for net, a, b in (("p410", "l1", "untrained-l1"), ("gpt2", "gpt2-l1", "gpt2-untrained-l1")):
            t, u = ({x: point(swept(k, x), c) for x in (0.3, 1, 3, 10)} for k in (a, b))
            out[net] = {"trained": t, "untrained": u, **v.untrained_share_verdict(t, u)}
        return (all(x["share"] >= 0.8 and x["untrained"][1] >= x["trained"][1]
                    for x in out.values()), out)
    claim("II19", "the untrained networks gain at least as much (rule of check J4, and at "
          "penalty 1)", untrained)

    def coverage(c: str):
        a, b = f"{E}mlsae-s0", f"{E}mlsae-12l"
        ga, gb = ((ss(f, R32, c) - ss(f, SSM, c))[:, :12].sum(1) for f in (a, b))
        tot, answers = layers[f"{b}|ss_tot"].sum(1), layers[f"{b}|answer"]
        d = cluster_ratio_ci(ga - gb, tot, answers)
        part = {arm: cluster_ratio_ci((ss(b, arm, c) - ss(a, arm, c)[:, :12]).sum(1), tot, answers)
                for arm in (SSM, R32)}
        return v.coverage_verdict(d) == "coverage adds at fixed targets", {
            "fit_24": cluster_ratio_ci(ga, tot, answers), "fit_12":
            cluster_ratio_ci(gb, tot, answers), "difference": d, "fit_24_minus_12": part}
    claim("II20", "on layers 0-11 the 24-layer fit gains more than the 12-layer one (check I)",
          coverage)

    best = {"Pythia-410m": [k for k in THREE_ARMS if k.startswith("Pythia-410m")
                            and "tmpl" not in k and "disjoint" not in k],
            "GPT-2-small": [k for k in THREE_ARMS if k.startswith("GPT-2")]}
    claim("II21", "no decoder of Pythia-410m's codes reaches the ridge regression on the layer's "
          "input (0.921)",
          lambda c: ((top := {m: max(r2(f, a, c) for k in ks for f in THREE_ARMS[k][0]
                                     for a in (SSM, R32, R64)) for m, ks in best.items()})
                     and top["Pythia-410m"] < RIDGE["Pythia-410m"],
                     top | {"gpt2 rank 64, seed 0": r2(f"{E}gpt2-s0", R64, c)}))

    shuffled = {}
    for d in ("mlsae", "l1"):
        for c, run_name in (("recorded", f"{H}shuffled-{d}"), ("exact", f"{args.runs}shuffled-{d}"),
                            ("common", f"{args.runs}shuffled-{d}-common")):
            p = ROOT / run_name / "tables/shuffled_latents.json"
            if not p.exists():
                missing.append(run_name)
                continue
            j = json.loads(p.read_text())
            t = pd.DataFrame(j["rows"]).query("codes == 'steps 100'")
            active = t.assign(s=t["shuffle"] >= 0).groupby(["arm", "s"])["l0_of_alive"].mean()
            shuffled.setdefault(c, {}).update({f"{d}/{a}": {
                "kept": x, "active_ratio": float(active[a, True] / active[a, False])}
                for a, x in j["retention"].items()})
    claim("II22", "after 100 steps a decoder whose latents are exchanged keeps at least 90% of "
          "its score (rule of check O)",
          lambda c: (v.three_way("O", [x["kept"] for x in shuffled[c].values()])
                     == "insensitive to feature identity" and len(shuffled[c]) == 6, shuffled[c]))

    cc = {}
    p = ROOT / f"{args.runs}crossclass/tables/crossclass.json"
    if p.exists():
        j = json.loads(p.read_text())
        old = json.loads((ROOT / f"{H}crossclass/tables/crossclass.json").read_text())
        cc["recorded"] = {"matrix": j["matrix"], "refit": j["matrix_bias_refit"],
                          "shuffled": j["matrix_bias_refit_shuffled"]}
        cc["gate"] = max(abs(j[t][a][b] - old[t][a][b]) for t in (
            "matrix", "matrix_bias_refit", "matrix_bias_refit_shuffled") for a in j["classes"]
            for b in j["classes"])
        for rule, x in j["by_step"].items():  # the common step is stored under its number
            cc["exact" if rule == "exact" else "common"] = x

    def transfer(c: str):
        x = {t: v.crossclass_verdict(cc[c][t]) for t in ("matrix", "refit", "shuffled")}
        return x["refit"]["verdict"] == "withdrawn", x
    claim("II23", "with the intercept refit the decomposition of one class keeps more than 20% "
          "on another (check Q1 stays withdrawn)", transfer)

    top = arms.reset_index()
    levels = top[top["fit"].isin([f"{E}mlsae-s0", f"{E}l1-s0", f"{E}topk-s0"])]
    # the recorded step: 1/L where the backtracking starts (the value the fit's own training
    # ended with) and where it ends
    steps: dict[str, dict] = {}
    for r in top[top["codes"] == "recorded"].to_dict("records"):
        start = torch.load(ROOT / r["fit"] / "checkpoints" / f"{r['arm']}.pt", map_location="cpu",
                           weights_only=False)["meta"]["lipschitz"]
        steps.setdefault(r["fit"], {})[r["arm"]] = [float(start), float(r["lipschitz"])]

    # fits whose training codes were solved further too (400 steps per update)
    deep = {}
    for key, fit in (("mlsae", f"{E}mlsae-deep"), ("l1", f"{E}l1-deep"),
                     ("topk", f"{args.runs}topk-deep")):
        p = ROOT / fit / "tables/solver_budget.json"
        if not p.exists():
            missing.append(fit)
            continue
        found = json.loads(p.read_text())["gaps"]
        deep[key] = {f"{kind}/{at}": found[f"{kind}/{at}"]["answer"]
                     for kind in ("rank_matched", "param_matched") for at in ("100", "solved")}

    def different(a: str, b: str) -> list[int]:
        both = [x for x in steps.values() if a in x and b in x]
        return [sum(x[a][1] != x[b][1] for x in both), len(both)]
    ends = top.pivot_table(index=["fit", "arm"], columns="codes", values="lipschitz")
    out = {"comparisons": gaps, "claims": claims, "crossclass_gate": cc.get("gate"),
           "recorded_lipschitz_start_end": steps,
           "fits_ending_on_different_recorded_steps": {"equal size": different(SSM, R64),
                                                       "equal rank": different(SSM, R32)},
           # 1/L_max is the longest step that is safe for any codes; backtracking can pass it
           "decoders_ending_on_a_step_longer_than_exact": [
               int((ends["recorded"] < ends["exact"]).sum()), len(ends)],
           "trained_on_solved_codes": deep,
           "levels": levels[["fit", "arm", "codes", "lipschitz", "steps", "r2", "l0_of_alive"]
                            ].to_dict("records"),
           "active_outside_alive": int(top["active_outside_alive"].sum()),
           "uncertified": [{k: r[k] for k in ("fit", "arm", "rel_duality_gap")}
                           for r in top[top["codes"] == "solved"].to_dict("records")
                           if not r["rel_duality_gap"] <= 1e-3],
           "missing": sorted(set(missing))}
    run.save_json("tables/summary.json", out)
    pd.DataFrame([{"check": k, "claim": x["claim"], "row": x["row"],
                   **{c: x["cells"].get(c, {}).get("holds") for c in CODES}}
                  for k, x in claims.items()]).to_csv(run.path("tables/claims.csv"), index=False)
    print(pd.DataFrame(table).pivot_table(index=["comparison", "row"], columns="codes",
                                          values="gap", sort=False).reindex(columns=CODES).round(4)
          .to_string())
    for k, x in claims.items():
        print(f"{k:5s} {x['row']:24s} {x['claim']}")
    print("missing:", out["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
