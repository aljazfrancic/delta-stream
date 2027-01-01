#!/usr/bin/env python3
"""Generate the curated headline paper-figure set as clean SVG (Phase-4 D2).

Reads only saved ``tables/`` across run dirs — no model, no GPU — and writes
``figures/figNN_*.svg`` at the repo root. Unlike ``scripts/replot.py`` (which
re-emits each run's own diagnostics in place), this driver *combines* runs into
the figures the paper actually uses, including the cross-store views where the
newer data changes the picture: factual-vs-generic tautology (T1), the
three-axis CLT comparison (R1/R2/R3), and the two-dictionary R7 state probe.

Usage:  python scripts/make_paper_figures.py [--out figures]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from layer_dynamics import figures

ROOT = Path(__file__).resolve().parent.parent


def find_run(pattern: str, *, general: bool = False, exact: bool = False) -> Path | None:
    """Latest run whose name contains ``pattern`` (``exact``: ends with it)."""
    cands = [p for p in ROOT.glob(f"runs/*{pattern}{'' if exact else '*'}") if p.is_dir()
             and (("general" in p.name) == general)]
    return sorted(cands, key=lambda p: p.name)[-1] if cands else None


def tbl_csv(pattern: str, name: str, *, general: bool = False, exact: bool = False,
            **kw) -> pd.DataFrame | None:
    r = find_run(pattern, general=general, exact=exact)
    p = r / "tables" / name if r else None
    return pd.read_csv(p, **kw) if p and p.exists() else None


def tbl_json(pattern: str, name: str, *, general: bool = False,
             exact: bool = False) -> dict | None:
    r = find_run(pattern, general=general, exact=exact)
    p = r / "tables" / name if r else None
    return json.loads(p.read_text()) if p and p.exists() else None


# --- builders: each returns a Figure or None (source missing) ---------------

def h1_predictability():
    """fig01: the recorded low-rank ridge and the two cuts of it without our error (check JJ)."""
    df, cuts = tbl_csv("ph1-step3-410md", "ridge_r2.csv"), tbl_csv("v11t-ridge", "ridge_cut.csv")
    if df is None or cuts is None:
        return None
    return figures.ridge_cuts(df, cuts[cuts["store"] == "410"].reset_index(drop=True))


def h1_ar():
    """fig02: one kernel for all layers, cut as registered and uncut (check JJ)."""
    df = tbl_csv("ph1-step5-410md", "ar_r2.csv")
    js = tbl_json("v11t-lags-410", "lag_order.json", exact=True)
    if df is None or js is None:
        return None
    return figures.lag_curves(js["pooled"]["updates"], df[df["label"].fillna("null") == "null"])


def h1_granger():
    df = tbl_csv("ph1-step5-410md", "granger_real.csv")
    if df is None:
        return None
    # 10th-pass review: mark the Bonferroni cut on the colour bar — on the 0–300
    # −log10 p scale the deepest lag-20 cells render near-black, visually
    # indistinguishable from "not significant" without the reference line.
    thr = -math.log10(0.05 / len(df))
    return figures.granger_heatmap(
        df, title=r"Granger nested-F ($-\log_{10}\, p$): depth structure to lag 20",
        thr=thr)


def h2_cross_band():
    """fig04: the cross-band test on the trained network, on an untrained one, and on data in
    which one kernel does serve every depth (v1.1 check Y4)."""
    df = tbl_csv("ph2-step1-410md", "cross_band_r2.csv")
    cells = {t: tbl_json(run, "h2_controls.json", exact=True) for t, run in (
        ("untrained network", "v11i-h2-410-untrained"),
        ("one planted kernel", "v11i-h2-410-planted"))}
    if df is None or not all(cells.values()):
        return None
    df = df.set_index(df.columns[0])
    trained = {a: {b: float(df.loc[a, f"eval_{b}"]) for b in df.index} for a in df.index}
    return figures.cross_band_panels(
        {"trained network": trained} | {t: c["cross_band"] for t, c in cells.items()})


def kstar():
    """fig05: one fit per layer and number of lags, nothing cut (check JJ), and the recorded k*."""
    rec, t = tbl_csv("ph2-step2-410md", "per_depth_kstar.csv"), tbl_csv("v11t-summary",
                                                                       "per_layer.csv", exact=True)
    if rec is None or t is None:
        return None
    return figures.order_by_depth(t[(t["store"] == "410") & (t["arm"] == "uncut")], rec)


def fitted_bias() -> dict | None:
    """Corrected numbers (v1.1 check J): every reconstruction comparison with the bias at its
    exact minimiser. The recorded tables under-fit it in some decoders and not in others."""
    return tbl_json("v11e-summary", "fitted_bias_summary.json")


def depth_scaling():
    js, fix = tbl_json("crossmodel", "depth_scaling_gaps.json"), fitted_bias()
    if not js or not fix:
        return None
    rows = js if isinstance(js, list) else js["rows"]
    key = {"Pythia-70m": "p70", "Pythia-160m": "p160", "Pythia-410m": "p410",
           "GPT-2-small": "gpt2"}
    rank, param = (fix["J3_depth"][k] for k in ("rank_matched", "param_matched"))
    for r in rows:
        m = key.get(r["label"], "qwen" if r["family"] == "Qwen" else None)
        r.update(knee_mean=rank[m]["mean"], knee_sd=rank[m]["sd"],
                 param_mean=param[m]["mean"], param_sd=param[m]["sd"])
    # refit stability has its own table since check Y8
    return figures.depth_scaling(rows, stability=False)


def sweep_pareto():
    """fig07: both λ sweeps of the corrected fits, with 100-step and with solved codes."""
    sweeps = {}
    for name, stem, lams in (("MLSAE", "mlsae", (0.3, 1, 3, 10, 30)),
                             ("trained L1", "l1", (0.3, 1, 3, 10))):
        rows = []
        for lam in lams:
            run = f"v11e-{stem}-s0" if lam == 1 else f"v11e-{stem}-lam{lam:g}"
            df = tbl_csv(f"{run}-solved", "sweep_solved.csv", exact=True)
            if df is None:
                return None
            rows.append(df.assign(lambda_l1=lam))
        sweeps[name] = pd.concat(rows, ignore_index=True)
    js = tbl_json("baseline-pareto", "baseline_comparison.json")
    return None if js is None else figures.sweep_pareto(
        sweeps, implied_r2=js["baseline_B_mlsae_implied_delta"]["r2"])


def clt_three_axis():
    """SSM, per-layer decoder and residual-write CLT on frozen sources: size, model, data."""
    fix, recount = fitted_bias(), tbl_csv("v11d-alive-params", "alive_params.csv")
    if fix is None or recount is None:
        return None
    clt, recount = fix["J5_clt"], recount.set_index(["family", "rank"])
    # Panel A: one optimisation budget at every size; the axis counts slots with a latent.
    budget: dict[str, list] = {}
    for run, rk in (("clt-410-r16", 16), ("clt-410-r32", 32), ("clt-410-r64", 64),
                    ("clt-410-pl128", 128)):
        for fam, r2 in clt[run]["r2"].items():
            n = recount.loc[(fam, rk), "n_params_alive"]
            budget.setdefault(fam, []).append((n / 1e6, r2, rk))
    # v1.1 check X2: a per-layer decoder of the rank-32 transcoder's size (size is linear in rank)
    wide = tbl_json("v11h-per-layer-r312", "baseline_clt.json", exact=True)
    if wide:
        n32, n128 = (recount.loc[("per_layer", r), "n_params_alive"] for r in (32, 128))
        budget["per_layer"].append(((n32 + (312 - 32) * (n128 - n32) / 96) / 1e6,
                                    wide["rows"][0]["test_r2"], 312))

    def point(run):
        g = clt[run]["gaps"]["ssm-clt_full"]
        return (g["gap"], *(g["example_ci"] if "ci_lo" not in g else (g["ci_lo"], g["ci_hi"])))
    model_gaps = [(label, *point(run), True) for label, run in (
        ("Pythia-70m (6L)", "clt-p70"), ("GPT-2-small (12L)", "clt-gpt2"),
        ("Pythia-160m (12L)", "clt-p160"), ("Qwen2-0.5B (12L prefix)", "clt-qwen"),
        ("Pythia-410m (24L)", "clt-410-r32"))]
    n_curve = [(clt[r]["n_train"], *point(r))
               for r in ("clt-410-n300", "clt-410-n600", "clt-410-r32")]
    return figures.clt_three_axis(budget, model_gaps, n_curve)


def distributed_code():
    """fig09: the group ablation and its controls on the corrected fits, both dictionaries, on
    the scales of probability and log-probability (v1.1 check GG1)."""
    js = tbl_json("v11q-summary", "summary.json", exact=True)
    cells = tbl_csv("v11q-summary", "cells.csv", exact=True)
    if js is None or cells is None:
        return None
    return figures.group_ablation(
        cells, {"mlsae": "MLSAE (TopK) dictionary", "l1": "trained L1 dictionary"},
        {f: v["clean"] for f, v in js["fits"].items()})


def crossclass():
    """fig10: class transfer before and after refitting only the intercept (v1.1 check Q1)."""
    js = tbl_json("v11h-crossclass", "crossclass.json", exact=True)
    return figures.crossclass(js) if js else None


def seed_stability():
    """fig11: per-feature against system-level refit stability, three refits on one split, latents
    ranked as (layer, latent) pairs (v1.1 check Y8)."""
    js = tbl_json("v11i-gauge-latents", "gauge_stability.json", exact=True)
    pf = tbl_csv("v11i-gauge-latents", "gauge_perfeature_cos.csv", exact=True)
    l1 = tbl_json("v11i-strata-l1", "refit_strata.json", exact=True)
    if not js or pf is None or l1 is None:
        return None
    # R12 retired cosine-of-sorted-spectrum statistics as near-vacuous (random spectra score
    # 0.999), so the bar panel plots 1 − the median relative modulus difference instead.
    r12 = tbl_json("v11h-operator-fixedsplit", "aL_stats.json", exact=True) or {}
    return figures.gauge_full(
        js["summary"], pf["raw_D_cos"].to_numpy(), pf["impulse_cos"].to_numpy(),
        spectrum_reldiff=r12.get("cross_seed_modulus_rel_diff_mean"),
        l1_note="over the trained L1 dictionary the 200 heaviest latents\n"
                f"reach match@0.7 = {l1['top']['200']['match']:.2f}")


def aL_spectrum():
    """fig12: the corrected L1 fit's spectrum; the state path on real, untrained and
    depth-scrambled data (v1.1 check V)."""
    spec = tbl_csv("v11h-operator-fixedsplit", "spectrum_by_depth.csv", exact=True)
    js = tbl_json("v11h-summary", "summary.json", exact=True)
    if spec is None or not js:
        return None
    look = (("l1", "trained network, L1", "-o", "tab:purple"),
            ("mlsae", "trained network, MLSAE", "-s", "tab:blue"),
            ("untrained-l1", "untrained network, L1", ":^", "0.5"),
            ("scrambled-l1", "layers scrambled, L1", "--o", "tab:orange"),
            ("scrambled-mlsae", "layers scrambled, MLSAE", "--s", "tab:red"))
    fits = js["V"]["fits"]
    return figures.aL_spectrum(spec, paths=[(lab, fits[k]["ratio_to_gap1"], style, color)
                                            for k, lab, style, color in look])


def source_prefix():
    """fig13: the mean-initialised rerun (v1.1 check B) over the recorded sweep."""
    rerun = tbl_json("v11c-prefix-mean-init", "embed_only.json")
    recorded = tbl_json("e5-prefix", "embed_only.json")
    if not (rerun and rerun.get("rows")):
        return None
    return figures.source_prefix(rerun, notes=True, recorded=recorded,
                                 carry_cutoffs=(3, 7, 11))


def removed_sweeps(store: str) -> dict | None:
    """AR(1) against the number of state directions removed (T1) and split (T5): one uncut kernel
    for all depths (check JJ) and one per depth (check HH), on every depth a lag exists for."""
    out = {}
    for name, suffix, key in (("one kernel for all depths", "v11t-kernels", "shared"),
                              ("one kernel per depth", "v11r-kernels", "layer")):
        js = tbl_json(f"{suffix}-{store}", "layer_kernels.json", exact=True)
        if js is None:
            return None
        sweep = {int(m): c for m, c in sorted(js["sweep"].items(), key=lambda v: int(v[0]))}
        out[name] = {"left": {m: c["removed"][key]["of its own variance"]
                              for m, c in sweep.items()}} | {
            part: {m: c["split"][key][part] for m, c in sweep.items() if m}
            for part in ("persistent", "complement")}
    return out


def stripped_scores():
    """fig14, T1: factual prompts and generic text."""
    found = {n: removed_sweeps(s) for n, s in (("factual", "410"), ("generic", "generic"))}
    if None in found.values():
        return None
    return figures.stripped_scores({k: {n: f[k]["left"] for n, f in found.items()}
                                    for k in found["factual"]})


def split_scores():
    """fig15, T5: factual prompts."""
    found = removed_sweeps("410")
    return figures.split_scores(found) if found else None


def state_probe():
    """fig16: the state probe with depth-causal codes (v1.1 check A), both dictionaries. The
    in-panel intervals resample answers, as those in the text do."""
    dfs, notes = {}, {}
    clustered = tbl_json("v11h-summary", "summary.json", exact=True)
    if not clustered:
        return None
    majority = None
    for source, title in (("mlsae", "MLSAE (TopK) dictionary, corrected fit"),
                          ("l1", "trained L1 dictionary, corrected fit")):
        df = tbl_csv(f"v11f-probe-{source}", "state_probe_causal.csv")
        js = tbl_json(f"v11f-probe-{source}", "state_probe_causal.json")
        if df is None or js is None:
            continue
        dfs[title] = df
        majority = js["majority_acc"]["object"]
        a, b = (clustered["A_probe_clustered"][f"{source}/state_causal-{arm}/object"]
                for arm in ("prefix_pca_causal", "feed_prev_causal"))
        notes[title] = (f"layers 8–15, codes from $\\Delta_{{<\\ell}}$:\n"
                        f"state − PCA {a['value']:+.3f} [{a['ci_lo']:+.3f}, {a['ci_hi']:+.3f}]\n"
                        f"state − feedthrough {b['value']:+.3f} "
                        f"[{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}]")
    if not dfs:
        return None
    return figures.state_probe_causal(dfs, majority=majority, notes=notes)


def solver_budget():
    """fig17: the corrected fits' gaps against the encoder's step budget (v1.1 checks E, J)."""
    panels = {}
    for suffix, title in (("v11e-mlsae-s0", "MLSAE (TopK) sources"),
                          ("v11e-l1-s0", "trained-L1 sources")):
        df = tbl_csv(suffix, "solver_path.csv", exact=True)
        js = tbl_json(suffix, "solver_budget.json", exact=True)
        if df is None or js is None:
            return None
        panels[title] = (df, js["gaps"])
    return figures.solver_budget(panels)


def output_dimension():
    """fig18: the equal-rank gain against output dimensions (v1.1 check N)."""
    new, fix = tbl_json("v11h-summary", "summary.json", exact=True), fitted_bias()
    if not new or not fix or len(new["N1"]["cells"]) < 4:
        return None
    names = {"mlsae-s0": "MLSAE\nfit 1", "mlsae-s1": "MLSAE\nfit 2", "mlsae-s2": "MLSAE\nfit 3",
             "l1-s0": "trained L1"}
    cells = {}
    for run, label in names.items():
        wide = tbl_json(f"v11e-{run}", "solver_budget.json", exact=True)["arms"]["base_r64"]
        cells[label] = {**new["N1"]["cells"][run], "base64": wide}
    pca, rank = new["N_pca"]["pca"], fix["J3_depth"]["rank_matched"]
    untrained = {m: fix["J4_untrained_share"][m]["untrained"]["1.0"] for m in ("p410", "gpt2")}
    look = {"p70": ("Pythia-70m", (7, -4), "left"), "p160": ("Pythia-160m", (7, -4), "left"),
            "p410": ("Pythia-410m", (-7, -9), "right"), "gpt2": ("GPT-2-small", (-7, 6), "right"),
            "qwen": ("Qwen2 prefix", (7, -10), "left")}
    points = [{"x": pca[m]["r64_minus_r32"], "y": rank[m]["mean"], "sd": rank[m]["sd"],
               "trained": True, "label": lab, "offset": off, "ha": ha}
              for m, (lab, off, ha) in look.items()]
    points += [{"x": pca[f"{m}-untrained"]["r64_minus_r32"], "y": y, "trained": False,
                "label": lab, "offset": off, "ha": ha} for (m, y), (lab, off, ha) in zip(
                    untrained.items(), (("410m, untrained", (7, 5), "left"),
                                        ("GPT-2-small, untrained", (-7, 5), "right")),
                    strict=True)]
    return figures.output_dimension(cells, points)


def direct_effects():
    """fig19: what layers pass on, measured in the network, the sizes of the updates and the scores
    (v1.1 checks Z1, AA1, CC1, with the intervals of BB1)."""
    js = tbl_json("v11m-summary", "summary.json", exact=True)
    old = tbl_json("v11l-summary", "summary.json", exact=True)
    pairs = tbl_csv("v11m-summary", "pairs_410.csv", exact=True)
    if not js or not old or pairs is None:
        return None
    layers = {}
    for run, label, style, color in (("410", "Pythia-410m", "-", "C0"),
                                     ("gpt2", "GPT-2-small", "-s", "C1"),
                                     ("410-untrained", "410m, untrained", "--", "0.5")):
        t = tbl_csv(f"v11j-effects-{run}", "layers.csv", exact=True)
        layers[label] = t.assign(context_share=t["context"] / t["total_variance"]), style, color
    names = {"410": "Pythia-410m", "p160": "Pythia-160m", "gpt2": "GPT-2-small",
             "qwen": "Qwen2 prefix"}
    cells = {}
    for k, label in names.items():
        new = js["networks"][k]
        cells[label] = {"size": {"distance": new["codes"]["query"]["size_minus_distance"]}} | {
            m: {"distance": old["networks"][k][kind][m]["query"]["minus_distance"],
                "beyond": new[kind]["query"]["scores"][m]["beyond_size_and_distance"]}
            for kind, ms in (("codes", ("clt", "ssm")), ("writes", ("lag", "unique"))) for m in ms}
    return figures.direct_effects(layers, pairs, cells)


PAPER_FIGURES = [
    ("fig01_h1_predictability", h1_predictability),
    ("fig02_h1_ar_r2_vs_k", h1_ar),
    ("fig03_h1_granger_real", h1_granger),
    ("fig04_h2_cross_band", h2_cross_band),
    ("fig05_kstar_vs_depth", kstar),
    ("fig06_depth_scaling", depth_scaling),
    ("fig07_baseline_pareto", sweep_pareto),
    ("fig08_clt_three_axis", clt_three_axis),
    ("fig09_distributed_code", distributed_code),
    ("fig10_crossclass", crossclass),
    ("fig11_seed_stability", seed_stability),
    ("fig12_aL_spectrum", aL_spectrum),
    ("fig13_source_prefix", source_prefix),
    ("fig14_tautology_factual_vs_generic", stripped_scores),
    ("fig15_t5_floor", split_scores),
    ("fig16_state_probe", state_probe),
    ("fig17_solver_budget", solver_budget),
    ("fig18_output_dimension", output_dimension),
    ("fig19_direct_effects", direct_effects),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    figures.apply_style()

    written, skipped = 0, []
    for stem, builder in PAPER_FIGURES:
        try:
            fig = builder()
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{stem}: {type(e).__name__}: {e}")
            continue
        if fig is None:
            skipped.append(f"{stem}: source tables missing")
            continue
        path = figures.save_svg(fig, args.out / f"{stem}.svg")
        written += 1
        rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print(f"  wrote {rel}")
    out = args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out
    print(f"\n{written}/{len(PAPER_FIGURES)} paper figures written to {out}/")
    for s in skipped:
        print(f"  ! skipped {s}")
    return 0 if not skipped else 1  # D1 reproduce.sh relies on this exit code


if __name__ == "__main__":
    raise SystemExit(main())
