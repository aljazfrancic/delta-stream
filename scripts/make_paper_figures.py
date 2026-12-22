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


def find_run(pattern: str, *, general: bool = False) -> Path | None:
    cands = [p for p in ROOT.glob(f"runs/*{pattern}*") if p.is_dir()
             and (("general" in p.name) == general)]
    return sorted(cands, key=lambda p: p.name)[-1] if cands else None


def tbl_csv(pattern: str, name: str, *, general: bool = False, **kw) -> pd.DataFrame | None:
    r = find_run(pattern, general=general)
    p = r / "tables" / name if r else None
    return pd.read_csv(p, **kw) if p and p.exists() else None


def tbl_json(pattern: str, name: str, *, general: bool = False) -> dict | None:
    r = find_run(pattern, general=general)
    p = r / "tables" / name if r else None
    return json.loads(p.read_text()) if p and p.exists() else None


# --- builders: each returns a Figure or None (source missing) ---------------

def h1_predictability():
    df = tbl_csv("ph1-step3-410md", "ridge_r2.csv")
    return figures.ridge_by_layer(df) if df is not None else None


def h1_ar():
    df = tbl_csv("ph1-step5-410md", "ar_r2.csv")
    return figures.ar_r2_vs_k(df) if df is not None else None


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
    df = tbl_csv("ph2-step1-410md", "cross_band_r2.csv")
    if df is None:
        return None
    return figures.cross_band(df, title="H2 fails: every cross-band $R^2$ negative")


def kstar():
    df = tbl_csv("ph2-step2-410md", "per_depth_kstar.csv")
    if df is None:
        return None
    # The one k*>1 bar: Δ_17's lag-1 R² collapses to 0.64 (≈0.86 elsewhere), so the
    # 95%-of-best rule needs a second lag. Store-specific: ℓ=17 is the 410m
    # answer-promotion depth (the R7 state probe jumps 0.57→0.76 there, and the SSM's
    # per-layer reconstruction R² dips to 0.46 there — NOT the source-prefix sweep,
    # which is monotone). Cross-figure pointers live in the paper prose, not in the
    # panels (figure numbers differ between the repo and the paper).
    note = (17, "$\\ell$=17: lag-1 $R^2$ dips to 0.64 —\nthe answer-promotion write"
                "\n(the probe accuracy jumps here)")
    return figures.kstar_vs_depth(df, granger_reach=20, spike_note=note)


def depth_scaling():
    js = tbl_json("crossmodel", "depth_scaling_gaps.json")
    if not js:
        return None
    rows = js if isinstance(js, list) else js["rows"]
    # 10th-pass review: the zoo alone confounds dictionary type with model family
    # (both unstable TopK points are Pythia), so the right panel also carries E2's
    # controlled within-model contrast — trained L1 vs trained TopK on the same
    # 410m activations (match@0.7 means over the three seed pairs: 1.00 vs 0.08).
    extra = []
    for pat, label, sae_type in (("e2-step4-l1-410md", "410m trained L1", "L1"),
                                 ("e2-step4-topk-410md", "410m trained TopK", "TopK")):
        pairs = tbl_csv(pat, "seed_pairs.csv")
        if pairs is not None:
            extra.append({"label": label, "L": 24, "sae_type": sae_type,
                          "seed": float(pairs["match_rate_0.7"].mean())})
    return figures.depth_scaling(rows, extra_seed_pts=extra or None)


def baseline_pareto():
    js = tbl_json("baseline-pareto", "baseline_comparison.json")
    src = tbl_json("ph3-sources-410md", "sources_mlsae.json")
    if js is None or src is None:
        return None
    alive = src["alive_count"]
    return figures.baseline_pareto(js, slots_per_latent=src["M_star"] * len(alive) / sum(alive))


def clt_three_axis():
    """R1/R2/R3 reframe (2026-07-03) — retires the E3/E8 "depth-graded tie" story.

    The E3 tie was an edge-limited reg-grid artifact; with the grid fixed the CLT
    leads at matched per-decoder rank everywhere, but the SSM Pareto-dominates at
    matched TOTAL params and wins outright below ~1k training examples.
    """
    def run_json(suffix):
        """baseline_clt.json of the newest run whose dir name ENDS with suffix
        (tbl_json's substring glob would let ...rank32 match ...rank32-lamprobe)."""
        hits = sorted(p for p in ROOT.glob(f"runs/*{suffix}") if p.is_dir())
        f = hits[-1] / "tables" / "baseline_clt.json" if hits else None
        return json.loads(f.read_text()) if f and f.exists() else None

    def best_rows(*suffixes):
        """Best (max test R²) row per model family across several runs' tables."""
        best: dict[str, dict] = {}
        for suf in suffixes:
            js = run_json(suf)
            if not js:
                continue
            for row in js["rows"]:
                cur = best.get(row["model"])
                if cur is None or row["test_r2"] > cur["test_r2"]:
                    best[row["model"]] = row
        return best

    # Panel A: param-budget Pareto (410m; rank-32 = best across base grid + λ probe;
    # rank-64/128 per_layer points from R9, the 4th-pass param-matched control —
    # per_layer@r64 ≈ ssm@r32, per_layer@r128 ≈ ssm@r64). The run tables count every
    # stored slot; the axis counts the slots that hold a latent (v1.1 recount).
    by_rank = {16: best_rows("r2-clt-410md-rank16"),
               32: best_rows("r2-clt-410md-rank32", "r2-clt-410md-rank32-lamprobe"),
               64: best_rows("r2-clt-410md-rank64", "r9-perlayer-rank64"),
               128: best_rows("r9-perlayer-rank128")}
    recount = tbl_csv("v11d-alive-params", "alive_params.csv")
    if recount is None:
        return None
    recount = recount.set_index(["family", "rank"])
    budget: dict[str, list] = {}
    for rk, fam_rows in by_rank.items():
        for fam, row in fam_rows.items():
            counts = recount.loc[(fam, rk)]
            if counts["n_params_slots"] != row["n_params"]:
                raise ValueError(f"parameter count of {fam} rank {rk} does not match its run")
            budget.setdefault(fam, []).append(
                (counts["n_params_alive"] / 1e6, row["test_r2"], rk))

    # Panel B: SSM−CLT per model at rank 32 (paired CIs; Qwen = pre-review grid, open).
    # The 410m point is the extended-grid (lamprobe) best-of-grid gap −0.0142 — the
    # paper's axis-1 headline — while the other models sit on the shared λ_reg=1
    # grid, so the panel says so per point (10th-pass review; the shared-grid 410m
    # value is −0.0105, the "24L −0.011" of the paper's depth list).
    model_gaps = []
    for label, suf in (("Pythia-70m (6L)", "r1-clt-p70"),
                       ("GPT-2-small (12L)", "r1-clt-gpt2"),
                       ("Pythia-160m (12L)", "r1-clt-p160"),
                       ("Pythia-410m (24L)\n(extended $\\lambda$ grid)",
                        "r2-clt-410md-rank32-lamprobe")):
        js = run_json(suf)
        ci = (js or {}).get("paired_bootstrap_cis", {}).get("ssm_minus_clt_full")
        if ci:
            model_gaps.append((label, ci["gap"], ci["ci_lo"], ci["ci_hi"], True))
    e8 = run_json("e8-clt-qwen")
    if e8 and "ssm_vs_clt_test_r2_gap" in e8:
        g = e8["ssm_vs_clt_test_r2_gap"]
        model_gaps.append(("Qwen2-0.5B (12L)\n(coarse $\\lambda$ grid, no CI)", g, g, g, False))

    # Panel C: sample-efficiency (410m rank 32, consistent λ≤1 grid across N)
    n_curve = []
    for n, suf in ((300, "r3-clt-410md-n300"), (600, "r3-clt-410md-n600"),
                   (1244, "r2-clt-410md-rank32")):
        js = run_json(suf)
        ci = (js or {}).get("paired_bootstrap_cis", {}).get("ssm_minus_clt_full")
        if ci:
            n_curve.append((n, ci["gap"], ci["ci_lo"], ci["ci_hi"]))

    if not (budget and model_gaps and n_curve):
        return None
    return figures.clt_three_axis(budget, model_gaps, n_curve)


def distributed_code():
    js = tbl_json("e1-distributed", "distributed_control.json")
    return figures.distributed_control(
        js, title="Causal null: group effect is magnitude-driven") if js else None


def crossclass():
    js = tbl_json("crossclass", "crossclass.json")
    return figures.crossclass(js) if js else None


def seed_stability():
    js = tbl_json("gauge", "gauge_stability.json")
    if not js or "summary" not in js:
        return None
    # R12 retired cosine-of-sorted-spectrum statistics as near-vacuous (random
    # spectra score 0.999), so the bar panel no longer plots the gauge run's
    # eig_spectrum_mean_cos; the honest cross-seed agreement is 1 − the median
    # relative modulus difference, which lives in R12's aL_stats.json.
    r12 = tbl_json("r12-aL-operator-invariance", "aL_stats.json") or {}
    reldiff = r12.get("cross_seed_modulus_rel_diff_mean")
    pf = tbl_csv("gauge", "gauge_perfeature_cos.csv")  # persisted by reproduce_full_figs.py
    if pf is not None:
        return figures.gauge_full(js["summary"], pf["raw_D_cos"].to_numpy(),
                                  pf["impulse_cos"].to_numpy(),
                                  spectrum_reldiff=reldiff)
    return figures.gauge_bars(js["summary"], spectrum_reldiff=reldiff)


def aL_spectrum():
    spec = tbl_csv("aL-operator", "spectrum_by_depth.csv")
    decay = tbl_csv("aL-operator", "state_path_decay.csv")
    return figures.aL_spectrum(spec, decay) if spec is not None else None


def source_prefix():
    """fig13: the mean-initialised rerun (v1.1 check B) over the recorded sweep."""
    rerun = tbl_json("v11c-prefix-mean-init", "embed_only.json")
    recorded = tbl_json("e5-prefix", "embed_only.json")
    if not (rerun and rerun.get("rows")):
        return None
    return figures.source_prefix(rerun, notes=True, recorded=recorded,
                                 carry_cutoffs=(3, 7, 11))


def tautology_factual_vs_generic():
    """T1 persistence-stratified AR: factual + generic overlaid, at a common k.

    The per-store `t1_persistence_sweep.csv` takes a max over the k sweep, and the
    winning k sets how many depths get scored (ℓ ≥ k), so overlaying two stores that
    selected different k compares different depth sets. R13 recomputes the sweep at
    k=1 (all feasible depths) for every store; that is what this figure plots.
    """
    df = tbl_csv("r13-common-depth-pressure", "t1_common_depth.csv")
    if df is None:
        return None
    dfs = {}
    for name, store in (("factual", "410m-factual-trained"),
                        ("generic", "410m-generic-trained")):
        sub = df[df["store"] == store]
        if not sub.empty:
            dfs[name] = sub
    return figures.tautology_t1(dfs, r2_col="real_r2", fixed_k=True) if dfs else None


def t5_floor():
    df = tbl_csv("t5-taut-floor", "t5_taut_floor.csv")
    if df is None:
        return None
    stats = tbl_json("t5-taut-floor", "t5_stats.json") or {}
    return figures.t5_floor(df, r2_full=stats.get("r2_full"), label="factual")


def state_probe():
    """fig16: the state probe with depth-causal codes (v1.1 check A), both dictionaries."""
    dfs, notes = {}, {}
    majority = None
    for suffix, title in (("v11c-probe-causal-mlsae", "mlsae (TopK) sources"),
                          ("v11c-probe-causal-l1", "trained-L1 sources")):
        df = tbl_csv(suffix, "state_probe_causal.csv")
        js = tbl_json(suffix, "state_probe_causal.json")
        if df is None or js is None:
            continue
        dfs[title] = df
        majority = js["majority_acc"]["object"]
        bc = js["band_contrasts"]
        a = bc["object/state_causal−prefix_pca_causal/mid"]
        b = bc["object/state_causal−feed_prev_causal/mid"]
        notes[title] = (f"layers 8–15, codes from $\\Delta_{{<\\ell}}$:\n"
                        f"state − PCA {a['diff']:+.3f} [{a['ci_lo']:+.3f}, {a['ci_hi']:+.3f}]\n"
                        f"state − feedthrough {b['diff']:+.3f} "
                        f"[{b['ci_lo']:+.3f}, {b['ci_hi']:+.3f}]")
    if not dfs:
        return None
    return figures.state_probe_causal(dfs, majority=majority, notes=notes)


def solver_budget():
    """fig17: how the reconstruction gap depends on the encoder's step budget (v1.1 check E)."""
    panels = {}
    for suffix, title in (("v11d-solver-mlsae", "MLSAE (TopK) sources"),
                          ("v11d-solver-l1", "trained-L1 sources")):
        df = tbl_csv(suffix, "solver_path.csv")
        js = tbl_json(suffix, "solver_budget.json")
        if df is None or js is None:
            return None
        panels[title] = (df, js["gaps"])
    return figures.solver_budget(panels)


PAPER_FIGURES = [
    ("fig01_h1_predictability", h1_predictability),
    ("fig02_h1_ar_r2_vs_k", h1_ar),
    ("fig03_h1_granger_real", h1_granger),
    ("fig04_h2_cross_band", h2_cross_band),
    ("fig05_kstar_vs_depth", kstar),
    ("fig06_depth_scaling", depth_scaling),
    ("fig07_baseline_pareto", baseline_pareto),
    ("fig08_clt_three_axis", clt_three_axis),
    ("fig09_distributed_code", distributed_code),
    ("fig10_crossclass", crossclass),
    ("fig11_seed_stability", seed_stability),
    ("fig12_aL_spectrum", aL_spectrum),
    ("fig13_source_prefix", source_prefix),
    ("fig14_tautology_factual_vs_generic", tautology_factual_vs_generic),
    ("fig15_t5_floor", t5_floor),
    ("fig16_state_probe", state_probe),
    ("fig17_solver_budget", solver_budget),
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
    print(f"\n{written}/{len(PAPER_FIGURES)} paper figures written to "
          f"{args.out.relative_to(ROOT)}/")
    for s in skipped:
        print(f"  ! skipped {s}")
    return 0 if not skipped else 1  # D1 reproduce.sh relies on this exit code


if __name__ == "__main__":
    raise SystemExit(main())
