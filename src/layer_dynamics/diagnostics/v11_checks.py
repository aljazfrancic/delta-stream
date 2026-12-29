"""Verdict logic for the four v1.1 on-box checks (post hoc; paper §8).

Every threshold here is fixed in ``runs/v11-onbox-checks/memo.md``, committed before any
of the checks ran. The functions are pure: they turn numbers a run wrote into the memo's
verdict rows, and they are what the summary script and the tests both call.

  A  the state probe with codes inferred from earlier layers only
  B  the source-prefix sweep with the bias initialised at the per-depth mean
  C  the parameter-matched gap at further seeds, over the L1 dictionary, on the untrained
     network and at 12 layers
  D  AR-kernel transfer between the trained and the untrained network (the verdict for D
     is :func:`layer_dynamics.diagnostics.kernel_transfer.classify_transfer`)
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# --- A: state probe -----------------------------------------------------------------------
PROBE_PRIMARY = "object/state_causal−prefix_pca_causal/mid"
PROBE_SECONDARY = (
    "object/state_causal−feed_prev_causal/mid",
    "object/state_causal−sae_pca/mid",
    "object/state_causal−resid_pca/mid",
    "object/state−feed_image/mid",
    "object/state−state_causal/mid",
)


def ci_verdict(contrast: dict) -> str:
    """``survives`` if the paired 95% CI lies above 0, ``reversed`` if below, else neither."""
    if contrast["ci_lo"] > 0:
        return "survives"
    if contrast["ci_hi"] < 0:
        return "reversed"
    return "not distinguishable"


def probe_verdict(primary: dict) -> str:
    """Verdict for one dictionary from its primary contrast (state_causal − prefix PCA)."""
    return ci_verdict(primary)


def probe_overall(per_dictionary: dict[str, str]) -> str:
    """The memo's row for check A, from the per-dictionary verdicts."""
    if not per_dictionary:
        return "undetermined"
    n = sum(v == "survives" for v in per_dictionary.values())
    if n == len(per_dictionary):
        return "survives on every dictionary"
    if n == 0:
        return "does not survive"
    return "dictionary-dependent"


def probe_reproduction(new: dict, recorded: dict, arms: list[str], layers: list[int],
                       *, tol: float = 1e-6) -> dict:
    """Do the recorded arms of the new probe reproduce the tracked R7 table?

    Compares per-layer answer-identity and relation accuracy and the confidence ``R²`` of
    ``arms`` at ``layers``, and every band contrast the two tables share.
    """
    diffs: dict[str, float] = {}
    for key in ("object_top1_acc", "relation_acc", "conf_logit_r2"):
        worst = 0.0
        for arm in arms:
            for ell in layers:
                a, b = new[key][arm][ell], recorded[key][arm][ell]
                if a is None or b is None:
                    worst = math.inf
                else:
                    worst = max(worst, abs(float(a) - float(b)))
        diffs[key] = worst
    shared = sorted(set(new.get("band_contrasts", {})) & set(recorded.get("band_contrasts", {})))
    band = 0.0
    for key in shared:
        for field in ("diff", "ci_lo", "ci_hi"):
            band = max(band, abs(new["band_contrasts"][key][field]
                                 - recorded["band_contrasts"][key][field]))
    worst_all = max([*diffs.values(), band])
    return {
        "max_abs_diff_object_top1": diffs["object_top1_acc"],
        "max_abs_diff_relation": diffs["relation_acc"],
        "max_abs_diff_conf_r2": diffs["conf_logit_r2"],
        "max_abs_diff_band_contrasts": band, "n_band_contrasts_compared": len(shared),
        "tol": tol, "ok": bool(worst_all <= tol),
    }


# --- B: source-prefix sweep ---------------------------------------------------------------
PREFIX_FLOOR_TOL = 0.02        # |R²| of the embedding-only point at or below this: at the mean
PREFIX_LATE_GAIN = 0.10        # R²(full) − R²(ℓ_max=19) at or above this: late sources matter
PREFIX_STABLE_TOL = 0.02       # upper-half cutoffs moving less than this: §6.9 stands as is
PREFIX_UPPER_FROM = 15


def prefix_verdict(new_rows: list[dict], recorded_rows: list[dict]) -> dict:
    """The memo's three rows for check B.

    ``new_rows`` / ``recorded_rows`` are the ``rows`` of an ``embed_only.json`` (mean- and
    zero-initialised bias respectively): ``{"cutoff", "train_r2", "test_r2"}`` each.
    """
    new = {int(r["cutoff"]): float(r["test_r2"]) for r in new_rows}
    rec = {int(r["cutoff"]): float(r["test_r2"]) for r in recorded_rows}
    cutoffs = sorted(new)
    full, embed = max(cutoffs), min(cutoffs)
    below_full = [c for c in cutoffs if c < full]
    late_from = max(below_full) if below_full else full
    late_gain = new[full] - new[late_from]
    shared = [c for c in cutoffs if c in rec]
    upper = [c for c in shared if c >= PREFIX_UPPER_FROM]
    lower = [c for c in shared if c < PREFIX_UPPER_FROM]
    upper_move = max((abs(new[c] - rec[c]) for c in upper), default=float("nan"))
    lower_move = max((abs(new[c] - rec[c]) for c in lower), default=float("nan"))
    steps = [new[b] - new[a] for a, b in zip(cutoffs, cutoffs[1:], strict=False)]
    return {
        "embed_only_r2": new[embed], "embed_only_recorded_r2": rec.get(embed),
        "embed_only_at_mean_floor": bool(abs(new[embed]) <= PREFIX_FLOOR_TOL),
        "late_gain": late_gain, "late_gain_from_cutoff": late_from,
        "late_sources_load_bearing": bool(late_gain >= PREFIX_LATE_GAIN),
        "monotone": bool(all(s >= -1e-3 for s in steps)),
        "upper_half_max_move": upper_move, "lower_half_max_move": lower_move,
        "upper_half_stable": bool(upper_move <= PREFIX_STABLE_TOL) if upper else None,
        "test_r2_by_cutoff": {str(c): new[c] for c in cutoffs},
        "recorded_test_r2_by_cutoff": {str(c): rec[c] for c in shared},
    }


# --- C: parameter-matched gap -------------------------------------------------------------
SHARE_ARCHITECTURAL = 0.75     # untrained / trained gap at or above: largely architectural
SHARE_LEARNED = 0.25           # at or below: largely learned
RESOLVABLE_SDS = 3.0           # a gap below this many refit sds is not resolvable


def seeds_verdict(gaps: list[float]) -> dict:
    """Robustness of a gap to refit: every seed positive and ``mean − 2 sd > 0``."""
    g = np.asarray(gaps, dtype=np.float64)
    mean = float(g.mean())
    sd = float(g.std(ddof=1)) if g.size > 1 else float("nan")
    all_pos = bool((g > 0).all())
    robust = bool(all_pos and g.size > 1 and mean - 2 * sd > 0)
    return {"gaps": [float(x) for x in g], "mean": mean, "sd": sd, "all_positive": all_pos,
            "robust": robust,
            "verdict": "robust to refit" if robust else "not robust to refit"}


def paired_gap_verdict(ci: dict) -> str:
    """``holds`` / ``reversed`` / ``not established`` from a paired-bootstrap gap CI."""
    if ci["ci_lo"] > 0:
        return "holds"
    if ci["ci_hi"] < 0:
        return "reversed"
    return "not established"


def learned_share_verdict(trained_gap: float, untrained_gap: float, refit_sd: float) -> dict:
    """How much of the parameter-matched gap an untrained network already has.

    A ratio of two single-fit gaps on two networks; it is not resolvable when the trained
    gap is itself within ``RESOLVABLE_SDS`` refit standard deviations of zero.
    """
    out = {"trained_gap": float(trained_gap), "untrained_gap": float(untrained_gap),
           "refit_sd": float(refit_sd)}
    if not np.isfinite(refit_sd) or trained_gap <= RESOLVABLE_SDS * refit_sd:
        return {**out, "untrained_share": None, "verdict": "not resolvable"}
    share = untrained_gap / trained_gap
    if share >= SHARE_ARCHITECTURAL:
        v = "largely architectural"
    elif share <= SHARE_LEARNED:
        v = "largely learned"
    else:
        v = "about half"
    return {**out, "untrained_share": float(share), "verdict": v}


def depth_verdict(shallow_gaps: list[float], deep_gaps: list[float]) -> dict:
    """Is the parameter-matched gap larger at the deeper model? Two depths, refit sds."""
    a, b = np.asarray(shallow_gaps, float), np.asarray(deep_gaps, float)
    ma, mb = float(a.mean()), float(b.mean())
    sa = float(a.std(ddof=1)) if a.size > 1 else float("nan")
    sb = float(b.std(ddof=1)) if b.size > 1 else float("nan")
    pooled = math.sqrt(sa**2 + sb**2) if np.isfinite(sa) and np.isfinite(sb) else float("nan")
    out = {"shallow_mean": ma, "shallow_sd": sa, "deep_mean": mb, "deep_sd": sb,
           "difference": mb - ma, "pooled_sd": pooled}
    if not np.isfinite(pooled):
        return {**out, "verdict": "undetermined"}
    if mb - ma > 2 * pooled:
        v = "larger at the deeper model"
    elif ma - mb > 2 * pooled:
        v = "larger at the shallower model"
    else:
        v = "no depth trend at matched parameters"
    return {**out, "verdict": v}


# --- Second round (E–I): thresholds fixed in runs/v11-protocol-checks/memo.md ---------------
GROUP_MAGNITUDE = 0.8          # random direction / top-k drop at or above: magnitude-driven
GROUP_DIRECTION = 0.5          # at or below: the direction matters
KERNEL_TRANSFERS, KERNEL_NO_TRANSFER = 0.5, 0.1      # as in check D


def solver_budget_verdict(cells: dict[str, dict]) -> str:
    """Check E: does a gap survive solving the codes?

    ``cells`` maps ``dictionary/fit`` to ``{"ci": answer-clustered CI, "certified": bool}``
    for the solved codes. Every cell has to clear zero for the gap to count as robust.
    """
    if not cells or not all(c["certified"] for c in cells.values()):
        return "undetermined (a solve was not certified)"
    lows = [c["ci"]["ci_lo"] > 0 for c in cells.values()]
    highs = [c["ci"]["ci_hi"] < 0 for c in cells.values()]
    if all(lows):
        return "robust to the step budget"
    if all(highs):
        return "reversed when solved"
    return "depends on the step budget"


def seed_control_verdict(a_to_b: float, b_to_a: float) -> str:
    """Check F: do two untrained initialisations transfer to each other?"""
    if a_to_b >= KERNEL_TRANSFERS and b_to_a >= KERNEL_TRANSFERS:
        return "check D is informative"
    if a_to_b <= KERNEL_NO_TRANSFER and b_to_a <= KERNEL_NO_TRANSFER:
        return "check D is uninformative"
    return "partial"


def band_gain_verdict(off_diagonal: list[float]) -> str:
    """Check G: retention of every off-diagonal cell with a gain refit per depth."""
    if max(off_diagonal) <= KERNEL_NO_TRANSFER:
        return "not a matter of scale"
    if min(off_diagonal) >= KERNEL_TRANSFERS:
        return "a matter of scale"
    return "partly scale"


def group_control_verdict(ks: list[int], top: list[float], iso: list[float], *,
                          threshold: float = 0.20, fallback_k: int = 100) -> dict:
    """Check H: is a group ablation's effect reproduced by a random direction of its norm?"""
    crossing = next((k for k, v in zip(ks, top, strict=True) if v >= threshold), None)
    i = ks.index(crossing if crossing is not None else fallback_k)
    ratio = iso[i] / top[i] if top[i] > 0 else float("nan")
    if crossing is None:
        v = "no group effect at threshold"
    elif ratio >= GROUP_MAGNITUDE:
        v = "magnitude-driven"
    elif ratio <= GROUP_DIRECTION:
        v = "direction matters"
    else:
        v = "partial"
    return {"crossing_k": crossing, "read_at_k": ks[i], "top": top[i], "isotropic": iso[i],
            "ratio": ratio, "verdict": v}


def coverage_verdict(ci: dict) -> str:
    """Check I: gap of the 24-layer fit minus the 12-layer fit's, both on layers 0–11."""
    if ci["ci_lo"] > 0:
        return "coverage adds at fixed targets"
    if ci["ci_hi"] < 0:
        return "coverage hurts at fixed targets"
    return "no coverage effect at fixed targets"


# --- check J: refits with the bias at its exact minimiser ----------------------------------

def fitted_margin_verdict(cis: dict[str, dict]) -> str:
    """J1, the parameter-matched gap over the dictionaries."""
    above = [c["ci_lo"] > 0 for c in cis.values()]
    if len(above) < 2:
        return "incomplete"
    return "margin stands" if all(above) else (
        "dictionary-dependent" if any(above) else "no margin")


def fitted_gain_verdict(cis: dict[str, dict]) -> str:
    """J2, the rank-matched gap over the dictionaries."""
    if len(cis) < 2:
        return "incomplete"
    return "gain stands, corrected" if all(c["ci_lo"] > 0 for c in cis.values()) else "gain falls"


def welch_interval(a: list[float], b: list[float], level: float = 0.95) -> dict:
    """Interval for ``mean(b) − mean(a)`` without assuming equal variances."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    va, vb = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    diff, se = float(y.mean() - x.mean()), float(np.sqrt(va + vb))
    df = (va + vb) ** 2 / (va ** 2 / (len(x) - 1) + vb ** 2 / (len(y) - 1))
    half = float(stats.t.ppf(0.5 + level / 2, df)) * se
    return {"diff": diff, "ci_lo": diff - half, "ci_hi": diff + half, "df": float(df)}


def depth_growth_verdict(series: dict[int, list[float]]) -> dict:
    """J3: does the rank-matched gap rise at both depth steps, beyond refit noise?"""
    depths = sorted(series)
    steps = {f"{a}->{b}": welch_interval(series[a], series[b])
             for a, b in zip(depths, depths[1:], strict=False)}
    ok = len(steps) == 2 and all(s["ci_lo"] > 0 for s in steps.values())
    return {"verdict": "growth stands" if ok else "growth falls", "steps": steps}


def untrained_share_verdict(trained: dict[float, float], untrained: dict[float, float]) -> dict:
    """J4 for one network: mean over the λ sweep of untrained / trained gap."""
    shares = {lam: untrained[lam] / trained[lam] for lam in sorted(trained)}
    share = float(np.mean(list(shares.values())))
    return {"share": share, "ratio_of_means": float(
                np.mean([untrained[k] for k in shares]) / np.mean([trained[k] for k in shares])),
            "per_lambda": shares,
            "verdict": "part of the gain is learned" if share < 0.8
            else "not shown to be learned"}


def clt_axis_verdicts(matched_rank: dict, n300: dict, n1244: dict, ssm_r64: float,
                      clt_r32: float, width_4m: float, width_8m: float) -> dict[str, str]:
    """J5. ``width_*`` are per-layer minus SSM test R² at 4M and 8M parameters."""
    lo, hi = matched_rank["ci_lo"], matched_rank["ci_hi"]
    flip = n300["ci_lo"] > 0 and n1244["ci_hi"] < 0
    return {
        "clt_ahead_at_rank_32": "stands" if hi < 0 else ("reversed" if lo > 0 else "withdrawn"),
        "sample_efficiency_flip": "stands" if flip else "withdrawn",
        "ssm_dominates_to_19M": "stands" if ssm_r64 >= clt_r32 else "withdrawn",
        "width_does_as_well": "stands" if max(abs(width_4m), abs(width_8m)) <= 0.01
        else "restated"}


# --- Third round (N–X): thresholds fixed in runs/v11-confound-checks/memo.md ----------------
# check -> (high, low, row if every value >= high, row if every value <= low); else "partial"
THREE_WAY = {
    "N1": (0.8, 0.2, "cross-layer path", "output dimension"),
    "N2": (0.8, 0.2, "needs no cross-layer structure", "needs cross-layer structure"),
    "O": (0.9, 0.5, "insensitive to feature identity", "feature identity matters"),
    "P1": (0.8, 0.5, "mostly between templates", "mostly within templates"),
    "P3": (0.8, 0.5, "carries to new templates", "template-specific"),
    "R": (0.9, 0.5, "approximately shared", "not shared"),
}


def three_way(check: str, values: list[float]) -> str:
    """The row of a check whose cells are all shares: every cell has to agree."""
    high, low, if_high, if_low = THREE_WAY[check]
    if not values:
        return "incomplete"
    if min(values) >= high:
        return if_high
    if max(values) <= low:
        return if_low
    return "partial"


def unseen_template_verdict(cis: dict[str, dict]) -> str:
    """P6: causal state − PCA on templates the probe was not fit on, per dictionary."""
    if all(c["ci_lo"] > 0 for c in cis.values()):
        return "probe result stands"
    if any(c["ci_hi"] < 0 for c in cis.values()):
        return "withdrawn"
    return "scoped to templates the probe has seen"


def within_template_learned_verdict(trained: float, untrained: list[float]) -> dict:
    """P2: AR R² on template residuals, untrained over trained."""
    share = max(untrained) / trained
    return {"share": share, "verdict": "within-template part is partly learned" if share <= 0.8
            else "not shown to be learned"}


def first_order_verdict(kstar: list[int]) -> dict:
    """P4: k* per depth on template residuals."""
    share = float(np.mean(np.asarray(kstar) <= 2))
    return {"share_at_most_2": share, "verdict": "first-order within templates" if share >= 0.8
            else "longer memory within templates"}


def band_template_verdict(matrix: dict[str, dict[str, float]]) -> str:
    """P5: the cross-band table on template residuals."""
    off = [(matrix[f][e], matrix[e][e]) for f in matrix for e in matrix if f != e]
    if all(v <= 0 for v, _ in off):
        return "bands differ within templates too"
    if any(v >= 0.5 * own for v, own in off):
        return "partly a template effect"
    return "partial"


def crossclass_verdict(matrix: dict[str, dict[str, float]]) -> dict:
    """Q1: cross-class transfer of the decomposition with the intercept refit."""
    within = float(np.mean([matrix[c][c] for c in matrix]))
    cross = float(np.mean([matrix[a][b] for a in matrix for b in matrix if a != b]))
    return {"within": within, "cross": cross, "ratio": cross / within,
            "verdict": "class-specific" if cross <= 0.2 * within else "withdrawn"}


def class_or_template_verdict(within: float, other_template: float, other_class: float) -> dict:
    """Q2: kernels from the same class at large, from its other templates, from other classes."""
    t, c = other_template / within, other_class / within
    if t <= 0 or c > 0.5 * t:
        v = "not class-specific"
    elif t >= 0.5:
        v = "class-specific"
    else:
        v = "partial"
    return {"other_templates_ratio": t, "other_class_ratio": c, "verdict": v}


def reference_verdict(reference: float, statistic: float) -> str:
    """S: is the trained–untrained map correlation as high as Null 2's?"""
    return "uninformative" if reference >= statistic - 0.05 else "informative"


def reach_verdict(drops: list[float], drops_confident: list[float], *,
                  threshold: float = 0.20) -> str:
    """T: does removing the SAE latent itself from the state reach the screen's threshold?"""
    if max(drops + drops_confident) >= threshold:
        return "a single latent is load-bearing"
    return "the null extends to the latent itself"


def state_path_verdict(ratio_gap2: list[float], tau: list[float]) -> str:
    """V: do fits to data without cross-layer structure decay like the real ones (K2's band)?"""
    inside = [0.35 <= r <= 0.60 and 1.0 <= t <= 1.5 for r, t in zip(ratio_gap2, tau, strict=True)]
    if all(inside):
        return "decay is a property of the fit"
    return "decay needs the data" if not any(inside) else "partial"


def refit_lead_verdict(gaps: list[float]) -> dict:
    """X1: SSM − transcoder over refits on one split, 95% t interval."""
    x = np.asarray(gaps, float)
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = float(x.mean()) - half, float(x.mean()) + half
    v = "transcoder ahead" if hi < 0 else ("SSM ahead" if lo > 0 else "not separated over refits")
    return {"mean": float(x.mean()), "ci_lo": lo, "ci_hi": hi, "n": len(x), "verdict": v}


def same_size_verdict(per_layer_r2: float, clt_r2: float) -> str:
    """X2: a per-layer decoder with the transcoder's parameter count against the transcoder."""
    return ("matched by a per-layer decoder of its size" if per_layer_r2 >= clt_r2 - 0.01
            else "its cross-layer terms add")
