#!/usr/bin/env python3
"""v1.1 checks P (k*, bands), Q (class transfer) and R (cost of one shared kernel).

All on the AR kernels of one store, with the paper's settings (k = 5 for the bands,
256 predictor PCs), raw and with each prompt's template mean removed.

* **R** — each band's own kernel against one kernel pooled over all depths, scored on that
  band. H2 was tested by carrying one band's kernel to another; that a borrowed kernel
  fails does not say how much a shared one loses.
* **P4/P5** — k* at every depth and the cross-band table on template residuals.
* **Q2** — an AR(1) kernel fit on some prompts of a class and scored on *other templates* of
  the same class, against a kernel from another class scored on the same prompts and one
  from the same class at large. Equal numbers of training prompts, intercepts refit on the
  target templates. Separates "specific to the class" from "specific to the template".

CPU only. Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import (
    eval_kernel_on_band,
    fit_ar_pooled,
    fit_delta_pca,
)
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.effective_depth import depth_r2_curve, kstar_from_curve
from layer_dynamics.diagnostics.stationarity import band_depths, cross_band_r2, fit_band_kernels
from layer_dynamics.diagnostics.templates import (
    group_folds,
    kernel_ss,
    template_means,
    usable_templates,
)
from layer_dynamics.runlog import init_run


def class_transfer(x, cls, tmpl, tr, te, *, rank, halvings, seed) -> list[dict]:
    """One row per class × halving × source of the kernel (Q2)."""
    basis = fit_delta_pca(x[tr], 256)
    depths = list(range(1, x.shape[1]))
    classes = sorted(set(cls))
    rows = []
    for c in classes:
        in_c = tr[cls[tr] == c]
        for h in range(halvings):
            halves = group_folds(tmpl[cls == c], 2, seed + h)
            for source, target in (halves, halves[::-1]):
                rng = np.random.default_rng([seed, h, classes.index(c)])
                tgt_tr, tgt_te = (r[(cls[r] == c) & np.isin(tmpl[r], target)] for r in (tr, te))
                pools = {"same class, all templates": in_c,
                         "same class, other templates": in_c[np.isin(tmpl[in_c], source)],
                         **{f"other class: {o}": tr[cls[tr] == o] for o in classes if o != c}}
                n = min(len(p) for p in pools.values())
                for name, pool in pools.items():
                    fit_rows = rng.choice(pool, n, replace=False)
                    k = fit_ar_pooled(x[fit_rows], x[tgt_te], 1, ranks=(rank,), input_basis=basis)
                    coef = k.coef_at_rank(rank)
                    r = {"class": c, "halving": h, "kernel": name, "n_fit": n,
                         "n_target_test": len(tgt_te)}
                    for tag, gain in (("r2", False), ("r2_gain", True)):
                        res, tot = kernel_ss(coef, x, tgt_tr, tgt_te, depths, 1, basis, gain=gain)
                        r[tag] = 1 - res / tot
                    rows.append(r)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--transfer-rank", type=int, default=128)
    parser.add_argument("--halvings", type=int, default=5)
    parser.add_argument("--kstar-lags", type=int, nargs="+", default=[1, 2, 3, 5, 8])
    parser.add_argument("--only-kstar", action="store_true",
                        help="Only k* per depth and AR(1), raw and within templates (check Z5).")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    rs, cls, _ = load_residual_stream(args.h5)
    cls = np.asarray(cls).astype(str)
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    raw = deltas(rs)
    tr, te = train_test_split_idx(len(raw), test_frac=0.2, seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    resid = raw - template_means(raw, tmpl, a)
    bands = band_depths(raw.shape[1], args.k)

    out: dict = {"bands": {n: list(d) for n, d in bands.items()}, "k": args.k, "sharing": {},
                 "cross_band": {}}
    if args.only_kstar:
        out["ar1"] = {n: fit_ar_pooled(x[a], x[b], 1).best_r2
                      for n, x in (("raw", raw), ("template_residual", resid))}
        run.log(f"AR(1): {out['ar1']}")
    for name, x, xa, xb in () if args.only_kstar else (
            ("raw", raw, tr, te), ("template_residual", resid, a, b)):
        basis = fit_delta_pca(x[xa], 256)
        pooled = fit_ar_pooled(x[xa], x[xb], args.k, ranks=(args.rank,), input_basis=basis)
        cells = {}
        for band, depths in bands.items():
            own = fit_ar_pooled(x[xa], x[xb], args.k, ranks=(args.rank,), input_basis=basis,
                                depths=depths)
            cell = {}
            for tag, c_own, c_pool in (
                    (f"r{args.rank}", own.coef_at_rank(args.rank), pooled.coef_at_rank(args.rank)),
                    ("full", own.coef, pooled.coef)):
                o, p = (eval_kernel_on_band(c, x[xa], x[xb], depths, args.k, basis)
                        for c in (c_own, c_pool))
                cell[tag] = {"own": o, "pooled": p, "ratio": p / o}
            cells[band] = cell
            run.log(f"{name} {band}: " + ", ".join(
                f"{t} own {c['own']:.3f} pooled {c['pooled']:.3f} ({c['ratio']:.0%})"
                for t, c in cell.items()))
        out["sharing"][name] = {"pooled_all_depths": {f"r{args.rank}": pooled.r2[args.rank],
                                                      "full": pooled.r2["full"]}, "bands": cells}
        kernels = fit_band_kernels(x[xa], x[xb], args.k, args.rank, basis, bands)
        out["cross_band"][name] = cross_band_r2(kernels, x[xa], x[xb], args.k, basis)
        run.log(f"{name} cross-band: {out['cross_band'][name]}")
    kstar = []
    for ell in range(1, raw.shape[1]):
        row = {"depth": ell}
        for name, x in (("raw", raw), ("template_residual", resid)):
            curve = depth_r2_curve(x[a], x[b], ell, sweep=tuple(args.kstar_lags))
            row[f"kstar_{name}"] = kstar_from_curve(curve)
            row.update({f"{name}_k{k}": v for k, v in curve.items()})
        kstar.append(row)
        run.log(f"ℓ={ell}: k* raw {row['kstar_raw']}, residual {row['kstar_template_residual']}")
    pd.DataFrame(kstar).to_csv(run.path("tables/kstar.csv"), index=False)
    if args.only_kstar:
        run.save_json("tables/kstar.json", out)
        return 0
    rows = class_transfer(raw, cls, tmpl, tr, te, rank=args.transfer_rank,
                          halvings=args.halvings, seed=args.seed)
    t = pd.DataFrame(rows)
    t.to_csv(run.path("tables/class_transfer.csv"), index=False)
    t["kind"] = t["kernel"].str.split(":").str[0]
    summary = t.groupby(["class", "kind"])[["r2", "r2_gain"]].mean()
    overall = summary.groupby("kind").mean()
    run.log("\n" + summary.to_string() + "\n" + overall.to_string())
    out["class_transfer"] = {k: v.to_dict() for k, v in overall.iterrows()}
    out["class_transfer_by_class"] = {f"{c}/{k}": v.to_dict() for (c, k), v in summary.iterrows()}
    run.save_json("tables/kernel_sharing.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
