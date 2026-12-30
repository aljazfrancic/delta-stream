#!/usr/bin/env python3
"""v1.1 check P — how much of the AR-on-Δ result is shared by all prompts of a template?

For one activation store, with 0 and 50 state directions removed:

* ``template_r2``     — R² of predicting an update by its template's train mean. No lag used.
* ``ar_real``         — the pooled AR(1), as in the paper.
* ``ar_deranged``     — the same fit after every example's depths are drawn from *different*
                        examples of its template (3 draws): only between-template structure is left.
* ``ar_residual``     — AR(1) on updates minus their template mean: only within-template
                        structure is left, as a share of the within-template variance.
* ``disjoint``        — the kernel fit without a fold's templates, scored on that fold's test
                        prompts with intercepts refit there, beside the all-template kernel
                        scored the same way.

The first four use templates with at least 20 train and 5 test prompts. CPU only.
Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import (
    fit_ar_pooled,
    fit_delta_pca,
    remove_state_dirs,
    state_pca_basis,
)
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.templates import (
    derange_within,
    exchange_within,
    group_folds,
    kernel_ss,
    template_means,
    usable_templates,
)
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--strip", type=int, nargs="+", default=[0, 50])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--rank", type=int, default=128, help="Kernel rank of the fold test.")
    parser.add_argument("--strict", action="store_true",
                        help="Never take neighbouring depths from the same prompt (check Z2).")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    exchange = exchange_within if args.strict else derange_within

    rs, _, _ = load_residual_stream(args.h5)
    df = pd.read_parquet(args.triples)
    if len(df) != len(rs):
        raise SystemExit("prompt table and store differ in length")
    tmpl = df["relation_template"].astype(str).to_numpy()
    raw = deltas(rs)
    tr, te = train_test_split_idx(len(raw), test_frac=0.2, seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    folds = group_folds(tmpl, args.folds, args.seed)
    depths = list(range(1, raw.shape[1]))
    crossing = (df.assign(t=tmpl).groupby("t")["relation_class"].nunique() > 1).sum()
    run.log(f"{args.h5}: {len(np.unique(tmpl))} templates ({crossing} in more than one class), "
            f"{len(keep)} usable with {len(a)}/{len(b)} of {len(tr)}/{len(te)} prompts")
    out = {"h5": str(args.h5), "strict": args.strict, "n_templates": int(len(np.unique(tmpl))),
           "templates_in_several_classes": int(crossing), "usable": int(len(keep)),
           "n_train": len(a), "n_test": len(b), "strip": {}}
    raw_tot = float(((raw[b][:, 1:] - raw[a].mean(0)[1:]) ** 2).sum())
    for m in args.strip:
        x = raw if m == 0 else remove_state_dirs(raw, state_pca_basis(rs, m)[1])
        mean = template_means(x, tmpl, a)
        tot = float(((x[b][:, 1:] - x[a].mean(0)[1:]) ** 2).sum())
        within = float(((x[b] - mean[b])[:, 1:] ** 2).sum())
        real = fit_ar_pooled(x[a], x[b], 1)
        der = []
        for s in range(args.draws):
            y = exchange(x, tmpl, b, np.random.default_rng([args.seed, s, 1]))
            y = exchange(y, tmpl, a, np.random.default_rng([args.seed, s, 0]))
            der.append(fit_ar_pooled(y[a], y[b], 1).best_r2)
        e = x - mean
        resid = fit_ar_pooled(e[a], e[b], 1)
        row = {"variance_share_of_raw": tot / raw_tot, "template_r2": 1 - within / tot,
               "ar_real": real.best_r2, "ar_real_rank": real.best_rank, "ar_deranged": der,
               "retention": float(np.mean(der)) / real.best_r2, "ar_residual": resid.best_r2,
               "ar_residual_share_of_total": resid.best_r2 * within / tot}

        basis = fit_delta_pca(x[tr], 256)
        full = fit_ar_pooled(x[tr], x[te], 1, ranks=(args.rank,), input_basis=basis)
        ss = {"seen": np.zeros(2), "disjoint": np.zeros(2)}
        for held in folds:
            fit_rows, fold_tr, fold_te = (tr[~np.isin(tmpl[tr], held)], tr[np.isin(tmpl[tr], held)],
                                          te[np.isin(tmpl[te], held)])
            k = fit_ar_pooled(x[fit_rows], x[fold_te], 1, ranks=(args.rank,), input_basis=basis)
            for name, coef in (("seen", full.coef_at_rank(args.rank)),
                               ("disjoint", k.coef_at_rank(args.rank))):
                ss[name] += kernel_ss(coef, x, fold_tr, fold_te, depths, 1, basis)
        seen, dis = (1 - ss[n][0] / ss[n][1] for n in ("seen", "disjoint"))
        row["fold_r2_seen"], row["fold_r2_disjoint"] = seen, dis
        row["fold_retention"] = dis / seen
        out["strip"][str(m)] = row
        run.log(f"m={m}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()
                                       if isinstance(v, float)))
    run.save_json("tables/template_confound.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
