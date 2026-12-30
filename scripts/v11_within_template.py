#!/usr/bin/env python3
"""v1.1 checks Y5 and Y6 — what is the predictability that is left within a template?

* **Y5** — after template means are removed, every depth of an example is drawn from another prompt
  with the same template *and the same answer*. What AR(1) keeps is common to those prompts and does
  not follow one of them through depth.
  With ``--strict`` (check Z2) neighbouring depths never come from the same prompt, which needs
  cells of three or more, and the part that does follow a prompt is also measured directly: AR(1)
  on differences of two prompts of a cell, where everything the cell shares cancels.
* **Y6** — ridge at every depth from lags 1…k of the (template-centred) updates, from the state, and
  from both. The state determines the update; lags see it in part.

CPU. Criteria: ``runs/v11-attribution-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import fit_ar_pooled
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.templates import (
    derange_within,
    exchange_within,
    pair_differences,
    template_means,
    usable_templates,
)
from layer_dynamics.diagnostics.v11_attribution import gram, ridge_predict
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", choices=["answer", "state"],
                        default=["answer", "state"])
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--min-cell", type=int, default=2,
                        help="Smallest number of training and of test prompts of a cell.")
    args = parser.parse_args(argv)
    if args.strict and args.min_cell < 3:
        parser.error("--strict needs --min-cell 3 or more")
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    rs, _, _ = load_residual_stream(args.h5)
    df, d = pd.read_parquet(args.triples), deltas(rs)
    tmpl = df["relation_template"].astype(str).to_numpy()
    cell = np.array([f"{a}|{b}" for a, b in zip(tmpl, df["object"], strict=True)])
    tr, te = train_test_split_idx(len(d), test_frac=0.2, seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    e = np.nan_to_num(d - template_means(d, tmpl, a))
    out: dict = {"h5": str(args.h5), "n_templates": len(keep)}
    if "answer" in args.parts:
        cells = usable_templates(cell, a, b, min_train=args.min_cell, min_test=args.min_cell)
        fit, test = a[np.isin(cell[a], cells)], b[np.isin(cell[b], cells)]
        real = fit_ar_pooled(e[fit], e[test], 1).best_r2
        exchange = exchange_within if args.strict else derange_within
        kept = []
        for s in range(args.draws):
            y = exchange(e, cell, test, np.random.default_rng([args.seed, s, 1]))
            y = exchange(y, cell, fit, np.random.default_rng([args.seed, s, 0]))
            kept.append(fit_ar_pooled(y[fit], y[test], 1).best_r2)
        out["answer"] = {"n_cells": len(cells), "n_train": len(fit), "n_test": len(test),
                         "ar_real": real, "ar_same_answer": kept,
                         "retention": float(np.mean(kept)) / real, "strict": args.strict,
                         "min_cell": args.min_cell}
        if args.strict:
            within, share = [], []
            for s in range(args.draws):
                f, t = (pair_differences(e, cell, r, np.random.default_rng([args.seed, s, i]))
                        for i, r in ((2, fit), (3, test)))
                within.append(fit_ar_pooled(f, t, 1).best_r2)
                share.append(float((t[:, 1:] ** 2).sum() / len(t))
                             / float((e[test][:, 1:] ** 2).sum() / len(test)))
            out["answer"] |= {"ar_within_cell": within, "variance_within_cell": share,
                              "individual_share": float(np.mean(np.multiply(within, share)))}
        run.log(str(out["answer"]))
    if "state" in args.parts:
        w = np.nan_to_num(rs - template_means(rs, tmpl, a))
        n_val, rows = int(round(0.15 * len(a))), []
        for ell in range(5, d.shape[1]):
            lags = [gram(e[:, ell - j], a) for j in range(1, 6)]
            state, y = gram(w[:, ell], a), e[:, ell]
            tot = float((y[b] ** 2).sum())
            row = {"depth": ell, "ss_tot": tot}
            for name, blocks in {"lag1": lags[:1], "lag3": [sum(lags[:3])], "lag5": [sum(lags)],
                                 "state": [state], "state+lags": [state, sum(lags)]}.items():
                p = ridge_predict(blocks, y, a, b, n_val)
                row[name] = 1 - float(((y[b] - p) ** 2).sum()) / tot
            rows.append(row)
        t = pd.DataFrame(rows)
        t.to_csv(run.path("tables/state_vs_lags.csv"), index=False)
        best = t[["lag1", "lag3", "lag5"]].max(axis=1)
        pooled = {c: float((t[c] * t["ss_tot"]).sum() / t["ss_tot"].sum())
                  for c in ("lag1", "lag3", "lag5", "state", "state+lags")}
        out["state"] = {"pooled": pooled, "n_depths": len(t),
                        "share_of_depths": float((t["state"] >= 0.95 * best).mean()),
                        "lags_add": pooled["state+lags"] - pooled["state"]}
        run.log(str(out["state"]))
    run.save_json("tables/within_template.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
