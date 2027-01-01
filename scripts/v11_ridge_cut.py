#!/usr/bin/env python3
"""v1.1 check JJ — the low-rank ridge from a layer's input, cut as recorded and cut correctly.

For each store and layer, one ridge map ``v_ℓ → Δ_ℓ`` (penalty by leave-one-out on the training
prompts, as recorded), scored on the test prompts uncut and at ranks 16 to 128 in three ways:

* ``carried`` — coefficients cut, intercept of the uncut map kept: the recorded tables of Gate 1;
* ``refit`` — the same cut with the intercept that belongs to the cut map;
* ``fitted`` — cut in the fitted values (reduced-rank regression).

``tables/ridge_cut.csv`` has R² per layer. CPU. Criteria: ``runs/v11-order-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.lowrank_ridge import fit_lowrank_ridge
from layer_dynamics.runlog import init_run

RANKS = (16, 32, 64, 128)
CUTS = {"carried": {"cut": "coefficients", "intercept": "carried"},
        "refit": {"cut": "coefficients", "intercept": "refit"},
        "fitted": {"cut": "fitted values", "intercept": "refit"}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--stores", nargs="+", required=True, metavar="NAME=H5")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rows, out = [], {}
    for spec in args.stores:
        name, path = spec.split("=")
        rs, _, _ = load_residual_stream(Path(path))
        x = deltas(rs)
        tr, te = train_test_split_idx(len(x), test_frac=0.2, seed=args.seed)
        for ell in range(x.shape[1]):
            data = rs[tr, ell], x[tr, ell], rs[te, ell], x[te, ell]
            row = {"store": name, "layer": ell,
                   "ss_tot": float(((data[3] - data[1].mean(0)) ** 2).sum())}
            for how, kw in CUTS.items():
                fit = fit_lowrank_ridge(*data, ranks=RANKS, **kw)
                row |= {"alpha": fit["alpha"], "uncut": fit["full"],
                        **{f"{how}_{r}": fit[r] for r in RANKS}}
            rows.append(row)
        t = pd.DataFrame([r for r in rows if r["store"] == name])
        means = t.drop(columns=["store", "layer", "ss_tot", "alpha"]).mean()
        out[name] = {"layers equal": means.to_dict(), "pooled": {
            c: float(1 - ((1 - t[c]) * t["ss_tot"]).sum() / t["ss_tot"].sum())
            for c in means.index}}
        run.log(f"{name}: " + ", ".join(f"{c} {means[c]:.3f}" for c in
                                        ("carried_128", "refit_128", "fitted_128", "uncut")))
    pd.DataFrame(rows).to_csv(run.path("tables/ridge_cut.csv"), index=False)
    run.save_json("tables/ridge_cut.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
