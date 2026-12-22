#!/usr/bin/env python3
"""v1.1 check G — is the cross-band failure of H2 a matter of scale?

The size of the updates changes with depth, so a kernel from one band could be right in
direction and wrong only in gain on another. This rescores every cell of the recorded
cross-band matrix (k = 5) with one least-squares scalar refit per target depth, the variant
check D used. Verdict rows: ``runs/v11-protocol-checks/memo.md``, frozen before the run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import fit_delta_pca
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.kernel_transfer import gain_refit_r2
from layer_dynamics.diagnostics.stationarity import band_depths, cross_band_r2, fit_band_kernels
from layer_dynamics.diagnostics.v11_checks import band_gain_verdict
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--recorded-csv", type=Path, required=True,
                        help="rank_robustness.csv of the recorded stationarity test")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rs, _, _ = load_residual_stream(
        Path("data") / run.config["model"]["name"] / "residual_stream.h5")
    dlt = deltas(rs)
    tr, te = train_test_split_idx(len(dlt), test_frac=0.2, seed=args.seed)
    k, bands = 5, band_depths(dlt.shape[1], 5)
    basis = fit_delta_pca(dlt[tr], 256)
    ref = pd.read_csv(args.recorded_csv).set_index(["rank", "fit_band"])
    rows, worst = [], 0.0
    for r in (32, 64, 128, 256):
        kern = fit_band_kernels(dlt[tr], dlt[te], k, r, basis, bands)
        plain = cross_band_r2(kern, dlt[tr], dlt[te], k, basis)
        for a in bands:
            for b in bands:
                worst = max(worst, abs(plain[a][b] - ref.loc[(r, a), f"eval_{b}"]))
                g = gain_refit_r2(kern[a].coef_r, dlt[tr], dlt[te], bands[b], k, basis)
                rows.append({"rank": r, "fit": a, "eval": b, "r2": plain[a][b],
                             "r2_gain_refit": g, "retention_gain_refit": g / plain[b][b]})
    df = pd.DataFrame(rows)
    df.to_csv(run.path("tables/band_gain.csv"), index=False)
    off = df[(df["rank"] == 256) & (df["fit"] != df["eval"])]["retention_gain_refit"].tolist()
    res = {"k": k, "max_diff_vs_recorded": worst, "reproduces": bool(worst <= 1e-6),
           "off_diagonal_retention_rank256": off, "verdict": band_gain_verdict(off)}
    run.save_json("tables/band_gain.json", res)
    print(res)
    return 0 if res["reproduces"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
