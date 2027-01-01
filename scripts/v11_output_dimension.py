#!/usr/bin/env python3
"""v1.1 check N, the bound — how much of an update fits in r output dimensions per layer?

A per-layer decoder of rank r writes into r dimensions per layer; the rank-r SSM's state
path has its own output factor and writes into up to r more. Under held-out re-inference
the codes are fit to the test update itself, so what limits a decoder is largely which
subspace it can write into. Per-layer PCA is the best r-dimensional subspace, so its
held-out R² at r and 2r says how much the second r dimensions are worth on their own, with
no codes and no cross-layer path. ``--ridge`` adds the dense linear map from the state
``v_ℓ`` to ``Δ_ℓ`` as a reference for the size of the reconstruction scores.

Layers without a source (all-zero codes; layer 0 except under res-jb) get the mean only, as
every decoder in the paper does. CPU only. Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.lowrank_ridge import fit_lowrank_ridge
from layer_dynamics.runlog import init_run

RANKS = (16, 32, 64)


def pca_curve(x: np.ndarray, tr: np.ndarray, te: np.ndarray, sourceless: tuple[int, ...]) -> dict:
    """Held-out pooled R² of per-layer PCA at each rank, about the train mean."""
    res, tot = dict.fromkeys(RANKS, 0.0), 0.0
    for ell in range(x.shape[1]):
        mu = x[tr, ell].mean(0, dtype=np.float64)
        y = x[te, ell] - mu
        ss = float((y ** 2).sum())
        tot += ss
        if ell in sourceless:
            for r in RANKS:
                res[r] += ss
            continue
        c = x[tr, ell] - mu
        _, vec = np.linalg.eigh(c.T @ c)
        proj = (y @ vec[:, ::-1][:, :max(RANKS)]) ** 2
        for r in RANKS:
            res[r] += ss - float(proj[:, :r].sum())
    return {f"r{r}": 1.0 - res[r] / tot for r in RANKS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--stores", nargs="+", required=True, metavar="NAME=H5[:LAYERS]",
                        help="LAYERS truncates to the first layers (partial SAE coverage).")
    parser.add_argument("--with-layer0", nargs="*", default=[], help="Stores with a source at 0.")
    parser.add_argument("--ridge", type=str, default=None, help="Store to fit the dense map on.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    out: dict = {"pca": {}}
    for spec in args.stores:
        name, path = spec.split("=")
        path, _, depth = path.partition(":")
        rs, _, _ = load_residual_stream(Path(path))
        x = deltas(rs)[:, :int(depth) if depth else None]
        tr, te = train_test_split_idx(len(x), test_frac=0.2, seed=args.seed)
        r = pca_curve(x, tr, te, () if name in args.with_layer0 else (0,))
        r["r64_minus_r32"], r["n_layers"] = r["r64"] - r["r32"], x.shape[1]
        out["pca"][name] = r
        run.log(f"{name}: " + ", ".join(f"{k} {v:.4f}" for k, v in r.items()))
        if name == args.ridge:
            num = den = 0.0
            per_layer = []
            for ell in range(x.shape[1]):
                fit = fit_lowrank_ridge(rs[tr, ell], x[tr, ell], rs[te, ell], x[te, ell],
                                        ranks=(32,), intercept="carried")   # as recorded
                ss = float(((x[te, ell] - x[tr, ell].mean(0)) ** 2).sum())
                num, den = num + fit["full"] * ss, den + ss
                per_layer.append({"layer": ell, "full": fit["full"], "r32": fit[32], "ss_tot": ss})
            out["ridge"] = {"store": name, "pooled_full": num / den, "per_layer": per_layer,
                            "pooled_r32": sum(p["r32"] * p["ss_tot"] for p in per_layer) / den}
            run.log(f"dense ridge v_ℓ → Δ_ℓ on {name}: pooled R² {num / den:.4f}, "
                    f"rank 32 {out['ridge']['pooled_r32']:.4f}")
    run.save_json("tables/output_dimension.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
