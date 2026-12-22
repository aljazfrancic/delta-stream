#!/usr/bin/env python3
"""v1.1 check F — is "the two networks' kernels do not transfer" informative?

Check D fit the pooled AR(1) kernel on the trained and on the untrained network and found
that neither transfers to the other. Two networks do not share a residual basis, so a
kernel written in one network's coordinates could fail on the other even if the dynamics
were the same up to a rotation. The control is a pair that differs in nothing but the
random draw: two untrained initialisations.

Every ordered pair of the three networks is scored twice: as in check D, and after
rotating the target network's updates into the source network's basis with the orthogonal
Procrustes map fit on the train split's updates (paired by prompt and depth; the null pairs
them wrongly). Verdict rows:
``runs/v11-protocol-checks/memo.md``, frozen before the run.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.autoregress import (
    eval_kernel_on_band,
    feasible_depths,
    fit_ar_pooled,
    remove_state_dirs,
    state_pca_basis,
)
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.kernel_transfer import gain_refit_r2, procrustes, transfer_table
from layer_dynamics.diagnostics.v11_checks import seed_control_verdict
from layer_dynamics.runlog import init_run

RANK, M_STRIP = 128, 50


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--untrained", type=Path, nargs=2, required=True,
                        metavar=("SEED0", "SEED1"))
    parser.add_argument("--recorded-json", type=Path, required=True,
                        help="Check D's kernel_transfer.json, which the shared pairs must "
                             "reproduce.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    import json

    recorded = json.loads(args.recorded_json.read_text())
    paths = {"trained": args.trained, "untrained": args.untrained[0],
             "untrained_seed1": args.untrained[1]}
    rs = {n: load_residual_stream(p)[0] for n, p in paths.items()}
    if len({x.shape for x in rs.values()}) != 1:
        raise SystemExit("the stores must hold the same prompts")
    if np.allclose(rs["untrained"], rs["untrained_seed1"]):
        raise SystemExit("the two untrained stores are the same network")
    tr, te = train_test_split_idx(len(rs["trained"]), test_frac=0.2, seed=args.seed)
    dlt = {n: deltas(x) for n, x in rs.items()}
    depths = feasible_depths(dlt["trained"].shape[1], 1)
    perm = np.random.default_rng(args.seed).permutation(len(tr))
    out: dict = {"stores": {n: str(p) for n, p in paths.items()}, "rank": RANK, "by_m": {}}
    for m in (0, M_STRIP):
        x = {n: remove_state_dirs(d, state_pca_basis(rs[n], m)[1]) if m else d
             for n, d in dlt.items()}
        table = transfer_table(x, tr, te, k=1, ranks=(RANK,), input_pcs=256)
        cell = table["by_rank"][str(RANK)]
        aligned: dict = {}
        fits = {n: fit_ar_pooled(d[tr], d[te], 1, ranks=(RANK,), input_pcs=256)
                for n, d in x.items()}
        for a in x:
            for b in x:
                if a == b:
                    continue
                rot, resid = procrustes(x[b][tr], x[a][tr])      # b's basis -> a's basis
                bt, be = x[b][tr] @ rot, x[b][te] @ rot
                coef, basis = fits[a].coef_at_rank(RANK), fits[a].basis
                r2 = eval_kernel_on_band(coef, bt, be, depths, 1, basis)
                # null: the same rotation fit with the prompts mispaired
                rot0, _ = procrustes(x[b][tr][perm], x[a][tr])
                null = eval_kernel_on_band(coef, x[b][tr] @ rot0, x[b][te] @ rot0, depths, 1,
                                           basis)
                aligned[f"{a}->{b}"] = {
                    "r2": r2, "retention": r2 / cell["r2"][b][b],
                    "retention_gain_refit": gain_refit_r2(coef, bt, be, depths, 1, basis)
                    / cell["r2"][b][b],
                    "retention_mispaired_null": null / cell["r2"][b][b],
                    "alignment_r2": 1.0 - resid}
        rec = recorded["by_m"][str(m)]["by_rank"][str(RANK)]["r2"]
        diff = max(abs(cell["r2"][a][b] - rec[a][b])
                   for a in ("trained", "untrained") for b in ("trained", "untrained"))
        out["by_m"][str(m)] = {**cell, "aligned": aligned, "max_diff_vs_check_d": diff}
        run.log(f"m={m}: retention {cell['retention']}  (vs check D: {diff:.1e})")
        run.log(f"m={m}: aligned { {k: round(v['retention'], 3) for k, v in aligned.items()} }")
        if diff > 1e-6:
            raise SystemExit("the pairs shared with check D do not reproduce")
    ret = out["by_m"][str(M_STRIP)]["retention"]
    out["primary"] = {"m": M_STRIP, "rank": RANK,
                      "untrained->untrained_seed1": ret["untrained->untrained_seed1"],
                      "untrained_seed1->untrained": ret["untrained_seed1->untrained"],
                      "verdict": seed_control_verdict(ret["untrained->untrained_seed1"],
                                                      ret["untrained_seed1->untrained"])}
    run.save_json("tables/seed_transfer.json", out)
    print(out["primary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
