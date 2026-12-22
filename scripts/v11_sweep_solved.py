#!/usr/bin/env python3
"""v1.1 check J, addendum L — the sparse end of the λ sweep with solved held-out codes.

The sweep scores 100-step held-out codes against operators trained on codes with 250 steps.
This takes the saved fits of a finished sweep run, solves their held-out codes to check E's
duality gap and reports the gap both ways. No refit and no verdict row
(addendum L of ``runs/v11-protocol-checks/memo.md``).

    uv run python scripts/v11_sweep_solved.py --config configs/pythia-410m-deduped.yaml \
        --fit runs/<date>-v11e-l1-lam10 --sources-npz <npz> --out runs/<date>-v11e-l1-lam10-solved
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.decompose import infer_inputs
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream
from layer_dynamics.runlog import init_run

ARMS = ("ssm_r32", "base_r32")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--fit", type=Path, required=True, help="finished sweep run directory")
    parser.add_argument("--h5", type=Path, default=None)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=30_000)
    parser.add_argument("--n-boot", type=int, default=10_000)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rec = json.loads((args.fit / "tables/solver_budget.json").read_text())
    saved = np.load(args.fit / "tables/ss_by_layer.npz", allow_pickle=True)
    lam, te, ss_tot = rec["lambda_l1"], saved["test_idx"], saved["ss_tot"]

    z = np.load(rec["sources"])
    width = int(z["alive_count"].max())
    u_te = torch.from_numpy(z["u"][:, :, :width][te])
    alive = torch.from_numpy(z["feat_index"][:, :width] >= 0)
    name = run.config["model"]["name"]
    rs, _, _ = load_residual_stream(args.h5 or Path("data") / name / "residual_stream.h5")
    d_te = torch.from_numpy(deltas(rs))[te]
    run.log(f"{args.fit.name}: λ={lam:g}, {len(te)} test examples")

    ss, rows = {}, []
    for arm in ARMS:
        ck = args.fit / "checkpoints" / f"{arm}.pt"
        model = load_ssm(ck, device=dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        lip = torch.load(ck, map_location="cpu", weights_only=False)["meta"]["lipschitz"]
        u100 = infer_inputs(model, u_te, d_te, lambda_l1=lam, n_steps=100, lipschitz=lip,
                            batch_size=128).cpu()
        u_sol, info = ReducedLasso(model, alive).solve(u_te, d_te, lam, tol=args.tol,
                                                       max_steps=args.max_steps)
        for codes, u in (("recorded", u100), ("solved", u_sol.cpu())):
            with torch.no_grad():
                pred = torch.cat([model(b.to(dev)).cpu() for b in u.split(128)])
            ss[arm, codes] = ((d_te - pred) ** 2).sum(2).numpy()
            rows.append({"arm": arm, "codes": codes,
                         "steps": 100 if codes == "recorded" else info.steps,
                         "r2": 1 - float(ss[arm, codes].sum() / ss_tot.sum()),
                         "l0_of_alive": float((u != 0).sum()) / len(u) / int(alive.sum()),
                         "certified": codes == "recorded" or info.rel_duality_gap <= args.tol})
            run.log(f"  {arm} {codes:8s} R² {rows[-1]['r2']:+.4f}  "
                    f"L0 {rows[-1]['l0_of_alive']:.4f}")
        drift = abs(rows[-2]["r2"] - rec["arms"][arm])
        if drift > 1e-4:
            raise SystemExit(f"{arm}: 100-step R² is {drift:.1e} away from the sweep's")
    gaps = {c: cluster_ratio_ci((ss["base_r32", c] - ss["ssm_r32", c]).sum(1), ss_tot.sum(1),
                                saved["answers"], n_boot=args.n_boot)
            for c in ("recorded", "solved")}
    pd.DataFrame(rows).to_csv(run.path("tables/sweep_solved.csv"), index=False)
    run.save_json("tables/sweep_solved.json", {"fit": str(args.fit), "lambda_l1": lam,
                                               "tol": args.tol, "gaps": gaps})
    for c, g in gaps.items():
        print(f"{c:8s} {g['value']:+.4f} [{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
