#!/usr/bin/env python3
"""v1.1 check O — does the held-out reconstruction score depend on which latent is which?

The headline scores are read with the operators frozen and the test codes fit to the test
updates. Such a score can be high because the decoder's latents mean something, or only
because their directions span the right space. This script gives every latent another
latent's decoder (:func:`shuffle_latents`), refits the per-depth intercept on part of the
train split, and scores the same test prompts the same way.

* ``steps 0``   — the SAE's own codes, no re-inference. Identity has to matter here.
* ``steps 100`` — the paper's encoder.
* ``solved``    — codes at the optimum over a λ grid, to compare at equal sparsity (``--lambdas``).

Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.decompose import evaluate, infer_inputs, refit_bias
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.decompose_sanity import shuffle_latents
from layer_dynamics.diagnostics.v11_step_rule import fixed_step_codes
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--fit-dir", type=Path, required=True, help="Run with checkpoints/*.pt.")
    parser.add_argument("--sources-npz", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["ssm_r32", "base_r32", "base_r64"])
    parser.add_argument("--shuffles", type=int, default=3)
    parser.add_argument("--n-refit", type=int, default=384, help="Train prompts for the bias.")
    parser.add_argument("--lambda-l1", type=float, default=1.0)
    parser.add_argument("--lambdas", type=float, nargs="*", default=[],
                        help="Also solve the codes at these penalties (first shuffle only).")
    parser.add_argument("--solve-tol", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--step", default="backtracked", metavar="RULE",
                        help="step of the 100-step refit: 'backtracked' (as recorded), 'exact' "
                             "(1/L_max of the decoder, the same before and after a swap) or a "
                             "number L for 1/L (v1.1 check II)")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    name = run.config["model"]["name"]
    delta = torch.from_numpy(deltas(load_residual_stream(
        Path("data") / name / "residual_stream.h5")[0]))
    with np.load(args.sources_npz) as z:
        u, alive = torch.from_numpy(z["u"]), z["feat_index"] >= 0
    tr, te = train_test_split_idx(len(delta), test_frac=0.2, seed=args.seed)
    sub = tr[: args.n_refit]
    bs, n_alive = args.batch_size, int(alive.sum())
    rows = []

    def record(arm, shuffle, codes, lam, u_te, model, **extra):
        e = evaluate(model, u_te, delta[te], batch_size=bs)
        rows.append({"arm": arm, "shuffle": shuffle, "codes": codes, "lambda_l1": lam,
                     "r2": e["r2"], "l0_of_alive": e["l0"] * alive.size / n_alive, **extra})
        run.log(f"{arm} {'as fitted' if shuffle < 0 else f'shuffle {shuffle}'} {codes} "
                f"λ={lam:g}: R² {e['r2']:+.4f}, active {rows[-1]['l0_of_alive']:.2%}")

    for arm in args.arms:
        for shuffle in range(-1, args.shuffles):                         # -1: as fitted
            model = load_ssm(args.fit_dir / "checkpoints" / f"{arm}.pt", device=dev)
            for p in model.parameters():
                p.requires_grad_(False)
            if shuffle >= 0:
                shuffle_latents(model, alive, shuffle)

            def infer(rows_, model=model):
                if args.step != "backtracked":
                    return fixed_step_codes(
                        ReducedLasso(model, torch.ones(alive.shape, dtype=torch.bool)),
                        u[rows_], delta[rows_], args.lambda_l1, batch_size=bs,
                        lipschitz=None if args.step == "exact" else float(args.step))
                return infer_inputs(model, u[rows_], delta[rows_], lambda_l1=args.lambda_l1,
                                    n_steps=100, lipschitz=1.0, batch_size=bs).cpu()
            fitted_b = model.b.clone()
            if shuffle >= 0:                                    # its own best intercept, per code
                refit_bias(model, u[sub], delta[sub], batch_size=bs)
            record(arm, shuffle, "steps 0", 0.0, u[te], model)
            model.b.copy_(fitted_b)
            if shuffle >= 0:
                refit_bias(model, infer(sub), delta[sub], batch_size=bs)
            record(arm, shuffle, "steps 100", args.lambda_l1, infer(te), model)
            if shuffle <= 0:
                for lam in args.lambdas:
                    model.b.copy_(fitted_b)
                    if shuffle >= 0:
                        c, _ = ReducedLasso(model, torch.from_numpy(alive)).solve(
                            u[sub], delta[sub], lam, tol=args.solve_tol)
                        refit_bias(model, c, delta[sub], batch_size=bs)
                    c, info = ReducedLasso(model, torch.from_numpy(alive)).solve(
                        u[te], delta[te], lam, tol=args.solve_tol)
                    record(arm, shuffle, "solved", lam, c, model, solver_steps=info.steps,
                           rel_duality_gap=info.rel_duality_gap)
            del model
            torch.cuda.empty_cache()
    t = pd.DataFrame(rows)
    t.to_csv(run.path("tables/shuffled_latents.csv"), index=False)
    s = t[t["codes"] == "steps 100"]
    ret = {arm: float(g.loc[g["shuffle"] >= 0, "r2"].mean() / g.loc[g["shuffle"] < 0, "r2"].iloc[0])
           for arm, g in s.groupby("arm")}
    run.log(f"retention at 100 steps: {ret}")
    run.save_json("tables/shuffled_latents.json", {"fit_dir": str(args.fit_dir),
                                                   "sources": str(args.sources_npz),
                                                   "step": args.step,
                                                   "retention": ret, "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
