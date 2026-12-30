#!/usr/bin/env python3
"""v1.1 checks E, I and J — do the reconstruction gaps depend on how far the LASSO is solved?

The recorded evaluation infers held-out codes with 100 FISTA steps from the SAE codes. This
script scores the same frozen operators with the codes solved to a certified duality gap,
for the rank-32 SSM and the rank-32 and rank-64 per-layer decoders, and records R², L0,
objective and overlap with the SAE codes along the way.

Modes (criteria: ``runs/v11-protocol-checks/memo.md``, frozen before any run):

* ``--fit recorded`` — operators from the recorded recipe. The SSM comes from the rebuilt
  checkpoint; the per-layer decoders are refit and must reproduce the tracked test R²
  (``--gate arm=value``). Check E1, and the per-layer gaps.
* ``--fit deep`` — the same alternation with the code update taken ``--deep-steps`` steps
  instead of 25, all arms refit. Check E2.
* ``--n-layers 12`` — both fits restricted to the first 12 layers. Check I: its gap is
  compared, at the same layers, with the 24-layer fit's.
* ``--bias fitted`` — every arm refit with its bias at the exact minimiser instead of under
  Adam from zero. Check J. ``--no-solve`` stops at the recorded 100-step codes.
* ``--arms ssm_r32_tied`` — the SSM with its state writing through the feedthrough's output
  factor, so it has the per-layer decoder's output dimension. Check N
  (``runs/v11-confound-checks/memo.md``).
* ``--scramble-depths`` — codes and updates permuted together across examples, independently
  at each depth: every layer keeps its own data, nothing links the layers. Check N.
* ``--plant-share q`` — a signal that depends on earlier layers' codes only, added to every
  update (after the scramble, if both are given). Check Y7
  (``runs/v11-attribution-checks/memo.md``).

Per-example, per-layer sums of squares go to ``tables/ss_by_layer.npz`` (git-ignored); the
tracked tables hold the summaries, with example- and answer-clustered intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm, save_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.decompose import AltMinConfig, alternating_minimize, infer_inputs
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci, paired_gap_ci
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.dataset import (
    deltas,
    entity_split_idx,
    load_residual_stream,
    train_test_split_idx,
)
from layer_dynamics.diagnostics.v11_attribution import plant_signal, scramble_depths
from layer_dynamics.runlog import init_run
from layer_dynamics.ssm import LowRankSSM, SSMDims

# arm -> rank, state path, output factor shared between state path and feedthrough
ARMS = {"ssm_r32": (32, True, False), "base_r32": (32, False, False),
        "base_r64": (64, False, False), "ssm_r32_tied": (32, True, True)}
DEFAULT_ARMS = ["ssm_r32", "base_r32", "base_r64"]
GAPS = {"rank_matched": ("ssm_r32", "base_r32"), "param_matched": ("ssm_r32", "base_r64"),
        "tied_rank_matched": ("ssm_r32_tied", "base_r32")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--sources-npz", type=Path, required=True)
    parser.add_argument("--fit", choices=["recorded", "deep"], default="recorded")
    parser.add_argument("--ssm-checkpoint", type=Path, default=None,
                        help="Run dir with the rebuilt SSM checkpoint (recorded fit only; "
                             "omit to refit the SSM too).")
    parser.add_argument("--bias", choices=["recorded", "fitted"], default="recorded")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=DEFAULT_ARMS)
    parser.add_argument("--scramble-depths", action="store_true")
    parser.add_argument("--plant-share", type=float, default=0.0)
    parser.add_argument("--plant-offset", type=int, default=0,
                        help="Principal directions of the update to skip (check Z4).")
    parser.add_argument("--keep-best", action="store_true",
                        help="keep the outer iterate with the lowest training loss")
    parser.add_argument("--no-solve", action="store_true",
                        help="Score the recorded 100-step codes only.")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Residual store (default: the config model's).")
    parser.add_argument("--split-by", default="random",
                        choices=["random", "object", "relation_template"])
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Seed of the train/test split. Default: --seed, so fits at two "
                             "seeds differ in their split as well as their initial weights.")
    parser.add_argument("--gate", type=str, nargs="*", default=[], metavar="ARM=R2")
    parser.add_argument("--gate-tol", type=float, default=1e-4)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--lambda-l1", type=float, default=1.0)
    parser.add_argument("--outer-iters", type=int, default=10)
    parser.add_argument("--deep-steps", type=int, default=400)
    parser.add_argument("--marks", type=int, nargs="+",
                        default=[0, 100, 200, 400, 800, 1600, 3200])
    parser.add_argument("--max-steps", type=int, default=30_000)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = run.config["model"]["name"]
    lam = args.lambda_l1
    if args.bias == "fitted" and args.ssm_checkpoint is not None:
        parser.error("--bias fitted refits every arm; drop --ssm-checkpoint")

    z = np.load(args.sources_npz)
    alive_count = z["alive_count"]
    n_l = args.n_layers or z["u"].shape[1]
    width = int(alive_count[:n_l].max())
    u0 = torch.from_numpy(z["u"][:, :n_l, :width])
    alive = torch.from_numpy(z["feat_index"][:n_l, :width] >= 0)
    rs, _, _ = load_residual_stream(args.h5 or Path("data") / name / "residual_stream.h5")
    delta = torch.from_numpy(deltas(rs))[:, :n_l]
    pq = Path("data") / name / "filtered_triples.parquet"
    split_seed = args.seed if args.split_seed is None else args.split_seed
    if args.split_by == "random":
        tr, te = train_test_split_idx(len(delta), test_frac=0.2, seed=split_seed)
    else:
        tr, te = entity_split_idx(len(delta), pq, args.split_by, test_frac=0.2, seed=split_seed)
    if args.scramble_depths:
        u0, delta = scramble_depths(u0, delta, [tr, te], args.seed)
    if args.plant_share:
        delta, planted = plant_signal(u0, delta, tr, args.plant_share,
                                      offset=args.plant_offset)
        run.log(f"planted {args.plant_share:g} of the variance at layers {planted}")
    d_te, u_te = delta[te], u0[te]
    ss_tot = ((d_te - d_te.mean(0, keepdim=True)) ** 2).sum(2).numpy()          # [n, L]
    answers = pd.read_parquet(pq)["object"].astype(str).to_numpy()[te]
    run.log(f"sources {tuple(u0.shape)}, alive {int(alive.sum())}, fit={args.fit}, "
            f"bias={args.bias}, λ={lam:g}, split {len(tr)}/{len(te)} by {args.split_by}"
            + (", depths scrambled" if args.scramble_depths else ""))

    def deep_solver(model, u, d):
        red = ReducedLasso(model, alive)
        out, info = red.solve(u, d, lam, tol=None, max_steps=args.deep_steps)
        run.log(f"    code update: {info.steps} steps, rel. duality gap "
                f"{info.rel_duality_gap:.2e}")
        return out

    def fit(arm):
        rank, use_state, tied = ARMS[arm]
        model = LowRankSSM(SSMDims(n_l, delta.shape[2], width, rank, rank),
                           use_state=use_state, tie_output=tied, seed=args.seed).to(dev)
        cfg = AltMinConfig(lambda_l1=lam, lambda_reg=1e-4, outer_iters=args.outer_iters,
                           operator_steps=40, operator_lr=1e-2, input_steps=25,
                           batch_size=args.batch_size, fit_bias=args.bias == "fitted",
                           keep_best=args.keep_best)
        res = alternating_minimize(model, u0[tr], delta[tr], cfg, log=run.log,
                                   input_solver=deep_solver if args.fit == "deep" else None)
        for p in model.parameters():
            p.requires_grad_(False)
        lip, hist = res.lipschitz, res.history
        del res
        torch.cuda.empty_cache()
        save_ssm(model, run.path(f"checkpoints/{arm}.pt"), meta={"lipschitz": lip})
        return model.eval(), lip, hist

    def score(model, u) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(u), args.batch_size):
                p = model(u[i:i + args.batch_size].to(dev)).cpu()
                out.append(((d_te[i:i + args.batch_size] - p) ** 2).sum(2))
        return torch.cat(out).numpy()

    def describe(u, model, ss) -> dict:
        nnz = int((u != 0).sum())
        return {"r2": 1.0 - float(ss.sum() / ss_tot.sum()),
                "active_per_example": nnz / len(u),
                "l0_of_alive": nnz / len(u) / int(alive.sum()),
                "l0_of_slots": nnz / u.numel(),
                "objective": float(ss.sum()) + lam * float(u.abs().sum()),
                "cos_with_sae_codes": float((u * u_te).sum()
                                            / (u.norm() * u_te.norm()).clamp_min(1e-30)),
                "active_not_active_in_sae": float(((u != 0) & (u_te == 0)).sum()) / max(nnz, 1)}

    gates = {g.split("=")[0]: float(g.split("=")[1]) for g in args.gate}
    ss, rows, solves, gate_out, train_loss = {}, [], {}, {}, {}
    for arm in args.arms:
        run.log(f"=== {arm} ===")
        ck = args.ssm_checkpoint
        if arm == "ssm_r32" and args.fit == "recorded" and ck is not None:
            model = load_ssm(ck / "checkpoints" / "ssm_seed0.pt", device=dev)
            for p in model.parameters():
                p.requires_grad_(False)
            u_rec = torch.from_numpy(
                np.load(ck / "checkpoints" / "u_infer_full.npy", mmap_mode="r")[te])
        else:
            model, lip, hist = fit(arm)
            train_loss[arm] = [h["loss"] for h in hist]
            u_rec = None if args.fit == "deep" else infer_inputs(
                model, u_te, d_te, lambda_l1=lam, n_steps=100, lipschitz=lip,
                batch_size=args.batch_size).cpu()
        if u_rec is not None:                       # the recorded 100-step evaluation
            ss[f"{arm}/recorded"] = score(model, u_rec)
            rows.append({"arm": arm, "codes": "recorded", "steps": 100,
                         **describe(u_rec, model, ss[f"{arm}/recorded"])})
            r2 = rows[-1]["r2"]
            if arm in gates:
                gate_out[arm] = {"r2": r2, "recorded_r2": gates[arm],
                                 "ok": abs(r2 - gates[arm]) <= args.gate_tol}
                run.log(f"  gate: R² {r2:.6f} vs {gates[arm]:.6f} -> {gate_out[arm]['ok']}")
                if not gate_out[arm]["ok"]:
                    run.save_json("tables/gate_failed.json", gate_out)
                    raise SystemExit(f"gate failed for {arm}")
            run.log(f"  recorded-budget codes: R² {r2:+.4f}")
        if args.no_solve:
            del model
            torch.cuda.empty_cache()
            continue

        red = ReducedLasso(model, alive)
        kept = {m: torch.zeros_like(u_te) for m in args.marks}

        def on_mark(step, rows_, codes, kept=kept):
            kept[step][rows_] = codes.cpu()
        u_sol, info = red.solve(u_te, d_te, lam, tol=args.tol, max_steps=args.max_steps,
                                marks=tuple(args.marks), on_mark=on_mark)
        for step, u in kept.items():
            if step > info.steps:
                continue
            key = f"{arm}/{step}"
            ss[key] = score(model, u)
            rows.append({"arm": arm, "codes": "path", "steps": step, **describe(u, model, ss[key])})
        ss[f"{arm}/solved"] = score(model, u_sol)
        rows.append({"arm": arm, "codes": "solved", "steps": info.steps,
                     **describe(u_sol, model, ss[f"{arm}/solved"])})
        # a slot without a latent is left out of the solve; would the LASSO have used it?
        with torch.enable_grad():
            v = u_sol[:64].to(dev).requires_grad_(True)
            g, = torch.autograd.grad(((d_te[:64].to(dev) - model(v)) ** 2).sum(), v)
        empty = float(g.abs()[:, ~alive.to(dev)].amax()) if bool((~alive).any()) else 0.0
        solves[arm] = {"steps": info.steps, "rel_duality_gap": info.rel_duality_gap,
                       "certified": info.rel_duality_gap <= args.tol,
                       "lipschitz": info.lipschitz, "max_grad_on_empty_slots": empty}
        run.log(f"  solved: {solves[arm]}  R² {rows[-1]['r2']:+.4f}  "
                f"cos(SAE) {rows[-1]['cos_with_sae_codes']:.3f}")
        del model, red
        torch.cuda.empty_cache()

    gaps, by_layer = {}, []
    stages = [s for s in ["recorded", *map(str, args.marks), "solved"]
              if all(f"{a}/{s}" in ss for a in args.arms)]
    for gname, (a, b) in GAPS.items():
        if not {a, b} <= set(args.arms):
            continue
        for s in stages:
            sa, sb = ss[f"{a}/{s}"], ss[f"{b}/{s}"]
            gaps[f"{gname}/{s}"] = {
                "example": paired_gap_ci(sa.sum(1), sb.sum(1), ss_tot.sum(1),
                                         n_boot=args.n_boot),
                "answer": cluster_ratio_ci((sb - sa).sum(1), ss_tot.sum(1), answers,
                                           n_boot=args.n_boot)}
            for ell in range(n_l):
                by_layer.append({"gap": gname, "codes": s, "layer": ell,
                                 "r2_ssm": 1 - sa[:, ell].sum() / ss_tot[:, ell].sum(),
                                 "r2_baseline": 1 - sb[:, ell].sum() / ss_tot[:, ell].sum(),
                                 "gap_r2": (sb - sa)[:, ell].sum() / ss_tot[:, ell].sum(),
                                 "variance_share": ss_tot[:, ell].sum() / ss_tot.sum(),
                                 "contribution": (sb - sa)[:, ell].sum() / ss_tot.sum()})
    np.savez_compressed(run.path("tables/ss_by_layer.npz"), test_idx=te, ss_tot=ss_tot,
                        answers=answers, **{k.replace("/", "__"): v for k, v in ss.items()})
    pd.DataFrame(rows).to_csv(run.path("tables/solver_path.csv"), index=False)
    pd.DataFrame(by_layer).to_csv(run.path("tables/gap_by_layer.csv"), index=False)
    run.save_json("tables/solver_budget.json", {
        "sources": str(args.sources_npz), "fit": args.fit, "n_layers": n_l,
        "bias": args.bias, "seed": args.seed, "split_seed": split_seed,
        "split_by": args.split_by,
        "scramble_depths": args.scramble_depths, "plant_share": args.plant_share,
        "plant_offset": args.plant_offset, "keep_best": args.keep_best,
        "arms": {r["arm"]: r["r2"] for r in rows if r["codes"] == "recorded"},
        "lambda_l1": lam, "tol": args.tol, "deep_steps": args.deep_steps,
        "alive_slots": int(alive.sum()), "slots": int(alive.numel()),
        "gates": gate_out, "solves": solves, "gaps": gaps, "train_loss": train_loss})
    for k, g in gaps.items():
        e, c = g["example"], g["answer"]
        print(f"{k:28s} {e['gap']:+.4f}  example [{e['ci_lo']:+.4f}, {e['ci_hi']:+.4f}]  "
              f"answer [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
