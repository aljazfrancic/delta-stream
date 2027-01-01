#!/usr/bin/env python3
"""v1.1 check II — finished fits rescored with one stated step rule for the code refit.

The re-inference protocol refits the test codes with 100 proximal-gradient steps. Their size
was found by backtracking in each fit's own training and can differ between the arms of a
comparison. This takes the saved operators of finished ``v11_solver_budget.py`` runs, rebuilds
their data (split, scramble, planted signal, number of layers) and scores the test prompts

* ``recorded`` — as recorded, which has to repeat the recorded R² (gate);
* ``exact`` — 100 steps of ``1/L_max`` of each arm's own operators;
* ``common`` — 100 steps of one size for every arm of a family;
* ``solved`` — the same problem solved to a duality gap of ``--tol`` (``--codes solved``).

No fit is changed. Comparisons, families and rows: ``runs/v11-step-checks/memo.md``.

    uv run python scripts/v11_step_rule.py --config configs/pythia-410m-deduped.yaml \
        --family mlsae runs/<fit> runs/<fit> ... --family l1 runs/<fit> ... --out runs/<run>

``tables/ss_by_prompt.csv.gz`` has the sums of squares per fit, codes, arm and test prompt;
``tables/ss_by_layer.npz`` (git-ignored) has them per layer.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.code_solver import ReducedLasso
from layer_dynamics.diagnostics.dataset import (
    deltas,
    entity_split_idx,
    load_residual_stream,
    train_test_split_idx,
)
from layer_dynamics.diagnostics.v11_attribution import plant_signal, scramble_depths
from layer_dynamics.diagnostics.v11_step_rule import (
    backtracked_codes,
    common_lipschitz,
    fixed_step_codes,
)
from layer_dynamics.runlog import init_run

ARMS = ("ssm_r32", "base_r32", "base_r64", "ssm_r32_tied")


@lru_cache(maxsize=1)
def load_store(sources: str) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
    """Codes, latent index, alive counts and updates; the residual store is the one in the
    nearest directory above the codes."""
    z = np.load(sources)
    h5 = next(p / "residual_stream.h5" for p in Path(sources).parents
              if (p / "residual_stream.h5").exists())
    return (torch.from_numpy(z["u"]), z["feat_index"], z["alive_count"],
            torch.from_numpy(deltas(load_residual_stream(h5)[0])))


def rebuild(fit: Path, name: str) -> dict:
    """The test side of a finished fit, as ``v11_solver_budget.py`` made it."""
    rec = json.loads((fit / "tables/solver_budget.json").read_text())
    if "plant_share" not in rec:  # check Y7's fit is older than the field; its log has the option
        argv = json.loads((fit / "meta.json").read_text())["argv"]
        if "--plant-share" in argv:
            rec |= {"plant_share": float(argv[argv.index("--plant-share") + 1]), "plant_offset": 0}
    saved = np.load(fit / "tables/ss_by_layer.npz", allow_pickle=True)
    u, index, count, delta = load_store(rec["sources"])
    n_l = rec["n_layers"]
    width = int(count[:n_l].max())
    u0, delta = u[:, :n_l, :width], delta[:, :n_l]
    seed = rec.get("seed") or 0
    split_seed = rec.get("split_seed")
    split_seed = seed if split_seed is None else split_seed
    triples = Path("data") / name / "filtered_triples.parquet"
    if rec.get("split_by", "random") == "random":
        tr, te = train_test_split_idx(len(delta), test_frac=0.2, seed=split_seed)
    else:
        tr, te = entity_split_idx(len(delta), triples, rec["split_by"], test_frac=0.2,
                                  seed=split_seed)
    assert np.array_equal(te, saved["test_idx"]), fit
    if rec.get("scramble_depths"):
        u0, delta = scramble_depths(u0, delta, [tr, te], seed)
    if rec.get("plant_share"):
        delta, _ = plant_signal(u0, delta, tr, rec["plant_share"], offset=rec["plant_offset"])
    u_te, d_te = u0[te], delta[te]
    ss_tot = ((d_te - d_te.mean(0, keepdim=True)) ** 2).sum(2).numpy()
    assert np.allclose(ss_tot, saved["ss_tot"], rtol=1e-4), fit
    table = pd.read_parquet(triples)
    return {"rec": rec, "u": u_te, "d": d_te, "ss_tot": ss_tot, "test_idx": te,
            "answer": table["object"].astype(str).to_numpy()[te],
            "template": table["relation_template"].astype(str).to_numpy()[te],
            "alive": torch.from_numpy(index[:n_l, :width] >= 0)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--family", nargs="+", action="append", required=True,
                        metavar=("NAME", "RUN"), help="a name and the fits that share one step")
    parser.add_argument("--codes", nargs="+", default=["recorded", "exact", "common"],
                        choices=["recorded", "exact", "common", "solved"])
    parser.add_argument("--gate-tol", type=float, default=1e-4)
    parser.add_argument("--tol", type=float, default=1e-3)
    parser.add_argument("--max-steps", type=int, default=30_000)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = run.config["model"]["name"]

    def load(path: Path):
        model = load_ssm(path, device=dev).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        meta = torch.load(path, map_location="cpu", weights_only=False)["meta"]
        every = torch.ones(model.dims.n_layers, model.dims.d_input, dtype=torch.bool)
        return model, ReducedLasso(model, every), meta["lipschitz"]

    def checkpoints(fit: Path) -> dict[str, Path]:
        return {a: p for a in ARMS if (p := fit / "checkpoints" / f"{a}.pt").exists()}

    rows, prompts, layers, families = [], [], {}, {}
    for family, *fits in args.family:
        fits = [Path(f) for f in fits]
        exact = {}
        for fit in fits:
            for arm, ck in checkpoints(fit).items():
                exact[f"{fit.name}/{arm}"] = load(ck)[1].lipschitz
                torch.cuda.empty_cache()
        common = common_lipschitz(exact.values())
        families[family] = {"fits": [f.name for f in fits], "common": common, "exact": exact}
        run.log(f"=== {family}: L_max {min(exact.values()):.0f} to {max(exact.values()):.0f}, "
                f"common L {common:g}")
        for fit in fits:
            t = rebuild(fit, name)
            lam, u, d, ss_tot = t["rec"]["lambda_l1"], t["u"], t["d"], t["ss_tot"]
            alive = t["alive"]
            sums = {}
            for arm, ck in checkpoints(fit).items():
                model, red, start = load(ck)
                todo = {}
                if "recorded" in args.codes:
                    codes, ended = backtracked_codes(model, u, d, lam, lipschitz=start)
                    todo["recorded"] = (codes, ended, 100)
                if "exact" in args.codes:
                    todo["exact"] = (fixed_step_codes(red, u, d, lam), red.lipschitz, 100)
                if "common" in args.codes:
                    todo["common"] = (fixed_step_codes(red, u, d, lam, lipschitz=common),
                                      common, 100)
                if "solved" in args.codes:
                    sol, info = red.solve(u, d, lam, tol=args.tol, max_steps=args.max_steps)
                    todo["solved"] = (sol, info.lipschitz, info.steps)
                for which, (c, lip, steps) in todo.items():
                    with torch.no_grad():
                        ss = torch.cat([((d[i:i + 128] - model(c[i:i + 128].to(dev)).cpu()) ** 2
                                         ).sum(2) for i in range(0, len(c), 128)]).numpy()
                    sums[arm, which] = ss
                    on = c != 0
                    row = {"family": family, "fit": fit.name, "arm": arm, "codes": which,
                           "lambda_l1": lam, "lipschitz": lip, "steps": steps,
                           "r2": 1 - float(ss.sum() / ss_tot.sum()),
                           "l0_of_alive": int(on.sum()) / len(c) / int(alive.sum()),
                           "l0_of_slots": float(on.float().mean()),
                           "active_outside_alive": int(on[:, ~alive].sum())}
                    if which == "recorded":
                        row["was"] = t["rec"]["arms"][arm]
                        if abs(row["r2"] - row["was"]) > args.gate_tol:
                            raise SystemExit(f"gate failed: {fit.name}/{arm} {row['r2']:.6f} "
                                             f"against {row['was']:.6f}")
                    if which == "solved":
                        row["rel_duality_gap"] = info.rel_duality_gap
                    rows.append(row)
                    run.log(f"{fit.name:42s} {arm:12s} {which:8s} L {lip:7.0f}  "
                            f"steps {steps:5d}  R² {row['r2']:+.4f}  L0 {row['l0_of_alive']:.4f}")
                    prompts.append(pd.DataFrame({
                        "fit": fit.name, "arm": arm, "codes": which, "test_idx": t["test_idx"],
                        "ss_res": [f"{x:.6g}" for x in ss.sum(1)]}))
                del model, red
                torch.cuda.empty_cache()
            prompts.append(pd.DataFrame({
                "fit": fit.name, "arm": "", "codes": "total", "test_idx": t["test_idx"],
                "ss_res": [f"{x:.6g}" for x in ss_tot.sum(1)]}))
            layers |= {f"{fit.name}|{a}|{w}": s.astype(np.float32) for (a, w), s in sums.items()}
            layers |= {f"{fit.name}|ss_tot": ss_tot, f"{fit.name}|test_idx": t["test_idx"],
                       f"{fit.name}|answer": t["answer"], f"{fit.name}|template": t["template"]}
            # after every fit, so that an interruption keeps what is finished
            pd.DataFrame(rows).to_csv(run.path("tables/arms.csv"), index=False)
            pd.concat(prompts).to_csv(run.path("tables/ss_by_prompt.csv.gz"), index=False)
            np.savez_compressed(run.path("tables/ss_by_layer.npz"), **layers)
    run.save_json("tables/step_rule.json", {"families": families, "gate_tol": args.gate_tol,
                                            "tol": args.tol, "codes": args.codes})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
