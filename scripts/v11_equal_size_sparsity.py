#!/usr/bin/env python3
"""v1.1 check JJ, part 7 — the SSM against the per-layer decoder of its size at equal sparsity.

With solved codes and one penalty the rank-64 per-layer decoder keeps more latents active than the
rank-32 SSM. Here each arm is trained at a second penalty as well (``v11_solver_budget.py``), and
the margin is read at the SSM's own sparsity and at the per-layer decoder's, between two fits of the
other arm that were each trained at their own penalty: linear in log L0, per test prompt. Intervals
resample answers. No fit is made here. Criteria: ``runs/v11-order-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_order as vo
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.runlog import init_run

SSM, BASE = "ssm_r32", "base_r64"


def load(root: Path, arm: str) -> dict:
    """Penalty, sparsity and residual sum per test prompt of one arm with solved codes."""
    path = pd.read_csv(root / "tables/solver_path.csv")
    row = path[(path["arm"] == arm) & (path["codes"] == "solved")].iloc[0]
    meta = json.loads((root / "tables/solver_budget.json").read_text())
    if not meta["solves"][arm]["certified"]:
        raise SystemExit(f"{root.name}, {arm}: codes not solved")
    z = np.load(root / "tables/ss_by_layer.npz", allow_pickle=True)
    return {"fit": root.name, "lambda": meta["lambda_l1"], "l0": float(row["l0_of_alive"]),
            "r2": float(row["r2"]), "ss": z[f"{arm}__solved"].sum(1), "tot": z["ss_tot"].sum(1),
            "answers": z["answers"]}


def at(fits: list[dict], l0: float) -> np.ndarray | None:
    """Residual sums of an arm at ``l0``, between the two neighbouring fits."""
    fits = sorted(fits, key=lambda f: f["l0"])
    for a, b in zip(fits, fits[1:], strict=False):
        if a["l0"] <= l0 <= b["l0"]:
            t = vo.between((a["l0"], b["l0"]), l0)
            return (1 - t) * a["ss"] + t * b["ss"]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--family", nargs="+", action="append", required=True, metavar="ARG",
                        help="NAME, the run at penalty 1 with both arms, then further runs.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rows, prompts, out = [], [], {}
    for name, first, *more in args.family:
        arms: dict = {SSM: [], BASE: []}
        for root in map(Path, (first, *more)):
            have = pd.read_csv(root / "tables/solver_path.csv")["arm"].unique()
            for arm in arms:
                if arm in have:
                    f = load(root, arm)
                    arms[arm].append(f)
                    rows.append({"family": name, "arm": arm} | {
                        k: f[k] for k in ("fit", "lambda", "l0", "r2")})
                    prompts.append(pd.DataFrame({"family": name, "arm": arm, "lambda": f["lambda"],
                                                 "answer": f["answers"], "tot": f["tot"],
                                                 "res": f["ss"]}))
        ssm, base = arms[SSM][0], arms[BASE][0]
        pairs = {"equal penalty": (ssm["ss"], base["ss"]),
                 "at the SSM's sparsity": (ssm["ss"], at(arms[BASE], ssm["l0"])),
                 "at the per-layer decoder's sparsity": (at(arms[SSM], base["l0"]), base["ss"])}
        cells = {k: cluster_ratio_ci(b - a, ssm["tot"], ssm["answers"])
                 for k, (a, b) in pairs.items() if a is not None and b is not None}
        out[name] = {"latents, per-layer over SSM, at equal penalty": base["l0"] / ssm["l0"],
                     "margin": cells}
        equal = [[c["ci_lo"], c["ci_hi"]] for k, c in cells.items() if k != "equal penalty"]
        out[name]["row"] = vo.sparsity_row(equal) if len(equal) == 2 else "one side only"
        run.log(f"{name}: " + "; ".join(f"{k} {c['value']:+.4f} [{c['ci_lo']:+.4f}, "
                                        f"{c['ci_hi']:+.4f}]" for k, c in cells.items())
                + f" -> {out[name]['row']}")
    pd.DataFrame(rows).to_csv(run.path("tables/fits.csv"), index=False)
    pd.concat(prompts).to_csv(run.path("tables/ss_by_prompt.csv.gz"), index=False,
                              float_format="%.6g", compression={"method": "gzip", "mtime": 0})
    run.save_json("tables/equal_size_sparsity.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
