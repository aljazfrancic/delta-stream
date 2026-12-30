#!/usr/bin/env python3
"""v1.1 check Z3 — scores that relate two layers' updates, one number per pair of layers.

Template means are removed, because the interventions they are set beside exchange prompts of
one template. For every pair, held-out R² of a ridge regression (no optimiser)

* ``lag``     from the earlier update alone,
* ``unique``  what the fit on *all* earlier updates loses without it,

with ``size`` (variance of the earlier update) as a predictor that knows nothing about the
target. CPU. Criteria: ``runs/v11-reference-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.templates import template_means, usable_templates
from layer_dynamics.diagnostics.v11_attribution import gram, ridge_predict
from layer_dynamics.runlog import init_run

G: dict = {}                                    # inherited by the forked workers


def one_target(t: int) -> list[dict]:
    e, a, b, k = G["e"], G["a"], G["b"], G["k"]
    y = e[:, t]
    tot = float((y[b] ** 2).sum())

    def r2(block):
        return 1 - float(((y[b] - ridge_predict([block], y, a, b, G["n_val"])) ** 2).sum()) / tot

    with threadpool_limits(G["threads"]):
        past = sum(k[:t])
        full = r2(past)
        return [{"source": j, "target": t, "lag": r2(k[j]), "all_earlier": full,
                 "unique": full - (r2(past - k[j]) if t > 1 else 0.0),
                 "size": float((e[b, j] ** 2).sum())} for j in range(t)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--max-layers", type=int, default=None, help="Only the first blocks.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    d = deltas(load_residual_stream(args.h5)[0])[:, : args.max_layers]
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    tr, te = train_test_split_idx(len(d), test_frac=0.2, seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    e = np.nan_to_num(d - template_means(d, tmpl, a))
    n_l = d.shape[1]
    G.update(e=e, a=a, b=b, k=[gram(e[:, j], a) for j in range(n_l)], threads=args.threads,
             n_val=int(round(0.15 * len(a))))
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("fork")) as pool:
        rows = [r for part in pool.map(one_target, range(n_l - 1, 0, -1)) for r in part]
    t = pd.DataFrame(rows).sort_values(["target", "source"])
    t.to_csv(run.path("tables/pair_scores.csv"), index=False)
    run.log(f"{args.h5}: {len(a)}/{len(b)} prompts, {len(t)} pairs, median lag R² "
            f"{t['lag'].median():.3f}, median unique {t['unique'].median():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
