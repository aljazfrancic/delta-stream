#!/usr/bin/env python3
"""v1.1 check Z1, second part — what the state at the last token leaves out, by regression.

Per layer, held-out R² of ridge fits of the update at the last token from the state there, and
from that state beside (a) the state at the last *subject* token and (b) all earlier updates at
the last token. (a) is a place the block's attention reads; (b) is what an update could know
about earlier layers beyond their sum. Needs ``collect_multipos.py``. CPU, about a minute.
Criteria: ``runs/v11-reference-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.v11_attribution import gram, ridge_predict
from layer_dynamics.runlog import init_run
from layer_dynamics.token_positions import POSITION_NAMES

G: dict = {}                                    # inherited by the forked workers


def one_layer(ell: int) -> dict[str, np.ndarray]:
    y, tr, te = G["d"][:, ell], G["tr"], G["te"]
    state = gram(G["rs"][:, ell], tr)
    arms = {"state": [state], "state+subject": [state, gram(G["subject"][:, ell], tr)],
            "state+earlier": [state, G["past"][ell]]}
    with threadpool_limits(G["threads"]):
        return {a: ((y[te] - ridge_predict(b, y, tr, te, G["n_val"])) ** 2).sum(1)
                for a, b in arms.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--multipos", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    rs, _, _ = load_residual_stream(args.h5)
    with h5py.File(args.multipos, "r") as f:
        subject = f["residual_stream"][:, POSITION_NAMES.index("subj_last")].astype(np.float32)
    d = deltas(rs)
    tr, te = train_test_split_idx(len(d), test_frac=0.2, seed=args.seed)
    grams = np.stack([gram(d[:, ell], tr) for ell in range(d.shape[1])])
    G.update(d=d, rs=rs, subject=subject, tr=tr, te=te, past=np.cumsum(grams, 0) - grams,
             n_val=int(round(0.15 * len(tr))), threads=args.threads)
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("fork")) as pool:
        layers = list(pool.map(one_layer, range(d.shape[1])))
    ss = {a: np.stack([x[a] for x in layers], 1) for a in layers[0]}
    tot = ((d[te] - d[te].mean(0)) ** 2).sum(2)
    answers = pd.read_parquet(args.triples)["object"].astype(str).to_numpy()[te]
    out = {"h5": str(args.h5), "r2": {a: float(1 - s.sum() / tot.sum()) for a, s in ss.items()},
           "r2_by_layer": {a: (1 - s.sum(0) / tot.sum(0)).tolist() for a, s in ss.items()},
           "gain": {a: {k: r[k] for k in ("value", "ci_lo", "ci_hi")} for a in ss if a != "state"
                    for r in [cluster_ratio_ci((ss["state"] - ss[a]).sum(1), tot.sum(1), answers)]}}
    run.save_json("tables/subject_state.json", out)
    run.log(f"{out['r2']}  gains {out['gain']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
