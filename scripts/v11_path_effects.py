#!/usr/bin/env python3
"""v1.1 checks Z1 and Z3 — what one layer passes to another, measured in the network.

Pairs of prompts share a template and a token length. For one of them, part of a block's input
is taken from the other and that block is run again; half the squared change of its write at the
last position is the share of variance that part carries.

* **Z1** — the state at the last position, or the states at all other positions. The paper
  regresses on the first and called an update a function of it.
* **Z3** — only what one earlier block wrote (its direct effect), at the last position, at the
  others, or at all; and the same exchange with everything after it running on.
* ``--entering`` — the whole state entering an earlier block, which is what the codes of that
  layer describe (``runs/v11-margins-checks/memo.md``).

Tables hold sums over prompts per layer or pair of layers, whole and in two halves. The
network's states are checked against the stored ones first. GPU, a few minutes.
Criteria: ``runs/v11-reference-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream
from layer_dynamics.diagnostics.v11_reference import block_inputs, exchange_effects, matched_pairs
from layer_dynamics.modeling import load_model, load_untrained_model
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--untrained", action="store_true")
    parser.add_argument("--init-seed", type=int, default=0, help="Of the untrained network.")
    parser.add_argument("--cap", type=int, default=24, help="Prompts per template and length.")
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--store-tol", type=float, default=1e-3)
    parser.add_argument("--max-layers", type=int, default=None,
                        help="Only the first blocks (check AA1, the Qwen2 prefix).")
    parser.add_argument("--entering", action="store_true",
                        help="Also exchange the whole state entering each earlier block.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    name = run.config["model"]["name"]
    model = (load_untrained_model(name, seed=args.init_seed) if args.untrained
             else load_model(name))
    dev = next(model.parameters()).device
    df = pd.read_parquet(args.triples)
    ids = [model.to_tokens(p, prepend_bos=True)[0].cpu() for p in df["prompt"]]
    length = np.array([len(i) for i in ids])
    a, b = matched_pairs(df["relation_template"].astype(str).to_numpy(), length, cap=args.cap,
                         seed=args.seed)
    rs, _, _ = load_residual_stream(args.h5)
    d = deltas(rs)[:, : args.max_layers]
    total = d.var(0).sum(1)                                    # of every update, all prompts
    halves = np.random.default_rng([args.seed, 1]).integers(0, 2, len(a))
    sums: dict[str, np.ndarray] = {}
    worst = 0.0
    for n in np.unique(length[a]):
        rows = np.flatnonzero(length[a] == n)
        for i in range(0, len(rows), args.batch_size):
            r = rows[i:i + args.batch_size]
            ta, tb = (torch.stack([ids[k] for k in x[r]]).to(dev) for x in (a, b))
            got = torch.stack([x[:, -1] for x in block_inputs(model, ta)], 1).cpu().numpy()
            worst = max(worst, float((np.linalg.norm(got - rs[a[r]], axis=2)
                                      / np.linalg.norm(rs[a[r]], axis=2)).max()))
            for k, v in exchange_effects(model, ta, tb, n_layers=args.max_layers,
                                         entering=args.entering).items():
                s = sums.setdefault(k, np.zeros((2, *v.shape[1:])))
                for h in (0, 1):
                    s[h] += v.numpy()[halves[r] == h].sum(0)
    run.log(f"{name} untrained={args.untrained}: {len(a)} prompts, largest relative distance to "
            f"the stored states {worst:.1e}")
    if worst > args.store_tol:
        raise SystemExit("the network does not reproduce the stored states")
    count = np.bincount(halves, minlength=2)
    layers = pd.DataFrame({"layer": np.arange(len(total)), "total_variance": total,
                           **{k: sums[k].sum(0) / len(a) for k in ("pair", "state", "context",
                                                                   "rerun")}})
    layers.to_csv(run.path("tables/layers.csv"), index=False)
    n_l = len(total)
    kinds = ("query", "others", "all", "total", *(("entering",) if args.entering else ()))
    pairs = [{"source": j, "target": t, **{k: sums[k][:, j, t].sum() / len(a) for k in kinds},
              **{f"query_half{h}": sums["query"][h, j, t] / count[h] for h in (0, 1)}}
             for t in range(1, n_l) for j in range(t)]
    p = pd.DataFrame(pairs)
    p.to_csv(run.path("tables/pairs.csv"), index=False)
    share = layers["context"] / layers["total_variance"]
    out = {"h5": str(args.h5), "untrained": args.untrained, "n_prompts": len(a),
           "store_distance": worst, "rerun_max": float(layers["rerun"].max()),
           "context_of_total": {"pooled": float(layers["context"].sum() / total.sum()),
                                "largest": float(share.max()), "at": int(share.idxmax())},
           "context_of_pair": float(layers["context"].sum() / layers["pair"].sum()),
           "state_of_pair": float(layers["state"].sum() / layers["pair"].sum()),
           "direct_effects": {k: float(p[k].sum() / layers["pair"][1:].sum())
                              for k in ("query", "others", "all", "total")}}
    run.save_json("tables/path_effects.json", out)
    run.log(str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
