#!/usr/bin/env python3
"""v1.1, added after a review — do equal latent indices of two layers' trained dictionaries match?

``sae_train.initial_decoder`` starts the dictionary of every layer from one matrix, so latent ``i``
of two layers begins as the same direction. For the trained L1 and TopK dictionaries: the share of a
layer's alive latents whose namesake is alive ``gap`` layers later with a decoder direction at
cosine 0.7 or more, and the same for a namesake drawn at random. Descriptive, no rule: the numbers
of the first two gaps were in the review (``runs/v11-order-checks/memo.md``). CPU.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.sae_seed_stability import twin_share
from layer_dynamics.runlog import init_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--dictionaries", nargs="+", required=True, metavar="NAME=STEM",
                        help="STEM.npz holds the alive latents, STEM.weights.pkl the decoders.")
    parser.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 5, 11])
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    out: dict = {}
    for spec in args.dictionaries:
        name, stem = spec.split("=")
        with open(f"{stem}.weights.pkl", "rb") as fh:
            states = pickle.load(fh)["state_dicts"]
        index = np.load(Path(f"{stem}.npz"))["feat_index"]
        layers = [ell for ell, s in enumerate(states) if s is not None]
        dec = {ell: np.asarray(states[ell]["W_dec"], dtype=np.float64) for ell in layers}
        alive = {ell: index[ell][index[ell] >= 0] for ell in layers}
        rng = np.random.default_rng(args.seed)
        for gap in args.gaps:
            pairs = [(a, a + gap) for a in layers if a + gap in dec]
            own = [twin_share(dec[a], dec[b], alive[a], alive[b]) for a, b in pairs]
            other = [twin_share(dec[a], dec[b], alive[a], alive[b], rng) for a, b in pairs]
            out.setdefault(name, {})[str(gap)] = {
                "pairs of layers": len(pairs), "share with a twin": float(np.mean(own)),
                "namesake at random": float(np.mean(other))}
            run.log(f"{name}, {gap} layers apart: {out[name][str(gap)]}")
    run.save_json("tables/slot_twins.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
