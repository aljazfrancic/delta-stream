#!/usr/bin/env python3
"""v1.1 check Y1 — what do earlier layers' codes add to a layer's own, and to its input?

An update is a function of the state that enters its block, so codes of earlier layers can help to
predict it only where the layer's own codes describe that state incompletely. Per layer, held-out
R² of ridge fits (no optimiser, no rank) from

* ``own``        the layer's own codes,
* ``earlier``    own + the codes of all earlier layers,
* ``second/<d>`` own + the codes of another dictionary of the *same* layer,
* ``state``      the state v_ℓ, ``state+earlier`` and ``state+own`` with codes beside it,
* ``template``   the training mean of the prompt's template, no regression.

``--fits`` also scores recorded fits (``ss_by_layer.npz`` / ``per_example_ss.npz``) against the
template's mean instead of the overall one. CPU. Criteria: ``runs/v11-attribution-checks/memo.md``.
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
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.templates import template_means
from layer_dynamics.diagnostics.v11_attribution import gram, ridge_predict
from layer_dynamics.runlog import init_run

G: dict = {}                                    # inherited by the forked workers


def one_layer(ell: int) -> tuple[int, dict[str, np.ndarray]]:
    y, tr, te, own = G["delta"][:, ell], G["tr"], G["te"], G["codes"][G["base"]][ell]
    state = G["state"][ell]
    arms = {"own": [own], "earlier": [own, G["past"][ell]], "state": [state],
            "state+earlier": [state, G["past"][ell]], "state+own": [state, own],
            **{f"second/{d}": [own, k[ell]] for d, k in G["codes"].items() if d != G["base"]}}
    with threadpool_limits(G["threads"]):
        # a layer without codes of its own (layer 0) keeps its mean, whatever is put beside them
        pred = {a: ridge_predict(b if own.any() or a.startswith("state") else [own], y, tr, te,
                                 G["n_val"]) for a, b in arms.items()}
    pred["template"] = G["template"][te, ell]
    return ell, {a: ((y[te] - p) ** 2).sum(1) for a, p in pred.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--codes", nargs="+", required=True, metavar="NAME=NPZ",
                        help="First: the layer's own codes. Others: further dictionaries. "
                             "NAME=hf:REPO builds the 70m sources.")
    parser.add_argument("--fits", nargs="*", default=[], metavar="NAME=RUN_DIR")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    rs, _, _ = load_residual_stream(args.h5)
    df = pd.read_parquet(args.triples)
    tr, te = train_test_split_idx(len(rs), test_frac=0.2, seed=args.seed)
    sources = {}
    for item in args.codes:
        name, path = item.split("=", 1)
        if path.startswith("hf:"):
            from layer_dynamics.saes import build_sources
            sources[name] = build_sources(rs, path[3:])
        else:
            sources[name] = np.load(path)["u"]
    n_l = min(u.shape[1] for u in sources.values())
    d = deltas(rs)[:, :n_l]
    tmpl = df["relation_template"].astype(str).to_numpy()
    lookup = template_means(d, tmpl, tr)
    lookup = np.where(np.isnan(lookup), d[tr].mean(0), lookup)
    base = next(iter(sources))
    codes = {k: np.stack([gram(u[:, ell], tr) for ell in range(n_l)]) for k, u in sources.items()}
    past = np.cumsum(codes[base], axis=0) - codes[base]
    G.update(delta=d, tr=tr, te=te, codes=codes, base=base, template=lookup, past=past,
             state=np.stack([gram(rs[:, ell], tr) for ell in range(n_l)]),
             n_val=int(round(args.val_frac * len(tr))), threads=args.threads)
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("fork")) as pool:
        layers = dict(pool.map(one_layer, range(n_l)))
    ss = {a: np.stack([layers[ell][a] for ell in range(n_l)], 1) for a in layers[0]}
    tot = ((d[te] - d[te].mean(0)) ** 2).sum(2)
    answers = df["object"].astype(str).to_numpy()[te]

    def gain(a, b):
        r = cluster_ratio_ci((ss[b] - ss[a]).sum(1), tot.sum(1), answers)
        return {k: r[k] for k in ("value", "ci_lo", "ci_hi")}

    out = {"h5": str(args.h5), "base": base, "n_layers": n_l, "n_test": len(te),
           "r2": {a: float(1 - s.sum() / tot.sum()) for a, s in ss.items()},
           "gain": {"earlier": gain("earlier", "own"),
                    "state+earlier": gain("state+earlier", "state"),
                    "state+own": gain("state+own", "state"),
                    "state over earlier": gain("state", "earlier"),
                    **{a: gain(a, "own") for a in ss if a.startswith("second/")}},
           "r2_by_layer": {a: (1 - s.sum(0) / tot.sum(0)).tolist() for a, s in ss.items()}}
    g = out["gain"]
    out["same_layer_share"] = {a: g[a]["value"] / g["earlier"]["value"]
                               for a in ss if a.startswith("second/")}
    out["given_state_share"] = g["state+earlier"]["value"] / g["earlier"]["value"]
    look = float(ss["template"].sum())
    out["fits"] = {}
    for item in args.fits:
        name, folder = item.split("=", 1)
        layered = Path(folder) / "tables/ss_by_layer.npz"
        with np.load(layered if layered.exists() else Path(folder) / "tables/per_example_ss.npz",
                     allow_pickle=True) as z:
            np.testing.assert_allclose(z["ss_tot"].sum(), tot.sum(), rtol=1e-4)     # same prompts
            for k in z.files:
                if k.startswith("ss_res_") or k.endswith("__recorded"):
                    s = float(z[k].sum())
                    arm = k.removeprefix("ss_res_").removesuffix("__recorded")
                    out["fits"][f"{name}/{arm}"] = {
                        "r2": 1 - s / float(tot.sum()), "r2_within_template": 1 - s / look}
    out["r2_within_template"] = {a: float(1 - s.sum() / look) for a, s in ss.items()}
    run.save_json("tables/layer_codes.json", out)
    run.log(f"{args.h5} base {base}: " + ", ".join(f"{a} {v:.4f}" for a, v in out["r2"].items()))
    run.log(f"same-layer share {out['same_layer_share']}, "
            f"given the state {out['given_state_share']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
