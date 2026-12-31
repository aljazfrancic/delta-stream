#!/usr/bin/env python3
"""v1.1 check P6 — does the state probe's advantage hold on templates the probe never saw?

The recorded probe (``v11_probe_causal.py``) reads answer identity from the SSM state better
than from a PCA of the same codes. On a random split the probe has seen every test template,
and a template alone narrows the answer a lot. Here the probes are fit without a fold's
templates and scored on that fold's test prompts, so the split differs and nothing else
does: same checkpoint, same codes, same arms, same classifier and grid, middle depth band.
The random split is scored beside it, together with what the template alone predicts.

The recorded intervals resample prompts. ``by_template`` resamples templates, which is what a
split over templates asks for (check AA5, ``runs/v11-alignment-checks/memo.md``).

CPU only. Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci
from layer_dynamics.diagnostics.templates import group_folds
from layer_dynamics.runlog import init_run

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase4_state_probe import (  # noqa: E402  (the recorded probe's own helpers)
    BANDS,
    _band_layers,
    _classifier,
    _paired_acc_ci,
    _standardize,
)

CONTRASTS = [("state_causal", "prefix_pca_causal"), ("state", "feed_image")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--causal-dir", type=Path, required=True)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--c-grid", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    ckpt = args.checkpoint_dir / "checkpoints"
    with np.load(ckpt / "split.npz") as s:
        tr, te = s["train_idx"], s["test_idx"]
    u = torch.from_numpy(np.load(ckpt / "u_infer_full.npy"))
    model = load_ssm(ckpt / "ssm_seed0.pt")
    d2 = model.D2.detach()
    with np.load(args.causal_dir / "checkpoints" / "features_causal.npz") as cf:
        feats = {"state_causal": cf["z_causal"], "prefix_pca_causal": cf["prefix_pca"]}
    feats["state"] = model.states(u).numpy()
    feats["feed_image"] = torch.stack([u[:, ell] @ d2[ell] for ell in range(u.shape[1])], 1).numpy()
    df = pd.read_parquet(args.triples)
    y, tmpl = df["object"].to_numpy(), df["relation_template"].astype(str).to_numpy()
    layers = args.layers or _band_layers(u.shape[1], *BANDS["mid"])
    rng = np.random.default_rng(args.seed)
    folds = group_folds(tmpl, args.folds, args.seed)
    splits = {"random": [(tr, te)],
              "template_disjoint": [(tr[~np.isin(tmpl[tr], f)], te[np.isin(tmpl[te], f)])
                                    for f in folds]}

    out: dict = {"layers": layers, "accuracy": {}, "contrasts": {}, "by_template": {}}
    saved = {"test_idx": te}
    major = pd.Series(y[tr]).mode()[0]
    by_template = pd.Series(y[tr]).groupby(tmpl[tr]).agg(lambda v: v.mode()[0])
    out["baseline"] = {"majority": float((y[te] == major).mean()), "template_majority": float(
        np.mean([by_template.get(t, major) == v for t, v in zip(tmpl[te], y[te], strict=True)]))}
    for name, parts in splits.items():
        correct = {arm: np.zeros((len(y), len(layers)), bool) for arm in feats}
        for fit_all, score in parts:
            if not len(score):
                continue
            perm = rng.permutation(fit_all)
            n_val = int(round(0.2 * len(perm)))
            val, fit = perm[:n_val], perm[n_val:]
            for i, ell in enumerate(layers):
                for arm, f in feats.items():
                    x = f[:, ell].astype(np.float64)
                    x_fit, x_te = _standardize(x[fit], x[score])
                    _, x_val = _standardize(x[fit], x[val])
                    correct[arm][score, i] = _classifier(
                        x_fit, y[fit], x_val, y[val], x_te, y[score],
                        c_grid=args.c_grid, seed=args.seed)[0]
        out["accuracy"][name] = {arm: float(c[te].mean()) for arm, c in correct.items()}
        out["contrasts"][name] = {f"{p}−{q}": _paired_acc_ci(correct[p][te], correct[q][te],
                                                             n_boot=10_000, seed=args.seed)
                                  for p, q in CONTRASTS}
        out["by_template"][name] = {f"{p}−{q}": cluster_ratio_ci(
            correct[p][te].mean(1) - correct[q][te].mean(1), np.ones(len(te)), tmpl[te])
            for p, q in CONTRASTS}
        saved |= {f"{name}__{arm}": c[te] for arm, c in correct.items()}
        run.log(f"{name}: accuracy {out['accuracy'][name]}; {out['contrasts'][name]}")
    run.log(f"baselines {out['baseline']}")
    np.savez_compressed(run.path("tables/correct.npz"), **saved)
    run.save_json("tables/probe_templates.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
