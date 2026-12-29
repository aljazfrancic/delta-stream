#!/usr/bin/env python3
"""v1.1 check T — could the causal screen have found a bottleneck?

The screen (``phase4_causal.py``) calls a feature load-bearing if removing its contribution
lowers the answer probability by at least 0.20 on its 100 strongest prompts. Two things
limit what that null says, both measured here for the same candidates:

* **Reach.** Many prompts are answered with a clean probability below 0.20, where the
  threshold cannot be met. The drop is also reported on prompts with clean p ≥ 0.30 and as
  a share of the clean probability.
* **What is removed.** The screen subtracts the feature's contribution to the *updates*, as
  the decomposition models it. The SAE latent itself stays in the state ``v_ℓ`` it was read
  from. Here it is taken out there: ``z_j · σ · W_dec[:, j]`` is subtracted from the residual
  stream entering the home layer, at the query token. Random latents of the same layer
  that are active on the same prompts give the scale.

``--size-controls N`` adds two readings of a latent that is a large part of the state (memo,
Addendum C): N random directions, each removed in the same amount per prompt, and the latent
set to its mean over all prompts instead of to zero.

The recorded update ablation is repeated first and must reproduce the recorded drop.
Criteria: ``runs/v11-confound-checks/memo.md``.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.causal import (
    answer_probs,
    feature_delta_contribution,
    run_prompts_with_resid_edit,
    top_and_control_examples,
)
from layer_dynamics.checkpoint import load_ssm
from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics.dataset import load_residual_stream
from layer_dynamics.modeling import load_model
from layer_dynamics.runlog import init_run
from layer_dynamics.sae_train import TrainableSAE
from layer_dynamics.saes_mlsae import encode, encode_sparse, load_mlsae

THRESHOLD, CONFIDENT = 0.20, 0.30


def latent_writer(kind: str, weights: Path | None, layer: int):
    """``x[N, D] -> (z[N, M], σ[N, 1], W_dec[D, M])`` for the SAE read at ``v_layer``."""
    if kind == "mlsae":
        sae = load_mlsae(layer - 1)
        return lambda x: (encode(sae, x), np.broadcast_to(encode_sparse(sae, x)[3], (len(x), 1)),
                          sae.W_dec)
    with open(weights, "rb") as f:                       # written by scripts/train_410m_saes.py
        w = pickle.load(f)
    sd = w["state_dicts"][layer]
    sae = TrainableSAE(sd["W_dec"].shape[0], sd["W_dec"].shape[1], mode=w["mode"], k=w["k"],
                       standardize=w["standardize"])
    sae.load_state_dict({k: torch.as_tensor(v) for k, v in sd.items()})

    def f(x):
        with torch.no_grad():
            z, _, _, std = sae.encode(torch.from_numpy(x))
        return z.numpy(), std.numpy(), sd["W_dec"]
    return f


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--causal-dir", type=Path, required=True, help="phase4_causal run dir.")
    parser.add_argument("--sources-npz", type=Path, required=True)
    parser.add_argument("--sae", choices=["mlsae", "trained"], required=True)
    parser.add_argument("--weights", type=Path, default=None, help="Trained SAE .weights.pkl.")
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--size-controls", type=int, default=0)
    parser.add_argument("--n-candidates", type=int, default=None, help="Smoke only.")
    parser.add_argument("--gate-tol", type=float, default=2e-3)
    parser.add_argument("--model-batch", type=int, default=4)
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    name = run.config["model"]["name"]
    screen = json.loads((args.causal_dir / "tables/causal_screen.json").read_text())
    ckpt = Path(screen["checkpoint_dir"]) / "checkpoints"
    u = np.load(ckpt / "u_infer_full.npy", mmap_mode="r")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ssm = load_ssm(ckpt / "ssm_seed0.pt", device=dev)
    rs = load_residual_stream(Path("data") / name / "residual_stream.h5")[0]
    prompts = pd.read_parquet(Path("data") / name / "filtered_triples.parquet")["prompt"].tolist()
    with np.load(args.sources_npz) as z:
        feat_index = z["feat_index"]
    model = load_model(name, device=dev, dtype=run.config["model"].get("dtype", "float32"))
    rng = np.random.default_rng(args.seed)
    rows, per_prompt = [], []
    for cand in screen["results"][: args.n_candidates]:
        m, ell = cand["feature"], cand["home_layer"]
        top, _, _ = top_and_control_examples(np.asarray(u[:, ell, m]), n=cand["n_top"])
        text = [prompts[i] for i in top]
        clean_logits = run_prompts_with_resid_edit(model, text, batch_size=args.model_batch)
        ids = clean_logits.argmax(-1).numpy()
        clean = answer_probs(clean_logits, ids)

        def drop(edit, text=text, ids=ids, clean=clean):
            return clean - answer_probs(run_prompts_with_resid_edit(
                model, text, edit=edit, sign=-1.0, batch_size=args.model_batch), ids)

        d_update = drop(feature_delta_contribution(ssm, torch.from_numpy(u[top]), m, ell))
        gate = abs(float(d_update.mean()) - cand["ablate_drop_top_mean"])
        if gate > args.gate_tol:
            raise SystemExit(f"feat {m}@{ell}: update ablation off its record by {gate:.4f}")
        x = rs[top, ell].astype(np.float32)
        z, sigma, w_dec = latent_writer(args.sae, args.weights, ell)(x)

        def state_edit(removed, ell=ell):
            edit = torch.zeros(len(removed), rs.shape[1] - 1, removed.shape[1])
            edit[:, ell - 1] = torch.from_numpy(removed.astype(np.float32))
            return edit

        def latent_edit(j, z=z, sigma=sigma, w_dec=w_dec):
            return state_edit(z[:, [j]] * sigma * w_dec[:, j][None])

        j = int(feat_index[ell, m])
        d_latent = drop(latent_edit(j))
        share = float(np.mean((z[:, j] * sigma[:, 0]) ** 2 * (w_dec[:, j] ** 2).sum()
                              / (x ** 2).sum(1)))
        # the most active others on these prompts: a random pick would mostly be silent
        others = np.setdiff1d(np.argsort(-z.mean(0))[:50], [j])
        d_rand = [float(drop(latent_edit(int(o))).mean())
                  for o in rng.choice(others, args.n_random, replace=False)]
        sure = clean >= CONFIDENT
        r = {"feature": m, "home_layer": ell, "latent": j, "n": len(top),
             "clean_mean": float(clean.mean()),
             "share_below_threshold": float((clean < THRESHOLD).mean()),
             "n_confident": int(sure.sum()),
             "active_share": float((z[:, j] > 0).mean()), "latent_norm2_share": share}
        for tag, d in (("update", d_update), ("latent", d_latent)):
            r[f"{tag}_drop"] = float(d.mean())
            r[f"{tag}_drop_confident"] = float(d[sure].mean()) if sure.any() else float("nan")
            r[f"{tag}_relative"] = float(d.mean() / clean.mean())
        r["random_latent_drop_mean"] = float(np.mean(d_rand))
        r["random_latent_drop_max"] = float(np.max(d_rand))
        if args.size_controls:
            amount = z[:, [j]] * sigma                              # [n, 1], along W_dec[:, j]
            size = np.abs(amount) * np.linalg.norm(w_dec[:, j])
            same = []
            for _ in range(args.size_controls):
                g = rng.standard_normal(x.shape[1])
                same.append(float(drop(state_edit(size * (g / np.linalg.norm(g))[None])).mean()))
            z_all, sigma_all, _ = latent_writer(args.sae, args.weights, ell)(
                rs[:, ell].astype(np.float32))
            amount_all = z_all[:, j] * sigma_all[:, 0]
            to_mean = drop(state_edit((amount - amount_all.mean()) * w_dec[:, j][None]))
            r |= {"same_size_random_drop_mean": float(np.mean(same)),
                  "same_size_random_drop_max": float(np.max(same)),
                  "to_mean_drop": float(to_mean.mean()),
                  "to_mean_drop_confident": float(to_mean[sure].mean()) if sure.any()
                  else float("nan"),
                  "active_share_all_prompts": float((amount_all > 0).mean()),
                  "amount_cv_all_prompts": float(amount_all.std() / amount_all.mean())}
        rows.append(r)
        per_prompt.append(pd.DataFrame({"feature": m, "home_layer": ell, "example": top,
                                        "clean": clean, "update": d_update, "latent": d_latent}))
        run.log(", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                          for k, v in r.items()))
    pd.DataFrame(rows).to_csv(run.path("tables/causal_reach.csv"), index=False)
    pd.concat(per_prompt).to_csv(run.path("tables/causal_reach_prompts.csv"), index=False)
    run.save_json("tables/causal_reach.json", {"causal_dir": str(args.causal_dir), "rows": rows})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
