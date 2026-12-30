#!/usr/bin/env python3
"""Train matched per-layer L1 / TopK residual SAEs on the cached 410m activations (E2).

Closes the missing **within-Pythia-410m** L1-vs-TopK seed-stability control (``progress.md``
Fix 6 / E2): trains, on the *same* cached query-position residuals, two SAE dictionaries
that differ only in the sparsity mechanism, then caches each as a drop-in
``sources_trained_{mode}.npz`` consumed by ``gate3_pareto`` / ``step4_sanity`` /
``phase4_checkpoint`` via ``--sources-npz`` (identical mlsae ``CompressedSources`` format,
same ``v_0`` zero-init — so the only thing that changes vs the recorded Gate-3 run is the
dictionary).

    # TopK (matches mlsae k=32; isolates trained-here vs pretrained)
    python scripts/train_410m_saes.py --config configs/pythia-410m-deduped.yaml \
        --mode topk --k 32 --desc ph4-e2-train-topk-410md
    # L1 (the seed-stable hypothesis; tune --l1-coeff to match the TopK L0)
    python scripts/train_410m_saes.py --config configs/pythia-410m-deduped.yaml \
        --mode l1 --l1-coeff 3e-2 --desc ph4-e2-train-l1-410md

The build-step recon-R² gate (mean > 0.4, the same on-data smoke-test the mlsae/qwen
builders use) prints OK/SUSPECT and sets the exit code. SAE weights are saved next to the
npz so the dictionaries can be reloaded for interpretation / the causal re-run.
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import numpy as np

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.device import resolve_device
from layer_dynamics.diagnostics.dataset import load_residual_stream
from layer_dynamics.runlog import init_run
from layer_dynamics.sae_train import build_compressed_sources_trained


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--mode", choices=["topk", "l1"], required=True)
    parser.add_argument("--n-latents", type=int, default=8192,
                        help="dictionary width M (×8 expansion of D=1024 by default).")
    parser.add_argument("--k", type=int, default=32, help="TopK width (matches mlsae k=32).")
    parser.add_argument("--l1-coeff", type=float, default=3e-2, help="L1 penalty (l1 mode).")
    parser.add_argument("--no-standardize", action="store_true",
                        help="disable per-token standardization (mlsae uses it; default on).")
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-layers", type=int, default=None,
                        help="train only the first K source layers (smoke test).")
    parser.add_argument("--out-npz", type=Path, default=None,
                        help="default: data/<model>/sources_trained_<mode>.npz")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Override residual-stream HDF5 (e.g. the untrained-model "
                             "store for the T4 reconstruction control).")
    parser.add_argument("--exclude-test", action="store_true",
                        help="R4: train the SAEs (and alive masks) on the Gate-3 TRAIN "
                             "rows only (standard split, this run's --seed); all rows "
                             "are still encoded. Output gets a _trainonly suffix.")
    parser.add_argument("--split-by", default="random", choices=["random", "relation_template"],
                        help="Which split --exclude-test holds out (check Z6).")
    parser.add_argument("--triples", type=Path, default=None)
    args = parser.parse_args(argv)

    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    mcfg = run.config["model"]
    device = args.device or resolve_device(mcfg.get("device", "auto"))
    run.log(f"device={device}  mode={args.mode}  M={args.n_latents}  "
            f"k={args.k}  l1={args.l1_coeff}  standardize={not args.no_standardize}")

    h5 = args.h5 if args.h5 is not None else Path("data") / mcfg["name"] / "residual_stream.h5"
    rs, _, _ = load_residual_stream(h5)  # [N, L+1, D]
    if args.max_layers is not None and args.max_layers + 1 < rs.shape[1]:
        rs = rs[:, : args.max_layers + 1]
        run.log(f"--max-layers {args.max_layers}: truncated residual stream to {rs.shape}")
    n, n_states, d = rs.shape
    run.log(f"loaded {h5}: residual_stream {rs.shape}; training sources v_1..v_{n_states - 2}")

    train_rows = None
    if args.exclude_test:
        from layer_dynamics.diagnostics.dataset import entity_split_idx, train_test_split_idx

        if args.split_by == "random":
            train_rows, held = train_test_split_idx(n, test_frac=0.2, seed=args.seed)
        else:
            pq = args.triples or Path("data") / mcfg["name"] / "filtered_triples.parquet"
            train_rows, held = entity_split_idx(n, pq, args.split_by, test_frac=0.2,
                                                seed=args.seed)
        run.log(f"--exclude-test: SAEs fit on {len(train_rows)} train rows only "
                f"({len(held)} eval rows untouched by dictionary training)")
    cs, state_dicts = build_compressed_sources_trained(
        rs, mode=args.mode, n_latents=args.n_latents, k=args.k, l1_coeff=args.l1_coeff,
        standardize=not args.no_standardize, epochs=args.epochs, lr=args.lr,
        seed=args.seed, device=device, train_rows=train_rows, log=run.log,
    )
    m_star = cs.u.shape[2]
    init_l0 = float((cs.u != 0).mean())
    matched = ~np.isnan(cs.recon_r2)
    run.log(f"compressed sources u {cs.u.shape}  M*={m_star}  "
            f"({cs.u.nbytes / 1e6:.0f} MB)  init L0={init_l0:.5f}")
    run.log(f"alive per layer: min={int(cs.alive_count[matched].min())} "
            f"max={int(cs.alive_count.max())} mean={cs.alive_count[matched].mean():.0f}")
    run.log(f"matched recon R²: mean={np.nanmean(cs.recon_r2):+.3f} "
            f"min={np.nanmin(cs.recon_r2):+.3f} max={np.nanmax(cs.recon_r2):+.3f}")

    suffix = "_trainonly" if args.exclude_test else ""
    out_npz = args.out_npz or (
        Path("data") / mcfg["name"] / f"sources_trained_{args.mode}{suffix}.npz")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    # Both artefacts are written to a temporary name and renamed into place, so a run
    # killed mid-write never leaves a truncated file under the final name (a resumed
    # sweep would otherwise take it for a finished dictionary).
    weights_path = out_npz.with_suffix(".weights.pkl")
    tmp_npz, tmp_pkl = out_npz.with_name(out_npz.name + ".tmp"), weights_path.with_name(
        weights_path.name + ".tmp")
    with open(tmp_npz, "wb") as f:
        np.savez(f, u=cs.u, feat_index=cs.feat_index, alive_count=cs.alive_count,
                 recon_r2=cs.recon_r2, n_latents_full=cs.n_latents_full,
                 sae_template=f"trained-{args.mode}")
    with open(tmp_pkl, "wb") as f:
        pickle.dump({"mode": args.mode, "k": args.k, "n_latents": args.n_latents,
                     "standardize": not args.no_standardize, "seed": int(args.seed),
                     "state_dicts": state_dicts}, f)
    os.replace(tmp_npz, out_npz)
    os.replace(tmp_pkl, weights_path)
    run.log(f"cached sources -> {out_npz}")
    run.log(f"saved SAE weights -> {weights_path}")

    stats = {
        "model": mcfg["name"], "mode": args.mode, "n_latents": int(args.n_latents),
        "k": int(args.k), "l1_coeff": float(args.l1_coeff),
        "standardize": not args.no_standardize, "epochs": int(args.epochs),
        "lr": float(args.lr), "seed": int(args.seed),
        "exclude_test": bool(args.exclude_test), "split_by": args.split_by,
        "n_train_rows": int(len(train_rows)) if train_rows is not None else int(n),
        "n_examples": int(n), "n_source_layers": int(n_states - 1), "d_model": int(d),
        "M_star": int(m_star), "init_l0": init_l0, "out_npz": str(out_npz),
        "alive_count": cs.alive_count.tolist(),
        "recon_r2": [None if np.isnan(x) else float(x) for x in cs.recon_r2],
        "matched_recon_r2_mean": float(np.nanmean(cs.recon_r2)),
        "matched_recon_r2_min": float(np.nanmin(cs.recon_r2)),
    }
    run.save_json(f"tables/sources_trained_{args.mode}.json", stats)

    print(f"\n=== Phase 4 E2 SAE training ({mcfg['name']}, {args.mode}) ===")
    print(f"compressed u {cs.u.shape}  M*={m_star}  init L0={init_l0:.5f}")
    print(f"matched recon R²: mean {stats['matched_recon_r2_mean']:+.3f}, "
          f"min {stats['matched_recon_r2_min']:+.3f}")
    ok = stats["matched_recon_r2_mean"] > 0.4
    print("loader path:", "OK" if ok else "SUSPECT — recon below gate; tune epochs/M/l1")
    print(f"cached -> {out_npz}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
