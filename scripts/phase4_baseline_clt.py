#!/usr/bin/env python3
"""Phase 4 Step-1 Baseline D(b) — residual-write CLT vs the SSM, on-box (E3).

The *primary* §4.2 conceptual comparison, finally with a number. CLT places a **free**
low-rank decoder at every (source, target) layer pair ``ℓ' ≤ ℓ`` — the unconstrained
``O(L²)`` parameterisation our Branch-B state-space model is meant to compress. We fit
three decoders of the **same cached per-layer sparse sources** ``u`` (mlsae, frozen —
no LASSO, so the only thing that differs is the decoder parameterisation), each at the
same rank and each swept over ``λ_reg`` to its **best held-out** R²:

  * **per_layer** — diagonal-only (no cross-layer term): ``Δ̂_ℓ = b_ℓ + D_ℓ u_ℓ``
    (``LowRankSSM use_state=False``).
  * **ssm** — our first-order depth-indexed state-space decoder (``use_state=True``).
  * **clt_full** — the unconstrained lower-triangular CLT (``ResidualWriteCLT``).

R² is the project convention (pooled ``1 − ss_res/ss_tot`` vs the per-depth mean).
Reports held-out R², the train→test gap (overfit), and the **effective parameter
count** of each, so the §4.2 "shared-kernel compression ratio vs CLT's O(L²)" is visible.

    python scripts/phase4_baseline_clt.py --config configs/pythia-410m-deduped.yaml \
        --sources-npz data/pythia-410m-deduped/sources_mlsae.npz --desc ph4-e3-clt-410md
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.clt import PackedPerLayer, PackedResidualWriteCLT, ResidualWriteCLT
from layer_dynamics.decompose import refit_bias
from layer_dynamics.diagnostics.bootstrap import paired_gap_ci, per_example_ss
from layer_dynamics.diagnostics.dataset import (
    deltas,
    entity_split_idx,
    load_residual_stream,
    train_test_split_idx,
)
from layer_dynamics.diagnostics.templates import usable_templates
from layer_dynamics.diagnostics.v11_attribution import plant_signal, scramble_depths
from layer_dynamics.diagnostics.v11_reference import contribution_shares
from layer_dynamics.runlog import init_run
from layer_dynamics.ssm import LowRankSSM, SSMDims


def _free(*objs) -> None:
    for o in objs:
        del o
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _r2(model, u, d, *, bs, device) -> float:
    """Pooled R² vs the per-depth mean of ``d`` (matches ``decompose.evaluate``).

    ``u``/``d`` are kept on CPU and streamed per minibatch — the full ``[N,L,M]``
    source tensor never sits on the 3 GB GPU alongside the model + Adam state.
    """
    mean = d.mean(dim=0, keepdim=True).to(device)
    ss_res = ss_tot = 0.0
    with torch.no_grad():
        for i in range(0, u.shape[0], bs):
            sl = slice(i, i + bs)
            db = d[sl].to(device)
            ss_res += ((db - model(u[sl].to(device))) ** 2).sum().item()
            ss_tot += ((db - mean) ** 2).sum().item()
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _fit_frozen(model, u_tr, d_tr, *, lambda_reg, epochs, lr, bs, device, log,
                eval_every: int = 0, eval_cb=None, fit_bias: bool = False,
                lr_decay: bool = False) -> None:
    """Adam-fit a decoder against frozen sources ``u_tr`` (no LASSO input phase).

    Sources/targets live on CPU and are moved minibatch-by-minibatch (the unconstrained
    CLT is 52M params; pinning the 530 MB source tensor on-GPU too would OOM the box).
    ``eval_every``/``eval_cb`` hook the R2 convergence curve (review item R2): every
    ``eval_every`` epochs (and at the end) ``eval_cb(epoch_done)`` is called.
    ``lr_decay`` takes the rate linearly to zero over the fit (v1.1 check M).
    """
    if fit_bias:  # v1.1 check J: b at the per-depth mean, then at its exact minimiser
        with torch.no_grad():
            model.b.copy_(d_tr.mean(0))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = u_tr.shape[0]
    total = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: max(0.0, 1.0 - step / total) if lr_decay else 1.0)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            pred = model(u_tr[idx].to(device))
            loss = ((d_tr[idx].to(device) - pred) ** 2).sum() + lambda_reg * model.operator_fro2()
            loss.backward()
            opt.step()
            sched.step()
        if eval_cb is not None and eval_every > 0 and (ep + 1) % eval_every == 0:
            eval_cb(ep + 1)
    if fit_bias:
        refit_bias(model, u_tr, d_tr, batch_size=bs)
    log(f"    fit done ({epochs} epochs, λ_reg={lambda_reg:g})")


def _per_example_ss(model, u_te, d_te, *, bs, device):
    """Per-example (ss_res, ss_tot) on the test split for the paired bootstrap (R0), then the
    same two per example *and layer*, ``[N, L]`` (v1.1 check AA6).

    ``ss_tot`` uses the per-depth mean of the test Δ — same convention as ``_r2``.
    """
    mean = d_te.mean(dim=0, keepdim=True)
    preds = []
    with torch.no_grad():
        for i in range(0, u_te.shape[0], bs):
            sl = slice(i, i + bs)
            preds.append(model(u_te[sl].to(device)).cpu())
    pred = torch.cat(preds).numpy()
    y, m = d_te.numpy(), mean.numpy()
    return *per_example_ss(pred, y, m), ((y - pred) ** 2).sum(2), ((y - m) ** 2).sum(2)


def _ssm_params(L, D, M, dz, r, *, use_state: bool, tied: bool = False) -> int:
    """Effective (graph-reachable) parameter count of LowRankSSM at the given flags."""
    per_layer = L * (D + M) * r + L * D  # D_ℓ factors + b_ℓ
    if not use_state:
        return per_layer
    state = 2 * (L - 1) * dz * r + (L - 1) * (dz + M) * r + L * (dz if tied else D + dz) * r
    return per_layer + state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--sources-npz", type=Path, default=None,
                        help="Cached compressed sources; omit to build on the fly "
                             "from --sae-repo (the 70m EleutherAI lane).")
    parser.add_argument("--sae-repo", type=str, default=None,
                        help="Build full-width sources from this SAE repo when no "
                             "--sources-npz is given (same path as gate3_pareto).")
    parser.add_argument("--extra-sources-npz", type=Path, nargs="*", default=[],
                        help="Further dictionaries of the same layers, appended to each "
                             "layer's codes (v1.1 check Y2; needs --packed).")
    parser.add_argument("--h5", type=Path, default=None,
                        help="Residual store (default: the config model's).")
    parser.add_argument("--split-by", default="random",
                        choices=["random", "object", "relation_template"])
    parser.add_argument("--pair-contributions", action="store_true",
                        help="Also write what each source layer contributes to each target, as "
                             "a share of the within-template variance (check Z3).")
    parser.add_argument("--own-layer", action="store_true",
                        help="With --pair-contributions: also what each layer's own codes "
                             "contribute, as rows with source = target (check BB2).")
    parser.add_argument("--triples", type=Path, default=None,
                        help="Prompt table for --pair-contributions (default: the model's).")
    parser.add_argument("--scramble-depths", action="store_true", help="As in check N2.")
    parser.add_argument("--plant-share", type=float, default=0.0, help="As in check Y7.")
    parser.add_argument("--plant-offset", type=int, default=0,
                        help="Principal directions of the update to skip (check Z4).")
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--reg-grid", type=float, nargs="+",
                        default=[1e-4, 1e-3, 1e-2, 1e-1])
    parser.add_argument("--models", type=str, nargs="+",
                        default=["per_layer", "ssm", "clt_full"],
                        help="Subset of decoder families to fit (R3 runs ssm+clt only). "
                             "ssm_tied: the state writes through the feedthrough's output "
                             "factor (v1.1 check N). per_layer_packed: per_layer without "
                             "its empty slots (needs --packed; check Y).")
    parser.add_argument("--init-seed", type=int, default=None,
                        help="Seed of the initial weights and minibatch order; the split "
                             "stays on --seed (v1.1 check X). Default: --seed.")
    parser.add_argument("--n-train", type=int, default=None,
                        help="Subsample the train split to this many examples "
                             "(R3 sample-efficiency curve); test split unchanged.")
    parser.add_argument("--eval-every", type=int, default=0,
                        help="Log train/test R² every this many epochs "
                             "(R2 convergence curve; 0 = off).")
    parser.add_argument("--n-boot", type=int, default=10_000,
                        help="Paired-bootstrap resamples for the gap CIs (R0).")
    parser.add_argument("--packed", action="store_true",
                        help="Drop slots no example uses and fit the CLT without padding "
                             "(same model, ~4x faster; used by v1.1 check J).")
    parser.add_argument("--bias", choices=["recorded", "fitted"], default="recorded",
                        help="recorded: b starts at zero under Adam (every run before v1.1 "
                             "check J). fitted: b at its exact minimiser, every family.")
    parser.add_argument("--lr-decay", action="store_true",
                        help="Take the learning rate linearly to zero over each fit, so the "
                             "last iterate is not a spike (v1.1 check M).")
    parser.add_argument("--val-frac", type=float, default=0.0,
                        help="Carve this fraction of the train split into a validation "
                             "set and select each family's λ_reg on it instead of on "
                             "test (4th-pass finding 4: kills the test-selection bias "
                             "on the SSM−CLT CI). 0 = legacy best-test selection.")
    parser.add_argument("--refit", action="store_true",
                        help="With --val-frac: fit once more on the whole train split at the "
                             "penalty the validation prompts chose, and report that fit.")
    args = parser.parse_args(argv)
    if args.refit and not args.val_frac:
        parser.error("--refit needs --val-frac")

    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    cfg = run.config
    mcfg = cfg["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    h5 = args.h5 or Path("data") / mcfg["name"] / "residual_stream.h5"
    rs, _, _ = load_residual_stream(h5)
    delta = torch.tensor(deltas(rs), dtype=torch.float32)
    if args.sources_npz is not None:
        z = np.load(args.sources_npz)
        u = torch.tensor(z["u"], dtype=torch.float32)
        src_name = args.sources_npz.name
    elif args.sae_repo is not None:  # 70m lane: full-width sources built on the fly
        from layer_dynamics.saes import build_sources

        u = torch.tensor(build_sources(rs, args.sae_repo), dtype=torch.float32)
        src_name = args.sae_repo
    else:
        raise SystemExit("need --sources-npz or --sae-repo")
    if args.extra_sources_npz:
        if not args.packed:
            parser.error("--extra-sources-npz needs --packed")
        more = [torch.from_numpy(np.load(p)["u"]).float() for p in args.extra_sources_npz]
        u = torch.cat([u, *more], dim=2)
        src_name = " + ".join([src_name, *(p.name for p in args.extra_sources_npz)])
    widths = None
    if args.packed:  # latents some example uses, moved to the front of each layer
        used = (u != 0).any(0)
        widths = used.sum(1).tolist()
        packed = torch.zeros(u.shape[0], u.shape[1], max(widths))
        for ell, w in enumerate(widths):
            packed[:, ell, :w] = u[:, ell, used[ell]]
        u = packed
    N, L, M = u.shape
    if delta.shape[1] > L:  # partial SAE coverage (e.g. Qwen 12L prefix of a 24L model)
        run.log(f"partial SAE coverage -> truncating delta to first {L} layers")
        delta = delta[:, :L]
    D = delta.shape[2]
    r = args.rank
    init_seed = args.seed if args.init_seed is None else args.init_seed
    if args.init_seed is not None:
        torch.manual_seed(args.init_seed)
    run.log(f"sources {tuple(u.shape)} from {src_name}, delta {tuple(delta.shape)}, "
            f"rank={r}, device={device}")

    if args.split_by == "random":
        tr, te = train_test_split_idx(N, test_frac=0.2, seed=args.seed)
    else:
        tr, te = entity_split_idx(N, Path("data") / mcfg["name"] / "filtered_triples.parquet",
                                  args.split_by, test_frac=0.2, seed=args.seed)
    if args.scramble_depths:
        u, delta = scramble_depths(u, delta, [tr, te], args.seed)
    if args.plant_share:
        delta, planted = plant_signal(u, delta, tr, args.plant_share,
                                      offset=args.plant_offset)
        run.log(f"planted {args.plant_share:g} of the variance at layers {planted}")
    if args.n_train is not None:  # R3: tr is already a random permutation → prefix is random
        tr = tr[: args.n_train]
    val, tr_full = None, tr
    if args.val_frac > 0:  # tr is a random permutation → any slice is a random subset
        n_val = int(round(len(tr) * args.val_frac))
        val, tr = tr[:n_val], tr[n_val:]
        u_val, d_val = u[val], delta[val]
    u_tr, u_te = u[tr], u[te]            # kept on CPU; streamed per minibatch
    d_tr, d_te = delta[tr], delta[te]
    run.log(f"split: {len(tr)} train / {len(te)} test (same as Gate-3"
            + (f", train subsampled to {len(tr)}" if args.n_train else "")
            + (f", validation carve-out {len(val)}" if val is not None else "") + ")")

    builders = {
        "per_layer": (lambda: LowRankSSM(SSMDims(L, D, M, r, r), use_state=False, seed=init_seed),
                      _ssm_params(L, D, M, r, r, use_state=False)),
        "ssm": (lambda: LowRankSSM(SSMDims(L, D, M, r, r), use_state=True, seed=init_seed),
                _ssm_params(L, D, M, r, r, use_state=True)),
        "ssm_tied": (lambda: LowRankSSM(SSMDims(L, D, M, r, r), tie_output=True, seed=init_seed),
                     _ssm_params(L, D, M, r, r, use_state=True, tied=True)),
        "clt_full": (lambda: PackedResidualWriteCLT(L, D, widths, r, seed=init_seed)
                     if widths else ResidualWriteCLT(L, D, M, r, seed=init_seed),
                     L * (L + 1) // 2 * (D + M) * r + L * D),
    }
    if widths:
        builders["per_layer_packed"] = (
            lambda: PackedPerLayer(L, D, widths, r, seed=init_seed),
            r * (L * D + sum(widths)) + L * D)
    builders = {k: v for k, v in builders.items() if k in args.models}

    tmpl, pairs_out = None, {}
    if args.pair_contributions:
        pq = args.triples or Path("data") / mcfg["name"] / "filtered_triples.parquet"
        t = pd.read_parquet(pq)["relation_template"].astype(str).to_numpy()
        tmpl = np.where(np.isin(t, usable_templates(t, tr_full if args.refit else tr, te)), t, "")

    rows = []
    conv_rows: list[dict] = []
    grid_rows: list[dict] = []
    ss_arrays: dict[str, np.ndarray] = {}
    layer_arrays: dict[str, np.ndarray] = {}
    ss_tot_arr = None
    select_on = "val_r2" if val is not None else "test_r2"
    for name, (ctor, n_params) in builders.items():
        run.log(f"[{name}] n_params={n_params/1e6:.2f}M — λ_reg sweep {args.reg_grid} "
                f"(selected on {select_on})")
        best = None

        def _keep(model, *, _name=name):
            ss_res, ss_tot, by_layer, tot_by_layer = _per_example_ss(
                model, u_te, d_te, bs=args.batch_size, device=device)
            ss_arrays[_name], layer_arrays[_name] = ss_res, by_layer
            layer_arrays["tot"] = tot_by_layer
            if tmpl is not None:
                pairs_out[_name] = contribution_shares(model, u_te, d_te, tmpl[te],
                                                       own=args.own_layer, device=device)
            return ss_tot

        for lam in args.reg_grid:
            model = ctor().to(device)

            def _conv_cb(ep, *, _m=model, _name=name, _lam=lam):
                trr = _r2(_m, u_tr, d_tr, bs=args.batch_size, device=device)
                ter = _r2(_m, u_te, d_te, bs=args.batch_size, device=device)
                conv_rows.append({"model": _name, "lambda_reg": _lam, "epoch": ep,
                                  "train_r2": trr, "test_r2": ter})
                run.log(f"    [{_name}] λ={_lam:g} ep{ep}: train {trr:+.4f} test {ter:+.4f}")

            _fit_frozen(model, u_tr, d_tr, lambda_reg=lam, epochs=args.epochs,
                        lr=args.lr, bs=args.batch_size, device=device, log=run.log,
                        eval_every=args.eval_every, fit_bias=args.bias == "fitted",
                        lr_decay=args.lr_decay,
                        eval_cb=_conv_cb if args.eval_every > 0 else None)
            tr_r2 = _r2(model, u_tr, d_tr, bs=args.batch_size, device=device)
            te_r2 = _r2(model, u_te, d_te, bs=args.batch_size, device=device)
            point = {"lambda_reg": lam, "train_r2": tr_r2, "test_r2": te_r2}
            if val is not None:
                point["val_r2"] = _r2(model, u_val, d_val, bs=args.batch_size, device=device)
            grid_rows.append({"model": name, **point})
            run.log(f"  [{name}] λ_reg={lam:g}: train R²={tr_r2:+.4f}"
                    + (f" val R²={point['val_r2']:+.4f}" if val is not None else "")
                    + f" test R²={te_r2:+.4f}")
            if best is None or point[select_on] > best[select_on]:
                best = point
                ss_tot_arr = _keep(model)
            _free(model)
        if args.refit:  # the same fit a run with this one penalty would make
            torch.manual_seed(init_seed)
            model = ctor().to(device)
            u_all, d_all = u[tr_full], delta[tr_full]
            _fit_frozen(model, u_all, d_all, lambda_reg=best["lambda_reg"], epochs=args.epochs,
                        lr=args.lr, bs=args.batch_size, device=device, log=run.log,
                        fit_bias=args.bias == "fitted", lr_decay=args.lr_decay)
            best |= {"test_r2_selected": best["test_r2"],
                     "train_r2": _r2(model, u_all, d_all, bs=args.batch_size, device=device),
                     "test_r2": _r2(model, u_te, d_te, bs=args.batch_size, device=device)}
            run.log(f"  [{name}] refit on {len(tr_full)}: test R²={best['test_r2']:+.4f}")
            ss_tot_arr = _keep(model)
            _free(model)
        rows.append({"model": name, "n_params": n_params, "n_params_M": round(n_params / 1e6, 2),
                     **best, "overfit_gap": round(best["train_r2"] - best["test_r2"], 4)})
        # incremental save: a later model OOMing must not lose completed fits
        run.save_json("tables/baseline_clt_partial.json", {"rows": rows})
        np.savez_compressed(run.path("tables/per_example_ss.npz"),
                            test_idx=te, ss_tot=ss_tot_arr,
                            **{f"ss_res_{k}": v for k, v in ss_arrays.items()},
        **{f"layer_ss_{k}": v for k, v in layer_arrays.items()})

    # R0: paired bootstrap CIs over test examples for every fitted pair
    cis = {}
    pairs = [("ssm", "clt_full"), ("ssm", "per_layer"), ("clt_full", "per_layer"),
             ("ssm_tied", "per_layer"), ("ssm", "ssm_tied")]
    for a, b in pairs:
        if a in ss_arrays and b in ss_arrays:
            cis[f"{a}_minus_{b}"] = paired_gap_ci(
                ss_arrays[a], ss_arrays[b], ss_tot_arr, n_boot=args.n_boot, seed=args.seed)
    np.savez_compressed(
        run.path("tables/per_example_ss.npz"),
        test_idx=te, ss_tot=ss_tot_arr,
        **{f"ss_res_{k}": v for k, v in ss_arrays.items()},
        **{f"layer_ss_{k}": v for k, v in layer_arrays.items()})

    by_name = {row["model"]: row for row in rows}
    ssm, clt = by_name.get("ssm"), by_name.get("clt_full")
    summary = {
        "rank": r, "n_layers": L, "d_model": D, "n_sources": M,
        "sources": src_name, "epochs": args.epochs, "reg_grid": args.reg_grid,
        "bias": args.bias, "batch_size": args.batch_size, "lr_decay": args.lr_decay,
        "packed_widths": widths,
        "init_seed": init_seed, "split_by": args.split_by, "h5": str(h5),
        "scramble_depths": args.scramble_depths, "plant_share": args.plant_share,
        "plant_offset": args.plant_offset,
        "refit": args.refit, "split_seed": args.seed,
        "n_train": int(len(tr_full if args.refit else tr)), "n_test": int(len(te)),
        "lambda_selection": "validation" if val is not None else "test",
        "n_val": int(len(val)) if val is not None else 0,
        "rows": rows,
        "paired_bootstrap_cis": cis,
        "reference_gate3_ssm_lasso_test_r2": 0.857,
        "interpretation": (
            "All families decode the SAME frozen per-layer sources at rank r, so the "
            "only difference is the decoder parameterisation. The unconstrained O(L²) CLT "
            "is strictly more expressive in-sample; whether it beats the state-space SSM "
            "HELD-OUT (vs its larger overfit) is the §4.2 question. Positive "
            "ssm_vs_clt_test_r2_gap with clt_param_ratio_vs_ssm > 1 = parsimony win."
        ),
    }
    if ssm and clt:
        summary["ssm_vs_clt_test_r2_gap"] = round(ssm["test_r2"] - clt["test_r2"], 4)
        summary["clt_param_ratio_vs_ssm"] = round(clt["n_params"] / ssm["n_params"], 2)
    run.save_json("tables/baseline_clt.json", summary)
    if pairs_out:
        pd.concat([t.assign(model=k) for k, t in pairs_out.items()]).to_csv(
            run.path("tables/pair_contributions.csv"), index=False)
    pd.DataFrame(grid_rows).to_csv(run.path("tables/lambda_grid.csv"), index=False)
    if conv_rows:
        pd.DataFrame(conv_rows).to_csv(run.path("tables/convergence.csv"), index=False)
    _plot(run, rows)

    print("\n=== Residual-write CLT vs SSM vs per-layer (frozen mlsae sources, rank "
          f"{r}) ===")
    if val is not None:
        print(f"(λ_reg selected on a {len(val)}-example validation carve-out, not test)")
    print(f"{'model':<12}{'params':>10}{'best λ_reg':>12}{'train R²':>11}{'test R²':>10}"
          f"{'overfit':>9}")
    for row in rows:
        print(f"{row['model']:<12}{row['n_params_M']:>8.2f}M{row['lambda_reg']:>12g}"
              f"{row['train_r2']:>+11.4f}{row['test_r2']:>+10.4f}{row['overfit_gap']:>+9.4f}")
    if "ssm_vs_clt_test_r2_gap" in summary:
        print(f"\nSSM−CLT held-out R² gap: {summary['ssm_vs_clt_test_r2_gap']:+.4f}  "
              f"(CLT uses {summary['clt_param_ratio_vs_ssm']}× the SSM's params)")
    for key, ci in cis.items():
        star = " *" if ci["significant"] else ""
        print(f"CI [{key}]: gap {ci['gap']:+.4f}  95% [{ci['ci_lo']:+.4f}, "
              f"{ci['ci_hi']:+.4f}]{star}")
    return 0


def _plot(run, rows) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for row in rows:
        ax.scatter(row["n_params"] / 1e6, row["test_r2"], s=80)
        ax.annotate(f"{row['model']}\n(train {row['train_r2']:.3f})",
                    (row["n_params"] / 1e6, row["test_r2"]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("effective parameters (millions, log)")
    ax.set_ylabel("held-out Δ reconstruction R²")
    ax.set_title("Residual-write CLT vs state-space SSM (frozen sources, matched rank)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run.path("figures/clt_vs_ssm.svg"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
