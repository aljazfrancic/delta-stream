#!/usr/bin/env python3
"""v1.1 check JJ — how many earlier updates an update needs, with no rank cut that depends on it.

The registered sweeps over the number of lags cut every fitted kernel to one rank by an SVD of its
coefficients. That costs nothing with one lag (256 inputs, rank 256) and much with many. Here the
same regressions are fitted uncut, or cut in the fitted values to a rank chosen on held-out
training prompts (:mod:`layer_dynamics.diagnostics.reduced_rank`).

Parts, each on the updates as they are and, with a prompt table, after template means are removed:

* ``layers`` — a fit per target layer and number of lags: ``uncut`` and ``lowrank`` on 256 principal
  components per lag, ``all`` uncut on all inputs, ``state`` on the layer's own input instead of
  lags. The part ``scrambled`` has ``uncut`` with every layer's prompts permuted. ``--classes``
  repeats the first two arms within each relation class.
* ``pooled`` — one kernel for all layers, as registered: ``cut`` repeats the recorded score,
  ``uncut`` is the same fit without the cut, ``lowrank`` as above. On the layers that ``k`` lags
  leave, on those the longest lag leaves, and on layers 5 and up (``--sets``).
* ``bands`` — the test of H2 with uncut kernels, with what one kernel for all layers and one per
  layer reach on each band, and distances between kernels beside their spread over resamples.

Residual sums of squares per test prompt go to ``tables/*.csv.gz``. CPU.
Criteria: ``runs/v11-order-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics.autoregress import (
    LAG_SWEEP,
    fit_ar_pooled,
    fit_delta_pca,
    scramble_per_depth,
)
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.stationarity import band_depths, relative_frobenius
from layer_dynamics.diagnostics.templates import template_means, usable_templates
from layer_dynamics.diagnostics.v11_attribution import simulate_shared_kernel
from layer_dynamics.runlog import init_run

UNCUT = {"ranks": (None,)}
LOWRANK = {"ranks": (16, 32, 64, 128), "cut": "fitted values"}
SETS = ("own", "last", "from 5")


def save(run, name: str, frames: list[pd.DataFrame]) -> None:
    pd.concat(frames, ignore_index=True).to_csv(
        run.path(f"tables/{name}.csv.gz"), index=False, float_format="%.5g",
        compression={"method": "gzip", "mtime": 0})


# --- a fit per target layer ------------------------------------------------------------------
def layer_sweep(x, tr, te, lags, arms, state=None) -> tuple[pd.DataFrame, dict]:
    """Residual sums ``{arm}_{k}`` per test prompt and target layer, and what each fit chose."""
    basis = fit_delta_pca(x[tr], 256)
    frames, chosen = [], {}
    for ell in range(1, x.shape[1]):
        cols: dict = {}
        for arm in arms:
            if arm == "state":                 # lag 1 of the states shifted by a layer is v_ℓ
                specs = {1: (None, UNCUT, state[:, 1:])}
            else:
                spec = {"uncut": (basis, UNCUT, None), "lowrank": (basis, LOWRANK, None),
                        "all": (None, UNCUT, None)}[arm]
                specs = {k: spec for k in lags if k <= ell}
            for k, (b, how, source) in specs.items():
                fit = vk.fit_kernels(x, tr, b, [[ell]], k=k, source=source, **how)
                res, tot = vk.layer_ss(fit, x, tr, te, b, source=source)
                cols["tot"], cols[f"{arm}_{k}"] = tot[:, 0], res[:, 0]
                chosen.setdefault(arm, {}).setdefault(str(ell), {})[str(k)] = {
                    n: fit.chosen[0][n] for n in ("alpha", "rank", "held-out error")}
        frames.append(pd.DataFrame({"layer": ell, "prompt": te} | cols))
    return pd.concat(frames, ignore_index=True), chosen


# --- one kernel for all layers ---------------------------------------------------------------
def pooled_sweep(x, tr, te, lags, run, name, wanted=SETS) -> tuple[pd.DataFrame, list[dict]]:
    """The registered sweep, and the same without the cut, on three sets of target layers."""
    n_layers, basis = x.shape[1], fit_delta_pca(x[tr], 256)
    sets = [("own", k, list(range(k, n_layers))) for k in lags]
    sets += [("last", k, list(range(max(lags), n_layers))) for k in lags]
    sets += [("from 5", k, list(range(5, n_layers))) for k in lags if k <= 5 < n_layers]
    sets = [s for s in sets if s[0] in wanted]
    frames, rows = [], []
    for which, k, layers in sets:
        reg = fit_ar_pooled(x[tr], x[te], k, input_basis=basis, depths=layers)
        low = vk.fit_kernels(x, tr, basis, [layers], k=k, **LOWRANK)
        kern = {"cut": vk.shared(reg.coef_at_rank(reg.best_rank), layers, k),
                "uncut": vk.shared(reg.coef, layers, k), "lowrank": low}
        f, row = {"set": which, "k": k, "prompt": te}, {"set": which, "k": k, "layers": len(layers),
                  "cut rank": reg.best_rank, "lowrank rank": low.chosen[0]["rank"]}
        for arm, fitted in kern.items():
            res, tot = vk.layer_ss(fitted, x, tr, te, basis)
            f |= {"tot": tot.sum(1), arm: res.sum(1)}
            row[arm] = float(1 - res.sum() / tot.sum())
        if max(abs(row["cut"] - reg.best_r2), abs(row["uncut"] - reg.r2["full"])) > 1e-4:
            raise RuntimeError("sums of squares do not give the registered scores")
        frames.append(pd.DataFrame(f))
        rows.append(row)
        run.log(f"{name}, one kernel, layers {which}, k={k}: " + ", ".join(
            f"{a} {row[a]:.3f}" for a in kern))
    return pd.concat(frames, ignore_index=True), rows


# --- the test of H2 --------------------------------------------------------------------------
def band_test(x, tr, te, k, lags, n_boot, seed) -> tuple[pd.DataFrame, dict]:
    """Uncut kernels per band: scored on every band, against one for all layers and one per layer,
    and their distances beside the spread of refits to resampled prompts."""
    basis = fit_delta_pca(x[tr], 256)
    bands = {n: list(d) for n, d in band_depths(x.shape[1], k).items()}
    layers = [ell for d in bands.values() for ell in d]

    def fitted(blocks, rows=tr, **kw):
        return vk.fit_kernels(x, rows, basis, blocks, k=k, **UNCUT, **kw)

    own = fitted(list(bands.values()))
    coef = {n: own.coef[d[0]] for n, d in bands.items()}
    others = {"all layers": fitted([layers]), "one per layer": fitted([[ell] for ell in layers])}
    frames, out = [], {"k": k, "bands": bands, "r2": {}, "r2 with a gain per layer": {}}
    for to, d in bands.items():
        kern = {n: vk.shared(c, d, k) for n, c in coef.items()} | {
            n: vk.Kernels({ell: f.coef[ell] for ell in d}, [], k) for n, f in others.items()}
        for source, f in kern.items():
            for key, gain in (("r2", False), ("r2 with a gain per layer", True)):
                res, tot = (v.sum(1) for v in vk.layer_ss(f, x, tr, te, basis, gain=gain))
                out[key].setdefault(source, {})[to] = float(1 - res.sum() / tot.sum())
                if not gain:
                    frames.append(pd.DataFrame({"from": source, "to": to, "prompt": te,
                                                "tot": tot, "res": res}))
    names = list(bands)
    out["distance"] = {f"{a}-{b}": relative_frobenius(coef[a], coef[b])
                       for i, a in enumerate(names) for b in names[i + 1:]}
    if n_boot:
        rng, alpha = np.random.default_rng(seed), {n: c["alpha"] for n, c in
                                                   zip(names, own.chosen, strict=True)}
        out["distance of refits, 95th percentile"] = {n: float(np.quantile([relative_frobenius(
            vk.fit_kernels(x, rng.choice(tr, len(tr)), basis, [d], k=k, **UNCUT,
                           alphas=np.array([alpha[n]])).coef[d[0]], coef[n])
            for _ in range(n_boot)], 0.95)) for n, d in bands.items()}
    out["by number of lags"] = {n: {str(j): float(1 - np.divide(*(v.sum() for v in vk.layer_ss(
        vk.fit_kernels(x, tr, basis, [d], k=j, **UNCUT), x, tr, te, basis))))
        for j in lags if j <= min(d)} for n, d in bands.items()}
    return pd.concat(frames, ignore_index=True), out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, default=None,
                        help="Prompt table; without it only the updates as they are.")
    parser.add_argument("--parts", nargs="+", choices=["layers", "pooled", "bands"],
                        default=["layers", "pooled", "bands"])
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS),
                        help="Layers that the part 'pooled' is scored on.")
    parser.add_argument("--updates-only", action="store_true",
                        help="Nothing within templates; the prompt table is for the intervals.")
    parser.add_argument("--classes", action="store_true")
    parser.add_argument("--plant", action="store_true",
                        help="Updates generated by one uncut kernel at every layer (bands only).")
    parser.add_argument("--n-boot", type=int, default=0, help="Resamples for the distances.")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    rs, cls, _ = load_residual_stream(args.h5)
    raw, n = deltas(rs), len(rs)
    lags = [k for k in run.config.get("diagnostics", {}).get("ar_lags", LAG_SWEEP)
            if k < raw.shape[1]]
    k_band = max(1, raw.shape[1] // 3 - 3)                        # the plan's feasibility rule
    tr, te = train_test_split_idx(n, test_frac=0.2, seed=args.seed)
    data = {"updates": (raw, rs, tr, te)}
    if args.triples is not None:
        df = pd.read_parquet(args.triples)
        if len(df) != n:
            raise SystemExit("prompt table and store differ in length")
        tmpl, answer = (df[c].astype(str).to_numpy() for c in ("relation_template", "object"))
        pd.DataFrame({"prompt": np.arange(n), "template": tmpl, "answer": answer}).to_csv(
            run.path("tables/prompts.csv"), index=False)
        if not args.updates_only:
            keep = usable_templates(tmpl, tr, te)
            a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
            data["within templates"] = (*(np.nan_to_num(v - template_means(v, tmpl, a))
                                          for v in (raw, rs)), a, b)
            data["updates, usable templates"] = (raw, rs, a, b)
    if args.plant:
        basis = fit_delta_pca(raw[tr], 256)
        coef = fit_ar_pooled(raw[tr], raw[te], k_band, ranks=(16,), input_basis=basis).coef
        planted = simulate_shared_kernel(raw, coef, k_band, basis, [tr, te], args.seed)
        data, args.parts = {"planted": (planted, rs, tr, te)}, ["bands"]
    out: dict = {"h5": str(args.h5), "n": n, "layers": raw.shape[1], "lags": lags, "chosen": {},
                 "pooled": {}, "bands": {}}
    frames: dict = {"layers": [], "pooled": [], "bands": []}
    for name, (x, state, fit, test) in data.items():
        if "layers" in args.parts:
            t, out["chosen"][name] = layer_sweep(
                x, fit, test, lags, ("uncut", "lowrank", "all", "state"), state)
            frames["layers"].append(t.assign(part=name))
            run.log(f"{name}, a fit per layer: " + ", ".join(
                f"k={k} {1 - s[f'uncut_{k}'].sum() / s['tot'].sum():.3f}" for k in lags
                for s in [t[t["layer"] >= k]]))
        if name == "updates, usable templates":      # for the comparison with 'within' only
            continue
        if "pooled" in args.parts:
            t, out["pooled"][name] = pooled_sweep(x, fit, test, lags, run, name, args.sets)
            frames["pooled"].append(t.assign(part=name))
        if "bands" in args.parts:
            t, out["bands"][name] = band_test(x, fit, test, k_band, lags, args.n_boot, args.seed)
            frames["bands"].append(t.assign(part=name))
            run.log(f"{name}, bands: {out['bands'][name]['r2']}")
    if "layers" in args.parts:
        null = np.empty_like(raw)
        null[tr], null[te] = scramble_per_depth(raw[tr], 1234), scramble_per_depth(raw[te], 2011)
        t, out["chosen"]["scrambled"] = layer_sweep(null, tr, te, lags, ("uncut",))
        frames["layers"].append(t.assign(part="scrambled"))
        for c in sorted(set(np.asarray(cls).astype(str))) if args.classes else ():
            rows = np.flatnonzero(np.asarray(cls).astype(str) == c)
            i, j = train_test_split_idx(len(rows), test_frac=0.2, seed=args.seed)
            t, out["chosen"][f"class {c}"] = layer_sweep(raw, rows[i], rows[j], lags,
                                                         ("uncut", "lowrank"))
            frames["layers"].append(t.assign(part=f"class {c}"))
    for part, f in frames.items():
        if f:
            save(run, f"{part}_sums", f)
    run.save_json("tables/lag_order.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
