#!/usr/bin/env python3
"""v1.1 check HH, part 1 — the AR scores of one store with one kernel per target layer.

Every fit is made twice on the same rows: with one kernel for all layers, as registered (rank with
the best test score), and with one kernel per target layer (penalty and rank chosen on held-out
training prompts). With 0 and 50 state directions removed, and for each of

* ``all``        — all prompts, the registered setting;
* ``templates``  — the templates with at least 20 training and 5 test prompts;
* ``deranged``   — the same with every layer of a prompt taken from another prompt of its template;
* ``within``     — updates minus their template mean;
* ``exchange``   — the same with every layer taken from another prompt of the template: should be 0;
* ``cellN``, ``cellN same answer``, ``cellN pairs`` — cells of template and answer with at least N
  training and N test prompts: as they are, with layers exchanged within the cell, and on
  differences of two prompts of a cell;
* ``new templates`` — five folds of templates, kernel fitted without the fold's templates (and with
  them), intercepts refitted there;
* ``new answers`` — the split of the prompts in which no answer is on both sides,

residual and total sums of squares per prompt and layer go to ``tables/sums.csv.gz`` (averaged over
draws), so every score, weighting and interval can be had without another fit. The rows of a prompt
stand together in the order of the target layers; the columns ``shared`` and ``layer`` are the
residuals of the two estimators. The file
``layer_kernels.json`` holds the pooled numbers, the nulls (layers scrambled over prompts; Gaussian
steps drawn independently per layer), the sweep of removed directions with its exact split, all
inputs in place of 256 components, kernels per band, and further splits. CPU.
Criteria: ``runs/v11-kernel-checks/memo.md``.

``--uncut`` (check JJ, ``runs/v11-order-checks/memo.md``) fits only the one kernel for all layers,
with the registered penalty but without the registered rank cut, and nothing that it does not
touch. The sums then have no column ``layer``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics.autoregress import (
    fit_ar_pooled,
    fit_delta_pca,
    random_walk_surrogate,
    remove_state_dirs,
    scramble_per_depth,
    state_pca_basis,
)
from layer_dynamics.diagnostics.dataset import (
    deltas,
    entity_split_idx,
    load_residual_stream,
    train_test_split_idx,
)
from layer_dynamics.diagnostics.stationarity import band_depths
from layer_dynamics.diagnostics.templates import (
    exchange_within,
    group_folds,
    pair_differences,
    template_means,
    usable_templates,
)
from layer_dynamics.runlog import init_run

SWEEP = (0, 1, 5, 20, 50)
Sums = dict[str, np.ndarray]
MODE = {"uncut": False}                 # set by --uncut


def one_kernel(reg, rank: int | None = None) -> vk.Kernels:
    """The registered fit for all layers, cut to ``rank`` (its best on test if None) or uncut."""
    coef = reg.coef if MODE["uncut"] else reg.coef_at_rank(rank or reg.best_rank)
    return vk.shared(coef, list(reg.depths))


def both(x: np.ndarray, fit: np.ndarray, test: np.ndarray, *, chosen: list | None = None) -> Sums:
    """``tot``, ``shared`` and ``layer``: total and the two residual sums ``[test, layer]``."""
    reg = fit_ar_pooled(x[fit], x[test], 1)
    res, tot = vk.layer_ss(one_kernel(reg), x, fit, test, reg.basis)
    want = reg.r2["full"] if MODE["uncut"] else reg.best_r2
    if abs(1 - res.sum() / tot.sum() - want) > 1e-4:
        raise RuntimeError("sums of squares do not give the registered score")
    if MODE["uncut"]:
        return {"tot": tot, "shared": res}
    own = vk.fit_kernels(x, fit, reg.basis, vk.one_per_layer(x.shape[1]))
    if chosen is not None:
        chosen += own.chosen
    return {"tot": tot, "shared": res, "layer": vk.layer_ss(own, x, fit, test, reg.basis)[0]}


def average(draws: list[Sums]) -> Sums:
    return {k: np.mean([d[k] for d in draws], axis=0) for k in draws[0]}


def scores(s: Sums, whole: np.ndarray | None = None) -> dict:
    """Pooled numbers of one fit: the three measures per estimator, and R² per layer."""
    tot = s["tot"].sum(0)
    ref = tot if whole is None else whole.sum(0) * len(s["tot"]) / len(whole)
    return {e: {m: float(v) for m, v in vk.shares(tot - s[e].sum(0), tot, ref).items()}
            | {"by layer": [round(float(v), 4) for v in 1 - s[e].sum(0) / tot]}
            for e in s if e != "tot"}


def exchanged(x, groups, fit, test, seed, draw):
    y = exchange_within(x, groups, test, np.random.default_rng([seed, draw, 1]))
    return exchange_within(y, groups, fit, np.random.default_rng([seed, draw, 0]))


def template_parts(x, tmpl, answer, tr, te, seed, chosen, *, draws=3, cell_draws=5) -> dict:
    """``{condition: (rows, sums)}`` for everything that needs templates."""
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    e = np.nan_to_num(x - template_means(x, tmpl, a))
    out = {"templates": (b, both(x, a, b)),
           "deranged": (b, average([both(exchanged(x, tmpl, a, b, seed, s), a, b)
                                    for s in range(draws)])),
           "within": (b, both(e, a, b, chosen=chosen)),
           "exchange": (b, both(exchanged(e, tmpl, a, b, seed, 0), a, b))}
    cell = np.array([f"{t}|{o}" for t, o in zip(tmpl, answer, strict=True)])
    for n in (3, 5):
        cells = usable_templates(cell, a, b, min_train=n, min_test=n)
        if len(cells) < 2:
            continue
        fit, test = a[np.isin(cell[a], cells)], b[np.isin(cell[b], cells)]
        out[f"cell{n}"] = (test, both(e, fit, test))
        out[f"cell{n} same answer"] = (test, average(
            [both(exchanged(e, cell, fit, test, seed, s), fit, test) for s in range(cell_draws)]))
        pairs = []
        for s in range(cell_draws):
            f, t = (pair_differences(e, cell, r, np.random.default_rng([seed, s, i]))
                    for i, r in ((2, fit), (3, test)))
            z = np.concatenate([f, t])
            pairs.append(both(z, np.arange(len(f)), np.arange(len(f), len(z))))
        # which prompt is the first of a pair changes with the draw, its cell does not
        first = np.concatenate([np.sort(test[cell[test] == c])[:(cell[test] == c).sum() // 2]
                                for c in np.unique(cell[test])])
        out[f"cell{n} pairs"] = (first, average(pairs))
    # folds of templates that the kernel has not seen
    basis = fit_delta_pca(x[tr], 256)

    def both_kinds(fit, test):
        reg = fit_ar_pooled(x[fit], x[test], 1, ranks=(128,), input_basis=basis)
        kinds = {"shared": one_kernel(reg, 128)}
        if not MODE["uncut"]:
            kinds["layer"] = vk.fit_kernels(x, fit, basis, vk.one_per_layer(x.shape[1]))
        return kinds

    seen = both_kinds(tr, te)
    parts: dict = {"seen templates": [], "new templates": []}
    rows = []
    for held in group_folds(tmpl, 5, seed):
        rest, ftr, fte = (tr[~np.isin(tmpl[tr], held)], tr[np.isin(tmpl[tr], held)],
                          te[np.isin(tmpl[te], held)])
        new = both_kinds(rest, fte)
        rows.append(fte)
        for name, kern in (("seen templates", seen), ("new templates", new)):
            s = {n: vk.layer_ss(k, x, ftr, fte, basis) for n, k in kern.items()}
            parts[name].append({"tot": s["shared"][1], **{n: v[0] for n, v in s.items()}})
    for name, p in parts.items():
        out[name] = (np.concatenate(rows), {k: np.concatenate([q[k] for q in p]) for k in p[0]})
    return out


def sweep(rs, raw, tr, te) -> dict:
    """The score after ``m`` state directions are removed, and the exact split of the raw score
    over those directions and the rest (T1 and T5), for both estimators."""
    reg = fit_ar_pooled(raw[tr], raw[te], 1)
    kern = {"shared": one_kernel(reg)}
    if not MODE["uncut"]:
        kern["layer"] = vk.fit_kernels(raw, tr, reg.basis, vk.one_per_layer(raw.shape[1]))
    out: dict = {}
    for m in SWEEP:
        dirs = state_pca_basis(rs, m)[1]
        x = remove_state_dirs(raw, dirs) if m else raw
        s = both(x, tr, te)
        cell = {"removed": scores(s), "variance_left": None, "split": {}}
        for name, k in kern.items():
            res, tot = (v.sum() for v in vk.layer_ss(k, raw, tr, te, reg.basis))
            if m:
                r, t = (v.sum() for v in vk.layer_ss(k, raw, tr, te, reg.basis, dirs=dirs))
                cell["split"][name] = {"persistent": float((t - r) / tot),
                                       "complement": float((tot - res - t + r) / tot)}
                cell["variance_left"] = float(1 - t / tot)
        out[str(m)] = cell
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--triples", type=Path, default=None,
                        help="Prompt table; without it only the parts that need no template run.")
    parser.add_argument("--strip", type=int, nargs="+", default=[0, 50])
    parser.add_argument("--splits", type=int, nargs="*", default=[1, 2, 3, 4],
                        help="Further random splits for 'all' and 'within', scores only.")
    parser.add_argument("--basic", action="store_true", help="Only 'all' and the template parts.")
    parser.add_argument("--uncut", action="store_true",
                        help="Only the kernel for all layers, without its rank cut (check JJ).")
    args = parser.parse_args(argv)
    MODE["uncut"] = args.uncut
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)

    rs, _, _ = load_residual_stream(args.h5)
    raw, n = deltas(rs), len(rs)
    tr, te = train_test_split_idx(n, test_frac=0.2, seed=args.seed)
    tmpl = answer = None
    if args.triples is not None:
        df = pd.read_parquet(args.triples)
        if len(df) != n:
            raise SystemExit("prompt table and store differ in length")
        tmpl, answer = (df[c].astype(str).to_numpy() for c in ("relation_template", "object"))
        pd.DataFrame({"prompt": np.arange(n), "template": tmpl, "answer": answer}).to_csv(
            run.path("tables/prompts.csv"), index=False)
    out: dict = {"h5": str(args.h5), "n": n, "layers": raw.shape[1], "strip": {}}
    frames = []
    for m in args.strip:
        x = remove_state_dirs(raw, state_pca_basis(rs, m)[1]) if m else raw
        chosen: list = []
        parts = {"all": (te, both(x, tr, te, chosen=chosen))}
        if tmpl is not None:
            parts |= template_parts(x, tmpl, answer, tr, te, args.seed, chosen)
            ntr, nte = entity_split_idx(n, args.triples, "object", seed=args.seed)
            parts["new answers"] = (nte, both(x, ntr, nte))
        cell = {}
        for name, (rows, s) in parts.items():
            base = name.split()[0]
            whole = parts["templates"][1]["tot"] if base in ("within", "exchange") else None
            if base.startswith("cell"):                 # the same prompts' whole variance
                at = {r: i for i, r in enumerate(parts["templates"][0])}
                whole = parts["templates"][1]["tot"][[at[r] for r in parts[base][0]]]
            cell[name] = {"n": len(rows), **scores(s, whole)}
            f = pd.DataFrame({"removed": m, "part": name,
                              "prompt": np.repeat(rows, s["tot"].shape[1]),
                              "layer": np.tile(np.arange(1, raw.shape[1]), len(rows))})
            frames.append(f.assign(**{k: v.ravel() for k, v in s.items()}))
            run.log(f"m={m} {name}: " + ", ".join(
                f"{e} {cell[name][e]['of its own variance']:.3f}" for e in s if e != "tot"))
        cell["chosen"] = {k: dict(Counter(str(c[k]) for c in chosen)) for k in ("alpha", "rank")}
        if not args.basic and not args.uncut:
            basis = None                                # all inputs, one kernel per layer
            for name, y, rows in [("all", x, (tr, te))] + ([] if tmpl is None else [
                    ("within", *within_rows(x, tmpl, tr, te))]):
                k = vk.fit_kernels(y, rows[0], basis, vk.one_per_layer(raw.shape[1]))
                res, tot = vk.layer_ss(k, y, *rows, basis)
                cell[name]["layer, all inputs"] = scores({"tot": tot, "r": res})["r"]
        out["strip"][str(m)] = cell
    t = pd.concat(frames, ignore_index=True)
    t.to_csv(run.path("tables/sums.csv.gz"), index=False, float_format="%.4g",
             compression={"method": "gzip", "mtime": 0})
    if not args.basic:
        out["sweep"] = sweep(rs, raw, tr, te)
        out["nulls"] = {"scrambled": scores(both(np.concatenate(
            [scramble_per_depth(raw[tr], 1234), scramble_per_depth(raw[te], 2011)]),
            np.arange(len(tr)), np.arange(len(tr), n))),
            "independent steps": scores(both(random_walk_surrogate(raw, 7), tr, te))}
        if not args.uncut:
            out["bands"] = bands(raw, tr, te)
        out["splits"] = {}
        for seed in args.splits:
            a, b = train_test_split_idx(n, test_frac=0.2, seed=seed)
            row = {"all": scores(both(raw, a, b))}
            if tmpl is not None:
                e, rows = within_rows(raw, tmpl, a, b)
                whole = (raw[rows[1]][:, 1:] - raw[rows[0]].mean(0)[1:]) ** 2
                row["within"] = scores(both(e, *rows), whole.sum(2))
            out["splits"][str(seed)] = row
            run.log(f"split {seed}: " + ", ".join(
                f"{k} {v['shared']['of its own variance']:.3f}" for k, v in row.items()))
    run.save_json("tables/layer_kernels.json", out)
    return 0


def within_rows(x, tmpl, tr, te):
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    return np.nan_to_num(x - template_means(x, tmpl, a)), (a, b)


def bands(raw, tr, te) -> dict:
    """Score at each band of layers of one kernel for all layers, one for the band, and one per
    layer, all chosen on training prompts, with one and with five lags (the sharing of check R)."""
    basis, out = fit_delta_pca(raw[tr], 256), {}
    for k in (1, 5):
        if raw.shape[1] < 3 * k + 3 and k > 1:
            continue
        groups = band_depths(raw.shape[1], k)
        layers = [ell for g in groups.values() for ell in g]
        fits = {"all layers": [layers], "band": [list(g) for g in groups.values()],
                "layer": [[ell] for ell in layers]}
        ss = {n: vk.layer_ss(vk.fit_kernels(raw, tr, basis, b, k=k), raw, tr, te, basis)
              for n, b in fits.items()}
        order = sorted(layers)
        out[str(k)] = {g: {n: float(1 - r[:, at].sum() / t[:, at].sum())
                           for n, (r, t) in ss.items()}
                       for g, at in ((g, [order.index(e) for e in d]) for g, d in groups.items())}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
