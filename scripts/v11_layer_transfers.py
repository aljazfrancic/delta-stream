#!/usr/bin/env python3
"""v1.1 check HH, part 2 — transfers of AR(1) kernels, with one kernel per target layer as well.

Every transfer the paper reports was made with one kernel for all layers. Here each is made once
more as recorded (it has to repeat the recorded numbers) and once with a kernel per target layer,
applied at the same layer of the target, intercepts refitted there.

* ``classes``   — to other templates of the same relation class and to another class (check Q2);
* ``positions`` — between four token positions, on updates and within templates (check CC2);
* ``networks``  — between the trained network and two untrained copies (checks D and F), as they
  are and after a rotation of the target's updates into the source's coordinates. The rotation is
  fitted on training prompts paired with themselves, with another prompt of the same template, or
  with any other prompt, and all of it is repeated on updates minus their template mean. A
  rotation that needs the right prompt must do better than one from the same template.

CPU. Criteria: ``runs/v11-kernel-checks/memo.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics.autoregress import (
    fit_ar_pooled,
    fit_delta_pca,
    remove_state_dirs,
    state_pca_basis,
)
from layer_dynamics.diagnostics.dataset import deltas, load_residual_stream, train_test_split_idx
from layer_dynamics.diagnostics.kernel_transfer import procrustes
from layer_dynamics.diagnostics.templates import group_folds, template_means, usable_templates
from layer_dynamics.diagnostics.token_position import shared_position_basis
from layer_dynamics.runlog import init_run
from layer_dynamics.token_positions import POSITION_NAMES

MODE = {"uncut": False}                 # set by --uncut


def fits(x, rows, basis, rank) -> dict[str, vk.Kernels]:
    """The recorded fit (one kernel, penalty by GCV, a fixed rank) and one kernel per layer.
    With ``--uncut`` (check JJ) only the first, and without its rank."""
    one = fit_ar_pooled(x[rows], x[rows[:2]], 1, ranks=(rank,), input_basis=basis)
    if MODE["uncut"]:
        return {"shared": vk.shared(one.coef, list(one.depths))}
    return {"shared": vk.shared(one.coef_at_rank(rank), list(one.depths)),
            "layer": vk.fit_kernels(x, rows, basis, vk.one_per_layer(x.shape[1]))}


def r2(kernels, x, fit, test, basis, **kw) -> tuple[float, float]:
    """Pooled over layers, and the mean over layers."""
    res, tot = (v.sum(0) for v in vk.layer_ss(kernels, x, fit, test, basis, **kw))
    return float(1 - res.sum() / tot.sum()), float((1 - res / tot).mean())


# --- classes ---------------------------------------------------------------------------------
def classes(args, run) -> dict:
    rs, cls, _ = load_residual_stream(args.h5)
    cls, x = np.asarray(cls).astype(str), deltas(rs)
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    tr, te = train_test_split_idx(len(x), test_frac=0.2, seed=args.seed)
    basis, names, rows = fit_delta_pca(x[tr], 256), sorted(set(cls)), []
    for c in names:
        in_c = tr[cls[tr] == c]
        for h in range(args.halvings):
            halves = group_folds(tmpl[cls == c], 2, args.seed + h)
            for source, target in (halves, halves[::-1]):
                rng = np.random.default_rng([args.seed, h, names.index(c)])      # as recorded
                a, b = (r[(cls[r] == c) & np.isin(tmpl[r], target)] for r in (tr, te))
                pools = {"same class, all templates": in_c,
                         "same class, other templates": in_c[np.isin(tmpl[in_c], source)],
                         **{f"other class: {o}": tr[cls[tr] == o] for o in names if o != c}}
                n = min(len(p) for p in pools.values())
                for name, pool in pools.items():
                    k = fits(x, rng.choice(pool, n, replace=False), basis, 128)
                    for e, kern in k.items():
                        for g in (False, True):
                            v = r2(kern, x, a, b, basis, gain=g)
                            rows.append({"class": c, "halving": h, "kernel": name, "n_fit": n,
                                         "n_test": len(b), "estimator": e, "gain": g,
                                         "r2": v[0], "layers_equal": v[1]})
        run.log(f"class {c} done")
    t = pd.DataFrame(rows)
    t.to_csv(run.path("tables/classes.csv"), index=False)
    t["kind"] = t["kernel"].str.split(":").str[0]
    per = t.groupby(["estimator", "gain", "class", "kind"])[["r2", "layers_equal"]].mean()
    mean = per.groupby(["estimator", "gain", "kind"]).mean()
    return {"mean": nested(mean), "by class": nested(per)}


def nested(t: pd.DataFrame) -> dict:
    out: dict = {}
    for key, v in t.iterrows():
        cell = out
        for k in key:
            cell = cell.setdefault(str(k), {})
        cell |= v.to_dict()
    return out


# --- token positions -------------------------------------------------------------------------
def positions(args, run) -> dict:
    with h5py.File(args.multipos, "r") as f:
        names = list(f.attrs["position_names"])
        rows = np.flatnonzero(f["multi_token_subject"][:] & f["valid"][:].all(1))
        d = {p: deltas(f["residual_stream"][:, names.index(p)].astype(np.float32)[rows])
             for p in POSITION_NAMES}
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()[rows]
    tr, te = train_test_split_idx(len(rows), seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    rest = {p: x - template_means(x, tmpl, a) for p, x in d.items()}
    out: dict = {"n": len(rows)}
    for name, x, fit, test in (("updates", d, tr, te), ("within templates", rest, a, b)):
        x = {p: np.nan_to_num(v) for p, v in x.items()}
        basis = shared_position_basis(x, fit, 256)
        k = {p: fits(v, fit, basis, 256) for p, v in x.items()}
        out[name] = {e: {p: {q: dict(zip(("r2", "layers equal"),
                                         r2(k[p][e], x[q], fit, test, basis), strict=True))
                             for q in x} for p in x} for e in next(iter(k.values()))}
        for e, t in out[name].items():
            own = [t[p][p]["r2"] for p in t]
            other = [t[p][q]["r2"] for p in t for q in t if p != q]
            kept = [t[p][q]["r2"] / t[q][q]["r2"] for p in t for q in t if p != q]
            run.log(f"{name}, {e}: own {min(own):.3f} to {max(own):.3f}, foreign "
                    f"{min(other):.3f} to {max(other):.3f}, largest share kept {max(kept):.3f}")
    return out


# --- networks --------------------------------------------------------------------------------
def partner(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Another position of the same group for every position (itself where the group has one)."""
    out = np.arange(len(groups))
    for g in np.unique(groups):
        i = rng.permutation(np.flatnonzero(groups == g))
        out[i] = np.roll(i, 1)
    return out


def networks(args, run) -> dict:
    paths = {"trained": args.h5, "untrained": args.untrained[0], "untrained 2": args.untrained[1]}
    rs = {n: load_residual_stream(p)[0] for n, p in paths.items()}
    tmpl = pd.read_parquet(args.triples)["relation_template"].astype(str).to_numpy()
    tr, te = train_test_split_idx(len(tmpl), test_frac=0.2, seed=args.seed)
    keep = usable_templates(tmpl, tr, te)
    a, b = tr[np.isin(tmpl[tr], keep)], te[np.isin(tmpl[te], keep)]
    out: dict = {}
    for m in (50, 0):
        x = {n: remove_state_dirs(deltas(v), state_pca_basis(v, m)[1]) if m else deltas(v)
             for n, v in rs.items()}
        rest = {n: np.nan_to_num(v - template_means(v, tmpl, a)) for n, v in x.items()}
        for name, y, fit, test in (("updates", x, tr, te), ("within templates", rest, a, b)):
            basis = {n: fit_delta_pca(v[fit], 256) for n, v in y.items()}
            k = {n: fits(v, fit, basis[n], 128) for n, v in y.items()}
            own = {n: {e: r2(k[n][e], v, fit, test, basis[n]) for e in k[n]} for n, v in y.items()}
            cell: dict = {"own": own, "pairs": {}}
            pairings = {"itself": [np.arange(len(fit))],
                        "same template": [partner(tmpl[fit], np.random.default_rng([args.seed, i]))
                                          for i in range(3)],
                        "any prompt": [np.random.default_rng([args.seed, 9, i]).permutation(
                            len(fit)) for i in range(3)]}
            for s in y:
                for t in y:
                    if s == t:
                        continue
                    def kept(z, s=s, t=t, own=own, k=k, basis=basis, fit=fit, test=test):
                        return {e: [v / o for v, o in zip(r2(k[s][e], z, fit, test, basis[s]),
                                                         own[t][e], strict=True)] for e in k[s]}
                    pair = {"no rotation": kept(y[t])}
                    for how, orders in pairings.items():
                        got = [kept(y[t] @ procrustes(y[t][fit][o], y[s][fit])[0]) for o in orders]
                        pair[how] = {e: np.mean([g[e] for g in got], 0).tolist() for e in got[0]}
                    cell["pairs"][f"{s} -> {t}"] = pair
                    run.log(f"m={m} {name} {s} -> {t}: " + "; ".join(
                        f"{h} " + " / ".join(f"{r[0]:.3f}" for r in v.values())
                        for h, v in pair.items()))
            out[f"{m} removed, {name}"] = cell
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("part", choices=["classes", "positions", "networks"])
    parser.add_argument("--h5", type=Path)
    parser.add_argument("--multipos", type=Path)
    parser.add_argument("--untrained", type=Path, nargs=2)
    parser.add_argument("--triples", type=Path, required=True)
    parser.add_argument("--halvings", type=int, default=5)
    parser.add_argument("--uncut", action="store_true",
                        help="Only the kernel for all layers, without its rank cut (check JJ).")
    args = parser.parse_args(argv)
    MODE["uncut"] = args.uncut
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    run.save_json(f"tables/{args.part}.json", globals()[args.part](args, run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
