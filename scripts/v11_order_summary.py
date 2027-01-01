#!/usr/bin/env python3
"""v1.1 check JJ, last part — the rows of ``runs/v11-order-checks/memo.md``, with intervals.

Reads the per-prompt sums of ``v11_lag_order.py`` for every store, the ridge cuts, the two
``v11_kernel_summary.py`` runs (one kernel for all layers, with and without its rank cut) and the
equal-sparsity margins. Gates: the registered sweeps are repeated to 1e-3.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_order as vo
from layer_dynamics.runlog import init_run

TRAINED = ("410", "gpt2", "qwen", "p160", "p70")
RAW, WITHIN, SAME = "updates", "within templates", "updates, usable templates"
# the registered sweeps that the 'cut' arm has to repeat
RECORDED = {"410": "2026-06-22-ph1-step5-410md", "gpt2": "2026-06-25-xm-gpt2-step5",
            "p160": "2026-06-25-xm-p160-step5", "qwen": "2026-06-28-xm-qwen-step5",
            "gpt2-medium": "2026-06-28-xm-gpt2med-step5",
            "gpt2-large": "2026-06-28-xm-gpt2large-step5",
            "attn": "2026-07-05-r8-step5-attn-410md", "mlp": "2026-07-05-r8-step5-mlp-410md"}


class Store:
    """The saved sums of one ``v11_lag_order.py`` run."""

    def __init__(self, root: Path) -> None:
        self.meta = json.loads((root / "tables/lag_order.json").read_text())
        self.lags = self.meta["lags"]
        self.layers, self.pooled, self.bands = (
            pd.read_csv(p) if (p := root / f"tables/{n}_sums.csv.gz").exists() else None
            for n in ("layers", "pooled", "bands"))
        p = root / "tables/prompts.csv"
        self.labels = pd.read_csv(p, keep_default_na=False) if p.exists() else None

    def clusters(self, prompts: np.ndarray) -> dict[str, np.ndarray]:
        if self.labels is None:
            return {"prompts": prompts}
        return {f"{c}s": self.labels[c].to_numpy()[prompts] for c in ("answer", "template")}

    def chosen(self, name: str, arm: str) -> list[dict]:
        """What each fit chose, in the order of the layers (the file sorts them as text)."""
        c = self.meta["chosen"][name][arm]
        return [c[ell] for ell in sorted(c, key=int)]

    def part(self, name: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """``{column: [prompt, layer]}`` and the prompts."""
        t = self.layers[self.layers["part"] == name]
        n = t["layer"].nunique()
        prompts = t["prompt"].to_numpy().reshape(n, -1)[0]
        cols = {c: t[c].to_numpy(float).reshape(n, -1).T for c in t.columns
                if c == "tot" or c.rsplit("_", 1)[-1].isdigit()}
        return cols, prompts


def per_layer(s: Store, name: str, arm: str) -> dict | None:
    """Order of the per-layer fits of one arm."""
    cols, prompts = s.part(name)
    res = {k: cols[f"{arm}_{k}"] for k in s.lags if f"{arm}_{k}" in cols}
    if not res or np.isnan(res[1]).all():
        return None
    held = [{int(k): v["held-out error"] for k, v in c.items()} for c in s.chosen(name, arm)]
    out = vo.lag_summary(res, cols["tot"], held, s.clusters(prompts))
    return out | {"row": vo.order_row(out)}


def against_input(s: Store, name: str) -> dict:
    """The layer's own input against the updates before it, both uncut and on all inputs, the
    number of updates chosen on held-out training prompts."""
    cols, prompts = s.part(name)
    pick = [min(c, key=lambda k, c=c: c[k]["held-out error"]) for c in s.chosen(name, "all")]
    lags = np.stack([cols[f"all_{k}"][:, i] for i, k in enumerate(pick)], 1)
    tot, state = cols["tot"], cols["state_1"]
    best = np.nanmax([1 - (cols[f"all_{k}"].sum(0) / tot.sum(0)) for k in s.lags], axis=0)
    own = 1 - state.sum(0) / tot.sum(0)
    diff = vo.gain(lags, state, tot, s.clusters(prompts))
    return {"input minus updates": diff, "layers where the input is ahead of every lag fit":
            int((own > best).sum()), "layers": len(own),
            "share of layers at 95% of the best lag fit": float((own >= 0.95 * best).mean()),
            "input, layers equal": float(own.mean()), "best lag fit, layers equal": float(
                best.mean()), "input, pooled": float(1 - state.sum() / tot.sum()),
            "updates, pooled": float(1 - lags.sum() / tot.sum()), "input": own.tolist(),
            "row": vo.input_row(diff, float((own >= 0.95 * best).mean()))}


def context(a: Store, b: Store) -> dict:
    """JJ5: changed minus neutral preamble, one kernel, at each number of lags."""
    out: dict = {}
    for arm in ("cut", "uncut", "lowrank"):
        for k in a.lags:
            x, y = (s.pooled[(s.pooled["set"] == "own") & (s.pooled["k"] == k)
                             & (s.pooled["part"] == RAW)] for s in (a, b))
            if not np.array_equal(x["prompt"], y["prompt"]):
                raise SystemExit("the two contexts were not scored on the same prompts")
            changed, neutral = (float(1 - v[arm].sum() / v["tot"].sum()) for v in (x, y))
            boot = {}
            for c, labels in a.clusters(x["prompt"].to_numpy()).items():
                sums = vo.resample(labels)
                p, q, r, t = (sums(v.to_numpy(float)[:, None])[:, 0]
                              for v in (x[arm], x["tot"], y[arm], y["tot"]))
                boot[c] = np.quantile(r / t - p / q, [0.025, 0.975]).tolist()
            ends = [v for e in boot.values() for v in e]
            row = ("level" if -0.05 <= min(ends) and max(ends) <= 0.05 else
                   "above" if min(ends) > 0 else "below" if max(ends) < 0 else "open")
            out.setdefault(arm, {})[str(k)] = {
                "neutral": neutral, "changed": changed, "difference": changed - neutral, **boot,
                "row": row}
    return out


def gates(stores: dict[str, Store]) -> dict:
    """Largest distance of the 'cut' and 'uncut' arms from the registered sweeps."""
    dist = {}
    for n, run in RECORDED.items():
        if n not in stores:
            continue
        old = pd.read_csv(f"runs/{run}/tables/ar_r2.csv").query("label == 'real'")
        new = {r["k"]: r for r in stores[n].meta["pooled"][RAW] if r["set"] == "own"}
        dist[n] = {c: float(max(abs(new[int(r.k)][a] - getattr(r, c)) for r in old.itertuples()
                                if int(r.k) in new))
                   for a, c in (("cut", "best_r2"), ("uncut", "full"))}
    return dist


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--runs", required=True, help="Prefix of the run directories.")
    parser.add_argument("--registered", type=Path, required=True,
                        help="Summary of the kernel check with the registered cut (check HH).")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    stores = {p.name.split("-lags-")[1]: Store(p) for p in sorted(Path("runs").glob(
        f"{args.runs}lags-*")) if (p / "tables/lag_order.json").exists()}
    out: dict = {"stores": list(stores), "gates": gates(stores), "order": {}, "input": {},
                 "pooled": {}, "bands": {}, "H2": {}, "null": {}, "rows": {}}
    run.log(f"gates: {out['gates']}")

    for n, s in stores.items():
        if s.layers is not None:
            names = s.layers["part"].unique()
            out["order"][n] = {name: {arm: v for arm in ("uncut", "lowrank", "all")
                                      if (v := per_layer(s, name, arm))}
                               for name in names if name != "scrambled"}
            if not n.startswith(("mlp", "attn")):       # their stores hold sums of writes
                out["input"][n] = {name: against_input(s, name) for name in names
                                   if name in (RAW, WITHIN)}
            cols, _ = s.part("scrambled")
            out["null"][n] = float(max(1 - np.nansum(v) / cols["tot"][:, ~np.isnan(v[0])].sum()
                                       for c, v in cols.items() if c.startswith("uncut")))
            run.log(f"{n}: " + "; ".join(f"{name}: {v['uncut']['row']}, median k* "
                                         f"{v['uncut']['median k*']:g}"
                                         for name, v in out["order"][n].items()))
        out["pooled"][n] = s.meta["pooled"]
        out["bands"][n] = s.meta["bands"]
        out["H2"][n] = {name: vo.h2_row({a: v["r2"][a] for a in v["bands"]}) | {
            "share of the band's own score kept by one kernel for all layers": {
                b: v["r2"]["all layers"][b] / v["r2"][b][b] for b in v["bands"]},
            "share of one kernel per layer": {
                b: v["r2"]["all layers"][b] / v["r2"]["one per layer"][b] for b in v["bands"]},
            "largest off-diagonal with a gain per layer": vo.h2_row(
                {a: v["r2 with a gain per layer"][a] for a in v["bands"]})["largest off-diagonal"]}
            for name, v in s.meta["bands"].items()}
    rows, order = out["rows"], out["order"]
    have = [n for n in TRAINED if n in order]
    rows["JJ1"] = {n: {name: {arm: v["row"] for arm, v in c.items()}
                       for name, c in order[n].items()} for n in order}
    rows["JJ2"] = {n: {name: v["row"] for name, v in c.items()} for n, c in out["input"].items()}
    share = {n: {name: order[n][name]["uncut"]["first lag's share, median"]
                 for name in (SAME, WITHIN)} for n in have}
    out["first lag's share"] = share
    rows["JJ3"] = ("the first lag holds less within templates" if all(
        v[SAME] - v[WITHIN] >= 0.05 and order[n][WITHIN]["uncut"]["median k*"]
        > order[n][SAME]["uncut"]["median k*"] for n, v in share.items()) else
        "not in every network")
    rows["JJ4"] = {n: {name: (v["row"], "every off-diagonal " + (
        "negative" if v["every off-diagonal negative"] else "positive"
        if v["every off-diagonal positive"] else "of either sign")) for name, v in c.items()}
        for n, c in out["H2"].items()}
    if {"wrapped", "perturbed"} <= set(stores):
        out["context"] = context(stores["perturbed"], stores["wrapped"])
        rows["JJ5"] = {arm: {k: v["row"] for k, v in c.items()}
                       for arm, c in out["context"].items()}
    cut = Path("runs", f"{args.runs}ridge/tables/ridge_cut.json")
    if cut.exists():
        out["ridge"] = json.loads(cut.read_text())
    new = Path("runs", f"{args.runs}shared-summary/tables/summary.json")
    if new.exists():
        a, b = (json.loads(p.read_text())["rows"] for p in (
            args.registered / "tables/summary.json", new))

        def compare(x, y, path=()):
            if isinstance(y, dict):
                for k, v in y.items():
                    if k == "all" or (isinstance(x, dict) and k not in x):
                        continue                       # 'all' mixes the two estimators
                    yield from compare(x[k], v, (*path, k))
            else:
                yield " / ".join(path), x, y
        out["JJ6"] = [{"row": p, "cut": x, "uncut": y} for p, x, y in compare(a, b)]
        rows["JJ6, changed"] = [r for r in out["JJ6"] if r["cut"] != r["uncut"]]
    size = Path("runs", f"{args.runs}equal-size/tables/equal_size_sparsity.json")
    if size.exists():
        out["equal size"] = json.loads(size.read_text())
        rows["JJ7"] = {n: v["row"] for n, v in out["equal size"].items()}
    table = [{"store": n, "part": name, "arm": arm, "layer": i + 1,
              **{c: v[c][i] for c in ("k*", "chosen", "one lag", "best", "longest")},
              "input": out["input"].get(n, {}).get(name, {"input": [np.nan] * len(v["k*"])})[
                  "input"][i]}
             for n, c in order.items() for name, d in c.items() for arm, v in d.items()
             for i in range(len(v["k*"]))]
    if table:
        pd.DataFrame(table).to_csv(run.path("tables/per_layer.csv"), index=False)
    run.save_json("tables/summary.json", out)
    for k, v in rows.items():
        run.log(f"{k}: {json.dumps(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
