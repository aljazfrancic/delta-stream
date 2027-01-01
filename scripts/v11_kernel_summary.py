#!/usr/bin/env python3
"""v1.1 check HH, part 3 — intervals, and the rows of the memo.

Reads the sums of squares per prompt and layer that ``scripts/v11_layer_kernels.py`` saved for
every store, and the transfers. For each estimator (one kernel for all layers, one per layer) and
each measure (relative to the variance of the part itself, as a share of all variance, layers
weighted equally) it gives the value with 95% intervals, answers resampled and templates resampled,
and the same for trained minus untrained on the same prompts. Criteria:
``runs/v11-kernel-checks/memo.md``.

On runs made with ``--uncut`` (check JJ) it repeats the rows of the shared estimator, and leaves out
the gates and what the rank cut does not touch: the bands and the token positions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_kernels as vk
from layer_dynamics.diagnostics.v11_size import transfer_verdict
from layer_dynamics.runlog import init_run

ESTIMATORS = ("shared", "layer")
PAIRS = {"410m": ("410", "410-untrained"), "410m, second copy": ("410", "410-untrained-s1"),
         "GPT-2-small": ("gpt2", "gpt2-untrained")}
WRITES = {"MLP": ("mlp", "mlp-untrained"), "attention": ("attn", "attn-untrained")}
MEASURES = ("of its own variance", "of all variance", "layers equal")


class Store:
    """The saved sums of one store, as ``[prompt, layer]`` arrays per part.

    A prompt's rows stand together, in the order of the target layers. The column ``layer`` is the
    residual of the estimator with one kernel per layer, or the index of the layer in runs that do
    not have that estimator.
    """

    def __init__(self, root: Path) -> None:
        self.meta = json.loads((root / "tables/layer_kernels.json").read_text())
        self.sums = pd.read_csv(root / "tables/sums.csv.gz")
        self.estimators = [e for e in ESTIMATORS if e in self.meta["strip"]["0"]["all"]]
        first = self.sums[self.sums["part"] == "all"]
        self.layers = int((first["prompt"] != first["prompt"].iloc[0]).to_numpy().argmax())
        labels = root / "tables/prompts.csv"
        self.labels = pd.read_csv(labels, keep_default_na=False) if labels.exists() else None

    def part(self, removed: int, name: str) -> dict[str, np.ndarray]:
        t = self.sums[(self.sums["removed"] == removed) & (self.sums["part"] == name)]
        n = self.layers
        out = {c: t[c].to_numpy(float).reshape(-1, n) for c in ("tot", *self.estimators)}
        return out | {"prompt": t["prompt"].to_numpy().reshape(-1, n)[:, 0]}

    def clusters(self, prompts: np.ndarray, *names: str) -> dict[str, np.ndarray]:
        if self.labels is None:
            return {"prompts": prompts}
        names = names or ("answers", "templates")
        return {c: self.labels[c[:-1]].to_numpy()[prompts] for c in names}


def triple(s: Store, m: int, name: str, estimator: str) -> tuple[tuple, np.ndarray]:
    """``(explained, reference, whole)`` rows of one part, and the prompts of the rows.

    The whole is the variance of the updates as they are, also where ``m`` directions were removed.
    """
    p = s.part(m, name)
    e = p["tot"] - p[estimator]
    inside = name.startswith(("within", "cell"))
    whole = s.part(0, "templates" if inside else name)
    at = {q: i for i, q in enumerate(whole["prompt"])}
    cell = s.part(m, name.split()[0]) if name.startswith("cell") else p
    w = whole["tot"][[at[q] for q in cell["prompt"]]]
    if not name.endswith("pairs"):
        return (e, p["tot"], w), p["prompt"]
    # a pair stands for two prompts; the variance is that of the cells' prompts
    a, b = len(e), len(w)
    zero = np.zeros_like(e)
    return ((np.concatenate([e * b / a, np.zeros_like(w)]), np.concatenate([zero, cell["tot"]]),
             np.concatenate([zero, w])), np.concatenate([p["prompt"], cell["prompt"]]))


def one(s: Store, m: int, name: str, estimator: str) -> dict:
    parts, prompts = triple(s, m, name, estimator)
    return vk.measured([parts], s.clusters(prompts))


def against(a: Store, b: Store, m: int, name: str, estimator: str) -> dict:
    (pa, prompts), (pb, other) = triple(a, m, name, estimator), triple(b, m, name, estimator)
    if not np.array_equal(prompts, other):
        raise SystemExit(f"{name}: the two networks were not scored on the same prompts")
    return vk.measured([pa, pb], a.clusters(prompts))


def kept(s: Store, m: int, top: str, base: str, estimator: str) -> dict:
    """Share of the score of ``base`` that ``top`` reaches, templates resampled."""
    p, q = s.part(m, top), s.part(m, base)
    boot, value = [], []
    for w in (p, q):
        e, t = w["tot"] - w[estimator], w["tot"]
        value.append((1 - w[estimator].sum() / t.sum(), (e.sum(0) / t.sum(0)).mean()))
        sums = vk.resample(s.clusters(w["prompt"], "templates")["templates"])
        x, y = sums(e), sums(t)
        boot.append((x.sum(1) / y.sum(1), (x / y).mean(1)))
    return {n: {"value": float(value[0][i] / value[1][i]),
                "templates": np.quantile(boot[0][i] / boot[1][i], [0.025, 0.975]).tolist()}
            for i, n in enumerate(("pooled", "layers equal"))}


def share_row(v: float, high: str, low: str, top: float = 0.8, bottom: float = 0.5) -> str:
    return high if v >= top else low if v <= bottom else "partial"


def class_row(cell: dict) -> str:
    """Check Q2's rule on one estimator's three numbers."""
    i, ii, iii = (cell[k]["r2"] for k in ("same class, all templates",
                                          "same class, other templates", "other class"))
    if ii <= 0 or iii > ii / 2:
        return "not class-specific"
    return "class-specific" if ii >= i / 2 else "partial"


def rotation_row(cells: dict, estimators: tuple) -> str:
    """The rotation says something about kernels only if the right prompt beats its template."""
    gains = [v["itself"][e][0] - v["same template"][e][0] for pair, v in cells["pairs"].items()
             if "trained" in pair.split(" -> ") for e in estimators]
    return "needs the right prompt" if min(gains) >= 0.1 else "a match of templates"


def gates(stores: dict[str, Store], table) -> dict:
    """Largest distance of the shared estimator from the recorded values, per recorded run."""
    def read(path: str) -> dict:
        return json.loads(Path("runs", path).read_text())

    out: dict = {}
    dist = []
    for p in sorted(Path("runs").glob("2026-12-30-v11j-template-*")):
        n = p.name.split("template-")[1]
        if n not in stores:
            continue
        for m, old in read(f"{p.name}/tables/template_confound.json")["strip"].items():
            new = {k: v["shared"]["of its own variance"]
                   for k, v in stores[n].meta["strip"][m].items() if k != "chosen"}
            dist += [abs(new[a] - np.mean(old[b])) for a, b in (
                ("templates", "ar_real"), ("within", "ar_residual"), ("deranged", "ar_deranged"),
                ("seen templates", "fold_r2_seen"), ("new templates", "fold_r2_disjoint"))]
    out["template tables"] = {"values": len(dist), "largest": float(max(dist))}
    names = {"410m-factual-trained": "410", "410m-factual-untrained": "410-untrained",
             "410m-generic-trained": "generic", "410m-generic-untrained": "generic-untrained",
             "gpt2-factual-trained": "gpt2", "gpt2-factual-untrained": "gpt2-untrained"}
    old = pd.read_csv("runs/2026-07-09-r13-common-depth-pressure/tables/t1_common_depth.csv")
    dist = [abs(stores[names[r.store]].meta["sweep"][str(r.m_removed)]["removed"]["shared"][
        "of its own variance"] - r.real_r2) for r in old.itertuples()
        if str(r.m_removed) in stores[names[r.store]].meta["sweep"]]
    out["pressure table"] = {"values": len(dist), "largest": float(max(dist))}
    old, new = (read("2026-12-29-v11h-sharing/tables/kernel_sharing.json")["class_transfer"],
                table("classes")["mean"]["shared"])
    dist = [abs(new[g][k]["r2"] - v[c]) for k, v in old.items()
            for g, c in (("False", "r2"), ("True", "r2_gain"))]
    out["classes"] = {"values": len(dist), "largest": float(max(dist))}
    dist = []
    for net, name in (("trained", "410"), ("untrained", "410-untrained")):
        old, new = read(f"2026-12-31-v11m-tokens-{name}/tables/token_positions.json"), table(
            f"positions-{net}")
        for a, b in (("raw", "updates"), ("within templates", "within templates")):
            for cell, v in old[a]["cells"].items():
                p, q = cell.split("->")
                dist.append(abs(new[b]["shared"][p][q]["r2"] - v))
    out["token positions"] = {"values": len(dist), "largest": float(max(dist))}
    old, new = read("2026-12-22-v11d-seed-transfer/tables/seed_transfer.json")["by_m"], table(
        "networks")
    dist = [abs(new[f"{m} removed, updates"]["pairs"][
        pair.replace("->", " -> ").replace("_seed1", " 2")]["itself"]["shared"][0] - v["retention"])
        for m, c in old.items() for pair, v in c["aligned"].items()]
    out["networks, rotated"] = {"values": len(dist), "largest": float(max(dist))}
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True)
    parser.add_argument("--tag", default="v11r")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    found = {p.name.split(f"{args.tag}-kernels-")[1]: p
             for p in sorted(Path("runs").glob(f"{args.date}-{args.tag}-kernels-*"))}
    stores = {n: Store(p) for n, p in found.items()}
    factual = [n for n in ("410", "410-untrained", "410-untrained-s1", "gpt2", "gpt2-untrained",
                           "qwen", "p160", "p70") if n in stores]
    est = tuple(e for e in ESTIMATORS if all(e in s.estimators for s in stores.values()))
    out: dict = {"stores": list(stores), "networks": {}, "rows": {}}

    # every network by itself
    for n, s in stores.items():
        cell: dict = {}
        for m in sorted(s.sums["removed"].unique()):
            have = set(s.sums.loc[s.sums["removed"] == m, "part"])
            for name in ("all", "templates", "within", "exchange", "new answers", "cell3", "cell5",
                         "cell3 pairs", "cell5 pairs"):
                if name in have:
                    cell[f"{name}, {m} removed"] = {
                        e: one(s, m, name, e) for e in est}
            for top, base in (("deranged", "templates"), ("new templates", "seen templates"),
                              ("cell3 same answer", "cell3"), ("cell5 same answer", "cell5")):
                if top in have:
                    cell[f"{top} / {base}, {m} removed"] = {
                        e: kept(s, m, top, base, e) for e in est}
        out["networks"][n] = cell
        run.log(f"{n} done")

    # described, no row: the explained share of all variance inside the 50 persistent directions
    out["persistent directions"] = {
        n: {"variance held": 1 - c["variance_left"], **{e: {
            "of all variance": c["split"][e]["persistent"],
            "inside": c["split"][e]["persistent"] / (1 - c["variance_left"])} for e in est}}
        for n, s in stores.items() if (c := s.meta.get("sweep", {}).get("50"))}

    # HH1 to HH3: trained minus untrained
    for check, name in (("HH1", "within"), ("HH2", "all"), ("HH3, cells of 3", "cell3 pairs"),
                        ("HH3, cells of 5", "cell5 pairs")):
        cells = {f"{p}, {m} removed, {e}": against(stores[a], stores[b], m, name, e)
                 for p, (a, b) in PAIRS.items() for m in (0, 50) for e in est}
        out[check] = cells
        out["rows"][check] = {
            "all": vk.learned([c[k]["row"] for c in cells.values() for k in MEASURES]),
            **{f"{e}, {k}": vk.learned([c[k]["row"] for n, c in cells.items() if n.endswith(e)])
               for e in est for k in MEASURES}}
    # HH4: what a template carries; HH5: sublayer writes
    out["rows"]["HH4"] = {n: {e: share_row(
        out["networks"][n]["deranged / templates, 0 removed"][e]["pooled"]["value"],
        "mostly between templates", "mostly within") for e in est} for n in factual}
    writes = {f"{w}, {e}": against(stores[a], stores[b], 0, "within", e)
              for w, (a, b) in WRITES.items() for e in est}
    out["HH5"] = writes
    out["rows"]["HH5"] = {w: vk.learned([c[k]["row"] for n, c in writes.items() if n.startswith(w)
                                         for k in MEASURES]) for w in WRITES}
    # HH6: a kernel for all layers against one for the band and one per layer
    bands = {n: stores[n].meta["bands"] for n in stores if "bands" in stores[n].meta}
    out["bands"] = bands
    ratio = {n: {k: {b: v["all layers"] / v["layer"] for b, v in t.items()} for k, t in c.items()}
             for n, c in bands.items()}
    out["bands, share kept"] = ratio
    out["rows"]["HH6"] = {f"{n}, {k} lags": "approximately shared" if min(v.values()) >= 0.9 else
                          "not shared" if max(v.values()) <= 0.5 else "partial"
                          for n, c in ratio.items() for k, v in c.items()}
    out["rows"]["HH7"] = {n: {e: share_row(
        out["networks"][n]["new templates / seen templates, 0 removed"][e]["pooled"]["value"],
        "carries to new templates", "template-specific") for e in est} for n in factual}
    # HH8, HH10: transfers
    def table(part: str) -> dict:
        return json.loads(Path(f"runs/{args.date}-{args.tag}-{part}/tables",
                               f"{part.split('-')[0]}.json").read_text())

    mean = table("classes")["mean"]
    out["classes"] = mean
    out["rows"]["HH8 classes"] = {e: class_row(mean[e]["False"]) for e in est}
    for net in ("trained", "untrained") if est == ESTIMATORS else ():
        t = table(f"positions-{net}")
        for what in ("updates", "within templates"):
            out["rows"][f"HH8 positions, {net}, {what}"] = {
                e: transfer_verdict({p: {q: v["r2"] for q, v in c.items()}
                                     for p, c in t[what][e].items()})["row"] for e in est}
    nets = table("networks")
    out["networks, transfers"] = nets
    out["rows"]["HH10"] = {n: rotation_row(c, est) for n, c in nets.items()}
    # HH9: generic text, HH11: another context
    pick = {n: {f"{m} removed": out["networks"][n][f"all, {m} removed"] for m in (0, 50)}
            for n in ("410", "generic", "generic-untrained", "wrapped", "perturbed")}
    out["generic and context"] = pick
    out["rows"]["HH9"] = {}
    for e in est:
        a, b = (pick[n]["50 removed"][e] for n in ("410", "generic"))
        clear = [min(a[k][c][0] for c in ("answers", "templates")) > b[k]["prompts"][1]
                 for k in ("of its own variance", "layers equal")]
        out["rows"]["HH9"][e] = ("weaker on generic text" if all(clear) else
                                 "depends on the weighting" if any(clear) else "not weaker")
    diff = {e: against(stores["perturbed"], stores["wrapped"], 0, "all", e) for e in est}
    out["HH11"] = diff
    out["rows"]["HH11"] = {e: {k: d[k]["row"] for k in ("of its own variance", "layers equal")}
                           for e, d in diff.items()}
    # further splits: how often is the trained network ahead
    out["splits"] = {f"{p}, {part}, {e}, {k}": [
        round(stores[a].meta["splits"][s][part][e][k] - stores[b].meta["splits"][s][part][e][k], 4)
        for s in stores[a].meta["splits"]]
        for p, (a, b) in PAIRS.items() for part in ("all", "within") for e in est
        for k in MEASURES if "splits" in stores[a].meta}
    out["gates"] = gates(stores, table) if est == ESTIMATORS else {}
    for k, v in out["gates"].items():
        run.log(f"gate {k}: {v['values']} values, largest distance {v['largest']:.1e}")
    run.save_json("tables/summary.json", out)
    for k, v in out["rows"].items():
        run.log(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
