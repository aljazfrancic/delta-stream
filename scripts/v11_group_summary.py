#!/usr/bin/env python3
"""v1.1, after the fourteenth review: applies the frozen rows of check GG1.

Reads the per-prompt tables of ``v11_group_grid.py`` for the four fits and writes every cell (fit,
size, scale, arm or comparison) with both intervals to ``tables/cells.csv``, and the rows with the
levels that the paper quotes to ``tables/summary.json``. ``runs/v11-group-checks/memo.md`` has the
rows and what had been seen before.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.diagnostics import v11_groups as gr
from layer_dynamics.diagnostics.v11_prompts import over_prompts
from layer_dynamics.runlog import init_run

ROOT = Path(__file__).resolve().parent.parent
FITS = ("mlsae", "l1", "mlsae-v10", "l1-v10")
CONTROLS = ("same_number", "isotropic", "shaped", "same_activation")
# random features of the same activation minus the group: (first vector, second vector)
SAME = {"same_activation": ("same_activation", "cofiring"),
        "same_activation_shortened": ("same_activation_shortened", "cofiring"),
        "same_activation_lengthened": ("same_activation", "cofiring_lengthened")}
KEEP = ("value", "ci_lo", "ci_hi", "template_lo", "template_hi", "side", "ratio", "ratio_lo",
        "ratio_hi")


def cells(fit: str, p: pd.DataFrame, meta: dict, who: pd.DataFrame) -> list[dict]:
    """Every arm and every comparison of one fit. ``scale``: drop (probability), own (fall of the
    answer's log-probability) or specificity (that minus the fall of the other classes' answers)."""
    a, t = (who[k].astype(str).to_numpy()[p["prompt"]] for k in ("object", "relation_template"))
    out: list[dict] = []

    def read(arm: str, k: int, scale: str) -> np.ndarray:
        if scale == "specificity":
            return (p[f"{arm}_{k}_own"] - p[f"{arm}_{k}_other"]).to_numpy()
        return p[f"{arm}_{k}_{scale}"].to_numpy()

    for k in meta["sizes"]:
        ok = meta["same_activation_allowed"][str(k)]
        arms = ("cofiring", *(c for c in CONTROLS if ok or c != "same_activation"))
        for scale in ("drop", "own", "specificity"):
            base = {"fit": fit, "size": k, "scale": scale}
            for x in arms:
                out.append(base | {"what": x, **over_prompts(read(x, k, scale), a, t)})
            for x in arms[1:4]:
                c = gr.compare(read("cofiring", k, scale), read(x, k, scale), a, t)
                out.append(base | {"what": f"cofiring - {x}", **c})
            for name, (x, y) in SAME.items() if ok else ():
                c = over_prompts(read(x, k, scale) - read(y, k, scale), a, t)
                out.append(base | {"what": f"{name} - cofiring", **c})
    return [{n: r.get(n) for n in ("fit", "size", "scale", "what", *KEEP)} for r in out]


def rows(c: pd.DataFrame) -> dict:
    """The frozen rows, from the table of all cells."""
    def drops(fit: str, what: str) -> dict[int, float]:
        s = c[(c["fit"] == fit) & (c["scale"] == "drop") & (c["what"] == what)]
        return dict(zip(s["size"], s["value"], strict=True))

    fits = list(dict.fromkeys(c["fit"]))
    group = {f: drops(f, "cofiring") for f in fits}
    start = {f: gr.passes_from(group[f]) for f in fits}
    passing = {f: [k for k, d in group[f].items() if d >= gr.THRESHOLD] for f in fits}
    iso = {f"{f} {k}": drops(f, "isotropic")[k] for f in fits for k in passing[f]}

    def statement(what: str, scale: str, sizes: dict[str, list[int]]) -> dict:
        s = c[(c["what"] == what) & (c["scale"] == scale)]
        return gr.everywhere({f"{f} {k}": side for f, k, side in zip(
            s["fit"], s["size"], s["side"], strict=True) if k in sizes[f]})

    allowed = {f: sorted(set(c[(c["fit"] == f) & (c["what"] == "same_activation")]["size"]))
               for f in fits}
    return {
        "a": {"row": gr.groups_verdict(start), "passes_from": start, "passing": passing},
        "b": {"row": gr.direction_verdict(iso), "drops": iso,
              "lowest": min(iso, key=iso.get), "below_threshold": [
                  k for k, d in iso.items() if d < gr.THRESHOLD]},
        "c": {f"cofiring - {x}, {s}": statement(f"cofiring - {x}", s, passing)
              for x in ("isotropic", "shaped", "same_number")
              for s in ("drop", "own", "specificity")}
        | {f"{x} - cofiring, {s}": statement(f"{x} - cofiring", s, allowed)
           for x in SAME for s in ("drop", "own", "specificity")}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--date", required=True, help="Date prefix of this round's runs.")
    parser.add_argument("--tag", default="v11q")
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    who = pd.read_parquet(ROOT / "data/pythia-410m-deduped/filtered_triples.parquet")
    table, fits = [], {}
    for f in FITS:
        d = ROOT / "runs" / f"{args.date}-{args.tag}-grid-{f}" / "tables"
        p, meta = pd.read_csv(d / "prompts.csv"), json.loads((d / "grid.json").read_text())
        table += cells(f, p, meta, who)
        ks = meta["sizes"]
        fits[f] = {"n_prompts": len(p), "clean": float(p["clean"].mean()),
                   "active": float(p["active"].mean()),
                   "share": {k: float(p[f"share_{k}"].mean()) for k in ks},
                   "overlap": {k: float(p[f"overlap_{k}"].mean()) for k in ks},
                   "length_of_same_activation": {k: float(
                       p[f"same_activation_{k}_length"].mean() / p[f"cofiring_{k}_length"].mean())
                       for k in ks if meta["same_activation_allowed"][str(k)]}}
    c = pd.DataFrame(table)
    c.to_csv(run.path("tables/cells.csv"), index=False, float_format="%.5g")
    got = rows(c)
    run.save_json("tables/summary.json", {"rows": got, "fits": fits})
    run.log(f"(a) {got['a']['row']}: {got['a']['passes_from']}")
    run.log(f"(b) {got['b']['row']}: lowest {got['b']['lowest']} "
            f"{got['b']['drops'][got['b']['lowest']]:.3f}")
    for k, r in got["c"].items():
        run.log(f"(c) {k}: {r['row']} ({r['cells']} cells); not above {r['not_above']}; "
                f"below {r['below']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
