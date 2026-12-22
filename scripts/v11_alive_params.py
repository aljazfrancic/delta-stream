#!/usr/bin/env python3
"""v1.1 — decoder parameter counts over the slots that hold a latent.

Every decoder's source-side factors are stored at the widest layer's width, 4,433 on the
primary model, and the recorded counts multiply that out. Layers hold 0–4,433 alive latents
and the remaining slots are never used, so those entries are not parameters of the fit.
This recounts from the tracked alive counts and writes both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from layer_dynamics.cli import add_common_args, resolve_out
from layer_dynamics.runlog import init_run


def decoder_params(widths: list[int], d: int, rank: int, family: str) -> int:
    """Parameters of one decoder family over per-layer source ``widths`` (d_z = rank)."""
    n = len(widths)
    if family == "clt_full":
        return sum((n - ell) * m for ell, m in enumerate(widths)) * rank \
            + n * (n + 1) // 2 * d * rank + n * d
    per_layer = (sum(widths) + n * d) * rank + n * d
    if family == "per_layer":
        return per_layer
    if family != "ssm":
        raise ValueError(f"unknown family {family!r}")
    state = 2 * (n - 1) * rank * rank + ((n - 1) * rank + sum(widths[:-1])) * rank \
        + n * (d + rank) * rank
    return per_layer + state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    parser.add_argument("--sources-json", type=Path, default=Path(
        "runs/2026-06-25-ph3-sources-410md/tables/sources_mlsae.json"))
    args = parser.parse_args(argv)
    run = init_run(resolve_out(args), config_path=args.config, seed=args.seed)
    src = json.loads(args.sources_json.read_text())
    alive, m_star, d = src["alive_count"], src["M_star"], src["d_model"]
    rows = [{"family": f, "rank": r,
             "n_params_slots": decoder_params([m_star] * len(alive), d, r, f),
             "n_params_alive": decoder_params(alive, d, r, f)}
            for f in ("per_layer", "ssm", "clt_full") for r in (16, 32, 64, 128)]
    df = pd.DataFrame(rows)
    df.to_csv(run.path("tables/alive_params.csv"), index=False)
    run.log(f"alive latents {sum(alive)} of {m_star * len(alive)} slots")
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
