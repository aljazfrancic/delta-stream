"""Helpers and verdict rows of the v1.1 checks Z1–Z7 (``runs/v11-reference-checks/memo.md``).

The checks before these asked what else could give a score relating two layers. These measure
what one layer passes to another in the network itself, by exchanging part of a block's input
between two prompts and running that block, and set the scores beside it. Every threshold is
fixed in the memo, committed before the runs. The verdict functions are pure: the summary
script and the tests both call them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy import stats

PARTS = ("query", "others", "all")               # positions at which a write is exchanged


# --- interventions on the network (Z1, Z3) --------------------------------------------------
def matched_pairs(templates: np.ndarray, lengths: np.ndarray, *, cap: int, seed: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Prompts and a partner each, of the same template and token length (groups of 4 or more).

    At most ``cap`` prompts per group. Partners are a cyclic shift of a random order, so every
    prompt is used once on each side.
    """
    rng = np.random.default_rng(seed)
    key = np.array([f"{t}|{n}" for t, n in zip(templates, lengths, strict=True)])
    a, b = [], []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        if len(idx) >= 4:
            idx = rng.permutation(idx)[:cap]
            a += list(idx)
            b += list(np.roll(idx, 1))
    return np.array(a), np.array(b)


@torch.no_grad()
def block_inputs(model, tokens: torch.Tensor) -> list[torch.Tensor]:
    """The state entering every block and the final one, ``L + 1`` tensors ``[B, T, D]``."""
    n = model.cfg.n_layers
    names = [f"blocks.{i}.hook_resid_pre" for i in range(n)] + [f"blocks.{n - 1}.hook_resid_post"]
    _, cache = model.run_with_cache(tokens, names_filter=lambda s: s in set(names),
                                    return_type=None)
    return [cache[s] for s in names]


def _write(model, ell: int, x: torch.Tensor) -> torch.Tensor:
    """What block ``ell`` adds at the last position, given its whole input ``x``."""
    return model.blocks[ell](x)[:, -1] - x[:, -1]


@torch.no_grad()
def exchange_effects(model, tok_a: torch.Tensor, tok_b: torch.Tensor, *,
                     n_layers: int | None = None, entering: bool = False
                     ) -> dict[str, torch.Tensor]:
    """Half the squared change of every block's write at the last position, per prompt.

    Blocks are run one at a time on edited inputs. ``state`` / ``context``: the last position's
    state, or all the others', taken from the partner. ``query`` / ``others`` / ``all``: only
    what *one* earlier block ``j`` wrote is taken from the partner, at the last position, at
    the others, or at all, in the input of block ``ell`` alone (its direct effect). ``total``:
    the write of ``j`` at the last position is exchanged once and everything after it runs on.
    ``pair``: half the squared distance between the two prompts' writes, the variance between
    such prompts. Shapes ``[B, L]`` and ``[B, L, L]`` (source, target). ``n_layers`` stops after
    the first blocks (a network whose dictionaries cover only those).

    ``entering`` adds a map of that name: the last position's state *entering* block ``j``, the
    sum of everything written before it, is taken from the partner in the input of block ``ell``
    alone. That is what the codes of layer ``j`` describe; at ``j = ell`` it is ``state``.
    """
    xa, xb = block_inputs(model, tok_a), block_inputs(model, tok_b)
    n, batch = n_layers or model.cfg.n_layers, len(tok_a)
    wa, wb = ([x[i + 1] - x[i] for i in range(n)] for x in (xa, xb))
    base = [w[:, -1] for w in wa]
    out = {k: torch.zeros(batch, n, dtype=torch.float64) for k in ("state", "context", "pair",
                                                                  "rerun")}
    out |= {k: torch.zeros(batch, n, n, dtype=torch.float64) for k in (*PARTS, "total")}

    def half(ell, w):
        return (((w - base[ell]).double() ** 2).sum(1) / 2).cpu()

    for ell in range(n):
        out["pair"][:, ell] = half(ell, wb[ell][:, -1])
        out["rerun"][:, ell] = half(ell, _write(model, ell, xa[ell]))
        x = xa[ell].clone()
        x[:, -1] = xb[ell][:, -1]
        out["state"][:, ell] = half(ell, _write(model, ell, x))
        x = xb[ell].clone()
        x[:, -1] = xa[ell][:, -1]
        out["context"][:, ell] = half(ell, _write(model, ell, x))
    for j in range(n - 1):
        d = wb[j] - wa[j]
        only = {"query": torch.zeros_like(d), "others": d.clone(), "all": d}
        only["query"][:, -1] = d[:, -1]
        only["others"][:, -1] = 0
        x = xa[j + 1] + only["query"]
        for ell in range(j + 1, n):
            for part, e in only.items():
                out[part][:, j, ell] = half(ell, _write(model, ell, xa[ell] + e))
            y = model.blocks[ell](x)
            out["total"][:, j, ell] = half(ell, y[:, -1] - x[:, -1])
            x = y
    if entering:
        out["entering"] = torch.diag_embed(out["state"])
        for j in range(n - 1):
            d = xb[j][:, -1] - xa[j][:, -1]
            for ell in range(j + 1, n):
                x = xa[ell].clone()
                x[:, -1] += d
                out["entering"][:, j, ell] = half(ell, _write(model, ell, x))
    return out


# --- what a decoder of codes says about a pair of layers (Z3) -------------------------------
@torch.no_grad()
def pair_contributions(model, u: torch.Tensor, *, own: bool = False):
    """Yield ``(source, target, contribution[B, D])`` for ``source < target``.

    A cross-layer transcoder's block ``W^{s→t} u_s``, or the state-space model's prediction
    of layer ``t`` from the codes of layer ``s`` alone, through its state. ``own`` adds
    ``source = target``, what a layer's own codes contribute (for the state-space model its
    feedthrough), which a decoder without a cross-layer path has as well.
    """
    if hasattr(model, "widths"):                                      # PackedResidualWriteCLT
        for s, w in enumerate(model.widths):
            proj = torch.einsum("bm,mtr->btr", u[:, s, :w], model.V[s])
            for t in range(s if own else s + 1, model.L):
                yield s, t, proj[:, t - s] @ model.U[t][s].T
        return
    n = model.dims.n_layers
    if own:
        for s in range(n):
            yield s, s, (u[:, s] @ model.D2[s]) @ model.D1[s].T
    for s in range(n - 1):
        z = (u[:, s] @ model.B2[s]) @ model.B1[s].T
        for t in range(s + 1, n):
            yield s, t, (z @ model.C2[t]) @ model.C1[t].T
            if t < n - 1:
                z = (z @ model.A2[t]) @ model.A1[t].T


def contribution_shares(model, u: torch.Tensor, delta: torch.Tensor, groups: np.ndarray, *,
                        own: bool = False, device: str = "cpu") -> pd.DataFrame | None:
    """Variance of each source's contribution over that of the target's update, both within
    groups. Rows with an empty group name are left out. ``None`` without a cross-layer path.
    ``own``: also what a layer's own codes contribute."""
    if not (hasattr(model, "V") or getattr(model, "use_state", False)):
        return None
    keep = np.flatnonzero(np.asarray(groups).astype(str) != "")
    codes = np.unique(np.asarray(groups)[keep].astype(str), return_inverse=True)[1]
    one = torch.nn.functional.one_hot(torch.from_numpy(codes)).float().to(device)
    count = one.sum(0)

    def within(x):
        x = x.to(device)
        return float(((x - one @ ((one.T @ x) / count[:, None])) ** 2).sum())

    tot = [within(delta[keep, t]) for t in range(delta.shape[1])]
    return pd.DataFrame([{"source": s, "target": t, "share": within(c) / tot[t]}
                         for s, t, c in pair_contributions(model, u[keep].to(device), own=own)])


# --- comparing two maps over pairs of layers (Z3) -------------------------------------------
def normal_scores(x: np.ndarray) -> np.ndarray:
    """The ranks of a map as quantiles of the normal distribution."""
    return stats.norm.ppf((stats.rankdata(x) - 0.5) / len(x))


def take_out(x: np.ndarray, basis: np.ndarray, *, rounds: int = 3) -> np.ndarray:
    """Normal scores of a map minus their least-squares fit on the columns of ``basis``.

    Ranking bends additive effects, so the square and cube of the fitted part are taken out too.
    The fitted part changes when they are, so this is repeated: each round takes the square and
    cube of the part fitted in the round before.
    """
    y, full = normal_scores(x), basis
    for _ in range(rounds):
        fit = full @ np.linalg.lstsq(full, y, rcond=None)[0]
        z = (fit - fit.mean()) / max(fit.std(), 1e-12)
        full = np.column_stack([basis, z ** 2, z ** 3])
    return y - full @ np.linalg.lstsq(full, y, rcond=None)[0]


def dummies(*labels: np.ndarray) -> np.ndarray:
    """One indicator column per value of each label."""
    return np.concatenate([(v[:, None] == np.unique(v)[None]).astype(float) for v in labels], 1)


def beyond_margins(x: np.ndarray, source: np.ndarray, target: np.ndarray, *, rounds: int = 3
                   ) -> np.ndarray:
    """What a map over pairs holds beyond an effect of its source, its target and its distance.

    The ranks of the map are turned into normal scores and the three additive effects taken out,
    with the bend that ranking gives them (:func:`take_out`, three rounds): without it two maps
    that share nothing but their margins still agree, at 0.4 to 0.6 when their noise is small.
    Scores may be negative, which rules out logarithms.
    """
    return take_out(x, dummies(source, target, target - source), rounds=rounds)


def adjusted_correlation(x: np.ndarray, y: np.ndarray, source: np.ndarray, target: np.ndarray
                         ) -> dict:
    """Agreement of two maps over pairs: rank correlation (``raw``), and the correlation of what
    each holds beyond its margins (``adjusted``, :func:`beyond_margins`). Two maps that agree
    only because effects fade with distance, or because some layers write more, score about zero
    on the second.

    The interval resamples target layers with the margins **held fixed**, so it leaves out what
    is not known about them and is too narrow, most of all on short networks. It is kept because
    recorded runs quote it. Use :func:`layer_dynamics.diagnostics.v11_margins.interval`.
    """
    x, y, source, target = (np.asarray(v) for v in (x, y, source, target))
    rest = np.stack([beyond_margins(v, source, target) for v in (x, y)], 1)
    layers, rng, draws = np.unique(target), np.random.default_rng(0), []
    rows = {t: np.flatnonzero(target == t) for t in layers}

    def corr(r):
        d = np.sqrt((r[:, 0] ** 2).sum() * (r[:, 1] ** 2).sum())
        return float((r[:, 0] * r[:, 1]).sum() / d) if d > 1e-9 else 0.0

    for _ in range(2000):
        draws.append(corr(rest[np.concatenate([rows[t] for t in rng.choice(layers,
                                                                           len(layers))])]))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"raw": float(stats.spearmanr(x, y)[0]), "adjusted": corr(rest),
            "ci_lo": float(lo), "ci_hi": float(hi), "n": len(x)}


# --- verdict rows ---------------------------------------------------------------------------
def elsewhere_verdict(cells: dict[str, dict]) -> str:
    """Z1: ``pooled`` and ``largest`` share of an update's variance set by other positions."""
    if all(c["pooled"] >= 0.02 or c["largest"] >= 0.1 for c in cells.values()):
        return "reads elsewhere"
    if all(c["pooled"] < 0.02 and c["largest"] < 0.1 for c in cells.values()):
        return "negligible"
    return "partial"


def tracking(raw: float, adjusted: float) -> str:
    """Z3, one score on one network."""
    if raw >= 0.6 and adjusted >= 0.4:
        return "tracks"
    return "does not track" if adjusted <= 0.2 else "partial"


def reference_verdict(cells: dict[str, dict[str, str]]) -> str:
    """Z3: ``cells[network][score]`` over the trained networks."""
    scores = set.intersection(*(set(c) for c in cells.values()))
    if any(all(c[s] == "tracks" for c in cells.values()) for s in scores):
        return "a score shows the routes"
    if all(v == "does not track" for c in cells.values() for v in c.values()):
        return "no score shows the routes"
    return "partial"


def blindness_verdict(cells: list[dict]) -> str:
    """Z4: per placement, the frozen gain, and what the tied and the untied re-inferred gaps
    move by when the signal is planted."""
    valid = [c for c in cells if c["frozen_gain"] >= 0.5 * c["share"]]
    if len(valid) < len(cells):
        return "control failed in some cells"
    ratios = [c[k] / c["frozen_gain"] for c in cells for k in ("tied_move", "untied_move")]
    if max(ratios) <= 0.2:
        return "blind wherever we planted"
    return "it depends on the signal"


def sublayer_verdict(mlp_kstar: np.ndarray, attn_kstar: np.ndarray) -> str:
    """Z5: k* per depth within templates."""
    one = float((np.asarray(mlp_kstar) == 1).mean())
    if one >= 0.8 and np.median(attn_kstar) >= 2:
        return "the split survives"
    return "raw updates only" if one <= 0.5 else "partial"


def recovered_verdict(share: dict[str, float]) -> str:
    """Z6: (two dictionaries − one) / (transcoder − one), per model."""
    if min(share.values()) >= 0.8:
        return "worth as much"
    return "not matched" if max(share.values()) <= 0.5 else "depends on the model"


def granger_verdict(cells: dict[str, dict]) -> str:
    """Z7: share of significant cells within templates, and after the exchange."""
    ok = all(c["within"] >= 0.95 and c["exchanged"] <= 0.05 for c in cells.values())
    return "holds within templates" if ok else "partial"
