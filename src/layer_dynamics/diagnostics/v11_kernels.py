"""One autoregressive kernel per target layer beside one kernel for all layers (v1.1 check HH).

The registered H1 test fits a single kernel for every target layer. Its score therefore mixes two
things: how well an update is predicted by the one before it, and how alike the layers' maps are.
Two networks, or two parts of the same updates, can differ in it for either reason. The functions
here fit the map of each target layer (or of any block of layers) on its own, choose the ridge
penalty and the rank on held-out *training* rows, and return residual and total sums of squares
per test row and layer, from which every score, weighting and interval of the check follows.

All functions are pure: the scripts and the tests both call them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg

ALPHAS = np.logspace(-1.0, 8.0, 19)
RANKS = (16, 32, 64, 128, None)         # None: the full kernel
VAL_FRAC = 0.15
LEVEL = 0.05                            # differences in R² that the memo calls level
Basis = tuple[np.ndarray, np.ndarray] | None


@dataclass
class Kernels:
    """A fitted map per target layer, with what was chosen for its block."""

    coef: dict[int, np.ndarray]                       # layer -> [k·q, D]
    chosen: list[dict]                                # one row per block
    k: int = 1

    @property
    def layers(self) -> list[int]:
        return sorted(self.coef)


def one_per_layer(n_layers: int, k: int = 1) -> list[list[int]]:
    return [[ell] for ell in range(k, n_layers)]


def _design(x: np.ndarray, rows: np.ndarray, ell: int, k: int, basis: Basis) -> np.ndarray:
    """The ``k`` updates before layer ``ell``, on the input components if there is a basis."""
    lags = [x[rows, ell - j] for j in range(1, k + 1)]
    if basis is not None:
        lags = [(a - basis[0]) @ basis[1].T for a in lags]
    return np.concatenate(lags, axis=1).astype(np.float64)


def _centred(x: np.ndarray, rows: np.ndarray, ell: int, k: int, basis: Basis):
    """Design and target of layer ``ell`` on ``rows`` with their means: ``(p, y, p̄, ȳ)``."""
    p = _design(x, rows, ell, k, basis)
    y = x[rows, ell].astype(np.float64)
    pm, ym = p.mean(0), y.mean(0)
    return p - pm, y - ym, pm, ym


def _svd(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thin SVD; LAPACK's slower routine where the fast one does not converge."""
    try:
        return np.linalg.svd(a, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(a, full_matrices=False, lapack_driver="gesvd")


def _truncate(coef: np.ndarray, rank: int | None) -> np.ndarray:
    if rank is None or rank >= min(coef.shape):
        return coef
    u, s, vt = _svd(coef)
    return (u[:, :rank] * s[:rank]) @ vt[:rank]


def fit_kernels(x: np.ndarray, rows: np.ndarray, basis: Basis, blocks: list[list[int]], *,
                k: int = 1, alphas: np.ndarray = ALPHAS, ranks: tuple = RANKS,
                val_frac: float = VAL_FRAC, seed: int = 0) -> Kernels:
    """One ridge kernel per block of target layers, with an intercept per layer.

    ``blocks=[[1, 2, …]]`` is one kernel for all layers, ``one_per_layer(L)`` one for each. The
    penalty and then the rank are those with the smallest error on a random ``val_frac`` of
    ``rows``; the kernel is then fitted on all of ``rows``. No test row is passed in.
    """
    order = np.random.default_rng(seed).permutation(len(rows))
    n_val = max(1, int(round(val_frac * len(rows))))
    val, fit = rows[order[:n_val]], rows[order[n_val:]]
    out = Kernels({}, [], k)
    for block in blocks:
        def moments(use, block=block):
            gram = cross = 0.0
            means = {}
            for ell in block:
                p, y, pm, ym = _centred(x, use, ell, k, basis)
                gram, cross, means[ell] = gram + p.T @ p, cross + p.T @ y, (pm, ym)
            w, v = np.linalg.eigh(gram)
            return np.maximum(w, 0.0), v, v.T @ cross, means

        w, v, b, means = moments(fit)
        held = []
        for ell in block:
            pm, ym = means[ell]
            held.append((_design(x, val, ell, k, basis) - pm,
                         x[val, ell].astype(np.float64) - ym))

        def error(coef, held=held):
            return sum(float(((y - p @ coef) ** 2).sum()) for p, y in held)

        errors = [error(v @ (b / (w + a)[:, None])) for a in alphas]
        alpha = float(alphas[int(np.argmin(errors))])
        full = v @ (b / (w + alpha)[:, None])
        u, s, vt = _svd(full)
        size = {r: len(s) if r is None else min(r, len(s)) for r in ranks}
        errors = {r: error((u[:, :n] * s[:n]) @ vt[:n]) for r, n in size.items()}
        rank = min(ranks, key=errors.get)
        w, v, b, _ = moments(rows)
        coef = _truncate(v @ (b / (w + alpha)[:, None]), rank)
        out.coef |= {ell: coef for ell in block}
        out.chosen.append({"layers": list(block), "alpha": alpha, "rank": rank})
    return out


def shared(coef: np.ndarray, layers: list[int], k: int = 1) -> Kernels:
    """An already fitted kernel used at every one of ``layers``."""
    return Kernels({ell: coef for ell in layers}, [], k)


def layer_ss(kernels: Kernels, x: np.ndarray, fit_rows: np.ndarray, test_rows: np.ndarray,
             basis: Basis, *, gain: bool = False, dirs: np.ndarray | None = None
             ) -> tuple[np.ndarray, np.ndarray]:
    """``(residual, total)`` sums of squares ``[test row, layer]``; intercepts from ``fit_rows``.

    ``gain`` also refits one scalar per layer on ``fit_rows``. ``dirs`` (``[m, D]``, orthonormal)
    counts only the part of target and residual inside that subspace.
    """
    res, tot = (np.zeros((len(test_rows), len(kernels.coef))) for _ in range(2))
    for i, ell in enumerate(kernels.layers):
        p, y, pm, ym = _centred(x, fit_rows, ell, kernels.k, basis)
        coef = kernels.coef[ell]
        t = x[test_rows, ell].astype(np.float64) - ym
        pred = (_design(x, test_rows, ell, kernels.k, basis) - pm) @ coef
        if gain:
            f = p @ coef
            pred = pred * float((f * y).sum() / max(float((f * f).sum()), 1e-30))
        r = t - pred
        if dirs is not None:
            r, t = r @ dirs.T, t @ dirs.T
        res[:, i], tot[:, i] = (r ** 2).sum(1), (t ** 2).sum(1)
    return res, tot


# --- scores and intervals --------------------------------------------------------------------
def shares(explained: np.ndarray, reference: np.ndarray, whole: np.ndarray) -> dict:
    """The three measures of the memo from sums (or means) of squares ``[..., layer]``.

    ``explained`` is total minus residual of the part under study, ``reference`` the variance of
    that part, ``whole`` that of the updates themselves (about each layer's mean).
    """
    return {"of its own variance": explained.sum(-1) / reference.sum(-1),
            "of all variance": explained.sum(-1) / whole.sum(-1),
            "layers equal": (explained / reference).mean(-1)}


def resample(clusters: np.ndarray, *, n_boot: int = 10_000, seed: int = 0):
    """``f(a) -> [n_boot, layer]``: sums of a ``[row, layer]`` array over resampled clusters."""
    names, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    n = len(names)
    weight = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)

    def sums(a: np.ndarray) -> np.ndarray:
        c = np.zeros((n, a.shape[1]))
        np.add.at(c, inv, a)
        return weight @ c

    return sums


def measured(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
             clusters: dict[str, np.ndarray], *, n_boot: int = 10_000) -> dict:
    """The three measures of one fit, or of the first minus the second, with 95% intervals.

    ``parts`` holds one or two ``(explained, reference, whole)`` triples of ``[row, layer]``
    arrays on the same rows; ``clusters`` names the labels to resample (answers, templates).
    """
    def diff(rows):
        a = [shares(*p) for p in rows]
        return a[0] if len(a) == 1 else {m: a[0][m] - a[1][m] for m in a[0]}

    point = diff([[v.sum(0) for v in p] for p in parts])
    out = {m: {"value": float(v)} for m, v in point.items()}
    for name, labels in clusters.items():
        sums = resample(labels, n_boot=n_boot)
        boot = diff([[sums(v) for v in p] for p in parts])
        for m, v in boot.items():
            lo, hi = np.quantile(v, [0.025, 0.975])
            out[m][name] = [float(lo), float(hi)]
    for cell in out.values():
        cell["row"] = row([cell[c] for c in clusters])
    return out


def row(intervals: list[list[float]], level: float = LEVEL) -> str:
    """``level`` if all intervals lie within ±``level``; else ``above`` or ``below`` zero if all
    of them exclude it on that side; else ``open``."""
    lo, hi = min(i[0] for i in intervals), max(i[1] for i in intervals)
    if -level <= lo and hi <= level:
        return "level"
    return "above" if lo > 0 else "below" if hi < 0 else "open"


def learned(rows: list[str]) -> str:
    """HH1 to HH3: what the paper may say from the rows of trained minus untrained."""
    kinds = set(rows)
    if kinds == {"above"}:
        return "learned"
    if "above" in kinds:
        return "depends on estimator, measure or network"
    return "not ahead when trained"
