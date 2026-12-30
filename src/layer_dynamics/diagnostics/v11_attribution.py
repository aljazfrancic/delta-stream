"""Helpers and verdict rows of the v1.1 checks Y1–Y9 (``runs/v11-attribution-checks/memo.md``).

Every threshold is fixed in the memo, committed before any of the checks ran. The verdict
functions are pure: the summary script and the tests both call them.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import stats

# --- dual ridge (Y1, Y6) --------------------------------------------------------------------
PENALTIES = 10.0 ** np.arange(-5, 2.01, 0.5)     # relative to the mean eigenvalue of the Gram
MIX = (0.1, 0.3, 1.0, 3.0)                       # weight of the second block of predictors


def gram(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``[n, n]`` Gram matrix of ``x``, centred and scaled to unit mean diagonal on ``rows``."""
    x = x[:, x.any(0)].astype(np.float32)
    if x.shape[1] == 0:
        return np.zeros((len(x), len(x)))
    x = x - x[rows].mean(0)
    k = (x @ x.T).astype(np.float64)
    return k / np.diag(k)[rows].mean()


def dual_ridge(k: np.ndarray, y: np.ndarray, fit: np.ndarray, ev: np.ndarray,
               penalties) -> list[np.ndarray]:
    """Predictions on ``ev`` of ridge with an intercept fit on ``fit``, one per penalty."""
    mean = y[fit].mean(0)
    w, v = np.linalg.eigh(k[np.ix_(fit, fit)])
    w = np.maximum(w, 0.0)
    coef, cross, scale = v.T @ (y[fit] - mean), k[np.ix_(ev, fit)] @ v, w.mean()
    return [mean + (cross / (w + p * scale)) @ coef for p in penalties]


def ridge_predict(blocks: list[np.ndarray], y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                  n_val: int) -> np.ndarray:
    """Test predictions from one block of predictors, or two with a weight on the second.

    Penalty and weight are chosen on the first ``n_val`` training rows, then refit on all.
    ``blocks`` are :func:`gram` matrices; an all-zero one is ignored.
    """
    y = y.astype(np.float64)
    blocks = [b for b in blocks if b.any()]
    if not blocks:
        return np.tile(y[tr].mean(0), (len(te), 1))
    val, fit = tr[:n_val], tr[n_val:]
    kernels = blocks[:1] if len(blocks) == 1 else [blocks[0] + m * blocks[1] for m in MIX]
    err = np.array([[((y[val] - p) ** 2).sum() for p in dual_ridge(k, y, fit, val, PENALTIES)]
                    for k in kernels])
    i, j = np.unravel_index(int(err.argmin()), err.shape)
    return dual_ridge(kernels[i], y, tr, te, [PENALTIES[j]])[0]


# --- data edits (Y4, Y7) --------------------------------------------------------------------
def scramble_depths(u: torch.Tensor, delta: torch.Tensor, parts: list[np.ndarray], seed: int
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute examples within each part, independently per depth, ``(u_ℓ, Δ_ℓ)`` together."""
    u, delta = u.clone(), delta.clone()
    rng = np.random.default_rng(seed)
    for ell in range(u.shape[1]):
        for rows in parts:
            src = rng.permutation(rows)
            u[rows, ell], delta[rows, ell] = u[src, ell], delta[src, ell]
    return u, delta


def _top_scores(x: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """Top-``k`` principal scores of ``x`` (directions and scale from ``rows``), unit variance."""
    x = x[:, x.any(0)].astype(np.float64)
    x = x - x[rows].mean(0)
    _, v = np.linalg.eigh(x[rows].T @ x[rows])
    s = x @ v[:, ::-1][:, :k]
    return s / s[rows].std(0)


def plant_signal(u: torch.Tensor, delta: torch.Tensor, train: np.ndarray, share: float, *,
                 k: int = 8, decay: float = 0.5, offset: int = 0
                 ) -> tuple[torch.Tensor, list[int]]:
    """Add to every update a signal that depends on *earlier* layers' codes only (check Y7).

    ``z_{ℓ+1} = decay·z_ℓ + (top-k principal scores of u_ℓ)``, written into the top-``k``
    principal directions of ``Δ_ℓ`` and scaled so that it is ``share`` of the new update
    variance on ``train`` (exact if it is uncorrelated with ``Δ_ℓ``, as on scrambled depths).
    ``offset`` skips that many principal directions of ``Δ_ℓ`` first (check Z4).
    Returns the new updates and the layers that carry a signal.
    """
    un, dn = u.numpy(), delta.numpy().astype(np.float64).copy()
    z, planted = np.zeros((len(un), k)), []
    for ell in range(dn.shape[1]):
        if z.any():
            d = dn[train, ell] - dn[train, ell].mean(0)
            _, v = np.linalg.eigh(d.T @ d)
            s = z @ v[:, ::-1][:, offset:offset + k].T
            size = share / (1 - share) * (d ** 2).sum() / ((s[train] - s[train].mean(0)) ** 2).sum()
            dn[:, ell] += np.sqrt(size) * s
            planted.append(ell)
        z = decay * z
        if un[:, ell].any():
            z = z + _top_scores(un[:, ell], train, k)
    return torch.from_numpy(dn.astype(np.float32)), planted


def simulate_shared_kernel(x: np.ndarray, coef: np.ndarray, k: int,
                           basis: tuple[np.ndarray, np.ndarray], parts: list[np.ndarray],
                           seed: int) -> np.ndarray:
    """Updates in which H2 is true (check Y4): one AR(k) kernel at every depth ``ℓ ≥ k``.

    ``x[N, L, D]`` supplies the first ``k`` depths and, at each later one, the kernel's own
    residual, given to another row of the same part. ``coef`` maps the ``k`` lagged updates
    in ``basis`` coordinates to an update; depth means come from the first part.
    """
    mean, dirs = basis
    mu = x[parts[0]].mean(0)

    def step(y, ell):
        lags = [(y[:, ell - j] - mu[ell - j]) @ dirs.T for j in range(1, k + 1)]
        return mu[ell] + np.concatenate(lags, axis=1) @ coef

    rng = np.random.default_rng(seed)
    resid = {ell: x[:, ell] - step(x, ell) for ell in range(k, x.shape[1])}
    out = x.copy()
    for ell, e in resid.items():
        src = np.arange(len(x))
        for rows in parts:
            src[rows] = rng.permutation(rows)
        out[:, ell] = step(out, ell) + e[src]
    return out


# --- verdict rows ---------------------------------------------------------------------------
def t_interval(x, level: float = 0.95) -> dict:
    x = np.asarray(x, dtype=np.float64)
    half = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "ci_lo": float(x.mean() - half),
            "ci_hi": float(x.mean() + half), "n": len(x)}


def earlier_codes_verdict(same_layer_share: list[float], given_state_share: list[float]) -> str:
    """Y1: second dictionary's gain over all earlier layers' gain, per pair of dictionaries;
    what earlier codes add to the state over what they add to the codes, per store."""
    if min(same_layer_share) >= 0.8 and max(given_state_share) <= 0.2:
        return "more of the input, not other layers"
    if max(same_layer_share) <= 0.5:
        return "other layers add"
    return "partial"


def second_look_verdict(fits: dict[str, dict]) -> str:
    """Y2: transcoder − two-dictionary per-layer decoder, :func:`t_interval` per model."""
    if all(f["mean"] <= 0.01 for f in fits.values()):
        return "matched by a second look at the same layer"
    if all(f["mean"] > 0.01 and f["ci_lo"] > 0 for f in fits.values()):
        return "its cross-layer terms add beyond it"
    return "partial"


def equal_size_verdict(fits: dict[str, dict]) -> str:
    """Y3: transcoder − per-layer decoder of its size, :func:`t_interval` per model."""
    return "ahead at equal size" if all(f["ci_lo"] > 0 for f in fits.values()) else "not separated"


def h2_control_verdict(untrained_off: dict[str, list[float]], planted_off: list[float]) -> str:
    """Y4: off-diagonal cells of the cross-band table."""
    if min(planted_off) <= 0:
        return "test uninformative"
    if all(max(c) < 0 for c in untrained_off.values()):
        return "the default for independently drawn layers"
    if any(np.mean(c) >= 0 for c in untrained_off.values()):
        return "needs training"
    return "partial"


def shared_by_answer_verdict(retention: list[float]) -> str:
    """Y5: within-template AR(1) kept when depths come from the same template and answer."""
    if min(retention) >= 0.8:
        return "shared by answer"
    return "individual" if max(retention) <= 0.5 else "partial"


def observation_verdict(cells: dict[str, dict]) -> str:
    """Y6: ``share_of_depths`` where v_ℓ reaches 0.95 of the best lag fit; ``lags_add``."""
    ok = all(c["share_of_depths"] >= 0.8 and c["lags_add"] <= 0.02 for c in cells.values())
    return "a partial view of the state" if ok else "both facts are given"


def positive_control_verdict(frozen_gain: float, reinferred_gain: float, share: float) -> str:
    """Y7: tied SSM − per-layer decoder on planted data, frozen and re-inferred codes."""
    if frozen_gain < 0.5 * share:
        return "control failed"
    ratio = reinferred_gain / frozen_gain
    if ratio <= 0.2:
        return "the score is blind"
    return "the score has power" if ratio >= 0.5 else "partial"


def firing_rate_verdict(l1: float, topk: float) -> str:
    """Y8: match@0.7 of latents that fire on 2–60% of prompts."""
    if l1 - topk >= 0.5:
        return "not a matter of always-on latents"
    return "confounded with firing rate" if l1 - topk <= 0.2 else "partial"


def varying_screen_verdict(drops: list[float], threshold: float = 0.20) -> str:
    """Y9: mean drops of the features that differ between prompts."""
    return "overturned" if max(drops) >= threshold else "extends to features that vary"
