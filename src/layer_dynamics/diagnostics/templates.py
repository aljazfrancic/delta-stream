"""How much of a result is the prompt template? (v1.1 checks P, Q and R)

The CounterFact prompts are filled-in templates ("The mother tongue of {} is"), and the
updates are read at the last token, which every prompt of a template shares. A quantity
that is constant within a template is predictable from any other such quantity, so an AR
kernel or a cross-class comparison can score well without following an example through
depth. The helpers here split an update into its template mean and the rest, and rebuild
the data with each example's depths taken from *different* examples of its template.
"""

from __future__ import annotations

import numpy as np


def usable_templates(templates: np.ndarray, train: np.ndarray, test: np.ndarray, *,
                     min_train: int = 20, min_test: int = 5) -> np.ndarray:
    """Templates with enough examples on both sides of the split to estimate a mean and score."""
    templates = np.asarray(templates).astype(str)
    return np.array([t for t in np.unique(templates)
                     if (templates[train] == t).sum() >= min_train
                     and (templates[test] == t).sum() >= min_test])


def template_means(x: np.ndarray, templates: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Each row's template mean over the train rows; NaN where the template has none."""
    templates = np.asarray(templates).astype(str)
    out = np.full_like(x, np.nan)
    for t in np.unique(templates):
        rows = train[templates[train] == t]
        if len(rows):
            out[templates == t] = x[rows].mean(0)
    return out


def derange_within(x: np.ndarray, groups: np.ndarray, rows: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """At every depth, give each of ``rows`` the value of another row of its group.

    A fresh cyclic shift of a random order per group and depth, so no row keeps its own value
    (groups of one are left alone; callers drop them). What survives is exactly what the
    members of a group share.
    """
    groups = np.asarray(groups).astype(str)
    out = x.copy()
    for g in np.unique(groups[rows]):
        idx = rows[groups[rows] == g]
        for ell in range(x.shape[1]):
            order = rng.permutation(idx)
            out[order, ell] = x[np.roll(order, 1), ell]
    return out


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """Partition the distinct groups into folds of similar example counts (largest first)."""
    names, counts = np.unique(np.asarray(groups).astype(str), return_counts=True)
    rng = np.random.default_rng(seed)
    order = sorted(range(len(names)), key=lambda i: (-counts[i], rng.random()))
    folds, load = [[] for _ in range(n_folds)], np.zeros(n_folds)
    for i in order:
        best = np.flatnonzero(load == load.min())
        f = int(rng.choice(best))
        folds[f].append(names[i])
        load[f] += counts[i]
    return [np.array(f) for f in folds]


def kernel_ss(coef: np.ndarray, x: np.ndarray, fit_rows: np.ndarray, score_rows: np.ndarray,
              depths: list[int], k: int, basis: tuple[np.ndarray, np.ndarray],
              *, gain: bool = False) -> tuple[float, float]:
    """``(ss_res, ss_tot)`` of an AR(k) kernel on ``score_rows``, intercepts from ``fit_rows``.

    ``ss_tot`` is about the ``fit_rows`` mean, so 0 means "no better than the refitted
    intercept". ``gain`` also refits one scalar per depth on ``fit_rows``: a kernel that only
    has the wrong size then scores as if it had the right one.
    """
    mean, dirs = basis

    def design(rows, ell):
        return np.concatenate([(x[rows, ell - j] - mean) @ dirs.T for j in range(1, k + 1)], 1)

    res = tot = 0.0
    for ell in depths:
        xf, yf = design(fit_rows, ell), x[fit_rows, ell].astype(np.float64)
        xbar, ybar = xf.mean(0), yf.mean(0)
        pred = (design(score_rows, ell) - xbar) @ coef
        if gain:
            pf = (xf - xbar) @ coef
            pred = pred * float((pf * (yf - ybar)).sum() / max((pf * pf).sum(), 1e-30))
        y = x[score_rows, ell] - ybar
        res += float(((y - pred) ** 2).sum())
        tot += float((y ** 2).sum())
    return res, tot
