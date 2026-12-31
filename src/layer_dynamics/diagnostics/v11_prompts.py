"""Intervals over distinct prompts, and two descriptions added after the thirteenth review
(``runs/v11-prompt-checks/memo.md``).

A group ablation removes each prompt's own strongest features. The candidate feature behind it
only picks the hundred prompts, and candidates pick many of the same ones, so they are no
independent units. Here every distinct prompt counts once and the prompts are resampled by answer,
and once more by template, as in the rest of the paper. The other functions say where an answer
stands among a template's training answers, and add up a write over token positions with a weight.
All are pure: the scripts and the tests both call them.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from layer_dynamics.diagnostics.bootstrap import cluster_ratio_ci


# --- distinct prompts ------------------------------------------------------------------------
def distinct_prompts(prompt: np.ndarray, *values: np.ndarray) -> tuple[np.ndarray, ...]:
    """Rows of the same prompt averaged: the prompts in order, then one array per input.

    A random control is drawn anew each time a prompt comes up, so its value for a prompt is the
    mean over the draws. The group's own ablation is the same every time.
    """
    ids, inv = np.unique(np.asarray(prompt), return_inverse=True)
    n = np.bincount(inv)
    return (ids, *(np.bincount(inv, np.asarray(v, float)) / n for v in values))


def over_prompts(value: np.ndarray, answers: np.ndarray, templates: np.ndarray) -> dict:
    """Mean over prompts with two 95% intervals: answers resampled, and templates resampled.
    ``side`` is above or below zero only if both exclude it."""
    one = np.ones(len(value))
    a, t = (cluster_ratio_ci(value, one, np.asarray(c).astype(str)) for c in (answers, templates))
    lo, hi = min(a["ci_lo"], t["ci_lo"]), max(a["ci_hi"], t["ci_hi"])
    return {"value": a["value"], "ci_lo": a["ci_lo"], "ci_hi": a["ci_hi"],
            "template_lo": t["ci_lo"], "template_hi": t["ci_hi"], "n_prompts": len(value),
            "answers": [a["n_clusters"], a["kish_n"]], "templates": [t["n_clusters"], t["kish_n"]],
            "side": "above" if lo > 0 else "below" if hi < 0 else "open"}


def first_size(sizes: list[int], drops: list[float], threshold: float = 0.20) -> int | None:
    """Smallest group whose mean drop reaches the threshold."""
    return next((k for k, d in zip(sizes, drops, strict=True) if d >= threshold), None)


# --- what a template gives -------------------------------------------------------------------
def rank_in_template(train_template, train_answer, template, answer) -> np.ndarray:
    """Place of each prompt's answer among the training answers of its own template, most frequent
    first and ties in alphabetical order; infinite where the template never had it."""
    seen: dict = {}
    for t, a in zip(train_template, train_answer, strict=True):
        seen.setdefault(t, Counter())[a] += 1
    order = {t: {a: i + 1 for i, a in enumerate(sorted(c, key=lambda a: (-c[a], a)))}
             for t, c in seen.items()}
    return np.array([order.get(t, {}).get(a, np.inf)
                     for t, a in zip(template, answer, strict=True)], float)


# --- writes exchanged at all positions -------------------------------------------------------
def weight_elsewhere(query: np.ndarray, size_query: np.ndarray, elsewhere: np.ndarray,
                     size_elsewhere: np.ndarray) -> float:
    """How much a unit of variance written at the other positions moves a later block, relative to
    one at the query token: the ratio of the median responses over the pairs of layers. It is read
    off the measured effects, so a size weighted with it describes them and predicts nothing."""
    return float(np.median(np.asarray(elsewhere) / size_elsewhere)
                 / np.median(np.asarray(query) / size_query))


# --- verdict rows ----------------------------------------------------------------------------
def equal_length_drop_verdict(shortened: dict, lengthened: dict) -> str:
    """FF1 (b): random features of the same activation minus the strongest hundred, lengths made
    equal in two ways."""
    s = {shortened["side"], lengthened["side"]}
    return "more at equal length" if s == {"above"} else "not separated at equal length"
