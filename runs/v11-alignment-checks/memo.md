# v1.1 post-hoc checks AA1–AA6 — is the comparison with distance fair, and what do the transcoder's numbers depend on?

**Models:** Pythia-410m-deduped (L=24) and GPT-2-small (L=12); for the maps also Pythia-160m-deduped (L=12) and the
12-layer prefix of Qwen2-0.5B that its public dictionaries cover. Query-position residuals, the recorded stores.
**Status:** design, statistics and verdict rows **frozen 2026-12-30, before any run named here
exists**. Everything is **post hoc** relative to the pre-registered protocol (`docs/`, untouched) and to
paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

An eighth whole-paper review (our own, reviewer-2 reading, 12 findings) found that two headline sentences of the last round do not follow from its numbers:

1. "No score agrees with the direct effects as well as distance does." The codes of layer j describe the state **before** block j writes, and check Z3
   set what a decoder takes from them beside what block j wrote. On the Pythia models layer 0 has no codes at all, so every pair with source 0 scores zero
   by construction. Z3's memo named the comparison with block j − 1; the paper gives it in an appendix, without the value of distance on the same pairs.
2. "How much of the transcoder's lead a second dictionary recovers depends on the model" (133% and 61%). Model and pair of dictionaries were never varied apart.

Four more need runs: the maps come from one fit each; the lead at equal size was measured on one random split, at a penalty chosen on the test prompts;
the intervals on new templates resample answers and not templates; and every R² is pooled, so layers with large updates decide it.
The other findings are about text.

## What was already known when this was frozen

Computed by the review from saved tables. **These cells are not blind**, and a row that they decide says so.

- **AA1.** One fit per map. Rank correlation with the direct effect after alignment, against distance on the same pairs: 410m CLT 0.858 against 0.791
  (difference [+0.03, +0.11]), SSM 0.703 (behind); GPT-2-small CLT 0.870 against 0.886 ([−0.07, +0.01]), SSM 0.797 (behind). Beyond source, target and distance: CLT −0.06 and
  +0.08, SSM −0.09 and +0.14. Untrained 410m: CLT 0.886 against 0.796. **"No more than distance" is therefore already excluded for the CLT, and "more than distance" for the SSM.**
- **AA3.** Recorded split only: share recovered 1.33 [1.22, 1.50] and 0.61 [0.44, 0.78], answers resampled.
- **AA4.** Ridge regressions: a second dictionary over all earlier layers 0.78 and 0.82 on 410m (the two orders), 0.84 and 1.55 on GPT-2-small. From recorded fits
  with an L1 dictionary that had seen the test prompts, the share on 410m with the order turned round is 1.04.
- **AA5.** Recorded split, templates resampled: CLT − one dictionary [−0.013, +0.020], CLT − two dictionaries [−0.065, −0.013]. **The second part is decided: it stands.**
- **AA6.** Shares of the update variance: blocks 17–23 hold 60% on 410m, the last two 64% on GPT-2-small. Per-layer gains of the ridge regressions, not of any fit.
- **AA7.** Sums of direct effects over sources: up to 3.9 on 410m.

**Not seen:** Pythia-160m and Qwen2 in any form (no direct effects exist for them); any second fit of a map; the lead on other splits and at penalties chosen without the test prompts; GPT-2-small
with the dictionaries turned round; either arm with both dictionaries and a cross-layer path; per-layer leads of the fits; other template splits.

A smoke pass ran every script once with two epochs. Only exit codes were looked at, with one exception: the gate that compares the network with the stored states stopped Pythia-160m
(largest relative distance 3.1e-3, limit 1e-3). The cause is rounding: the median distance is 3e-6, one or two prompts exceed 1e-3 and only at the last state, a float64 pass is as far from a float32
rerun as from the store, and the error is at most 1e-7 of the variance of any update. The limit for this network is therefore 5e-3. For Qwen2 it is 2e-2, because its store was written from a half-precision model. No effect, map or fit was read.

## Checks

Every row needs all of its cells; anything else is the row that says so. Thresholds are in `layer_dynamics.diagnostics.v11_alignment`.
Fits use the exact bias and take the learning rate to zero. Correlations are rank correlations over pairs of layers; their intervals resample target layers (4,000 draws).

### AA1 — the scores against the write their codes can see

What the CLT and the SSM take from the codes of layer j is set beside the direct effect of block **j − 1**, the last write those codes contain. `distance` is scored on the same pairs. Each map is the mean
of three fits (three initialisations, one split, rank 32, recorded penalties: CLT 3 / SSM 1 on the Pythia models, 3 / 3 on GPT-2-small, 0.3 / 0.3 on Qwen2). Direct effects for Pythia-160m and Qwen2 are measured as in Z3.
A score is **ahead** of distance on a network if the interval of the difference lies above zero, **behind** if below, else **level**.

| Row, per score | Criterion | Consequence |
|---|---|---|
| **more than distance** | ahead on all four networks | The paper says that the score agrees with the network better than distance. |
| **depends on the network** | ahead on some | The paper names them, and says "as well as distance" for those that are level. |
| **no more than distance** | ahead on none | The bold sentence may stay for this score, with the aligned numbers. |

Second part, agreement beyond source, target and distance (statistic of Z3): **finds the routes** ≥ 0.4 on all four, **nothing beyond distance** ≤ 0.2 on all four, else **partial**.

**Said regardless:** "no score agrees as well as distance" leaves the abstract, the introduction, the contributions, §6.5, the discussion, the conclusion and Fig. 19 as a general sentence. The aligned comparison is the main one, the old one is reported beside it, and the paper says why it was wrong.
Described, no row: single fits; total effects and exchanges at all positions as the reference; the old alignment with and without source 0; the two regression scores.

### AA2 — is a map a property of the score, or of one fit?

Agreement of the three fits of each map with one another (mean over the three pairs of fits), beyond source, target and distance, on the pairs of AA1.

| Row, per score | Criterion | Consequence |
|---|---|---|
| **pinned down** | ≥ 0.6 on all four networks | A low agreement beyond distance is a statement about the score. |
| **not pinned down** | ≤ 0.3 on all four | The paper says that the fit does not determine this part of the map, and that its disagreement with the network shows nothing. |
| **partial** | anything else | Said per network. |

### AA3 — the lead at equal size on other splits, at penalties the test prompts did not choose

410m and GPT-2-small. The penalty of each arm is chosen on 15% of the training prompts of the recorded split, then the arm is fitted on all training prompts. Two more random splits use those penalties, same initial weights.

| Row | Criterion | Consequence |
|---|---|---|
| **holds over splits** | CLT − per-layer decoder of its size has an answer-clustered interval above zero on all three splits, on both models | "Ahead at equal size" stays, with the spread over splits in place of the one over initialisations. |
| **not over splits** | anything else | The abstract and the contributions drop it as a result about the models. |

Described: the share a second dictionary recovers, with an interval, on the recorded split and on a second one (its L1 dictionary trained without that split's test prompts).
The ranks stay those of the recorded split; the summary lists the parameter counts, which depend on how many latents of the new dictionary are alive.

### AA4 — the model or the pair of dictionaries?

(a) The same two dictionaries with their roles exchanged: the CLT and the one-dictionary decoder read the L1 dictionary, the public one comes second. The decoder over both is the same fit in either order.

| Row | Criterion | Consequence |
|---|---|---|
| **the model** | both shares of one model lie above both of the other | "Depends on the model" stays. |
| **the order of the dictionaries** | at least one model has its two shares on different sides of 0.8, and the row above does not hold | "Depends on the model" leaves the paper; it says that the share depends on which dictionary comes second. |
| **neither** | anything else | The paper gives the four numbers and no reason. |

(b) Do a second dictionary and the earlier layers supply **the same** thing? Both arms read both dictionaries; the per-layer decoder has the CLT's size. Kept = this lead over the lead with one dictionary.

| Row | Criterion | Consequence |
|---|---|---|
| **the same information** | ≤ 0.5 on both models | "Mostly a better description of the layer's own input" is supported by the fits themselves. |
| **other information** | ≥ 0.8 on both | That reading is withdrawn for the transcoder and rests on the ridge regressions alone. |
| **partial** | anything else | Both numbers, no general sentence. |

### AA5 — new templates, with templates as the unit

Two more template-disjoint splits of 410m (penalties of the recorded one). CLT − per-layer decoder of its size, pooled over the three splits, templates resampled.
**Holds on new templates** if the interval lies above zero, else **not shown on new templates**. The two-dictionary decoder's lead (recorded split) stands if its interval excludes zero with templates resampled.
**Said regardless:** every interval on a template-disjoint split in the paper resamples templates.

### AA6 — is the lead there when every layer counts the same?

From the fits of AA3 on the recorded split: the lead in each layer's own R², averaged over the layers that have codes (answers resampled), and the share of such layers in which it is positive.

| Row | Criterion | Consequence |
|---|---|---|
| **throughout the stack** | average above zero on both models, and positive in ≥ 75% of layers on both | Said, with the weights of the layers. |
| **carried by high-variance layers** | the average's interval includes zero or lies below it on either | The pooled lead is scoped to those layers wherever it is quoted. |
| **partial** | anything else | Both numbers. |

### AA7 — no row

The direct effects of single sources on one target are not shares of its variance: the estimator would need independent inputs, and the writes are not independent (H1). The paper gives the sums, calls them sensitivities to an exchange, and drops "share".

## Reproduction gate

Direct effects are only used if the network reproduces the stored states (limits above). The six fits on the recorded split repeat recorded ones wherever the validation prompts choose the recorded penalty. They must then agree to 2e-3 in held-out R² (GPT-2-small runs on the CPU here and ran on the GPU before).

## Running

`V11_DATE=2026-12-30 scripts/run_v11_alignment_checks.sh gpu` and `... cpu`, side by side; then `scripts/v11_alignment_summary.py`.
