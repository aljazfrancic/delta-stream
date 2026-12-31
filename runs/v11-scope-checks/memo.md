# v1.1 post-hoc checks DD1–DD2 — what a removed group is, and the dictionary that has not seen the test prompts

**Models:** Pythia-410m-deduped for both checks; the four of check AA1 for the sizes at all positions.
**Status:** the two rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

An eleventh whole-paper review (our own, reviewer-2 reading, 11 findings) made two larger points.

1. "Beyond sizes and distance no score agrees with the effects" was measured for the write exchanged **at the query token**. Many sentences left that out, and three values with the write exchanged at **all** positions go against the unscoped version. This is a matter of wording and of reporting recorded values. We compute the sizes at all positions, which the paper needed and did not have.
2. Version 1.0 reported a control that v1.1 does not: random features of the same **total activation** as the co-firing group. It left the text on 2026-12-29 (`8af365c`) without a note, although it was run again on the corrected fits. We then compared version 1.0's paper with today's for other results that went the same way. Two more did, and they are taken up here: how specific the group ablation is, class by class, and the L1 dictionary trained without the test prompts.

## What was already known when this was frozen

None of the following is blind. It enters the paper as description, marked as added after a review, and no row below is decided by it.

- **Same total activation, size 100** (`runs/2026-12-22-v11f-group-{mlsae,l1}`): MLSAE +0.195 against +0.063 for the co-firing group, L1 +0.258 against +0.256, both at the examples' clean probability. On average 769 and 1,184 features are removed.
- **Specificity, size 100, per candidate** (same tables): over the MLSAE the groups of three of the eight candidates, all organization features, lower the other classes' answers more than the example's own (own +0.15, +0.16, +0.09 nats, others +0.25, +0.32, +0.39). Over L1 all eight are specific.
- **L1 dictionary without the test prompts**, on the uncorrected fit of 2026-07-03: gaps +0.037 to +0.070 over the penalties, refits reproduce every direction. The dictionary itself was trained again on 2026-12-30 for check Z6 and used there as a second dictionary only.
- **All positions**, from the recorded maps of Pythia-410m: beyond source, target and distance one lag +0.65, "R² added to others" +0.52, both with both intervals above zero; the CLT +0.23, open; the untrained copy −0.18 and −0.43. One lag without any one layer 0.54 to 0.67. Beyond sizes and distance one lag −0.09.
- **Sizes at all positions**, computed by the review in scratch code for the four networks: the CLT stays at +0.40 to +0.57 on Pythia-410m, whichever way they enter; with the share of variance that a target block reads from other positions out as well +0.25, open.

**Not seen by anybody, as far as we know:** the length of the vectors that the two groups remove and how many features they share; own and other answers' log-probabilities under a random direction or a group of the same activation; the gaps and the refits over the train-only L1 dictionary with the corrected bias.

## Checks

### DD1 — is a co-firing group more specific than what it is compared with, and is the group of the same activation a larger perturbation?

`scripts/phase4_distributed.py` runs once more per dictionary with the recorded settings (eight candidates, 100 examples each, sizes 1 to 300, same seeds) and now also records, at size 100: own and other-class log-probabilities under the isotropic direction and under the same-activation group; the length of each removed vector (root of the squared norm summed over layers, mean over examples); the share of the co-firing features that the random draw contains; and the share of an example's total activation that the co-firing group holds, at every size.

**(a) Specificity.** `s` = fall of the own answer's log-probability minus that of the other classes' answers. Statistic: `s` of the co-firing group minus `s` of the isotropic direction of the same length, t interval over the eight candidates, per dictionary.

| Row | Criterion | Consequence |
|---|---|---|
| **more specific than a random direction** | above zero over both dictionaries | §6.6 says so, with the count of candidates for which the group is specific at all |
| **depends on the dictionary** | above zero over one | named |
| **not more specific** | above zero over neither | the sentence that the groups are answer-specific goes |

**(b) Length.** If the same-activation group removes a vector more than 10% longer than the co-firing group's, over a dictionary, the paper says that length can account for its larger effect there. If not, the paper says that it does not.

A group of the same activation cannot be a test where the co-firing group holds most of the activation, since the draw then has to take most of the same features. The paper reports the shares, and draws nothing from sizes at which the draw contains more than half of the co-firing features.

**Gate:** all drops recorded on 2026-12-22 are repeated to 2e-3.

### DD2 — does the L1 result need a dictionary that has seen the test prompts?

The trained L1 dictionary behind the second row block of the gap table was fit on all 1,555 prompts, the 311 test prompts among them. Now the same three models (rank-32 SSM, rank-32 and rank-64 per-layer decoder), corrected bias, recorded split, over the L1 dictionary trained on the 1,244 training prompts only. Two more SSM refits on the same split for the stability number.

| Row | Criterion | Consequence |
|---|---|---|
| **repeats** | equal rank: interval (answers resampled) above zero; equal parameters: interval not above zero; match@0.7 of the three refits at least 0.9 | the paper says that both L1 results hold without the test prompts, and gives the numbers |
| **differs** | anything else | the part that differs is reported next to the headline, and the headline is limited accordingly |

## Described, no row

- Sizes of the writes at the query token and at all other positions, four networks, on the prompt pairs of the effects. Agreement of the four scores with the all-positions effects when these sizes are taken out, in four ways (source at the query and elsewhere with a weight each; summed; source and target both; and with the share of variance that the target reads from other positions). **Gate:** the query-token sizes equal the recorded ones to 1e-4.
- For the all-positions effects beyond source, target and distance: both intervals for all scores and networks, one lag without any one layer and on subsets of pairs, the untrained copy, and how much of the variance of the effects' ranks is left.
- How many prompts answer with only the first piece of the object's name, per network; how many candidates each network answers; whether the 1,000 prompts of Pythia-70m are answered correctly.
- The two groups at size 100 beside each other, with the t interval of their difference, from the recorded tables.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_scope_checks.sh` (one lane, under an hour; ends with `scripts/v11_scope_summary.py`).

## Correction to the runner, 2026-12-31, before the refit numbers exist

The three fits of DD2 are done and their gaps are known (seed 0: +0.0391 at equal rank, -0.0049 at equal parameters). The step that compares the refits stopped with an error: `v11_gauge_corrected.py`
ranks latents by default with the codes of the MLSAE fit, and those are not this dictionary's latents. No refit number was computed. The runner now writes this dictionary's codes first (`phase4_checkpoint.py`, the step
that wrote them for the other dictionaries) and passes them on. The statistic stays as frozen: the 200 heaviest features in that script's ranking, three refits, 0.9. That ranking adds up slots of different layers
(check Y8), so `v11_refit_strata.py` runs beside it and gives the same number for (layer, latent) pairs, for 100 and for 200, which is what the paper's stability table has.

## Results — 2026-12-31

Runs `2026-12-31-v11n-{positions-*,group-*,l1-unseen-*,summary}`; every number below is in `v11n-summary/tables/summary.json` unless another file is named.

| Check | Values | Row |
|---|---|---|
| DD1 (a) | specificity of the co-firing group minus that of the isotropic direction, nats: MLSAE +0.28 [−0.50, +1.05], L1 +5.30 [+3.88, +6.72] | **depends on the dictionary** (L1) |
| DD1 (b) | length of the vector removed by the same-activation group over the co-firing group's: MLSAE 1.17 [1.15, 1.20], L1 1.08 [1.06, 1.10] | longer over the MLSAE, so length can account for its larger effect there; not longer over L1 |
| DD2 | equal rank +0.0391 [+0.0336, +0.0461], equal parameters −0.0049 [−0.0059, −0.0042], match@0.7 0.967 | **repeats** |

Both gates hold: all drops of 2026-12-22 repeat exactly, and the query-token sizes equal the recorded ones.

**DD1, the numbers behind the rows.** Specificity (own answer's fall minus the others'): co-firing 1.16 [−0.10, 2.43] and 8.20 [5.87, 10.53], isotropic 0.89 [0.38, 1.39] and 2.90 [1.82, 3.97], same activation 3.49 [1.57, 5.41] and 10.88 [9.37, 12.40]
(MLSAE, L1). The draw takes 769 of 1,662 and 1,184 of 1,325 active features. It contains 47% and **91%** of the co-firing hundred, so by the guard above **the L1 half of the control is no test**: version 1.0 and the review read +0.258 against +0.256 as "no more than
random features", and it is mostly the same features. The co-firing groups hold 46% and 90% of the activation at 100 features and 81% and 98% at 300, so the groups that reach the threshold are most of the code. No control of this kind is possible for them.

**DD2.** Over the dictionary that has seen all prompts the same numbers are +0.0404, −0.0051 and 0.96. Over (layer, latent) pairs match@0.7 is 0.95 for the 100 heaviest and 0.97 for the 200 heaviest (`v11n-l1-unseen-strata`); recorded 0.95 and 0.97.

### Described, no row

- **Writes at all positions.** Summed over the other positions the writes vary 24, 36, 23 and 50 times as much as at the query token (median block; 410m, GPT-2-small, 160m, Qwen2). On 410m the CLT's agreement with the all-positions effects is +0.49 with the query-token sizes and distance out; with the source at the query and elsewhere +0.43 [+0.14, +0.65],
  summed +0.57 [+0.42, +0.68], source and target both +0.40 [+0.08, +0.64], and with what the target reads elsewhere in place of its size there +0.25 [−0.03, +0.49]. Only the summed version passes both intervals. **The explanation in the paper, that the sizes at other positions were missing, does not hold.**
- **Beyond source, target and distance**, all positions, 410m: one lag +0.65 [+0.39, +0.81] / [+0.26, +0.86], added R² +0.52 [+0.37, +0.65] / [+0.07, +0.80]. Of the 64 values of that kind (four scores, four references, four networks) these two pass both intervals. One lag keeps 0.54 or more without any one layer,
  +0.55 without source 0, +0.57 and +0.46 on pairs at least two and three apart, +0.30 (open) on targets below 17. The added R² is at +0.33 without source 0 and +0.30 on pairs at least two apart, both open. Untrained −0.18 and −0.43. Beyond sizes and distance one lag is at +0.07 to +0.39 in the four ways and never passes, the added R² at +0.40 to +0.53 and passes in three.
- **12-layer networks:** no value at all positions passes both intervals, in any way of taking the sizes out.
- **Variance of the ranked effects left:** query token 2–4% (sizes, distance) and 0.3–0.7% (margins); all positions 5–16% and 3–5%.
- **Same activation, size 100:** MLSAE +0.195 [+0.130, +0.261] against +0.063 [−0.017, +0.143], difference +0.132 [+0.097, +0.167], positive for all eight; L1 +0.258 against +0.256.
- **Confidence** (log-odds of the top token, layers 8–15, depth-causal codes): state 0.18 and 0.14, PCA of the same codes 0.30 and 0.26, raw residual 0.37.
- **Prompts.** Only the first piece of the object: 179 of 1,555 (410m), 78 of 767 (160m), 3 of 2,540 (Qwen2), 0 of 1,358 (GPT-2-small). 410m answers 1,819 of 21,601 candidates, 1,649 of them above 0.1 and 724 above 0.3. Pythia-70m: 0 of its 1,000 prompts are answered correctly (top tokens " of" 734, " the" 171, " a" 94, " that" 1);
  over all candidates it answers 110, 74 of them above 0.1.

## What the search for other dropped results found

Version 1.0.2's paper was compared section by section with today's, and so was every rewriting commit of v1.1. Two results had gone although a sentence that they qualify still stood: that the groups' specificity depends on the class (now §6.6, DD1), and that the state reads the model's confidence worse than PCA of the same codes (now §6.7).
A third had left its trace: §5.2 named an L1 dictionary trained without the test prompts, and its results were gone (DD2). Everything else that left either was withdrawn with a note, was replaced by its corrected value, or carries no sentence that still stands: the rank-64 decoder's denser codes (no longer true at the recorded codes), the early and
late bands of the probe (replaced), the operator spectrum on GPT-2-small, the strongest regularisation, the H2 distances in SD (withdrawn on record).

## Changed after the freeze

- The runner, before the refit numbers existed (section above).
- `v11_scope_summary.py` gained two descriptive entries, the probe of confidence and both intervals for the older rows of the paper's table of agreement (`beyond`). No rule, statistic or input of DD1 or DD2 changed.

## Said against these results

- DD1's specificity is a comparison of eight candidates per dictionary, and the candidates share a class and often the prompts. Over the MLSAE the interval is wide enough to hide a difference of a nat.
- The all-positions values were looked at first and tested afterwards. The table of agreement has 64 cells of each kind, and two that pass is not far from what a two-interval rule lets through where neighbouring cells are related. That an untrained copy does not show them, and that one lag does not hang on one layer, speaks for them. It takes a rule and other prompts to settle it.
- The effects at all positions sum over positions of different kinds. Which positions carry the agreement was not asked.

## Added 2026-12-31, after the twelfth review

One recorded result of this round was left out of the section above and of the paper. `v11n-summary` also holds, under `all_positions.*.agreement`, how well the sizes rank the effects of writes exchanged at all positions. With the source's write summed over positions that is 0.77, 0.95, 0.80 and −0.03 (410m, GPT-2-small, 160m, Qwen2), against 0.88, 0.86, 0.75 and 0.92 for the ratio at the query token.
"The direct effects follow the sizes of the writes" therefore holds for writes at the query token, and the paper had said it without that limit in several places. `runs/v11-length-checks/memo.md` has the numbers and what follows.

## Correction, 2026-12-31 (thirteenth review)

The t intervals of DD1 treat the eight candidates as independent units. They are not: a candidate only chooses the hundred prompts, and the choices overlap (512 distinct prompts of 800 over the MLSAE dictionary, 463 over the L1 one). The other classes were also those other than the candidate's, which for some prompts held the own answer. Check FF1 (`runs/v11-prompt-checks/memo.md`) repeats the ablations with every prompt saved and corrects both: +0.52 [+0.01, +1.13], with templates resampled [−0.08, +1.30] (MLSAE), and +5.06 [+4.28, +5.84] (L1). The row is the same. The paper quotes FF1.
