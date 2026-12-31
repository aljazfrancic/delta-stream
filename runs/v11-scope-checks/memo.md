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
