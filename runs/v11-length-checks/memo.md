# v1.1 post-hoc checks EE1–EE2 — removed groups at equal length, and what else the state's probe reads

**Models:** Pythia-410m-deduped for both checks; the four of check AA1 for the description of the writes at all positions.
**Status:** the rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A twelfth whole-paper review (our own, reviewer-2 reading, 6 findings) made these points.

1. "The direct effects follow from how much the two blocks write" holds for a write exchanged **at the query token**. With the write exchanged at all positions it does not hold as well: the sizes summed over positions rank those effects less well, on one network not at all, and there some scores do better. The eleventh round measured the sizes, recorded the rank correlations (`v11n-summary`, `all_positions.*.agreement`) and did not report them.
2. The random features with the same total activation remove a longer vector than the strongest hundred. We wrote that the length "may account for the difference". It can be measured, and the review did so in scratch code.
3. The same control has a recorded specificity (3.49 nats against 1.16) that the main text leaves out.
4. The probe reads the model's confidence better from PCA of the codes than from the state, as we say, and better still from the per-layer projection, which we do not say.
5. The text quotes the all-positions agreement after taking out the sizes at the query token, not those of what is exchanged.
6. One table still has intervals that resample prompts where the text resamples answers.

## What was already known when this was frozen

None of the following is blind. It enters the paper as description, marked as added after a review, and no row below is decided by it.

- **Equal length, MLSAE**, computed by the review on the CPU, drop of the answer's probability: co-firing +0.063, same activation +0.195, the latter shortened to the length of the former +0.140, the former lengthened +0.121, equal length at every layer +0.155, isotropic direction of either length +0.114 and +0.153. The differences to the matching co-firing group are +0.132, +0.077, +0.074 and +0.092, all above zero (t over the eight candidates).
- **Specificity as drawn** (`v11n-summary`): same activation 3.49 nats, co-firing 1.16, difference 2.32 [1.62, 3.03] over the MLSAE; over L1 the draw is 91% the same features and is no test.
- **Probe, layers 8–15, depth-causal codes, no intervals** (`v11f-probe-*`), MLSAE / L1. R² of the top token's log-odds: state 0.18 / 0.14, PCA of the same codes 0.30 / 0.26, per-layer projection of the last past code 0.33 / 0.34, raw residual 0.37. Answer among the five most likely: state 0.745 / 0.746, PCA 0.733 / 0.718, projection 0.768 / 0.770. Relation class: state 0.960 / 0.941, the other two arms 0.999–1.000.
- **All positions** (410m, GPT-2-small, 160m, Qwen2): the source's write summed over positions, over the target's update, ranks the effects at 0.77, 0.95, 0.80, −0.03, the ratio at the query token at 0.88, 0.86, 0.75, 0.92, distance at 0.66, 0.60, 0.59, 0.73, the CLT at 0.76, 0.59, 0.78, 0.79. Response per unit of variance spans 2.0, 1.6, 1.7, 1.6 at the query token (10th to 90th percentile) and 11, 6.5, 8.1, 28 with everything summed. The effects of the write at the other positions alone, their size, and what ranks them, were computed as well.

**Not seen by anybody, as far as we know:** the log-probabilities of own and other answers with the removed vectors at equal length; an interval for any probe readout other than the answer itself; intervals for the comparisons of rank correlations at all positions.

## Checks

### EE1 — at equal length, are random features of the same activation still more specific to the answer?

`scripts/v11_equal_length.py`, one run per dictionary, with the candidates, examples, seeds and precision of the recorded group ablations (eight candidates, 100 examples each, size 100). Removed vectors: the three recorded ones (co-firing, same activation, isotropic direction) and four rescaled ones: same activation shortened, example by example, to the co-firing group's length (root of the squared norm summed over layers); co-firing lengthened to the other's; same activation with the co-firing group's length at every layer; an isotropic direction with the lengths of the same-activation group.

`s` = fall of the own answer's log-probability minus that of the other classes' answers. Statistic: `s` of the shortened same-activation vector minus `s` of the co-firing group, t interval over the eight candidates, **MLSAE only**. Over L1 the draw holds 91% of the co-firing features, so by the guard of check DD1 nothing is concluded there.

| Row | Criterion | Consequence |
|---|---|---|
| **more specific at equal length** | interval above zero | §6.6 says that random features of the same activation are more specific to the answer than the strongest hundred, also at equal length |
| **not separated at equal length** | interval includes zero | §6.6 gives the recorded difference and says that at equal length it is not separated from zero |
| **less specific at equal length** | interval below zero | §6.6 says that the difference as drawn is one of length |

The drops of probability at equal length were known (above). They are reported without a row: how much of the difference as drawn is left.

**Gate:** drops and log-probabilities of the three recorded vectors repeat to 2e-3.

### EE2 — what does the state's lead over PCA of its codes cover?

`scripts/v11_probe_readouts.py` repeats the recorded probes at layers 8–15 for three arms on depth-causal codes, the state, PCA of the same prefix codes, and the per-layer projection of the last past code, and keeps the outcome per test prompt. All differences are state minus the other arm, mean over the eight layers, 95% bootstrap over the test prompts' answers. Read over both dictionaries.

| Part | Row | Criterion | Consequence |
|---|---|---|---|
| **(a) five most likely answers**, minus PCA | **holds among the first five** | above zero over both | §6.7 adds that the lead is there as well |
| | **first rank only** | anything else | §6.7 says that the lead is one about the first rank, with the numbers |
| **(b) confidence**, R², minus PCA | **reads it worse** | below zero over both | the sentence in §6.7 stands, with the intervals |
| | **not separated** | anything else | the sentence is weakened to that |
| **(c) confidence**, minus the projection | as (b) | as (b) | §6.7 says it of the projection too, or that the two are not separated |
| **(d) relation class**, minus PCA | as (b) | as (b) | as (b); "near ceiling for every arm" goes in any case, since the state is at 0.94–0.96 |

**Gate:** accuracies and R² of the recorded probes repeat to 1e-6.

## Described, no row

- Writes exchanged at all positions, four networks: rank correlation with the effects, for the source's write at the query token, at the other positions and summed, over the target's update; for distance; for the four scores. The lead of the summed sizes over distance and of the CLT over the summed sizes, with the bootstrap over target layers and the jackknife that the other comparisons have. The spread of the response per unit of variance, and the same rank correlations among the sources of one target. The effects of the write at the other positions alone, in the same way.
- Probability drops at equal length (EE1), and all of EE1 over L1.
- Fields of the older summary files that qualify a sentence of the paper and are not in it, found by going through them one by one. They are listed with the results.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_length_checks.sh` (one lane, GPU for the ablations; ends with `scripts/v11_length_summary.py`).

## Correction to the gate of EE2, 2026-12-31, before any of its numbers exist

The first attempt was stopped after five layers of the first dictionary. Its log compares accuracies with the recorded ones, and they differed by one or two of the 311 test prompts at some layers. Nothing was saved and no interval was computed. The logistic
solver stops at a slightly different point when the number of threads changes: at layers 9 and 10, with 1, 4, 6 and 12 threads, zero to four top-1 predictions per arm and layer differ from the recorded ones, and none of the top-five accuracies. A gate of 1e-6
on accuracies cannot hold. The script now runs on one thread, and the gate is: R² of the confidence to 1e-6 at every layer, accuracies to 0.015 at every layer and to 2e-3 in the mean over the eight layers. Statistics and rows stay as frozen.

**Second correction, same day, still before any interval.** So corrected, the gate passed over the L1 dictionary and failed over the MLSAE: the top-1 accuracy of the per-layer projection is off by 0.0028 in the mean over the eight layers, against the 0.002 allowed. We looked at what differs, with one, three and four threads. The answer among the five most likely and the
relation class differ from the recorded ones by at most one prompt at a layer, and the R² of the confidence by nothing. Only top-1 predictions turn, up to three of 311 at a layer, and no row above reads them. The gate now applies to the three readouts that the rows read, with the tolerances above. How far top-1 is off is recorded, and the paper keeps the recorded top-1 values.
Both dictionaries are run with the script in this state.

## Results — 2026-12-31

Runs `2026-12-31-v11o-{length-*,readouts-*,summary}`; every number below is in `v11o-summary/tables/summary.json` unless another file is named.

| Check | Values | Row |
|---|---|---|
| EE1 | specificity of the same-activation vector at the co-firing group's length minus that of the group, MLSAE, nats: +1.48 [+1.09, +1.86], positive for all eight | **more specific at equal length** |
| EE2 (a) | answer among the five most likely, state − PCA: MLSAE +0.012 [−0.019, +0.046], L1 +0.027 [−0.006, +0.065] | **first rank only** |
| EE2 (b) | R² of the confidence, state − PCA: −0.122 [−0.178, −0.062], −0.114 [−0.167, −0.057] | **reads it worse** |
| EE2 (c) | the same, state − per-layer projection: −0.155 [−0.204, −0.101], −0.201 [−0.245, −0.147] | **reads it worse** |
| EE2 (d) | relation class, state − PCA: −0.040 [−0.052, −0.030], −0.057 [−0.074, −0.045] | **reads it worse** |

Gates: the recorded ablations repeat exactly. The confidence R² repeats exactly, the relation class too, the five most likely to 0.0012 in the mean over layers; top-1 is off by up to 0.0028.

**EE1, the drops at equal length (known before, repeated here on the GPU).** MLSAE, same activation minus co-firing: as drawn +0.132 [+0.097, +0.167]; shortened +0.077 [+0.040, +0.113]; co-firing lengthened +0.074 [+0.036, +0.113]; equal at every layer +0.092 [+0.054, +0.129]; all eight positive each time. So 56–69% of the difference is left. Specificity as drawn
+2.32 [+1.62, +3.03], co-firing lengthened +1.76 [+1.42, +2.10], equal at every layer +1.44 [+1.11, +1.77]. An isotropic direction as long as the same-activation vector: drop +0.153 [+0.107, +0.199], specificity 1.20 [0.45, 1.96], both below the same-activation vector's (−0.042 [−0.067, −0.018], −2.29 [−3.47, −1.10]).
Over L1, where the draw is 91% the same features, the drops are equal at any length and the draw is more specific by 1.27 to 2.69 nats; no conclusion, by the guard.

### Described, no row

- **Writes exchanged at all positions** (410m, GPT-2-small, 160m, Qwen2). Rank correlation with the effects: source summed over positions over the target's update 0.77, 0.95, 0.80, −0.03; the ratio at the query token 0.88, 0.86, 0.75, 0.92 (from the stored updates; 0.87, 0.82, 0.76, 0.92 from the exchanged prompts); distance 0.66, 0.60, 0.59, 0.73; CLT 0.76, 0.59, 0.78, 0.79; SSM 0.55, 0.47, 0.61, 0.79; one lag 0.08, −0.08, −0.05, 0.92.
  Summed sizes minus distance +0.11 [−0.10, +0.25], +0.35 [+0.14, +0.53], +0.21 [−0.13, +0.32], −0.76 [−1.05, −0.47]. CLT minus summed sizes −0.01 [−0.12, +0.22], −0.35 [−0.54, −0.17], −0.02 [−0.11, +0.30], +0.82 [+0.55, +1.08].
- **Response per unit of variance**, 10th to 90th percentile: query token 2.0, 1.6, 1.7, 1.6; other positions 11.5, 7.6, 6.3, 13.6; all, summed, 11.2, 6.5, 8.1, 27.6. Among the sources of one target the summed sizes rank the effects at 0.22, 0.82, 0.30, −0.28, and at the query token the sizes there at 0.97, 1.00, 1.00, 1.00.
- **The other positions alone.** The write there varies 24, 36, 23 and 50 times as much as at the query token and its median effect is 0.049, 0.040, 0.072, 0.078 against 0.056, 0.048, 0.086, 0.117. Its size ranks its effects at 0.85, 0.92, 0.88 and 0.15, over the sources of one target at 0.88, 0.51, 0.86 and 0.02. So on three networks size matters there as well, with a response that varies several times as much; on Qwen2 it does not. The two effects add up to the all-positions one (median ratio 0.98 to 1.01).
- **State minus the raw stream**, answers resampled: −0.030 [−0.053, −0.006], −0.039 [−0.063, −0.016].

## Recorded quantities that qualify a sentence of the paper and were not in it

Gone through field by field: the summaries of v11j, v11k, v11l, v11m and v11n, the tables behind §6.5 (`v11h-gauge-*`, `v11i-gauge-latents`, `v11i-strata-*`, `v11n-l1-unseen-*`, `v11-e1-sae-seed-stability`) and those behind §6.7 (`v11f-probe-*`, `v11h-summary` P6, `v11k-probe-templates-*`).

1. The summed sizes at all positions (`v11n-summary`, above). In the paper with this round.
2. The specificity of the same-activation draw (`v11n-summary`, `DD1.mlsae.cofiring_minus_mass`): in App. M, not in §6.6.
3. All-positions agreement with the sizes of what is exchanged taken out (`v11n-summary`, `all_positions.410.scores`): in App. M, while §6.4 quoted the value with the query-token sizes.
4. Confidence from the per-layer projection (`v11f-probe-*`, `conf_logit_r2.feed_prev_causal`).
5. Top-five accuracy of the probe (`v11f-probe-*`, `object_top5_acc`): never mentioned; the state's lead over PCA is mostly gone there. Now EE2 (a).
6. Relation class (`v11f-probe-*`, `relation_acc`): "near ceiling for every arm" is wrong for the state, 0.960 and 0.941 at mid-depth.
7. Scores against the ratio of sizes at the other references (`v11m-summary`, `minus_size`). With the total effect the CLT is **ahead** of the ratio on GPT-2-small, +0.14 [+0.07, +0.24], jackknife [+0.03, +0.25], and on 410m by +0.07 [+0.00, +0.13], jackknife [−0.00, +0.15]. At all positions it is behind the ratio at the query token on these two (−0.12, −0.27) and level on the others.
8. Refits within the stratum that fires on 2–60% of prompts (`v11i-strata-*`): among its 100 heaviest latents the contrast is back, 1.00 over L1 against 0.12 over TopK. App. N says so; §6.5 gave only the comparison over the whole stratum, where the two are level.

Everything else in these files either is in the paper, or repeats a value that is, or bears on no sentence that stands.

## Changed after the freeze

- The gate of EE2, twice, before any of its numbers existed (sections above).
- `v11_length_summary.py` gained the state against the raw stream with answers resampled, off recorded predictions. No rule, statistic or input of EE1 or EE2 changed.

## Said against these results

- A shortened vector is no longer what removing those features does. EE1 compares directions at one length; it does not say what a smaller random group would do.
- The draw contains 47% of the co-firing hundred, so the two groups are not independent, and the eight candidates share a class and often the prompts.
- "First rank only" is a failure to separate. Over L1 the interval reaches +0.065, so a lead among the first five that is half of the one at the first rank is not excluded.
- The sum over positions gives every position the same weight. Attention does not, and which positions carry the effect was not asked.

## Correction, 2026-12-31

The value of EE1 is +1.47, not +1.48 (1.4747 in `summary.json`; the interval and the row are as given in the table of results).

## Correction, 2026-12-31 (thirteenth review)

The t intervals of EE1 treat the eight candidates as independent units, which they are not, and its specificity used the candidate's class in place of the prompt's own. Check FF1 (`runs/v11-prompt-checks/memo.md`) corrects both over distinct prompts: +1.62 [+1.31, +1.89], with templates resampled [+1.25, +2.03]; drops at equal length +0.077 [+0.037, +0.120] and +0.069 [+0.026, +0.113]. The row is the same. The paper quotes FF1.

The reading given to EE2 in the paper, a lead "of the first guess only", is withdrawn. For 182 of the 311 test prompts the answer is among the five most frequent of its template, and there no summary has room to be ahead. The row "first rank only" stands as what it is, a failure to separate over all prompts.
