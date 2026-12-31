# v1.1 post-hoc check FF1 — the group ablations over distinct prompts

**Model:** Pythia-410m-deduped, the four SSM fits behind the paper's table of group ablations (corrected bias and version 1.0's, over the MLSAE and the trained L1 dictionary).
**Status:** estimator and rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A thirteenth whole-paper review (our own, reviewer-2 reading, 11 findings) made three points of substance.

1. **An error of ours.** The paper gives t intervals over eight candidate features for the group ablations and calls the candidates "the independent unit". They are not. The group that is removed is each prompt's own strongest features (`group_delta_contribution`), whatever the candidate; the candidate only chooses which hundred prompts are used, and the choices overlap. Two earlier memos of ours conceded that ("the eight candidates share a class and often the prompts") and the paper said the opposite.
2. "The state's lead over PCA is one of the first guess only" compares a probe with itself at a cut where the template alone already gives most answers. The paper gave that baseline for the first guess and not for the first five.
3. "With the write exchanged at all positions the sizes say less" rests on a sum that weights every position equally.

Points 2 and 3 are settled with numbers that the review had computed. They enter as description and have no rule. Point 1 needs a new run, and has one.

## What was already known when this was frozen

- **Every mean per candidate** of the recorded runs (`v11n-group-*`, `v11o-length-*`, `v11d-group-l1`, `ph4-e1-distributed-410md`), hence all levels in the paper to within what the weighting of prompts changes.
- **Overlap of the prompts**, from the codes: 512 distinct prompts of 800 (MLSAE) and 463 (L1) on the corrected fits, 602 and 512 on version 1.0's. Answers among them 91, 67, 116, 111 (effective number after Kish 25, 16, 29, 20), templates 43, 25, 50, 35 (14, 9, 17, 11).
- **The review's intervals** over groups of candidates that share prompts, four groups (MLSAE) and three (L1): the group minus the isotropic direction holds at 10 and 300 features over the MLSAE and not at 100; over L1 it does not hold at 100; same activation minus the strongest hundred holds as drawn and just includes zero at equal length; the specificity at equal length holds.
- **Points 2 and 3**, all of it (`round5` scratch scripts `top5*.py`, `weight*.py`), repeated below with repository code.

**Not seen by anybody, as far as we know:** the drop of any single prompt in any of these ablations; any interval over prompts; the specificity with the answer classes taken per prompt (next section).

## FF1

`scripts/v11_group_prompts.py`, one run per fit, repeats the ladder of `phase4_distributed.py` (1 to 300 features; co-firing group, as many random features, isotropic and shaped random direction) and the seven vectors of `v11_equal_length.py` at 100 features, with the recorded candidates, prompts, seeds and precision, and keeps every prompt.

**Estimator.** Every distinct prompt counts once. A random control is drawn anew each time a prompt comes up, so its value for a prompt is the mean over its draws. The estimate is the mean over distinct prompts. Main interval: percentile bootstrap that resamples **answers** with all their prompts (10,000 resamples, `cluster_ratio_ci`, as everywhere in the paper). Check: the same with **templates**. Neither covers the choice of the eight features, which is given.

**"Holds"** means that both intervals exclude zero on the same side. Anything else is "open", also where only one of the two includes zero. The paper prints the interval over answers, and says so where the one over templates disagrees.

**A second repair in the same run.** The recorded specificity compares the own answer with the answers of the classes other than the *candidate's*. Some of a candidate's prompts belong to another class (69 of 100 for candidate 123 over the MLSAE), and for these the basket held answers of their own class, their own answer among them. The specificity is now taken against the classes other than the *prompt's own*, without its own answer. The recorded version is recomputed for the gate only.

| | Statistic | Consequence |
|---|---|---|
| (a) | co-firing group minus isotropic direction, at every size, corrected fits | The paper names a direction only at sizes where it holds. At the others it gives the number and says that it is open. |
| (b) | drop, same activation minus the strongest hundred at 100 features, MLSAE, shortened **and** lengthened to equal length | **more at equal length** if both hold: the sentence stays. Otherwise **not separated at equal length**: the paper says so and gives both numbers. |
| (c) | DD1 again: specificity of the co-firing group minus that of the isotropic direction, per dictionary | the rows of DD1 (`v11_size.specific_verdict`), read with both intervals |
| (d) | EE1 again: specificity of the same-activation vector at the group's length minus the group's, MLSAE | the rows of EE1 (`v11_size.equal_length_verdict`), read with both intervals |
| (e) | first group size at which the mean over distinct prompts reaches 0.20 | The paper quotes this size. If the interval at that size goes below 0.20, it says so. |

Whatever comes out replaces the t intervals everywhere (text, Fig. 10, the table of readouts, the appendices), together with the means they belong to. The rows of checks H, DD1 and EE1 and the 0.8 of the bias correction were read with means over candidates; they stay on record as they came out, and the paper says where the new estimate would read differently.

Over L1 the draw of the same activation holds 91% of the strongest hundred, so by the guard of DD1 nothing is concluded from (b) and (d) there.

**Gate:** for the corrected fits and version 1.0's, all recorded means per candidate repeat to 2e-3 (drops; for the corrected fits the log-probabilities as well). An arm that does not repeat is not used.

## Described, no row

- **What the template gives.** Rank of each test prompt's answer among the training answers of its own template (most frequent first, ties in alphabetical order, as in the 28% the paper quotes). State minus PCA of its codes, and minus the per-layer projection, for the first guess and the first five, over all test prompts, those whose answer is among the template's five most frequent, and the others; the same with the cut at 1, 3 and 10.
- **Writes exchanged at all positions.** Size = variance at the query token plus w times the variance elsewhere, over the target's. One w per network, the ratio of the median responses, which is read off the measured effects and so describes and does not predict; and w = 0.01 for all networks.
- **The two screens of single features.** How many distinct prompts stand behind the candidates.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_prompt_checks.sh` (one lane, under an hour; ends with `scripts/v11_prompt_summary.py`).
