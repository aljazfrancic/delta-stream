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

## Results, 2026-12-31

Runs `2026-12-31-v11p-group-{mlsae,l1,mlsae-v10,l1-v10}` and `2026-12-31-v11p-summary` (`tables/summary.json`). Brackets are 95% intervals, answers resampled; a second bracket resamples templates.

**Gate: passed on all four fits.** Every recorded mean per candidate repeats, drops exactly, log-probabilities to 2 × 10⁻⁶.

| | Result | Reading |
|---|---|---|
| (a) | co-firing minus isotropic, sizes 1 / 3 / 10 / 30 / 100 / 300. MLSAE: open, open, −0.042 [−0.061, −0.020], −0.079 [−0.129, −0.032], −0.042 [−0.093, +0.010] (open), +0.075 [+0.053, +0.094]. L1: open, open, −0.017 [−0.032, −0.000] [−0.040, +0.002] (open), +0.032 [+0.009, +0.051], +0.048 [+0.032, +0.067], +0.034 [+0.022, +0.048] | MLSAE: the direction does more at 10 and 30, the group at 300. L1: the group does more from 30 on |
| (b) | +0.077 [+0.037, +0.120] [+0.046, +0.110] shortened, +0.069 [+0.026, +0.113] [+0.035, +0.106] lengthened | **more at equal length** |
| (c) | MLSAE +0.52 [+0.01, +1.13] [−0.08, +1.30]; L1 +5.06 [+4.28, +5.84] [+4.00, +6.28] | **depends on the dictionary: L1**, as before |
| (d) | +1.62 [+1.31, +1.89] [+1.25, +2.03] | **more specific at equal length**, as before |
| (e) | MLSAE 300, +0.283 [+0.252, +0.315]; L1 100, +0.264 [+0.229, +0.306]; version 1.0's fits 100 and 10 | sizes as before; no interval goes below 0.20 |

**Where the new estimate reads differently from the recorded t intervals.**
- "An isotropic direction does more than the MLSAE group at every size up to 100" holds at 10 and 30 only.
- The isotropic direction itself is at +0.208 [+0.176, +0.244] (MLSAE, 300) and +0.216 [+0.183, +0.254] (L1, 100), so its mean reaches 0.20 at the sizes at which the group does. Over candidates it was at 0.191 and 0.213.
- Isotropic over group: 0.74 and 0.82 on the corrected fits (0.71 and 0.83 over candidates), 0.94 and 0.79 on version 1.0's (0.95 and 0.78). The rows that were read against 0.8 are the same.
- On version 1.0's MLSAE fit the group's lead over the isotropic direction at 100 features is open, +0.015 [−0.005, +0.033]; its t interval had excluded zero.
- The review expected the L1 difference between group and isotropic direction (+0.043) to lose its interval, from three groups of candidates. Over prompts it holds.

**The repaired specificity.** MLSAE: group 1.58 [+0.79, +2.53], isotropic 1.07, same activation 4.19. L1: 7.89, 2.83, 10.71. On the prompts of three of the eight MLSAE candidates (234, 496, 26) the group is still not specific (−0.11, −0.16, −0.30 nats; `specificity_by_candidate`, added to the summary script before any summary had been run).

**Described, no row.**
- *What the template gives* (`readouts`). The answer is among the five most frequent of its template for 182 of 311 test prompts. The review had 188: it filled up templates that have fewer than five training answers with the most frequent answers of the class, and its count depends on the order of ties. State minus PCA for the five likeliest answers on the other 129 prompts: +0.064 [+0.006, +0.121] [−0.017, +0.124] (MLSAE), +0.094 [+0.029, +0.157] [+0.000, +0.176] (L1). The review had +0.083 and +0.120 on 123 prompts, with both intervals above zero. So the lead there is not clear with templates resampled, and the paper builds no reading on it. For the first guess on the same prompts: +0.156 [+0.087, +0.224] and +0.171 [+0.091, +0.249], above zero with templates as well.
- *Writes at all positions* (`positions`). The review's values repeat: weights 0.0064, 0.018, 0.010, 0.0041; rank correlations 0.93, 0.94, 0.87, 0.77; minus distance +0.27, +0.34, +0.28, +0.04. Beyond that size and distance the CLT on Pythia-410m is at +0.37 and passes both intervals, what Δ_j adds is at +0.33 and passes over targets only, one lag is at +0.05. On the 12-layer networks nothing passes.
- *The two screens* (`screens`). Different prompts behind the candidates: 457 (MLSAE) and 386 (L1) of 600 in the first screen, 532 and 456 of 1,200 in the second. Answers in the second: 50 and 28 (effective 19 and 7).

## Said against these results

- The eight candidates are given. Neither interval says what other candidates' prompts would show, and the prompts of an organization feature behave differently from the rest.
- The effective number of answers is 25 and 16, of templates 14 and 9. With so few clusters a percentile bootstrap is somewhat narrow.
- "The random direction reaches 0.20" is a statement about means; its intervals include 0.20.
- One weight for all other positions is still crude. It is read off the effects that it then describes.
- The split of the probe was made after the pooled result had been seen, and a cut at five is natural for the five likeliest answers and not otherwise special (3 and 10 are in the summary).

## Other units that share data

Gone through at the same time; App. C of the paper lists them.
- Three fits per reconstruction gap divide the same prompts three times. Mean ± sd and the Welch intervals over them (growth with depth) do not speak about other prompts.
- Target layers, as units of the comparisons with distance, share their sources and all prompts.
- Pairs of layers are resampled by target layer or left out by layer, not treated as independent.
- The probe intervals average layers 8 to 15 first and then resample answers. The template splits of AA5 were already pooled over templates. No change.

**Note, 2026-12-31 (fourteenth review, `runs/v11-group-checks/memo.md`).** FF1 read drops in probability at six sizes, and quoted the two corrected fits. Check GG1 repeats the ablations at twenty sizes for all four fits, in log-probability as well. Three readings above do not carry over. The sizes 300 and 100 are those of the coarse grid; on the finer one the groups pass from 170 and 40 features on. "More at equal length" for random features of the same activation does not hold on version 1.0's MLSAE fit, whose numbers (+0.006 as drawn, −0.025 shortened, +0.005 lengthened, +0.038 with equal length per layer) are in this check's summary and were not mentioned here. "Depends on the dictionary: L1" for the specificity is a reading at 100 features; at 130 and more it holds over the MLSAE as well. The recorded numbers stand.
