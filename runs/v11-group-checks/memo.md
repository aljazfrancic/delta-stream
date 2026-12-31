# v1.1 post-hoc check GG1 — the group ablations once and completely

**Model:** Pythia-410m-deduped, the four SSM fits behind the paper's group ablations (corrected bias and version 1.0's, over the MLSAE and the trained L1 dictionary).
**Status:** grid, controls and rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A fourteenth whole-paper review (our own, reviewer-2 reading, 7 findings) found four sentences about the group ablations that do not survive a change of scale, size or fit. It is the fourth review in a row to do so, and each repair had generalised from one more slice of the same data. Three causes:

1. **A ceiling.** A drop in probability cannot exceed the clean probability. Where the group brings the answer from 0.25 or so to nearly nothing, anything that does half as much on the log scale also loses most of the probability. "Four fifths of the group's effect come from its size" was a statement about that ceiling as well.
2. **A coarse grid.** Sizes went 1, 3, 10, 30, 100, 300. "The first size that passes" and "both cross at the same size" depend on it.
3. **Selective readouts.** Log-probabilities and the same-activation control existed at 100 features only, and the numbers on version 1.0's fits were recorded and not all reported.

So: everything once, for every fit, on a fine grid, on both scales, prompt by prompt. Whatever does not hold everywhere is given as a number and not as a sentence.

## What was already known when this was frozen

**Not blind.** All of FF1 (`runs/2026-12-31-v11p-*`), which includes for all four fits: drops of the group, of as many random features, and of both random directions at 1, 3, 10, 30, 100 and 300 features; log-probabilities at 100 features of the group, the isotropic direction and random features of the same activation (as drawn, equal length, equal length per layer). In particular:
- the group passes 0.20 at 300 (MLSAE), 100 (L1), 100 and 10 features (version 1.0's fits) on that grid;
- the isotropic direction is there at 0.208, 0.216, 0.223 and 0.192;
- group minus isotropic direction in probability is open at 100 features on version 1.0's MLSAE fit, so statement C1 below is **known to fail** in that cell; the specificity there is higher for the isotropic direction (−1.28), so C4 is **known to fail** as well; random features of the same activation do no more than the strongest hundred on that fit (+0.006, open), so C5 is **known to fail**.

**Seen by the review** (scratch scripts `nats.py`, `grid.py`, `spec2.py`, `share.py`; corrected fits only): drops and log-probabilities of group and isotropic direction on a grid close to this one up to 300. The group first passes at 170 (MLSAE) and 40 features (L1), the isotropic direction is at 0.166 and 0.179 there. On the log scale the isotropic direction reaches about half of the group's effect. **0.15 in row (b) was chosen knowing 0.166**, so on the corrected fits that row is a description and not a test.

**Seen by us while writing the script:** the share of the activation in the strongest features and the overlap of the same-activation draw, for all fits and sizes, from the codes alone; a smoke test at 1 and 100 features on the corrected L1 fit.

**Not seen by anybody, as far as we know:** version 1.0's fits at any size other than the six; their log-probabilities at any size other than 100; the same-activation control at any size other than 100; anything above 300 features; the L1 fit at 5, 7, 15 and 20; log-probabilities for as many random features and for the shaped direction.

## GG1

`scripts/v11_group_grid.py`, one run per fit, on the distinct prompts of FF1 (512, 463, 602, 512).

- **Sizes:** 1, 3, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 100, 130, 170, 200, 250, 300, 500, 1000.
- **Arms:** each prompt's k strongest features; k random features; an isotropic and a shaped random direction of the same length per prompt and layer; random features until the activation of the strongest k is reached, as drawn and shortened to the group's length, and the group lengthened to the draw's.
- **Overlap rule:** the same-activation arms are run only where a draw holds on average at most half of the strongest k. This allows them up to 100 (MLSAE), 20 (L1), 130 and 20 (version 1.0's).
- **Draws:** two per prompt for every random arm, averaged. They are new draws: a prompt no longer gets one per candidate it belongs to, and the shaped direction takes its covariance from all distinct prompts of the fit and no longer from the hundred of a candidate.
- **Kept per prompt:** drop of the probability; fall of the log-probability of the own answer and of the answers of the classes other than the prompt's own; length removed; share of the activation; overlap; clean probability; number of active features.
- **Estimator:** as in FF1. Mean over distinct prompts, percentile bootstrap (10,000) that resamples answers, and as a check templates.

**"Holds in a cell"** (fit, size) means that both intervals exclude zero on the same side. A **passing size** is one at which the group's mean drop is at least 0.20.

| | Statistic | Rows and what the paper may say |
|---|---|---|
| (a) | per fit, the smallest size from which on every size of the grid has a mean drop of at least 0.20 | **large enough groups pass** if every fit has one. Otherwise the paper names the fits that have none. |
| (b) | mean drop of the isotropic direction at every passing size of every fit | **passes as well** if at least 0.20 everywhere; **comes close or passes** if at least 0.15 everywhere; else **falls short in some cells**, and the paper names them. |
| (c) | statements that the paper has made or might make, each read in every cell. Over the passing sizes of all fits, group minus isotropic direction, minus shaped direction, minus as many random features. Over all sizes that the overlap rule allows, random features of the same activation minus the group, as drawn and with either vector rescaled to the other's length. Each on the probability, on the log-probability of the own answer, and for the specificity (own answer minus the other classes' answers). | **holds everywhere** if it holds in every cell: the paper may say it without a condition. Otherwise **depends**: the main text at most says that it depends on size, fit, dictionary or scale, and the numbers stand in one table of the appendix. |

The rows (a) and (b) are about means, as the registered threshold is. The main text gets one short paragraph from (a), (b) and what holds everywhere under (c). The other statements about groups that the paper has now are withdrawn as statements, whatever their numbers say. Everything else goes into one table without a reading.

**Gate:** the group's own ablation has no random part. It must repeat FF1 for every prompt, to 2e-3 in the drop and 2e-2 nats. Random arms are new draws; by how much their means move against FF1 is reported.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_group_checks.sh` (one lane, about an hour and a half; ends with `scripts/v11_group_summary.py`).

## Results, 2026-12-31

Runs `2026-12-31-v11q-grid-{mlsae,l1,mlsae-v10,l1-v10}` and `2026-12-31-v11q-summary` (`tables/cells.csv` has every cell, `tables/summary.json` the rows). Brackets are 95% intervals, answers resampled; "holds" needs templates as well.

**Gate: passed on all four fits.** Every prompt's own ablation repeats FF1 to 2.1 × 10⁻⁴ in the drop and 1.5 × 10⁻³ nats. With the new draws no mean of a random arm moves by more than 0.012.

| | Result | Row |
|---|---|---|
| (a) | mean drop at least 0.20 on every size from 170 (MLSAE, +0.210 [+0.172, +0.251]), 40 (L1, +0.229 [+0.183, +0.279]), 100 (version 1.0's MLSAE fit, +0.238 [+0.215, +0.261]) and 10 (version 1.0's L1 fit, +0.242 [+0.205, +0.280]). These groups hold 63%, 72%, 37% and 25% of a prompt's activation | **large enough groups pass** |
| (b) | isotropic direction at the 42 passing sizes: lowest +0.168 (MLSAE, 170). At the first passing size 0.168, 0.180, 0.227, 0.192; at least 0.20 from 300, 60, 100 and 15 features on | **comes close or passes** |
| (c) | group minus isotropic direction: log-probability above zero in all 42 cells; probability in 41, open at 100 features of version 1.0's MLSAE fit (+0.011 [−0.012, +0.032]); specificity in 39, open in two and below zero in one (that fit at 100, −1.33 [−1.78, −0.82]) | **holds everywhere** on the log-probability; **depends**; **depends** |
| | group minus shaped direction: probability and log-probability above zero in all 42; specificity in 40, below zero at 100 on version 1.0's MLSAE fit (−1.11) and open at 130 | **holds everywhere** (twice); **depends** |
| | group minus as many random features: probability and log-probability above zero in all 42; specificity in 41 | **holds everywhere** (twice); **depends** |
| | random features of the same activation minus the group, at the 41 sizes that the overlap rule allows: nine statements (as drawn, shortened, lengthened; three readouts) | **depends**, all nine |

**The two scales.** At the passing sizes the isotropic direction has 0.75 to 1.00 of the group's drop in probability and 0.28 to 0.63 of its fall in log-probability (shaped 0.59 to 0.99, and 0.18 to 0.52).

**Random features of the same activation, by fit.** Corrected MLSAE: more than the strongest from 5 features on (both scales, as drawn), and at every size when the lengths are equal. Corrected L1: more as drawn from 3 features on; at equal length mostly open. Version 1.0's MLSAE fit: as drawn open from 10 features on; at equal length more up to 40 to 70 features and not beyond. Version 1.0's L1 fit: less than the strongest from 10 features on, on both scales and in every version.

**Below the threshold**, in probability, the isotropic direction does more than the group, or the two are open, on every fit but version 1.0's L1 one, where the group is ahead from 7 features on. Over the MLSAE the group is behind from 5 to 70 features, and from 5 to 60 in log-probability. In log-probability the group is ahead a little before it passes the threshold, from 130 (MLSAE) and 30 features (L1) on.

## Said against these results

- The prompts are those of eight candidates per fit. No interval says what other prompts would show.
- 0.15 and the choice of statements came after most of FF1 and the review's grid had been seen. On the corrected fits (a), (b) and the statements about the isotropic direction describe. Version 1.0's fits between the old sizes, everything above 300 features, and the log-probabilities away from 100 features were new.
- "In all 42 cells" is not 42 tests. The sizes of one fit are nested groups on the same prompts, and at the largest sizes the drop has nowhere to go: a difference of 0.001 can exclude zero there.
- Version 1.0's fits have the under-trained bias. They are a second fit over the same dictionaries, and no better evidence than the corrected ones.
- "Specific" means a larger fall than that of the other classes' answers. That a group is specific at a large size does not say that it is at a small one.
