# v1.1 post-hoc checks CC1–CC2 — the sizes of the updates as a baseline, and token positions with controls

**Models:** the four of check AA1 (Pythia-410m-deduped, L=24; GPT-2-small, Pythia-160m-deduped and the 12-layer prefix of Qwen2-0.5B, L=12), and untrained copies of the first (two random initialisations) and of the second.
**Status:** the two rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A tenth whole-paper review (our own, reviewer-2 reading, 14 findings and one more from a re-read of the code) found that §6.4 compares the scores with one trivial baseline only, the distance between the two layers. There is a better one.

The direct effect of block j on block ℓ is the squared change of what ℓ writes when the write of j is exchanged between two prompts of one template, over the variance of what ℓ writes. It is therefore a ratio of two variances (the write of j over the write of ℓ, both within templates) times the response of block ℓ per unit of variance written. The ratio is read off the stored updates. It needs no transcoder, no regression and no intervention.

**We had asked this question before and did not carry it into the paper.** Check Z3 (`runs/v11-reference-checks/memo.md`) froze "the size of Δ_j alone" as a baseline, with "If raw agreement is high and `distance` or `size` alone reaches it, the paper says so". It read 0.29 on 410m, 0.17 on GPT-2-small and 0.11 on the untrained copy. That is the size of the source alone. We did not combine it with the size of the target, and the paper mentioned neither.

## What was already known when this was frozen

The review computed the following from recorded tables and stored updates. **None of it is blind.** It enters the paper as description, marked as added after a review, and no row below is decided by it.

- **The ratio against the direct effects** (last position; 253 or 55 pairs): rank correlation 0.98, 0.99, 0.98, 0.99 (410m, GPT-2-small, 160m, Qwen2) against 0.79, 0.89, 0.82, 0.75 for distance and 0.86, 0.87, 0.95, 0.79 for the CLT. Ratio − CLT +0.12, +0.12, +0.03, +0.20, all intervals above zero. With distance taken out +0.91 to +0.96.
- **Other references:** all positions 0.87, 0.82, 0.76, 0.92; total effect 0.85, 0.82, 0.62, 0.93 (distance 0.90, 0.92, 0.80, 0.89); whole state 0.95 to 0.98.
- **Untrained 410m:** ratio 0.37, distance 0.80, CLT 0.89.
- **Within one target layer** (its variance cancels): ratio 0.97 to 1.00, CLT 0.91, 0.99, 0.97, 0.96, distance 0.87, 1.00, 0.89, 0.96.
- **Per unit of variance written** the medians at distances 1 to 8 lie between 0.90 and 1.13 of the target's mean. We looked further while checking this: the rank correlation of the response per unit with nearness, within one target, is 0.64 on 410m, 0.18 on GPT-2-small, 0.19 on 160m and 0.92 on Qwen2. So there is a small fall on two networks, which "hardly falls" would hide.
- **What the maps hold beyond their margins** correlates between neighbouring targets (410m: about +0.20 for the effects and +0.17 for the CLT; +0.53 for the effects at all positions).
- One of the review's scripts also prints an agreement with distance and the size of the target taken out. Its output was not saved or reported, and we have not seen it.
- **Token positions:** the recorded 4×4 table (`runs/2026-06-23-ph2-step3-410md/`), all foreign cells negative.

**Not seen by anybody, as far as we know:** the agreement of any score with the effects once both sizes are taken out, with or without distance; how often an interval holds there; the state-space model's map on an untrained network; effects in a second untrained copy, in an untrained GPT-2-small, and of whole states in either; kernels at other token positions within templates or in an untrained network.

Before the freeze the simulation ran once with 24 pairs of maps per cell and its table was read (coverage of both intervals between 0.79 and 1.00). It showed that the simulated maps shared a fall with distance that "sizes out" leaves in; the maps for that statistic now have none. The summary script ran on maps whose values had been replaced by random numbers.

## Checks

Thresholds are in `layer_dynamics.diagnostics.v11_size`.

### CC1 — does a score know more than the sizes?

Two statistics, both on normal scores, both with the bend fitted in three rounds as in "beyond the margins":

- **beyond size:** the logarithms of the variance of the source's write and of that of the target's update are taken out of both maps. Each has a weight of its own, so a score that leans on the target only loses that too.
- **beyond size and distance:** one effect per distance is taken out as well.

What is left can still belong to whole layers. This is weaker than "beyond source, target and distance", which takes out everything a layer does on average; it asks whether a score knows anything about a layer that its size does not say.

Four scores (CLT, SSM, one lag, "R² added to others"), the first reference (the write exchanged at the query token, direct effect), the four trained networks. **A cell counts as above zero only if two intervals both exclude it:** the jackknife of check BB1, which leaves out one target layer at a time, and the same jackknife leaving out a layer both as source and as target. The second is needed because what is left can belong to the source.

| Row | Criterion | Consequence |
|---|---|---|
| **more than size** | above zero on all four networks | §6.4 and the abstract say that the score knows something about the network that sizes (or sizes and distance) do not. |
| **depends on the network** | above zero on one to three | The networks are named. The abstract makes no claim for the score beyond size. |
| **nothing beyond size that we can detect** | above zero on none | The paper says that what the score shows about direct effects can be read off the sizes of the updates (and the distance). |

The row for **beyond size and distance** decides the sentence in the abstract, that for **beyond size** is reported beside it. The interval of each cell is given. A simulation (`scripts/v11_size_coverage.py`) says how often both intervals hold a known agreement, and how often one of 0.4 or 0.8 would count as above zero. On 12 layers that will be rare, and the paper has to say so wherever a 12-layer network does not reach the row.

### CC2 — is the failure across token positions more than templates, and is it learned?

§4.2 reports that a kernel fit at one token position fails at another. The paper's other two results of this kind (depth bands, answer classes) were read again with templates removed and with an untrained copy. This one was not. Now: the same four positions, the same fits (AR(1), rank 256, intercepts refit at the evaluated position), first raw, then after every template's mean update has been removed at each position (templates as in check P5), on the trained network and on an untrained copy with the same prompts.

`kept` = R² of a foreign kernel over R² of the position's own. Positions whose own kernel has R² below 0.05 are not used as targets.

| Row | Criterion | Reading |
|---|---|---|
| **no transfer** | no foreign kernel keeps more than a tenth | the failure stands in this condition |
| **transfers** | foreign kernels keep half or more on average | it does not |
| **partial** | anything else | the range is given |
| **no signal** | fewer than three positions with an own R² of 0.05 | the condition says nothing |

Consequence: the paragraph says "stands within templates" only if the trained network reads **no transfer** there. If the untrained copy reads **no transfer** too (raw or within templates), the failure is not evidence of anything learned, and the paragraph says so.
**Gate:** the raw table of the trained network equals the recorded one to 1e-3.

## Described, no row

All of it is labelled in the paper as added after a review.

- The ratio, and each of the two sizes alone, beside distance and the four scores: all references, all four networks, the untrained copies, with the interval methods of the paper (targets resampled; the jackknife beside it).
- The same comparison within one target layer.
- An effect as size times response: how each falls per layer of distance (within one target, jackknife), how far each spreads over the pairs, and how the response of a block goes with the norm of the state it reads. This is meant to say why the ratio works in trained networks and not in untrained ones.
- Both statistics of CC1 for the other references and for the untrained copy.
- The jackknife of BB1 on synthetic maps whose departures are shared by neighbouring targets.
- "Beyond the margins" by the number of rounds in which the bend is fitted (1, 2, 3, 5, 10).
- The MLP's share of the energy of the two sublayer writes (median over layers, mean, pooled), and the distance between two bands' kernels less the 95th percentile within a band, in bootstrap SDs, from the recorded tables.

## Reproduction gates

"Beyond the margins" recomputed by the new summary must equal the values of `runs/2026-12-31-v11l-summary/` to 1e-6. The effects of the first untrained copy must equal the recorded ones (`runs/2026-12-30-v11j-effects-410-untrained/`) to 1e-3 of a target's variance.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_size_checks.sh` (one lane, about an hour; ends with `scripts/v11_size_summary.py`).

# Results — 2026-12-31

All 14 steps ran, none failed. `runs/2026-12-31-v11m-summary/tables/summary.json` holds every number below, `pairs_<network>.csv` the maps with the ratio, `layers_<network>.csv` the variances, `runs/2026-12-31-v11m-coverage/tables/` the simulations.
**Gates.** "Beyond the margins" repeats the values of the ninth round exactly, the effects of the first untrained copy repeat the recorded ones exactly, and the raw token-position table equals the recorded one.

| Check | Result | Row |
|---|---|---|
| **CC1** beyond both sizes and distance, 410m / GPT-2-small / 160m / Qwen2: CLT | +0.02 [−0.37, +0.41] / −0.15 [−0.65, +0.44] / +0.54 [−0.15, +0.88] / +0.37 [−0.39, +0.83] | **nothing beyond size that we can detect** |
| SSM | −0.07 [−0.55, +0.45] / −0.20 [−0.80, +0.60] / +0.44 [+0.13, +0.67], layers in both roles [−0.17, +0.80] / +0.28 [−0.59, +0.85] | **nothing beyond size that we can detect** |
| one lag | −0.15 / +0.14 / +0.19 / +0.09, all intervals include zero | **nothing beyond size that we can detect** |
| "R² added to others" | +0.10 / +0.28 / +0.06 / +0.10, all intervals include zero | **nothing beyond size that we can detect** |
| **CC1** beyond both sizes only: CLT, SSM, one lag | no cell passes both intervals; six pass the first only | **nothing beyond size that we can detect** (three times) |
| "R² added to others" | +0.38 [+0.23, +0.51], layers in both roles [+0.15, +0.57] on 410m; the others open | **depends on the network** |
| **CC2** trained, raw | own R² 0.28 to 0.55, foreign −1.18 to +0.02, largest share kept 0.05 | **no transfer** |
| trained, within templates | own 0.19 to 0.62, foreign −0.80 to +0.09, 8 of 12 negative, largest share kept 0.24 | **partial** |
| untrained, raw | own 0.20 to 0.54 (one position below 0.05 left out), foreign −0.25 to +0.05, 6 of 9 negative, largest share kept 0.23 | **partial** |
| untrained, within templates | own 0.12 to 0.30, foreign −0.11 to +0.09, 4 of 9 negative, largest share kept 0.58 | **partial** |

- **How far CC1 can be trusted.** On synthetic maps a cell counts as above zero without any agreement in at most 0.8% of cases. With sizes and distance out an agreement of 0.4 counts in 84–98% of cases at 24 layers and in 5–8% at 12; one of 0.8 always, and in 64–68%. The interval over target layers holds the true value in 83–98% of cases, that over layers in both roles in 96–100%.
  So the row is evidence on 410m only, and there the interval ends at +0.41, which does not quite exclude the 0.4 that AA1 asked for.
- **CC2.** The failure across positions stands for raw updates. Within templates the last three positions share a little. The untrained copy mostly fails too, so the failure alone is not evidence of anything learned, though its row is "partial" and not "no transfer". It fails by less than the trained network, raw and within templates (lowest foreign R² −0.25 against −1.18, and −0.11 against −0.80).

## Described (no row)

- **The ratio of sizes** repeats the review's values: 0.98, 0.99, 0.98, 0.99 with the direct effects. Minus distance +0.19 [+0.11, +0.27], +0.10 [+0.03, +0.15], +0.16 [+0.10, +0.24], +0.24 [+0.12, +0.39]. Ahead of all four scores on all four networks with the bootstrap; with a jackknife the CLT on GPT-2-small is level.
  Neither size does it alone (source 0.25, 0.12, 0.46, 0.87; target 0.69, 0.75, 0.55, −0.01).
- **Other references.** Whole state 0.98 on all four. All positions 0.88, 0.86, 0.75, 0.92 (ahead of distance on 410m and GPT-2-small, level on the others). Total effect 0.84, 0.76, 0.63, 0.93 (behind distance on 410m and GPT-2-small, level on the others).
- **Within one target layer:** ratio 0.97, 0.95, 1.00, 1.00; CLT 0.91, 0.99, 0.97, 0.96; distance 0.87, 1.00, 0.89, 0.96. On GPT-2-small the ratio is behind distance by 0.04 [0.01, 0.09].
- **Why the ratio works.** From the 10th to the 90th percentile of the pairs the ratio spans a factor of 18, 46, 54 and 21, the response per unit of variance written one of 2.1, 1.6, 1.8 and 1.7. Per layer of distance the effect falls by 17%, 35%, 38% and 39%, the response by 2% [2, 3], 4% [2, 6], 3% [−3, 10] and 4% [4, 5]. So 7% to 12% of the fall (in logarithms) is not size. "Hardly falls" is right, and the fall that is there is real on three networks.
- **Untrained copies.** Ratio 0.37 and 0.16 on two copies of 410m, −0.09 on GPT-2-small; distance 0.80, 0.74, 0.37. The writes differ by a factor of 4.7, 4.2 and 1.4 at most (trained: 54 to 1069), while the response falls from 0.6–1.0 at the first target to 0.03–0.06 at the last, in the exact order of the inverse squared norm of the state the block reads (rank correlation 1.00). Response per layer of distance: ×1.00, ×1.00, ×0.98.
  The CLT is at 0.89 (three fits), the SSM at 0.80, one lag at 0.29, "added to others" at 0.70. With sizes out the CLT keeps +0.55 (both intervals above zero), with distance out as well +0.26 [+0.08, +0.43], layers in both roles [−0.22, +0.64].
- **CC1's statistics with the other references:** of 48 cells beyond sizes and distance two pass both intervals, the CLT on 410m with the write exchanged at all positions (+0.49 [+0.20, +0.71], [+0.05, +0.78]) and one lag on GPT-2-small with the total effect (+0.60 [+0.37, +0.76], [+0.09, +0.86]). For the first the sizes taken out are those at the query token, not those of all that is exchanged.
- **Neighbouring departures** (0.5 in both synthetic maps): the jackknife of BB1 holds zero in 93% and 98% of cases (24 and 12 layers) and lies above it in 6% and 1%.
- **Rounds of the bend:** with 1, 2, 3, 5 and 10 rounds the CLT on 410m is at +0.00, −0.05, −0.04, +0.02 and +0.05 beyond the margins. No decoder value leaves zero on any network at any number. "R² added to others" on 410m (+0.26 with three) includes zero with one or two rounds.
- **Energy of the MLP write:** median over layers 78%, mean 76%, pooled 86%. **Bands (H2):** above the larger 95th percentile within bands the distance between two bands' kernels is 47 to 55 SD on factual prompts and 15 to 83 SD on generic text, where only middle–late is separated by the script's criterion.

## What this does to the paper

- §6.4 is written around the sizes. "The transcoder follows the direct effects as well as distance does, or better" stays as a side result. "It also shows which layers weigh much" is withdrawn: on 410m what it agrees with there are the sizes.
- The abstract makes no claim for any score beyond size.
- The null on single layers' extra agreement is scoped to writes exchanged at the query token.
- The paragraph on token positions says that templates account for part of the failure and that an untrained network mostly fails too.

## Changed after the freeze

`v11_size_summary.py`: the rounds now carry intervals, the share of the fall that is not size is saved, and the untrained effects are compared with the recorded ones by the script. No rule, statistic or input of CC1 or CC2 changed. The summary for the four trained networks was computed once into a temporary directory while the other runs were going, to plan the text; the recorded run repeats it.

## Said against these results

- The ratio and the effects share the variance of the target's update as a unit, and a larger exchange disturbs a block more. The comparison within one target removes the first. The second is what the ratio is. What the measurement adds is that the response varies so little.
- The size of a source is one number per layer. A block that reads particular directions could still respond more to one source than to another of equal size, and to the extent of the response's spread (a factor of 1.6 to 2.1) it does.
- With the first interval alone, one of the 16 cells beyond sizes and distance would have counted (SSM on 160m), and eight of the 16 beyond sizes alone.
- The untrained copies are one or two draws each.

**Note, 2026-12-31 (eleventh review, `runs/v11-scope-checks/memo.md`).** The reason suggested for the transcoder's value with the write exchanged at all positions (+0.49 on 410m), that only the sizes at the query token were taken out, does not hold. With the sizes at the other positions out as well it is +0.40 to +0.57.
The two regressions agree with those effects beyond source, target and distance (+0.65, +0.52), which this memo does not mention. The null of CC1 is about writes exchanged at the query token.

**Addition, 2027-01-01 (fifteenth review, `runs/v11-kernel-checks/memo.md`).** Check CC2 with one kernel per layer: in the trained network eleven of twelve transfers are negative again and the best keeps 0.15 of the position's own R² (0.21 within templates, eight of twelve negative). In the untrained copy only two of twelve are negative and the best keeps 0.48 (0.66 within templates). "A network need not be trained for that" therefore holds for one kernel for all layers only.
