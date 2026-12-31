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
