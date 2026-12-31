# v1.1 post-hoc checks BB1–BB2 — an interval that knows about the margins, and the pairs of neighbouring blocks

**Models:** the four of check AA1: Pythia-410m-deduped (L=24), GPT-2-small, Pythia-160m-deduped and the 12-layer prefix of Qwen2-0.5B (L=12).
**Status:** the two rows **frozen 2026-12-31, before any run named here exists**. Everything is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A ninth whole-paper review (our own, reviewer-2 reading, 23 findings) found one error in our analysis and several numbers that the paper should have given.

**The error.** "Agreement beyond source, target and distance" takes those effects out of two maps and correlates what is left. `v11_reference.adjusted_correlation`
estimates them once and then resamples the residuals over target layers, so its interval holds the effects as known. At 12 layers they are about 29 numbers from 55 pairs.
The intervals of checks Z3, AA1 and AA2 for this statistic are therefore too narrow, and sentences of the paper that rest on them ("all intervals above zero") have no support.

**What was missing.** The comparison with distance under the other references; agreement once distance alone is taken out; the state entering layer j as the reference; the nearest pairs, which were never saved;
intervals for the shares of the transcoder's lead; and the wording of 14 places, which needs no run.

## What was already known when this was frozen

The review computed the following from recorded tables, and measured the last reference itself. **None of it is blind.** It enters the paper as description, marked as added after a review, and no row below is decided by it.

- **Intervals beyond the margins**, made in two other ways (effects estimated again in each resample; leave one target layer out, with a t quantile). Under both, the two regressions on 410m with the write exchanged at all positions
  stay above zero (+0.65, +0.52). At 12 layers the refit interval includes zero in every cell. The jackknife interval of one lag leaves it out on GPT-2-small ([+0.08, +0.88]) and Pythia-160m ([+0.09, +0.74]), and includes it on Qwen2.
  **So the two candidates of BB1 are known to differ in two cells that the paper quotes.** This is why BB1 looks at synthetic maps only.
- **After distance alone**: CLT +0.46, +0.08, +0.74, +0.46 (410m, GPT-2-small, 160m, Qwen2), untrained 410m +0.64; SSM −0.37, −0.59, +0.44, +0.48.
- **CLT − distance** with the write exchanged at all positions +0.10, −0.01, +0.18, +0.06, and for the total effect +0.01, −0.01, −0.14, +0.01 (both in the tables of AA1, never put in the paper).
- **State entering layer j** as the reference: CLT − distance +0.05, −0.01, +0.08, +0.03; SSM −0.05, −0.04, +0.05, +0.04; the two references rank the pairs alike (0.95 to 0.99).
- **Shares of the transcoder's lead** left with both dictionaries: 22% [13, 28] and 48% [32, 65].

**Not seen:** how often any of the three intervals holds the true value; what a layer's own codes contribute, in any fit; anything on the pairs of neighbouring blocks other than the measured effects themselves (medians 0.32 to 0.51).

Before the freeze a smoke pass ran every script once with two epochs, two prompt pairs per group and two synthetic maps per cell. Only exit codes, the shapes of the tables and the log line of the 410m effects (distance to the stored states, and sums of effects that are recorded already) were looked at.

## Checks

Thresholds are in `layer_dynamics.diagnostics.v11_margins`.

### BB1 — which interval?

Synthetic pairs of maps over 23 and 11 layers (253 and 55 pairs, as in AA1). Both hold the same effects of source, target and distance; what is left of a pair has a known correlation between the maps (0, 0.4, 0.8)
and makes up about 1% of the variance of the first map, as in the measured effects. Its size is the same everywhere, or differs between target layers. 500 pairs of maps in each of the 12 cells. Coverage is the share of 95% intervals that hold the known correlation.

Three methods, all with target layers as the units: **fixed** (what the paper had), **refit** (the effects are taken out again in every resample; a target layer drawn twice brings no new pairs, so a resample has about a third fewer
pairs to estimate source and distance effects from), **jackknife** (one target layer left out at a time, effects taken out again, t quantile on Fisher's scale).

**Rule.** The method with the narrowest intervals among those that cover at least 92% in every cell. If none does, the one whose worst cell is best. It is then used for every agreement after effects are taken out, whatever it gives, including those of App. L.
The paper states its worst coverage, and how often it would find an agreement of 0.4 and of 0.8 at 12 layers. The recorded maps play no part in the choice.

### BB2 — the pairs of neighbouring blocks

The codes of layer j first contain the write of block j − 1, so for the block just before the target the matching term is what the layer's **own** codes contribute. No run saved it. The 24 fits behind the maps of AA1 (CLT and SSM, four networks, three initialisations) are repeated with it saved.
That adds 23 pairs on 410m and 11 on the others, one per target layer.

The comparison of pairs two or more blocks apart stays the main one, for a reason that does not depend on the outcome: a decoder without any path between layers has the same term, so it says nothing about a *cross-layer* score.

| Row | Criterion | Consequence |
|---|---|---|
| **same reading** | each score lies on the same side of distance (ahead, level, behind; interval as in AA1) with and without these pairs, on all four networks | One sentence in §6.4 says so. |
| **the reading changes** | anything else | The cells are named where the comparison is made, and both numbers are given. |

## Described, no row

From recorded tables unless a run is named. All of it is labelled in the paper as added after a review.

- Score − distance for each score and each reference (direct effect at the last position, at all positions, total effect), and for codes the state entering layer j (effects measured again with `--entering`). Beside the bootstrap interval of AA1 a jackknife interval of the same difference.
- Agreement after distance alone and beyond all margins, for the same cells, with the interval of BB1.
- The share of the transcoder's lead left when both arms read two dictionaries, answers and templates resampled.
- The gaps of §6.1 with answers and with templates resampled; the tied model's lead by layer; the state-space model's share of the transcoder's gain in every recorded rank-32 fit; active latents of the solved codes.

## Reproduction gates

The effects measured again must equal the recorded ones to 1e-3 of a target's variance in every pair. Each repeated fit must match the recorded map of its initialisation at a rank correlation of at least 0.99. If one does not, the check it feeds is not reported until the cause is known.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_margins_checks.sh` (one lane, about an hour; ends with `scripts/v11_margins_summary.py`).

# Results — 2026-12-31

All 30 steps ran, none failed. `runs/2026-12-31-v11l-summary/tables/summary.json` holds every number below, `pairs_<network>.csv` the maps, `runs/2026-12-31-v11l-coverage/tables/coverage.csv` the simulation.
**Gates.** The effects measured again equal the recorded ones to 5e-7. The 24 repeated fits order the pairs as the recorded maps do (rank correlation at least 0.998).

| Check | Result | Row |
|---|---|---|
| **BB1** coverage of 95% intervals, worst of 12 settings (range) | fixed 0.51 (to 0.88); refit 0.47 (to 1.00); jackknife 0.83 (to 0.99) | no method reaches 0.92 everywhere, so **the jackknife**, as the best |
| **BB2** score − distance with the nearest pairs, 410m / GPT-2-small / 160m / Qwen2 | CLT +0.06 / −0.01 / +0.07 / +0.03; SSM −0.07 / −0.06 / +0.03 / +0.03; the same side of distance as without them in all eight cells | **same reading** |

- **What the jackknife misses.** Its worst cell is 24 layers with an agreement of 0.8 and equal noise. The statistic reads 0.74 there: it understates a strong agreement. Under no agreement it covers 96–99% and lies above zero in 0.2–3.8% of cases. (The interval in use so far lay above zero in 16–21%.)
- **Power.** An agreement of 0.4 is told from zero in 13–14% of cases at 12 layers and in 91–99% at 24; one of 0.8 in 64–65% and always.

## What this does to the paper

- **An error of ours, corrected.** Every interval beyond the margins in Z3 and AA1 was too narrow. The run tables stay as they are; the paper now quotes the jackknife.
- **Withdrawn:** "both regressions keep a link beyond the margins on all four networks when the write is exchanged at all positions" (memo of AA1–AA6). With the new interval both do on 410m (+0.65 [+0.39, +0.81], +0.52 [+0.37, +0.65]); one lag barely does on GPT-2-small (+0.48 [+0.02, +0.78]) and Pythia-160m
  (+0.42 [+0.04, +0.69]); nothing does on Qwen2. Also withdrawn: the CLT's +0.23 and +0.24 on 410m with the other references ([−0.02, +0.46], [−0.03, +0.47]).
- **Scoped:** the CLT's agreement on single pairs is −0.04 [−0.24, +0.16] on 410m, which excludes the 0.4 asked for. On the 12-layer networks the intervals run from below −0.3 to above +0.7 and decide nothing.
- **Verdict rows of AA1** are decided by point values and do not change ("partial").

## Described (no row)

- **After distance alone:** CLT +0.46 [+0.36, +0.56] / +0.08 [−0.29, +0.43] / +0.74 [+0.51, +0.88] / +0.46 [+0.17, +0.67], untrained 410m +0.64 [+0.58, +0.70]; SSM −0.37 [−0.55, −0.16] / −0.59 [−0.78, −0.32] / +0.44 [−0.38, +0.87] / +0.48 [+0.19, +0.69].
  "It shows which layers matter much overall" therefore holds for the CLT on three of four networks.
- **CLT − distance, other references:** all positions +0.10, −0.01, +0.18, +0.06 (ahead on three; with a jackknife the last is level); total effect +0.01, −0.01, −0.14, +0.01 (level on all); state entering the block +0.05, −0.01, +0.08, +0.03 (the verdicts of the main reference).
- **Kept share of the lead at equal size:** 22% [13, 28] and 48% [32, 65] with answers resampled, [13, 28] and [33, 63] with templates.
- **Gaps of §6.1, templates instead of answers:** interval ends move by at most 0.0008 on the recorded split, 0.0031 for the untrained network, 0.0035 on the object-disjoint split.
- **Tied SSM, single layers:** ahead of the per-layer decoder by at most 0.0013 (at 0, 4, 5 and 12 of 23 layers in the four fits).
- **SSM's share of the CLT's gain at rank 32:** 44% best of grid, 41% penalty from validation, 37% rate to zero, 36% batch size 256, 42% at N = 600, 50% at N = 300.
- **Active latents with solved codes, SSM over per-layer:** 1.66 (MLSAE) and 1.48 (L1).

## Said against these results

- The jackknife covers less than 92% in two of the twelve settings (0.83 and 0.90), both with strong agreement on 24 layers.
- The interval has target layers as its units. That source layers, prompts and fits could have been others is not in it.
- With 48 cells beyond the margins in the table of the paper, a few intervals that barely exclude zero are to be expected.

## Correction, 2026-12-31 (tenth review)

- "It shows which layers matter much overall" is withdrawn as a statement about the transcoder. On Pythia-410m the agreement left after distance alone (+0.46) is an agreement with the sizes of the two updates; with these taken out as well, +0.02 [−0.37, +0.41] is left. The value itself is unchanged. See `runs/v11-size-checks/memo.md` (CC1).
- The synthetic maps of BB1 have independent departures from the margins. With neighbouring departures correlated at 0.5 the jackknife holds zero in 93% to 98% of cases, against 96% to 99% here, and an agreement of 0.8 at 24 layers in 82% against 88% (same memo).
