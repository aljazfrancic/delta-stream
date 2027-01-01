# v1.1 post-hoc check JJ — regressions on earlier updates without a rank cut, and the two errors behind it

**Models:** Pythia-410m-deduped and two untrained copies, GPT-2-small and one untrained copy, Qwen2-0.5B, Pythia-160m and Pythia-70m; generic text, sublayer writes and the context control on Pythia-410m.
**Status:** estimators, rows and code **committed 2027-01-01, before any run named here exists** (smoke runs on Pythia-70m went to a temporary directory). Everything is **post hoc** relative to the pre-registered protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A seventeenth whole-paper review (our own, reviewer-2 reading, 8 findings) found two errors in how we cut fitted maps to a low rank. Both are **errors of ours**, and both are in code that the pre-registered steps used.

1. **The order of the dependence on earlier updates was read from kernels whose cut depends on the number of lags.** Every fitted kernel is cut to a rank by an SVD of its coefficients. The sweeps for k\* use rank 256 on 256 components per lag, so the fit with one lag is not cut at all and the fit with k lags keeps 256 of its 256·k directions. The cut keeps the directions with the largest *coefficients*. The inputs have very unequal variance, and the directions with most of it have small coefficients, so the cut costs much, and more with every lag. "One preceding update is enough on raw updates", "lags ≥ 2 add +0.018", "longer lags cost up to 0.037", "k\* = 1 at every depth" and "reconstruction-negligible" compare an uncut fit with cut ones.
2. **The low-rank ridge keeps the intercept of the full map.** `fit_lowrank_ridge` predicts with `x W_r + b`, where `b` belongs to the uncut `W`. The error `(W_r − W) x̄` is in every prediction, and the residual stream has a large mean. Gate 1's recorded 0.602 and the "anomaly" of GPT-2-small (0.146 at rank 128 against 0.91 uncut) contain it.

The registered tests, their recorded values and the gate verdicts stay as they were registered. This check gives the numbers without the two errors, and decides which sentences of the paper are left.

## What was already known when this was written

**Not blind.** The review computed, for Pythia-410m: fits per layer uncut, penalty by GCV (k\* = 1 at 15 layers, 2 at seven, 3 at ℓ = 17; best over one lag +0.043 in the median, +0.091 at most; best R² 0.908 on average); the same with penalty and rank chosen on training prompts (k\* 1 at 18, 2 at four, 3 at one; +0.036 and +0.085) and for GPT-2-small (k\* = 1 everywhere, +0.027 and +0.042); the last four layers with a kernel for all of them (uncut 0.777 with one lag to 0.892 with fifteen; cut in the fitted values to rank 128 0.768 to 0.854); k\* of the bands uncut on 410m, Qwen2, GPT-2-small and 160m (2/3/5, 2/3/5, 1/2/2, 1/2/1); the MLP writes (k\* = 2 at ℓ = 18, 20, 21, 22) and the attention writes (median 3); within templates on 410m k\* = 3 at nine layers, 5 at seven, at most 2 at seven, first lag 81% of the best, +0.10 (at most 0.18); the cross-band table of 410m uncut (trained −0.70 to −2.31, untrained −0.76 to −1.18); a ridge on the layer's input ahead of every lag fit at all 23 layers of 410m, by 0.014 on average; the ridge of Gate 1 in all four versions on four networks (layer average at rank 128, recorded / intercept refit / cut in the fitted values / uncut: 410m 0.602 / 0.771 / 0.908 / 0.921; GPT-2-small 0.146 / 0.725 / 0.903 / 0.912; 160m 0.772 / 0.842 / 0.875 / 0.880; Qwen2 0.562 / 0.729 / 0.883 / 0.901); and the margins at equal sparsity with operators frozen at penalty 1.
**Known from our own records:** the column `full` of every registered sweep (one kernel for all layers, uncut): 0.598, 0.690, 0.736, 0.782, 0.822, 0.841, 0.891 on 410m for k = 1 to 20; 0.872 to 0.857 for the context control at k = 20; the `full` entries of check R; every kernel per layer of check HH, where the rank was chosen on training prompts and "no cut" won in all but four of the 980 fits whose choice is on record, so those numbers are free of the first error.
**Seen by us while writing the code:** six layers of 410m with a fixed penalty (a second lag helps at each, and the cut reverses it), the four layer averages of 410m's ridge, and every cell of Pythia-70m.
All of these are **descriptive**. Rows that they already decide are marked *known* below.

**Not seen by anybody, as far as we know:** every interval; the order per layer on Qwen2, 160m, the untrained networks, generic text and per relation class without the cut; within templates on any network but 410m and 70m; all inputs in place of 256 components per lag; the cross-band tables of the other networks within templates; the rows of check HH for an uncut kernel for all layers; the context control per number of lags with intervals; decoders of equal size trained at a second penalty.

## Estimators

Shared code: `diagnostics/reduced_rank.py`, `v11_kernels.fit_kernels`, `lowrank_ridge.py` (tests in `tests/test_v11_order_checks.py`, one of them on data with a large mean). Ridge with an intercept per layer, held-out R² about the layer's training mean, the registered split and sweep of lags.

- **uncut** — 256 principal components per lag, no rank. This arm decides every row.
- **lowrank** — cut to a rank of 16 to 128 *in the fitted values* (reduced-rank regression), the intercept refit.
- **all** — uncut on all 1,024 (768, 896, 512) inputs per lag. The 256 components are a cut as well, made before the fit and the same for every lag; this arm shows whether the order depends on it.

Penalty and rank are chosen on a random 15% of the *training* prompts. So is the number of lags wherever a fit with several lags is *compared* with the fit with one. k\* keeps its registered definition (the fewest lags within 5% of the best test score) and is reported beside that. Residual sums are saved per test prompt; intervals are 95% percentile bootstraps (10,000), answers and templates resampled. "Both measures" are variance pooled over layers, and layers counted alike.

## Rows

| | Statistic | Rows and what the paper may say |
|---|---|---|
| **JJ1** | per layer, number of lags chosen on training prompts minus one lag; k\*. For every network, raw and within templates; also generic text, the sublayer writes and each relation class | **one lag is enough**: k\* = 1 at 90% of the layers with a choice and the gain at most 0.02 at the upper end of every interval. **further lags add**: every interval of both measures above zero. Else **open**. "First-order", "k\* ≈ 1" and "one update is enough" may stand for raw updates only if *every* trained network has the first row. (*Known*: 410m has the second or third, so they go; what replaces them depends on the others.) The contrast "real but negligible" goes in any case. |
| **JJ2** | the layer's own input against the updates before it, both uncut on all inputs, the number of lags chosen on training prompts | **the input is ahead** (every interval above zero); **does as well** (at most 0.02 behind at the lower end, and at 95% of the best lag fit at 80% of the layers); **the updates are ahead**; **open**. The paper's sentence stays for the networks with the first two rows and names the others. |
| **JJ3** | the first lag's share of the best R², median over layers, within templates against raw, on the same prompts | "needs more lags within templates" stays only if the share is lower by 0.05 or more and the median k\* higher on all five trained networks. Else the numbers stand without the contrast. |
| **JJ4** | H2 with uncut kernels per band, raw and within templates, every network, and the planted data | **not stationary** if no kernel keeps 90% of another band's own R² (the registered tolerance). "Every off-diagonal is negative" is said only for the tables where it is so. The planted data must be positive in every cell. If a trained network turns out stationary, the paper says that the registered verdict rests on the cut. |
| **JJ5** | the context control, changed minus neutral preamble at each number of lags | check HH11's rule (±0.05 level). The rise at k = 20 is *known* to come from the cut. |
| **JJ6** | every row of check HH for the kernel for all layers, without its rank cut | a sentence that quotes this estimator stays if the row is the same; else it says that the cut decides, or goes. |
| **JJ7** | the SSM against the per-layer decoder of its size over three dictionaries, codes solved, at the SSM's sparsity and at the per-layer decoder's, the other arm trained at a second penalty | **ahead** or **behind** if both intervals lie on that side; else **no lead shown**. With training codes solved: the sentence "no lead is left over any of three dictionaries" stays only if no dictionary has the row *ahead*. If the dictionaries differ, the paper gives the numbers and claims nothing. |

**Also decided now.**
- The sentence that GPT-2's map from input to update is "far less low-rank than Pythia's" goes if, cut in the fitted values to rank 128, the two networks' layer averages are within 0.02 of each other (*known*: they are).
- The order is called the same across relation classes only if all three have one row and one median k\*; generic text is said to differ only if its row or its median differs.
- "Large memoryless channel beside a small one with a long memory" (sublayers, raw) stays as a description of the raw scores only if the MLP write has *one lag is enough* and the attention write *further lags add*.

**Guard.** With every layer's prompts permuted, no uncut fit may score above 0.01 for any number of lags. **Gate.** The registered sweeps, cut and uncut, have to be repeated to 10⁻³.

## Where maps are cut in this repository

Every place found by reading all code that calls an SVD, a ridge or `coef_at_rank`. "Uneven" means that the cut can cost the arms of a comparison differently.

| Place | Cut | Uneven between |
|---|---|---|
| Low-rank ridge, Gate 1 (`step3_ridge`, `verify_store`, `v11_output_dimension`) | 16–128, and the intercept | layers, networks; not the verdict's baseline, which scores below the mean |
| Registered sweep and its null, Table 3 (`step5_ar`) | 16–128, best on test | numbers of lags, networks |
| Context control (`step5_context_null`) | 16–128 | numbers of lags, prompt sets |
| k\* per layer, band, class, on generic text, for sublayers, within templates (`step2_kstar`, `v11_kernel_sharing`) | 256 | numbers of lags |
| H2: band kernels, distances, angles, resampled refits, planted data (`step1_stationarity`, `v11_band_gain`, `v11_h2_controls`) | 256 with five lags | bands; fitted on all bands or on one |
| T1, T2, T4, T5 and the common-depth table (`phase4_pressure_tests`, `r13_common_depth_pressure`) | 16–128 | networks, prompt sets, removed directions |
| Templates, same answer, new templates (`v11_template_confound`, `v11_within_template`) | 16–128 | networks; raw and within templates |
| Classes, networks with and without a rotation (`v11_kernel_sharing`, `v11_kernel_transfer`, `v11_seed_transfer`, `v11_layer_transfers`) | 128 | own and foreign kernels |
| Token positions (`step3_tokenpos`, `v11_token_positions`) | 256 with one lag | nothing: no cut |
| One kernel per layer (`v11_layer_kernels`) | chosen on training prompts, "none" almost everywhere | nothing |
| Granger tests | none (32 components of the response) | nothing |
| The layer's input against updates within templates (`v11_within_template`), references of §6 (`v11_layer_codes`, `v11_pair_scores`, `v11_subject_state`) | none | nothing |
| Class transfer of the SSM | no cut; its intercept was corrected by check Q1 | — |

The SSM and the decoders of §6 have their rank by construction and are not cut after the fit.

## Descriptions without a row

From the same review, known before: latents of equal index in two layers' trained dictionaries (`scripts/v11_slot_twins.py`); the decay of the state's contributions on the other networks (`2027-01-01-v11s-descriptions`, on record).

## Running

`V11_DATE=2027-01-01 scripts/run_v11_order_checks.sh`. Rows: `scripts/v11_order_summary.py`.
