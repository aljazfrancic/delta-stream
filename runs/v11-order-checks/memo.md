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

## Results — 2027-01-01

Runs `2027-01-01-v11t-*`; rows from `v11_order_summary.py` (`2027-01-01-v11t-summary`: `summary.json`, `per_layer.csv`) and, for one kernel for all layers, `v11_kernel_summary.py` (`2027-01-01-v11t-shared-summary`). Every gate passed: the registered sweeps, cut and uncut, are repeated to 2·10⁻⁷ on all eight stores that have one (Pythia-410m and its two sublayer streams, Pythia-160m, GPT-2-small, -medium and -large, Qwen2). The guard holds: with every layer's prompts permuted the best uncut fit scores at most 0.005. Sums of squares per prompt, layer, number of lags and arm: `tables/layers_sums.csv.gz`, `pooled_sums.csv.gz` and `bands_sums.csv.gz` of each `lags-*` run, and `sums.csv.gz` of each `kernels-*` run.

**JJ1 and JJ2, one uncut fit per layer.** "Gain" is the R² with the number of lags chosen on training prompts minus the R² with one, with the outer ends of the intervals (answers and templates, prompts on generic text). "All inputs" has every input dimension instead of 256 components per lag. The difference in the last columns is between a ridge on the layer's input and the chosen number of lags, both on all inputs.

| Store | Part | k\* median | k\* = 1 | first lag's share | gain, pooled | gain, layers equal | row | on all inputs: gain, row | input − updates | row |
|---|---|---|---|---|---|---|---|---|---|---|
| 410 | class geography | 1 | 18/22 | 0.97 | +0.039 [+0.033, +0.044] | +0.028 [+0.025, +0.033] | further lags add |  |  |  |
| 410 | class language | 1 | 21/22 | 0.99 | +0.019 [+0.014, +0.027] | +0.016 [+0.012, +0.021] | further lags add |  |  |  |
| 410 | class organization | 1 | 19/22 | 0.96 | +0.033 [+0.028, +0.039] | +0.032 [+0.028, +0.036] | further lags add |  |  |  |
| 410 | updates | 1 | 17/22 | 0.96 | +0.047 [+0.041, +0.054] | +0.039 [+0.035, +0.044] | further lags add | +0.022 [+0.019, +0.025], further lags add | −0.004 [−0.005, −0.003] | the input does as well |
| 410 | updates, usable templates | 1 | 21/22 | 0.98 | +0.028 [+0.023, +0.035] | +0.023 [+0.019, +0.027] | further lags add | +0.012 [+0.010, +0.016], one lag is enough |  |  |
| 410 | within templates | 2 | 0/22 | 0.87 | +0.078 [+0.069, +0.090] | +0.081 [+0.074, +0.091] | further lags add | +0.037 [+0.032, +0.045], further lags add | −0.001 [−0.005, +0.002] | the input does as well |
| 410-untrained | updates | 3 | 2/22 | 0.89 | +0.087 [+0.077, +0.096] | +0.089 [+0.079, +0.098] | further lags add | +0.037 [+0.034, +0.040], further lags add | −0.006 [−0.007, −0.006] | the input does as well |
| 410-untrained | updates, usable templates | 2 | 3/22 | 0.91 | +0.071 [+0.056, +0.086] | +0.072 [+0.058, +0.087] | further lags add | +0.030 [+0.026, +0.035], further lags add |  |  |
| 410-untrained | within templates | 5 | 0/22 | 0.76 | +0.165 [+0.147, +0.190] | +0.162 [+0.144, +0.186] | further lags add | +0.077 [+0.064, +0.096], further lags add | −0.004 [−0.007, −0.002] | the input does as well |
| 410-untrained-s1 | updates | 3 | 2/22 | 0.89 | +0.085 [+0.076, +0.094] | +0.087 [+0.078, +0.097] | further lags add | +0.036 [+0.033, +0.039], further lags add | −0.007 [−0.007, −0.006] | the input does as well |
| 410-untrained-s1 | updates, usable templates | 2 | 3/22 | 0.91 | +0.068 [+0.056, +0.081] | +0.070 [+0.058, +0.083] | further lags add | +0.029 [+0.026, +0.033], further lags add |  |  |
| 410-untrained-s1 | within templates | 5 | 0/22 | 0.75 | +0.172 [+0.152, +0.197] | +0.170 [+0.151, +0.194] | further lags add | +0.078 [+0.065, +0.096], further lags add | −0.006 [−0.008, −0.004] | the input does as well |
| gpt2 | updates | 1 | 9/10 | 0.97 | +0.038 [+0.033, +0.044] | +0.029 [+0.026, +0.034] | further lags add | +0.021 [+0.018, +0.024], further lags add | −0.009 [−0.010, −0.008] | the input does as well |
| gpt2 | updates, usable templates | 1 | 10/10 | 0.98 | +0.022 [+0.019, +0.027] | +0.016 [+0.014, +0.020] | further lags add | +0.012 [+0.010, +0.015], one lag is enough |  |  |
| gpt2 | within templates | 2 | 0/10 | 0.90 | +0.055 [+0.044, +0.067] | +0.062 [+0.053, +0.073] | further lags add | +0.032 [+0.025, +0.042], further lags add | −0.005 [−0.011, +0.002] | the input does as well |
| gpt2-untrained | updates | 3 | 0/10 | 0.84 | +0.126 [+0.118, +0.137] | +0.128 [+0.119, +0.138] | further lags add | +0.061 [+0.057, +0.066], further lags add | +0.006 [+0.005, +0.008] | the input is ahead |
| gpt2-untrained | updates, usable templates | 3 | 0/10 | 0.86 | +0.106 [+0.098, +0.116] | +0.107 [+0.099, +0.117] | further lags add | +0.052 [+0.048, +0.058], further lags add |  |  |
| gpt2-untrained | within templates | 3 | 0/10 | 0.80 | +0.131 [+0.116, +0.146] | +0.133 [+0.117, +0.148] | further lags add | +0.063 [+0.056, +0.070], further lags add | +0.020 [+0.014, +0.025] | the input is ahead |
| gpt2-medium | updates | 2 | 9/22 | 0.94 | +0.073 [+0.065, +0.083] | +0.052 [+0.047, +0.058] | further lags add | +0.040 [+0.036, +0.045], further lags add | −0.018 [−0.020, −0.016] | the updates are ahead |
| gpt2-medium | updates, usable templates | 1 | 17/22 | 0.97 | +0.048 [+0.043, +0.053] | +0.032 [+0.029, +0.036] | further lags add | +0.024 [+0.021, +0.027], further lags add |  |  |
| gpt2-medium | within templates | 3 | 0/22 | 0.85 | +0.082 [+0.069, +0.094] | +0.087 [+0.081, +0.096] | further lags add | +0.040 [+0.033, +0.048], further lags add | −0.014 [−0.019, −0.009] | the input does as well |
| gpt2-large | updates | 2 | 8/34 | 0.91 | +0.104 [+0.092, +0.116] | +0.076 [+0.067, +0.084] | further lags add | +0.052 [+0.046, +0.058], further lags add | −0.029 [−0.032, −0.027] | the updates are ahead |
| qwen | updates | 2 | 7/22 | 0.94 | +0.083 [+0.076, +0.091] | +0.057 [+0.052, +0.062] | further lags add | +0.043 [+0.039, +0.048], further lags add | −0.022 [−0.024, −0.020] | the updates are ahead |
| qwen | updates, usable templates | 1 | 15/22 | 0.96 | +0.061 [+0.054, +0.068] | +0.040 [+0.036, +0.044] | further lags add | +0.028 [+0.025, +0.032], further lags add |  |  |
| qwen | within templates | 3 | 0/22 | 0.85 | +0.103 [+0.092, +0.117] | +0.109 [+0.100, +0.119] | further lags add | +0.050 [+0.044, +0.058], further lags add | −0.025 [−0.028, −0.023] | the updates are ahead |
| p160 | updates | 1 | 10/10 | 0.98 | +0.013 [+0.010, +0.018] | +0.020 [+0.017, +0.024] | further lags add | +0.006 [+0.004, +0.009], one lag is enough | +0.000 [−0.001, +0.002] | the input does as well |
| p160 | updates, usable templates | 1 | 10/10 | 1.00 | +0.002 [+0.002, +0.003] | +0.004 [+0.004, +0.005] | one lag is enough | +0.001 [−0.000, +0.002], one lag is enough |  |  |
| p160 | within templates | 1 | 8/10 | 0.97 | +0.002 [−0.001, +0.012] | +0.006 [−0.027, +0.029] | open | +0.001 [−0.002, +0.007], one lag is enough | +0.003 [+0.001, +0.010] | the input is ahead |
| p70 | updates | 1 | 4/4 | 0.99 | +0.014 [+0.008, +0.020] | +0.012 [+0.007, +0.017] | one lag is enough | +0.009 [+0.004, +0.014], one lag is enough | +0.006 [+0.003, +0.009] | the input is ahead |
| p70 | updates, usable templates | 1 | 4/4 | 0.99 | +0.011 [+0.005, +0.017] | +0.009 [+0.004, +0.014] | one lag is enough | +0.008 [+0.003, +0.013], one lag is enough |  |  |
| p70 | within templates | 2 | 0/4 | 0.91 | +0.057 [+0.044, +0.075] | +0.048 [+0.038, +0.059] | further lags add | +0.043 [+0.029, +0.059], further lags add | +0.027 [+0.015, +0.046] | the input is ahead |
| generic | updates | 3 | 5/22 | 0.84 | +0.008 [+0.005, +0.017] | +0.051 [+0.047, +0.057] | further lags add | +0.007 [+0.004, +0.014], further lags add | +0.003 [+0.002, +0.007] | the input is ahead |
| generic-untrained | updates | 5 | 0/22 | 0.62 | +0.214 [+0.207, +0.221] | +0.219 [+0.212, +0.225] | further lags add | +0.110 [+0.107, +0.114], further lags add | +0.027 [+0.024, +0.029] | the input is ahead |
| mlp | updates | 1 | 19/22 | 0.97 | +0.038 [+0.033, +0.045] | +0.030 [+0.026, +0.034] | further lags add | +0.018 [+0.015, +0.021], further lags add |  |  |
| mlp | updates, usable templates | 1 | 22/22 | 0.98 | +0.022 [+0.018, +0.028] | +0.016 [+0.014, +0.020] | further lags add | +0.010 [+0.008, +0.012], one lag is enough |  |  |
| mlp | within templates | 2 | 1/22 | 0.88 | +0.064 [+0.056, +0.075] | +0.070 [+0.062, +0.080] | further lags add | +0.034 [+0.028, +0.042], further lags add |  |  |
| mlp-untrained | updates | 2 | 4/22 | 0.91 | +0.070 [+0.061, +0.078] | +0.072 [+0.063, +0.080] | further lags add | +0.030 [+0.027, +0.032], further lags add |  |  |
| mlp-untrained | updates, usable templates | 2 | 6/22 | 0.93 | +0.057 [+0.046, +0.070] | +0.058 [+0.048, +0.071] | further lags add | +0.022 [+0.019, +0.026], further lags add |  |  |
| mlp-untrained | within templates | 5 | 1/22 | 0.75 | +0.169 [+0.149, +0.198] | +0.162 [+0.142, +0.189] | further lags add | +0.068 [+0.058, +0.083], further lags add |  |  |
| attn | updates | 2 | 6/22 | 0.92 | +0.080 [+0.070, +0.091] | +0.078 [+0.069, +0.088] | further lags add | +0.056 [+0.049, +0.064], further lags add |  |  |
| attn | updates, usable templates | 1 | 12/22 | 0.95 | +0.055 [+0.047, +0.066] | +0.053 [+0.047, +0.061] | further lags add | +0.038 [+0.033, +0.046], further lags add |  |  |
| attn | within templates | 3 | 0/22 | 0.85 | +0.103 [+0.091, +0.118] | +0.097 [+0.089, +0.107] | further lags add | +0.080 [+0.069, +0.092], further lags add |  |  |
| attn-untrained | updates | 3 | 0/22 | 0.82 | +0.143 [+0.129, +0.161] | +0.144 [+0.129, +0.161] | further lags add | +0.049 [+0.046, +0.054], further lags add |  |  |
| attn-untrained | updates, usable templates | 3 | 0/22 | 0.86 | +0.112 [+0.096, +0.132] | +0.112 [+0.096, +0.133] | further lags add | +0.046 [+0.041, +0.052], further lags add |  |  |
| attn-untrained | within templates | 3 | 0/22 | 0.82 | +0.135 [+0.113, +0.164] | +0.135 [+0.113, +0.164] | further lags add | +0.055 [+0.046, +0.068], further lags add |  |  |

*One lag is enough* in every trained network: **no** (Pythia-70m alone, on raw updates). The sentence on the input stays for the networks that have one of the first two rows, and names the others: Qwen2, and GPT-2-medium and GPT-2-large, which we added later.

**JJ3: not in every network.** First lag's share of the best score, median over layers, usable templates, raw → within: Pythia-410m 0.98 → 0.87, GPT-2-small 0.98 → 0.90, Qwen2 0.96 → 0.85, Pythia-70m 0.99 → 0.91, and Pythia-160m 1.00 → 0.97, which is less than 0.05 and has a median k\* of 1 in both. So the numbers stand without a contrast.

**JJ4: not stationary** in every store, raw and within templates, and every off-diagonal is negative in each. The planted data are positive in every cell, +0.20 to +0.84 on Pythia-410m's and +0.53 to +1.00 on GPT-2-small's (`lags-410-planted`, `lags-gpt2-planted`). "Kept" compares one uncut AR(5) kernel for all layers with one per band and one per layer.

| Store | Part | every off-diagonal | range | largest share of a band's own R² | one kernel for all layers keeps, of the bands' own | of one per layer |
|---|---|---|---|---|---|---|
| 410 | updates | negative (not stationary) | −2.46 to −0.70 | −0.77 | 89% / 88% / 96% | 87% / 82% / 87% |
| 410 | within templates | negative (not stationary) | −0.74 to −0.12 | −0.27 | 31% / 42% / 96% | 26% / 30% / 82% |
| 410-planted | planted | positive (stationary) | 0.20 to 0.84 | 0.98 | 102% / 101% / 101% | 103% / 110% / 105% |
| 410-untrained | updates | negative (not stationary) | −1.18 to −0.76 | −1.01 | 86% / 91% / 91% | 82% / 79% / 77% |
| 410-untrained | within templates | negative (not stationary) | −0.43 to −0.22 | −0.39 | 55% / 76% / 80% | 46% / 51% / 55% |
| 410-untrained-s1 | updates | negative (not stationary) | −1.14 to −0.74 | −0.98 | 87% / 92% / 91% | 82% / 80% / 78% |
| 410-untrained-s1 | within templates | negative (not stationary) | −0.55 to −0.21 | −0.39 | 56% / 77% / 78% | 46% / 51% / 52% |
| attn | updates | negative (not stationary) | −2.26 to −0.58 | −0.66 | 91% / 89% / 89% | 90% / 82% / 70% |
| attn | within templates | negative (not stationary) | −0.84 to −0.13 | −0.37 | 41% / 59% / 91% | 34% / 44% / 71% |
| generic | updates | negative (not stationary) | −148.64 to −0.05 | −0.05 | 99% / −16% / 97% | 99% / −15% / 94% |
| generic-untrained | updates | negative (not stationary) | −0.36 to −0.25 | −0.76 | 49% / 67% / 63% | 37% / 35% / 33% |
| gpt2 | updates | negative (not stationary) | −2.03 to −0.83 | −1.08 | 54% / 75% / 97% | 51% / 69% / 87% |
| gpt2 | within templates | negative (not stationary) | −0.69 to −0.20 | −0.50 | −54% / −19% / 99% | −40% / −13% / 83% |
| gpt2-large | updates | negative (not stationary) | −0.84 to −0.34 | −0.38 | 62% / 81% / 96% | 61% / 72% / 80% |
| gpt2-medium | updates | negative (not stationary) | −0.89 to −0.59 | −0.66 | 67% / 80% / 97% | 65% / 73% / 85% |
| gpt2-medium | within templates | negative (not stationary) | −0.56 to −0.14 | −0.35 | −24% / 20% / 99% | −20% / 14% / 84% |
| gpt2-planted | planted | positive (stationary) | 0.53 to 1.00 | 1.00 | 102% / 100% / 100% | 104% / 100% / 100% |
| gpt2-untrained | updates | negative (not stationary) | −0.52 to −0.47 | −1.03 | 64% / 65% / 61% | 47% / 44% / 41% |
| gpt2-untrained | within templates | negative (not stationary) | −0.39 to −0.37 | −0.97 | 56% / 61% / 56% | 39% / 38% / 35% |
| mlp | updates | negative (not stationary) | −2.20 to −0.66 | −0.72 | 89% / 90% / 97% | 87% / 85% / 89% |
| mlp | within templates | negative (not stationary) | −1.14 to −0.09 | −0.19 | 35% / 47% / 96% | 30% / 34% / 84% |
| p160 | updates | negative (not stationary) | −2.68 to −0.33 | −0.38 | 73% / 74% / 97% | 70% / 66% / 92% |
| p160 | within templates | negative (not stationary) | −0.50 to −0.03 | −0.05 | 2% / 26% / 100% | 1% / 18% / 97% |
| p70 | updates | negative (not stationary) | −0.98 to −0.28 | −0.32 | 95% / 94% / 98% | 95% / 93% / 96% |
| p70 | within templates | negative (not stationary) | −0.52 to −0.03 | −0.06 | 36% / 66% / 87% | 36% / 59% / 77% |
| qwen | updates | negative (not stationary) | −2.13 to −0.50 | −0.56 | 74% / 69% / 97% | 72% / 62% / 86% |
| qwen | within templates | negative (not stationary) | −1.19 to −0.09 | −0.19 | −18% / −22% / 99% | −15% / −15% / 84% |

**JJ5, changed minus neutral preamble, uncut** (one kernel for all layers; answers and templates). The rise at 15 and 20 lags is the cut's. Uncut the score is never above, and below the ±0.05 band at 2 to 10 lags.

| lags | neutral | changed | difference, uncut | row | cut |
|---|---|---|---|---|---|
| 1 | 0.597 | 0.562 | −0.035 [−0.049, −0.021] | level | −0.019, level |
| 2 | 0.688 | 0.648 | −0.040 [−0.052, −0.027] | below | +0.005, level |
| 3 | 0.731 | 0.687 | −0.043 [−0.055, −0.031] | below | +0.012, level |
| 5 | 0.775 | 0.729 | −0.046 [−0.057, −0.035] | below | +0.013, level |
| 10 | 0.813 | 0.764 | −0.049 [−0.060, −0.038] | below | +0.011, level |
| 15 | 0.810 | 0.790 | −0.020 [−0.033, −0.005] | level | +0.052, above |
| 20 | 0.872 | 0.857 | −0.015 [−0.025, −0.003] | level | +0.057, above |

**JJ6.** One kernel for all layers, rows of check HH with the cut and without: 35 of 38 are the same. The others are shares near a threshold: what a template's other prompts keep is *partial* on GPT-2-small (0.76; with the cut *mostly between templates*, 0.88) and *mostly within* on its untrained copy (0.48; *partial*, 0.57), and what is kept on new templates is *partial* on Pythia-160m (0.79; *carries to new templates*, 0.80). No sentence of the paper rests on these rows with this estimator.

**JJ7, SSM minus per-layer decoder of its size, over three dictionaries.** Training and test codes solved: at the SSM's sparsity −0.0025 [−0.0032, −0.0021] (MLSAE), −0.0021 [−0.0030, −0.0015] (L1), +0.0102 [+0.0086, +0.0118] (TopK); at the per-layer decoder's sparsity −0.0025 [−0.0032, −0.0021], −0.0027 [−0.0034, −0.0021], +0.0038 [+0.0027, +0.0049]. Rows **behind, behind, ahead**. Protocol training, test codes solved, at the SSM's sparsity: +0.027, +0.036, +0.023. At equal penalty the per-layer decoder uses 1.12, 1.25 and 1.13 times the latents (1.07, 1.22, 1.08 after protocol training). So the sentence "no lead is left over any of three dictionaries" goes.

**The ridge of Gate 1 at rank 128, in four versions** (average over layers).

| Store | as recorded | intercept of the cut map | cut in the fitted values | uncut | pooled: recorded / own intercept / fitted values / uncut |
|---|---|---|---|---|---|
| 410 | 0.602 | 0.771 | 0.908 | 0.921 | 0.609 / 0.770 / 0.905 / 0.918 |
| 410-untrained | 0.112 | 0.470 | 0.858 | 0.914 | 0.123 / 0.474 / 0.860 / 0.914 |
| 410-untrained-s1 | 0.096 | 0.472 | 0.862 | 0.917 | 0.112 / 0.475 / 0.865 / 0.918 |
| gpt2 | 0.146 | 0.725 | 0.903 | 0.912 | 0.452 / 0.727 / 0.888 / 0.899 |
| gpt2-untrained | 0.184 | 0.525 | 0.711 | 0.799 | 0.198 / 0.520 / 0.698 / 0.783 |
| gpt2-medium | −0.436 | 0.623 | 0.865 | 0.882 | 0.232 / 0.640 / 0.832 / 0.853 |
| gpt2-large | 0.182 | 0.568 | 0.829 | 0.858 | 0.295 / 0.528 / 0.768 / 0.806 |
| qwen | 0.562 | 0.729 | 0.883 | 0.901 | 0.460 / 0.681 / 0.847 / 0.869 |
| p160 | 0.772 | 0.842 | 0.875 | 0.880 | 0.839 / 0.898 / 0.931 / 0.934 |
| p70 | 0.879 | 0.899 | 0.902 | 0.904 | 0.891 / 0.915 / 0.920 / 0.922 |
| generic | 0.432 | 0.449 | 0.492 | 0.519 | 0.948 / 0.950 / 0.960 / 0.962 |

GPT-2-small and Pythia-410m differ by 0.005 when cut in the fitted values, so "far less low-rank" goes.

**Described, no row.** Inside the 50 persistent directions AR(1) with one uncut kernel scores 0.72 on the trained Pythia-410m against 0.80 and 0.81 on the untrained copies, and 0.84 against 0.43 on GPT-2-small (`persistent directions` in the shared summary). Latents with a namesake at cosine 0.7 one, two, five and eleven layers on: 0.53, 0.43, 0.27, 0.12 (L1) and 0.15, 0.11, 0.05, 0.01 (TopK); a random partner gives below 0.001.

## Where the results went against the paper, and what changed

- **k\* ≈ 1, "first-order", "one preceding update is enough" and "real but reconstruction-negligible" are withdrawn** in every section. They compared a whole fit with cut ones. §4.2 is written anew, Table 3 has k\* as registered and without the cut, and Figs. 1, 2 and 5 show both.
- **Against us as well:** further lags add on raw updates on six of seven trained networks, and within templates on five of six (open on Pythia-160m), and the gain is larger on untrained copies. With all inputs the gains are about half, and one lag is then enough on raw updates of Pythia-160m and 70m. The size of the gain depends on the 256 components, and the paper says so.
- **On three of seven trained networks the layer's input does not do as well as the updates before it**: GPT-2-medium (0.018 behind), Qwen2 (0.022) and GPT-2-large (0.029). The paper had said that it does better everywhere, from one network.
- **One kernel for all layers.** Without the cut the exchange with other prompts of a template keeps 83% of Pythia-410m's score (92% with the cut), and the template's mean update scores about as much as that estimator. T1, T4, T5, the templates, the sublayer writes, the classes and the transfer between networks are quoted without the cut from now on. The registered sweep, Gate 1, H2's bands and k\* keep their recorded values, named as cut.
- **H2 and Gate 2 stand.** Branch B's first-order state was argued from k\* ≈ 1. That argument is gone, and the model is as it was.
- **GPT-2's "anomaly" was our intercept.**
- **No claim at equal size is left** in either direction. The numbers stand in §6.1 and App. H.

## Changed after the freeze

- **A bug in the summary, found before its first recorded run:** it read each layer's chosen number of lags in the order of the file, which sorts layers as text. Fixed, with a guard and a test.
- **A second one, found at its first complete run:** `v11_kernel_summary.py` took the column with the index of the layer for the residual of the other estimator in runs that have only one. It stopped with an error and had written nothing. Fixed, with a test.
- `v11_kernel_summary.py` writes the new key `persistent directions`.
- **Which code the runs used.** Most runs started while the tree had uncommitted changes (`dirty` in their `meta.json`). One of these changes concerns a script that made results: `v11_lag_order.py` got the option `--sets` (which layers the fits with one kernel for all layers are scored on) at 10:01 UTC and `--updates-only` (no fits within templates) at 13:11 UTC. Neither changes a fit that is made. Runs with the edited script: `lags-gpt2`, `-p160`, `-qwen`, `-mlp`, `-generic`, `-wrapped`, `-perturbed`, `-attn-untrained`, `-mlp-untrained`, `-gpt2-medium`, `-410-planted` and `-gpt2-planted` (`--sets`), and `-gpt2-large` (both options). They name commit `508f834`, and the script they used is in `66ce999`, from which they can be repeated (one help text was worded anew after the start of `-gpt2-large`). `lags-attn`, `-p70`, `-gpt2-untrained` and `-generic-untrained` used the script of `508f834`, and the three `lags-410*` runs started from a clean `1f7dc74`. The uncommitted changes during the other runs were in figures, comments, summaries and the paper.
- **Reductions.** The full grid (every target set, every prompt set) ran on Pythia-410m, its two untrained copies, Pythia-70m, untrained GPT-2-small, the attention writes and untrained generic text. To save time the other stores were fitted on each number of lags' own layers only (`--sets own`), the context stores with one kernel only (`--parts pooled`), the untrained sublayer stores with one per layer only (`--parts layers`) and GPT-2-large on raw updates only (`--updates-only`). No row needs what was left out.
- **GPT-2-medium and GPT-2-large were added** (not in the list of models above), because Table 3 gives their k\*. Their activations had not been kept. They were collected again with the recorded scripts, seed and configuration (`dataset-gpt2-*`, `collect-gpt2-*`). The statistics of both datasets and both collections are identical to the recorded ones.
- Runs were started by hand in another order than `run_v11_order_checks.sh` has, several at a time. Two were stopped without results and repeated. The latents' namesakes were run again because the first run had ended before it wrote its table. The script now lists what was run.

## Said against these results

- The penalty, rank and number of lags are chosen on 15% of the training prompts, which share templates and answers with the test prompts. The template-disjoint numbers of check HH are for one lag only.
- 256 components per lag is a cut, too, the same for every lag. With all inputs the gains are smaller, and nothing here says which of the two sizes is the better description.
- Most point estimates on Pythia-410m were known before the rules.
