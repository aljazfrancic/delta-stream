# v1.1 post-hoc checks N–X — what the reconstruction, AR and transfer scores can be read as

**Model:** Pythia-410m-deduped (L=24, D=1024), query-position residuals, N = 1,555
(1,244 train / 311 test, seed 0), unless a row names another store.
**Status:** design, statistics and verdict rows **frozen 2026-12-29, before any run named here
exists**. Everything is **post hoc** relative to the pre-registered protocol (`docs/`,
untouched) and to paper v1.0. Results are appended below under a dated heading; the sections
above them stay as written.

## Why

A fifth whole-paper review (2026-12-28), written as a hostile referee would, asked of each
headline what else could produce the same number. Five answers were not controlled for:

1. the SSM can write into up to 64 output dimensions per layer, the per-layer decoder it is
   compared with into 32;
2. codes re-inferred against the test update may score well whatever the latents mean;
3. every prompt of a template ends in the same token, so what a template shares is
   predictable without following any example through depth;
4. the cross-class test carried the training class's intercept to the other class;
5. the causal threshold (0.20) cannot be met on prompts answered with p < 0.20.

## What was already known when this was frozen

The review measured the following in scratch, single runs, no criteria. **The checks were
designed around them, so the cells named here are not blind.** Where a row's outcome is
already decided by them, the check says so.

- **N.** Per-layer PCA, held out, r = 16/32/64: 410m 0.772/0.841/0.889, untrained
  0.660/0.719/0.774, GPT-2-small 0.773/0.848/0.902. The step from 32 to 64 (+0.048, +0.055, +0.054) is as
  large as the SSM's equal-rank gain on the same stores (+0.046, +0.048, +0.048). The per-layer
  rank-32 decoder scores 0.830, so a tied SSM has at most about +0.012 of room.
- **O.** MLSAE, one shuffle, 100 steps: SSM 0.876 → 0.861, per-layer r32 0.830 → 0.820, r64
  0.872 → 0.842, at 2.5 to 4.5 times as many active latents. At 0 steps the shuffled decoders
  are far below zero.
- **P.** 77 templates, none in two classes. Within-template derangement keeps 93% of the trained
  AR(1) R² (GPT-2-small 88%, untrained 100%). AR(1) on template residuals 0.376 against 0.137 and 0.129
  untrained (GPT-2-small 0.492 against 0.181); with 50 directions removed 0.298 against 0.134/0.126 (0.349
  against 0.174). k* on residuals 2–3 at seven depths. A template's most common answer is right
  for 28% of test prompts, the overall one for 11%. Granger still 112/112 on residuals.
- **Q.** Refitting only the intercept takes the recorded off-diagonal from −0.19 to +0.37 on
  average (recorded bias, no shuffle control per cell). An AR(1) kernel with refitted intercepts
  still fails across classes (−0.09 to −0.43).
- **R.** Pooled over own-band R²: 0.77/0.74/0.96 at rank 256, 0.89/0.88/0.96 at full rank.
- **S.** Trained against untrained map correlation 0.964, Null 2's 0.964. Decided.
- **T.** Clean probability: median 0.275, 28.6% of prompts below 0.20.
- **V.** τ on the untrained fits 1.60 and 1.62, gap-2 ratios 0.55 and 0.57.
- A smoke pass on toy data or one outer iteration, scores not looked at.

**Not seen:** the tied SSM, the scrambled-depth fits, anything solved with shuffled latents, the L1 dictionary
under O, Pythia-160m, Pythia-70m and Qwen2 under P, the template-disjoint kernel, probe and
reconstruction gaps (P3, P6, P7), the cross-band table on residuals (P5), the class-or-template
control (Q2), the latent ablation (T), the scrambled state path (V), transcoder refits and the
rank-312 decoder (X).

## Checks

All shares are read by the same rule: every cell must agree, anything else is "partial" and is reported with
its values. Thresholds are in `v11_checks.THREE_WAY`. Fits use the exact bias of check J.

### N — is the equal-rank gain a matter of output dimensions?

**N1.** The SSM refit with the state writing through the feedthrough's output factor (`tie_output`): the same
state path, the per-layer decoder's 32 output dimensions. MLSAE seeds 0–2 and L1, re-inference protocol, against
check J's fits. Share left = (tied − per-layer r32) / (SSM − per-layer r32).

| Row | Criterion | Consequence |
|---|---|---|
| **output dimension** | share ≤ 0.2 in all four cells | The +0.046 is no longer read as evidence for a cross-layer state. Abstract, §6.1 and conclusion say that it is what a second set of output dimensions is worth, and that depth coverage and network growth inherit this. |
| **cross-layer path** | ≥ 0.8 in all four | The reading stands; the control is added. |
| partial | otherwise | Shares quoted wherever the gain is. |

The same row, one cell, for frozen sources (check J's rank-32 protocol), where the codes cannot
adapt and an earlier layer's codes are real extra input.

**N2.** Codes and updates permuted together across examples, independently per depth: every layer keeps its data,
nothing links the layers. Ratio = equal-rank gain there / real gain, MLSAE and L1.

| Row | Criterion | Consequence |
|---|---|---|
| **needs no cross-layer structure** | ≥ 0.8 on both | Said next to every equal-rank gain in the re-inference protocol. |
| **needs cross-layer structure** | ≤ 0.2 on both | The reading stands on this control. |

### O — do the re-inferred scores depend on which latent is which?

Within each layer the alive latents' decoders are permuted (local write and state write together), the
intercept refit on 384 train prompts, the test scored as in the paper. Three shuffles, three arms, two dictionaries.
Retention = shuffled / fitted R² at 100 steps.

| Row | Criterion | Consequence |
|---|---|---|
| **insensitive to feature identity** | ≥ 0.9 in all six cells | The paper says that the re-inferred R² measures the span of the decoder, not its features, and names which claims rest on it. |
| **feature identity matters** | ≤ 0.5 in all six | Reported as a control passed. |

Reported beside it, no row: the 0-step scores, and the shuffled R² at the fitted decoder's sparsity (codes
solved at λ = 1, 3, 10, 30, interpolated in log L0).

### P — how much of H1 and the network comparisons is the template?

Templates with ≥ 20 train and ≥ 5 test prompts for P1, P2, P4, P5; all prompts for P3, P6, P7.

| | Statistic | Rows and consequence |
|---|---|---|
| **P1** | AR(1) R² after every depth is drawn from another prompt of the same template / real, per store | ≥ 0.8 **mostly between templates**: §3 says so next to the headline R², and "example-specific" goes. ≤ 0.5 **mostly within**. |
| **P2** | AR(1) R² on template residuals, untrained / trained, 410m (two initialisations) and GPT-2-small, with 0 and 50 directions removed | ≤ 0.8 **within-template part is partly learned**: "architectural, not learned" is scoped to the part templates share. Else the T4 reading stands. |
| **P3** | AR(1) kernel fit without a fold's templates / with them, both scored on the fold with intercepts refit there (5 folds, five trained stores) | ≥ 0.8 **carries to new templates**; ≤ 0.5 **template-specific**: said in §3 and in the limitations. |
| **P4** | k* at every depth on template residuals, lags 1, 2, 3, 5, 8 | k* ≤ 2 at ≥ 80% of depths: **first-order** stands within templates. Else the reading is scoped to raw updates. Expected to fail. |
| **P5** | cross-band table on template residuals | all off-diagonal ≤ 0: H2's failure stands within templates. Any ≥ half the target band's own R²: **partly a template effect**. |
| **P6** | causal state − PCA of the same codes, answer identity, mid-depth, probe fit without the test fold's templates | interval above 0 on both dictionaries: the probe result stands. Else it is scoped to templates the probe has seen, or withdrawn if below 0. |
| **P7** | equal-rank and equal-parameter gaps on a template-disjoint split | reported, no row. |

### Q — "circuit-specific"

**Q1.** The class-to-class table with the exact bias, then with the intercept refit on the target class (4 rounds), then with
the latents shuffled as in O. **Class-specific** stands if the refitted off-diagonal mean is ≤ 0.2 of the
diagonal; otherwise the claim read off fig. 10 is **withdrawn**. Expected to be withdrawn.

**Q2.** An AR(1) kernel scored on half the templates of a class (intercepts refit there), fit on the same number of prompts from
(i) the class at large, (ii) the class's *other* templates, (iii) another class. Five halvings, both ways.

| Row | Criterion | Consequence |
|---|---|---|
| **class-specific** | (ii) ≥ 0.5 of (i) and (iii) ≤ half of (ii) | The AR evidence replaces the SSM evidence for a class effect. |
| **not class-specific** | (ii) ≤ 0, or (iii) > half of (ii) | "Circuit-specific" and "finely tuned" leave the paper. |

Read without the gain refit; the version with it is reported.

### R — what one shared kernel costs

One AR(5) kernel pooled over depths / the band's own, scored on the band, raw and template residual, rank 256 and full.
≥ 0.9 in all three bands: **approximately shared**, and H2's answer says that a shared kernel loses little although no band's kernel
fits another. ≤ 0.5 in all: **not shared**. Partial: both facts are given side by side. H2's
cross-band criterion and its "no" are not reopened.

### S — a scale for Null 2

Granger-map correlation, trained against untrained, 863 prompts. Within 0.05 of Null 2's 0.964: **uninformative**, and "a property of
subject–relation processing" goes.

### T — could the causal screen have found a bottleneck?

The twelve screened candidates of check K. Reported: the share of prompts below the threshold, drops on prompts with clean p ≥ 0.30, drops relative to
clean p. New: the SAE latent itself removed from the state entering its home layer, at the query token.

| Row | Criterion | Consequence |
|---|---|---|
| **a single latent is load-bearing** | mean drop ≥ 0.20 for any candidate, on all prompts or on the confident ones | "No single-feature bottleneck" is limited to contributions to the updates. |
| **the null extends to the latent itself** | otherwise | Said so, with the reach. |

### V — is "halves per layer" a finding about the network?

The state-path kernel of the scrambled-depth fits (N2). Gap-2 ratio in 0.35–0.60 and τ in 1.0–1.5 (check K's band) on both:
**a property of the fit**, and the sentence leaves the abstract. On neither: **needs the data**.

### X — the transcoder

**X1.** Two more refits (initial weights and minibatch order; same split, each family at the penalty its first fit chose) on five models. The transcoder is "ahead" on a model only if the
95% t interval over the three refits is below 0. **X2.** A per-layer decoder of rank 312, which has the rank-32
transcoder's 19.5M parameters over alive latents, λ_reg 0.3–10. Within 0.01 of the transcoder or above: its lead is **matched by a
per-layer decoder of its size**. Else its cross-layer terms add.

## Fixed in the text without a check

These need no new numbers: App. A's "NULL at all four" (the controls passed, the effect did not); "71–95%" as a share of recall
explained by a random direction (the ratio is not constant in k; all group sizes are shown instead); the pooled 0.59
compared with full-rank own-band scores; k* defined on the peak and not the asymptote (a deviation from the plan, listed); "at equal
total parameters" for pairs that differ by 20%; tab. 3's level comparison (two normalisations); version history in the body.

## Not in scope

No other positions, no new model sizes. The three-dictionary-seed experiment, the gauge analysis and the generic-text stores are not
repeated. No threshold above will be adjusted after the fact.

## Running it

`systemd-run --user --unit=v11-confound-gpu … scripts/run_v11_confound_checks.sh gpu`, and `cpu` beside it. Finished
steps are skipped. Then `scripts/v11_confound_summary.py`.

---

## Addendum A — "three refits" (2026-12-29, 00:10, written before its runs)

**Found while running N1.** `v11_solver_budget.py` and, since version 1.0, `gate3_pareto.py` take the train/test
split and the initial weights from the same `--seed`. The "three refits" behind every ± on a reconstruction
gap (tab. 2, tab. 6, fig. 6, the Welch intervals of the depth series, the recorded values beside them) are
therefore three fits that differ in **split and initialisation**. Read off the saved `ss_tot` arrays: the test sets of seeds 0,
1 and 2 differ on all models. Within a seed every arm has the same split, so no gap is affected, and N1 pairs tied, untied and
per-layer fits seed by seed. The stability statistic (`step4_sanity.py`, `phase4_checkpoint.py`) keeps the split
fixed and is not affected. The transcoder refits of X1 keep it fixed as well.

**Fixed in the text regardless:** these are called three fits, each with its own split and initialisation. The sentence that the
sign of the equal-parameter margin changes "from one refit to the next, so what separates the arms is the fit" goes.

**Added, descriptive, no row:** seeds 1 and 2 of all three arms on the seed-0 split, MLSAE dictionary
(`--split-seed 0`, `run_v11_fixed_split.sh`), to say how much of the spread is refitting alone. Seen when this was
written: `tied-mlsae-s0` (R² 0.8281 against 0.8296 per-layer and 0.8758 untied), the template runs of the 410m
model and its first untrained copy.

**Also added, descriptive:** the gauge analysis (fig. 11), which the plan above listed as not repeated, on the corrected fits. A first
pass over the seed 0–2 fits of check J gave match@0.7 0.277 (write directions) and 0.190 (gauge-invariant), but those fits
differ in their split. The figure uses the fixed-split refits.

**Where it ran.** The refits of X1 on Pythia-160m, GPT-2-small and Qwen2 run on the CPU, as their first fits did
in check J, with the commands of the `gpu` lane. The other two models run on the GPU, as before.

## Addendum B — the scrambled MLSAE fit diverged (2026-12-29, before any rerun)

**What happened.** The frozen recipe of N2 diverged on the scrambled MLSAE data. Training R² rose to 0.885 at outer iteration 6,
fell to 0.686 at 7 and was −9×10⁹ at 10 (`|b|` 66 → 1.3×10⁷). The run was stopped before it was scored; its training curve is in
`runs/2026-12-29-v11h-scrambled-mlsae/tables/diverged_training.csv`. Read by the frozen rule, such a fit would give a ratio far below 0.2 and so
"needs cross-layer structure", the row that favours the paper. A diverged fit says nothing about the data, so that row is not taken from it.

**Has this touched a recorded number?** No. Of the 114 fits with a stored loss history (checks E, J, M, N1), 113 have a loss that falls at every
iteration; the other (`v11e-p160-s0`, baseline arm) rises by 0.05% in its last one.

**Amended procedure for N2 and V, MLSAE.** Same recipe, seed and scramble; both arms keep the outer iterate with the lowest *training*
loss (`--keep-best`), which returns the last iterate, bit for bit, on a fit whose loss falls monotonically. The L1 fit runs as frozen, and gets the same
treatment only if its loss rises too. Thresholds are unchanged. Two additions:

* If the kept state-space iterate is `b` < 10, the ratio is also taken against a real pair stopped at `b`. A row is
  reached only if both ratios are in it; otherwise "partial".
* A second scrambled MLSAE fit (other initial weights and scramble, same split) is descriptive.

**Seen when this was written:** the training curve above (0.885 at iteration 6; the real fit has 0.887 there), and for the scrambled L1 fit the training R² of its first
two iterations. No held-out number of any scrambled fit.

## Addendum C — the size of the latents in check T (2026-12-29, after T, before these runs)

**Seen:** all of T. Over MLSAE the largest mean drop is 0.124; over L1 five of six latents reach 0.20 (up to 0.319), so T's row is
**a single latent is load-bearing**, and that verdict stays whatever comes out here. But the L1 latents hold 67–87% of the squared norm
of the state they are removed from, and T's random latents are far smaller.

**Added, descriptive, no row** (`v11_causal_reach.py --size-controls 5`, both dictionaries, same candidates and prompts):
the drop from removing the same amount along a random direction (five draws), and the drop from setting the latent to its mean
over all prompts instead of to zero. If the second is small, what the answer needs is a component all prompts share, and the text says that.

## Addendum D — a spiked transcoder fit in X1 (2026-12-29, after X1, before these runs)

**Seen:** X1 on all five models. On the primary model SSM − CLT is −0.0334, −0.0323 and +0.0011. The third transcoder fit ends on a spike of its
last iterate (training R² 0.864; 0.927 and 0.925 in the other two), the problem of check M. By the rule the primary model is **not separated over
refits**, and that stays its row. On Qwen2 the row is the same for a related reason: its first fit chose λ_reg = 3 for the transcoder because its fit at 0.3 had spiked.
Neither refit spikes at 0.3, and there the transcoder is ahead by 0.026 and 0.024.

**Added, descriptive, no row** (`scripts/run_v11_decay_refits.sh`): two more refits of the primary model's rank-32 SSM and transcoder with the learning rate taken to
zero, each at the penalty check M's fit chose (1 and 3). With check M's fit that makes three; their t interval is reported beside X1's.

## Addendum E — the second scrambled MLSAE fit diverged too (2026-12-29, after that fit, before this run)

**Seen.** The descriptive second fit of Addendum B (other initial weights and scramble, same split): its state-space arm diverged at the same place, iteration 7,
and keeps iterate 5. Its per-layer arm runs to 10. Scores 0.8519 and 0.8291, a gain of +0.0228, which is 0.49 of the recorded real gain. Its state path is like the first one's
(gap-2 ratio 0.281, τ 0.76). So the state-space model diverges on scrambled MLSAE data in two scrambles of two, and on real data in none of our fits. For the first fit, both state-space
arms at iterate 6 score 0.8613 (scrambled) and 0.8618 (real).

**Added, descriptive, no row** (`scripts/run_v11_real_it5.sh`): the real pair with the same initial weights and split, stopped at iterate 5. Reported whatever it shows: (a) the scrambled gain over the
real pair's with both real arms at 5; (b) the same with the per-layer arms at 10 on both sides (the real one is `v11h-fixedsplit-mlsae-s1`), so that each arm meets its own like. (b) is
also given for the first fit, where it is known to be 0.98. N2 stays **partial**. The paper gives 0.49 beside 0.69 and 0.84 wherever it quotes those.

## Results (2026-12-29)

All tables are in `runs/2026-12-29-v11h-*/tables/`; `runs/2026-12-29-v11h-summary/tables/summary.json` holds every statistic and verdict below, computed by
`scripts/v11_confound_summary.py` from the committed criteria.

| | Result | Row |
|---|---|---|
| **N1** | tied / per-layer / SSM: MLSAE 0.8281 / 0.8296 / 0.8758, 0.8291 / 0.8299 / 0.8715, 0.8258 / 0.8266 / 0.8667; L1 0.8393 / 0.8394 / 0.8797. Shares −0.031, −0.019, −0.020, −0.003 | **output dimension** |
| N1, frozen sources | tied 0.7860, per-layer 0.7799, SSM 0.8063: share 0.233; tied − per-layer +0.0062 [+0.0041, +0.0082] | partial |
| **N2** | MLSAE (kept iterate 6) +0.0317 against +0.0462: 0.686, and 0.845 against a real pair stopped at 6 (+0.0375); second MLSAE fit, no row, 0.49 (kept iterate 5); L1 +0.0341 against +0.0404: 0.844 | partial |
| **O** | retention 0.966–0.990 in six cells, with 2.6–4.4× as many active latents; at 0 steps R² falls below −6 | **insensitive to feature identity** |
| **P1** | 0.93 (410m), 0.93 (70m), 0.88 (GPT-2); 0.70 (Qwen2), 0.55 (160m) | mostly between templates on three; partial on two |
| **P2** | 0.36 / 0.37 (0 directions removed), 0.45 / 0.50 (50) | **within-template part is partly learned** |
| **P3** | 0.78, 0.58, 0.75, 0.83, 0.80 (410m, 70m, GPT-2, Qwen2, 160m); 50 removed 0.70, 0.18, 0.49, 0.76, 0.37 | carries on two; partial or template-specific on the rest |
| **P4** | k\* ≤ 2 at 8 of 23 depths; 3 at fourteen, 5 at ℓ=17 | **scoped to raw updates** (as expected) |
| **P5** | off-diagonal −0.095 to −1.04 | **H2's failure stands within templates** |
| **P6** | MLSAE +0.035 [−0.002, +0.072]; L1 +0.041 [+0.003, +0.077] | **scoped to templates the probe has seen** |
| P7 | MLSAE +0.054 [+0.049, +0.059], −0.0074; L1 +0.051 [+0.046, +0.056], −0.0100 | no row; same picture |
| **Q1** | off-diagonal −0.161 as fitted, +0.392 with the intercept refit, over 0.862 within: 0.454. Latents shuffled: 0.459 | **withdrawn** (as expected) |
| **Q2** | 0.461 / 0.181 / −0.355. With a gain refit 0.465 / 0.279 / 0.055, which would read class-specific | partial |
| **R** | raw r256 0.77 / 0.74 / 0.96, full 0.89 / 0.88 / 0.96; residual r256 0.19 / 0.16 / 0.99, full 0.30 / 0.34 / 0.97 | partial |
| **S** | 0.964 and 0.956 against 0.964 | **uninformative** |
| **T** | largest latent drop 0.124 (MLSAE), 0.319 (L1; five of six ≥ 0.20) | **a single latent is load-bearing** |
| **V** | scrambled MLSAE (kept iterate 6): gap-2 0.276, τ 0.71; scrambled L1: 0.300, 0.74. Real: 0.43–0.49, 1.13–1.17; untrained L1 0.549, 1.60 | **needs the data**; the sentence stays in the abstract |
| **X1** | 70m −0.0138 [−0.0149, −0.0126], 160m −0.0174 [−0.0208, −0.0141], GPT-2 −0.0317 [−0.0348, −0.0286]; Qwen2 −0.0064 [−0.0146, +0.0019]; 410m −0.0216 [−0.0703, +0.0272] | ahead on three; Qwen2 and 410m not separated |
| **X2** | 0.8211 (λ_reg = 1) against 0.8396; transcoder − per-layer +0.0185 [+0.0146, +0.0226] | **its cross-layer terms add** |

**Addendum A.** Three initialisations on one split: equal rank +0.0462 / +0.0471 / +0.0452 (0.0462 ± 0.0009), equal size +0.0039 / +0.0044 / +0.0027
(0.0037 ± 0.0009). With a split of its own per fit: 0.0427 ± 0.0032 and −0.0022 ± 0.0058. The sign changes at equal size come from the split. Gauge analysis on the three fixed-split fits
(`v11h-gauge-fixedsplit`): raw match@0.7 0.293 (the recorded pool's value), gauge-invariant 0.217, subspace overlaps 0.60 and 0.54. Operator statistics (`v11h-operator-fixedsplit`): modulus difference 0.085;
the 0.143 quoted in the bias appendix compared fits on different splits. `v11h-gauge-corrected` used the split-varying fits and is superseded.

**Addendum B.** The rerun diverged at the same iteration, with the same losses. At six iterations the state-space model scores 0.8613 on the scrambled and 0.8618 on the real data. The real pair's
baseline is stopped at 6 too (0.8244) while the scrambled one kept its tenth iterate (0.8297), so 0.845 leans against the row. The second scrambled fit
(other initial weights and scramble) diverged at iteration 7 as well and keeps iterate 5: 0.8519 and 0.8291, a gain of +0.0228, 0.49 of the recorded one. Its state path agrees with the first fit's (0.281, τ 0.76).

**Addendum E.** For the first fit, each arm against its own like (state-space arms at iterate 6, per-layer arms at 10) gives 0.98. For the second, the real pair stopped at 5 scores 0.8571 and 0.8220: 0.65 with both real arms at 5, and 0.81 with each arm against its own like
(real state-space arm at 5, 0.8571 against 0.8519 scrambled; per-layer arms at 10).

**Addendum C.** L1: removing the same amount along a random direction costs 0.07–0.24 (31–80% of the latent's drop); setting the latent to its mean over
all prompts costs −0.02 to +0.02. All six L1 latents are active on all 1,555 prompts (coefficient of variation 0.08–0.19). MLSAE: the one sizeable
drop (0.124) is below a random direction's (0.148); five of six candidates are active on at least 90% of prompts. What the L1 latents supply is a component every prompt shares, and
the screen chose features that are nearly always on.

**Addendum D.** SSM − transcoder on the primary model with the learning rate taken to zero: −0.0401 (check M's fit), −0.0404 and −0.0401, mean −0.0402 [−0.0407, −0.0398].
No fit spikes (transcoder training R² 0.924, 0.925, 0.924). On Qwen2 at λ_reg = 0.3 the two refits give −0.0256 and −0.0240. The X1 rows stay as they are: not separated on both.

**O, solved codes.** The solved R² of fitted and shuffled decoders agree at equal sparsity. This was planned as a statistic and is none: permuting decoders within a layer
renames the LASSO's unknowns, so the optimum can only differ through the refit intercept. Only the 100-step numbers say something.

**Where the results went against the paper's reading:** N1, O, P1, P4, P6, Q1, S and T. **For it:** P2, P5, P7, and X2 for cross-layer reads.

**Correction, 2027-01-01 (fifteenth review, `runs/v11-kernel-checks/memo.md`).** An error of interpretation of ours in check P2. All AR scores of P1 to P3 are those of one kernel for all target layers. Such a score falls when the layers' maps differ, and the layers of an untrained network are drawn independently, so P2 compares how alike the layers are as much as how predictable the updates are.
With one kernel per layer the ratios untrained over trained within templates are 0.78 and 0.76 (410m, two copies) and 0.82 (GPT-2-small), not 0.36 and 0.37. As a share of all variance the untrained networks reach 0.97, 0.88 and 1.87 of the trained ones, and with layers counted alike 0.92, 0.91 and 1.03. The row "within-template part is partly learned" is **withdrawn**. P2 no longer counts among the results that went for the paper's reading.
P1 with one kernel per layer: 0.75 (410m), 0.89 (70m), 0.73 (GPT-2-small), 0.55 (Qwen2), 0.54 (160m), so only Pythia-70m keeps the row "mostly between templates"; more than half is kept everywhere. P3: 0.83, 0.46, 0.80, 0.83, 0.84. The numbers and rows above stay as recorded.

**Correction, 2027-01-01 (sixteenth review, `runs/v11-step-checks/memo.md`).** An error of explanation of ours in Addendum A: "The sign changes at equal size come from the split" is **withdrawn**. The 100 steps of the code refit take their size from a search, which can end on different sizes for two decoders and on longer steps than 1/L_max. With one stated step rule in every arm the first split's margin is not +0.0039 / +0.0044 / +0.0027 (three initialisations) but +0.0007 / +0.0010 / −0.0008 (each decoder at its exact step) or −0.0017 / −0.0013 / −0.0030 (one common step); splits 1 and 2 give −0.0028 and −0.0042, or −0.0023 and −0.0039. So the positive margins belong to the step, and with one step for all arms no split has the state-space model ahead.
Rows under the stated steps, exact / common: N1 −1.6, −0.9, −1.2, −0.2% and −1.6, −1.1, −1.1, −0.3% of the gain left (recorded −3.1, −1.9, −2.0, −0.3%), "output dimension" stands. N2 0.69 and 0.84, or 0.77 and 0.85 (recorded 0.69, 0.84), "partial" stands; the second MLSAE scramble 0.48 or 0.58 (0.49). O: the lowest of six cells 0.965 or 0.956 (0.97), "insensitive to feature identity" stands. Q1 is in the memo named above. The numbers and rows above stay as recorded.

## Correction, 2027-01-01 (seventeenth review, check JJ)

Check P4 and the AR(1) levels of checks P, Q and R use kernels cut to one rank by the size of their coefficients (`runs/v11-order-checks/memo.md`). P4 (k\* within templates) uncut: k\* is 2 or 3 at all 22 layers that have a choice (1 at ℓ = 1, which has one lag only), and further lags add +0.078 [+0.069, +0.090]. Its row ("raw updates only") loses its other half, because one lag is not enough on raw updates either. R at full rank was on record and is the number the paper now quotes first. The remaining rows without the cut are in the memo of check JJ.
