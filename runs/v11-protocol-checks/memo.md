# v1.1 post-hoc checks E–I — the evaluation protocol, and four controls it was missing

**Model:** Pythia-410m-deduped (L=24, D=1024), query-position residuals, N = 1,555
(1,244 train / 311 test, seed 0).
**Status:** design, statistics, tolerances and verdict rows **frozen 2026-12-22, before any
of these runs exists**. Everything here is **post hoc** relative to the pre-registered
protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated
heading; the sections above them stay as written.

## What was already known when this was frozen

A fourth whole-paper review (2026-12-22) made these measurements in scratch. They motivated
the checks and are not blind:

- **SSM arm only**, 104 of the 311 test examples, codes run past the recorded 100 steps
  (no certificate): MLSAE R² 0.861 → 0.827 at 1,600 steps, cosine with the SAE codes
  0.999 → 0.07; L1 0.868 → 0.849 at 3,200 steps, 0.998 → 0.01. **No baseline was run, so no
  gap at convergence has been seen.**
- Answer-clustered intervals of the recorded parameter-matched gaps: MLSAE +0.0077
  [+0.0024, +0.0122], L1 +0.0055 [−0.0002, +0.0103].
- Alive widths sum to 37,796 slots, not 24 × 4,433.

Nothing has been seen of checks F, G, H or I.

## Rebuilt inputs and gates

The two rank-32 SSM checkpoints are check A's (gated there). The per-layer decoders at ranks
32 and 64 are refit with the recorded recipe and must reproduce the tracked test R² to 1e-4
under the recorded 100-step encoder; so must the checkpoints. Check F must reproduce check
D's cells, and check G the recorded cross-band matrix, to 1e-6. A failed gate stops the step.

## E — are the reconstruction gaps a property of the LASSO or of its step budget?

**What is wrong.** The paper says test codes are "re-inferred by the same LASSO". The code
takes 100 FISTA steps from the SAE codes. The parameter-matched margin exists under this
protocol and not with the codes held fixed, so it may depend on where between the two the
solver stops.

**Procedure.** `scripts/v11_solver_budget.py`: the same frozen operators and the same
objective (λ = 1), solved with fixed-step restarted FISTA until the duality gap summed over
the 311 examples is ≤ 1e-3 of the objective ("solved"; at most 30,000 steps). Slots holding
no latent are left out; the largest gradient on them is reported. R², L0 and overlap with
the SAE codes are recorded at 0, 100, 200, 400, 800, 1,600 and 3,200 steps.

- **E1, recorded operators:** rank-32 SSM, rank-32 and rank-64 per-layer decoders.
- **E2, deep refit:** all three arms refit with 400 steps per code update instead of 25,
  same ten outer iterations. E1 pairs solved codes with operators fit to unsolved ones; E2
  removes most of that mismatch.

Both on the MLSAE and the trained-L1 (seed 0) dictionaries: four cells per gap.

**Primary statistic:** the parameter-matched gap (SSM rank 32 − per-layer rank 64) with
solved codes. The rank-matched gap is read by the same rows. Intervals resample answers, not
prompts (94 distinct answers among the 311 test prompts), 10,000 resamples.

| Row | Criterion over the four cells | Consequence |
|---|---|---|
| **robust to the step budget** | every interval above 0 | The gap stands. The paper states the budget and gives the solved values beside the recorded ones. |
| **reversed when solved** | every interval below 0 | The gap is an artefact of early stopping; it leaves the abstract, and §6.1 says so. |
| **depends on the step budget** | anything else | The gap is quoted only together with its protocol ("100 steps from the SAE codes") and the solved cells; it is not called a property of the network. |
| undetermined | any solve not certified | Reported as such. |

Whatever the row, the paper stops calling the protocol a LASSO solution, reports the L0 per
alive slot and says how far solved codes are from the SAE's.

## F — is "the two networks' kernels do not transfer" informative?

**What is wrong.** Check D compares kernels written in the coordinates of two networks that
share no residual basis.

**Procedure.** `scripts/v11_seed_transfer.py`: check D's transfer (AR(1), m = 50, rank 128)
for a second untrained initialisation (seed 1) against the first.

| Row | Criterion (retention, both directions) | Consequence |
|---|---|---|
| **check D is uninformative** | both ≤ 0.1 | Two draws of the same architecture fail the same way. The clause that the untrained kernel "does not transfer to the trained one" leaves the abstract, the introduction and contribution 1; §3.4 reports both numbers and draws no conclusion about the kernels. |
| **check D is informative** | both ≥ 0.5 | The clause stands and gains its control. |
| partial | otherwise | Both reported; the clause leaves the abstract. |

**Secondary, no verdict:** the same after rotating the target network into the source
network's basis (orthogonal Procrustes on the train updates), for all ordered pairs.

## G — is the cross-band failure of H2 a matter of scale?

**Procedure.** `scripts/v11_band_gain.py`: every cell of the recorded cross-band matrix
(k = 5) rescored with one least-squares gain refit per target depth. Read at rank 256.

| Row | Criterion (gain-refit retention, six off-diagonal cells) | Consequence |
|---|---|---|
| **not a matter of scale** | all ≤ 0.1 | §4.1 adds the control; H2's reading is unchanged. |
| **a matter of scale** | all ≥ 0.5 | H2's failure is a failure of gain; §4.1, the abstract and the Gate-2 reading are rewritten to say so. |
| partly scale | otherwise | Reported with the cells; "pervasive" is qualified. |

## H — is the causal group effect magnitude-driven over the L1 dictionary too?

**What is wrong.** The paper says recall is "magnitude-driven" read through either
dictionary. The group ablation and its random-direction controls ran on the MLSAE fit only.

**Procedure.** `scripts/phase4_distributed.py`, unchanged, on the L1 checkpoint: the eight
top refit-stable candidates × 100 examples, group sizes 1–300, same seeds.

| Row | Criterion at the smallest k whose top-k drop reaches 0.20 | Consequence |
|---|---|---|
| **magnitude-driven** | isotropic norm-matched drop ≥ 0.8 × top-k drop | "Either dictionary" stands, now measured. |
| **direction matters** | ≤ 0.5 × | The magnitude claim is scoped to the MLSAE fit; the L1 result is reported as the exception. |
| partial | between | Reported with the ratio; scoped. |
| no group effect at threshold | no k reaches 0.20 | "Magnitude-driven" is scoped to the MLSAE fit. |

Per-candidate contrasts get a t interval over the eight candidates (a percentile bootstrap
over eight units is too narrow), for both dictionaries.

## I — does covering more layers raise the gain at fixed targets?

**What is wrong.** Limitation 2 reads the Qwen2 24- against 12-layer contrast (+0.072
against +0.043) as "depth doing work at constant width". The two pooled gaps score different
targets: layers 0–11 hold 9% of the 24-layer fit's variance.

**Procedure.** On the primary model and the MLSAE dictionary, refit all three arms on layers
0–11 only (recorded recipe) and compare with the 24-layer fit's gap **on layers 0–11**.
Statistic: difference of the two rank-matched gaps, paired by example, answers resampled,
recorded 100-step codes.

| Row | Criterion | Consequence |
|---|---|---|
| **coverage adds at fixed targets** | interval above 0 | Said for the primary model. |
| **no coverage effect at fixed targets** | interval covers 0 | The Qwen2 contrast is read as different targets. |
| **coverage hurts at fixed targets** | interval below 0 | Same, and reported. |

The Qwen2 sentence is withdrawn as deconfounding evidence whatever the row: its own fits
were not scored on common layers.

## Recomputed without a verdict

- **Answer-clustered intervals** for every gap with per-example arrays, and for the state
  probe's mid-depth contrasts.
- **Per-layer gaps** of the headline comparison.
- **Alive-only parameter counts.** Slots without a latent are never used, so they are not
  parameters. Computed from the tracked alive counts.

## Not in scope

The λ sweep, the untrained network, Pythia-160m and the CLT family are not re-solved. If E's
row is not "robust", the claims built on the recorded budget there are worded as such.
No threshold above will be adjusted after the fact.

## Running it

`systemd-run --user --unit=v11-protocol --working-directory="$PWD" bash
scripts/run_v11_protocol_checks.sh` (`--smoke` for a toy pass; finished steps are skipped).
Log: `runs/v11-protocol-checks.log`.

---

## Addendum, 2026-12-22 (after the smoke pass, before the full run of check F)

The smoke pass runs checks F and G in full, because they have no toy setting, so both
results were seen before the recorded run. That changes no criterion: F reads "check D is
uninformative" (−0.20 both ways), G "not a matter of scale".

One quantity is added to F's secondary, no-verdict part *after* seeing it. The aligned
transfer came out high (0.62–0.87), and a rotation might produce some of that by itself, so
the script now also scores the kernel under a Procrustes map fit with the prompts mispaired.

---

## Addendum J, 2026-12-22 — the per-layer baseline never reached its bias

**Frozen before any fit with the corrected bias exists.**

**What is wrong.** Every decoder here has an unpenalised per-depth bias `b`, there to carry the
mean update. It starts at zero and Adam trains it for a fixed number of steps: 400 at rate 1e-2
in the alternating fit, about 900 at 3e-3 in the frozen-source fits. That moves a coordinate by
about 4 and 2.7 at most. The mean update at layer 0 has a coordinate of 9.4 on the primary
model. Layer 0 has no sources, so the per-layer decoder can predict it with `b` alone and
misses. The SSM has a second constant there, `C_0 z_0`, and reaches it. Part of every
"SSM − per-layer" gap is therefore an optimisation artefact that has nothing to do with
propagation.

**Seen before this was frozen** (all from check E's first step and scratch simulation):

- L1 dictionary, per layer: the per-layer decoders score R² = −0.7988 on layer 0, the SSM
  −0.0044. Adam on `b_0` alone, no codes, reproduces −0.7988 exactly, so it holds for every
  rank, dictionary, λ and seed of the 410m alternating fits.
- That layer adds +0.021 to each of those gaps. Taking it out leaves the recorded L1
  parameter-matched gap at −0.016 (solved codes −0.005) and the rank-matched one at +0.028
  (+0.018); on the MLSAE dictionary, by subtraction, about −0.013 and +0.028.
- Simulated layer-0 offset elsewhere: untrained 410m 0.000, Pythia-160m 0.001, frozen-source
  fits on 410m 0.032 at the recorded batch size. Not simulated: 70m, GPT-2, Qwen2.
- Layer 23 also has 18 mean coordinates above 4. Its share has not been measured.

So the expected reading of J1 is "no margin", and nothing below is blind to that.

**Procedure.** `--bias fitted`: `b` starts at the train split's per-depth mean and is set to its
exact minimiser (current value + mean residual) after every operator phase, and at the end of a
frozen-source fit. Same rule for every decoder. All else as recorded: rank, λ, step budgets,
seeds, splits, 100-step held-out codes. `scripts/run_v11_fitted_bias.sh`.

Check E2 (deep refit) had not started. It would have trained all arms with the faulty bias, so it
is stopped and run with the fitted one instead. E1 stands as run; **E's rows are read on the four
fitted-bias cells** (solved codes and deep refit, two dictionaries), with the recorded-bias E1
cells reported beside them. Check I runs both ways.

### J1 — parameter-matched gap (SSM rank 32 − per-layer rank 64), λ = 1, seed 0

Answers resampled; MLSAE and trained-L1 dictionaries.

| Row | Criterion | Consequence |
|---|---|---|
| **margin stands** | both intervals above 0 | The corrected number replaces +0.008. |
| **no margin** | neither interval above 0 | The +0.008 leaves the abstract, introduction, contributions and conclusion. The paper says that at equal parameters a per-layer decoder reconstructs as well or better, and gives the size. The readings built on the margin (learned, present at 24 layers and not at 12) go with it. |
| **dictionary-dependent** | one of the two | Reported per dictionary; out of the abstract. |

### J2 — rank-matched gap (SSM rank 32 − per-layer rank 32), same fits

| Row | Criterion | Consequence |
|---|---|---|
| **gain stands, corrected** | both intervals above 0 | The corrected value replaces +0.049 everywhere, with the recorded value and the reason in §6.1 and the appendix. |
| **gain falls** | otherwise | The reconstruction headline is withdrawn. |

**Three refits** (seeds 0–2) of both gaps on the MLSAE dictionary; **object-disjoint split**; the
**trained-TopK dictionary**; the **λ sweep** (0.3–30): corrected values replace recorded ones, no
row. **Long fits** (30 outer iterations instead of 10, both dictionaries): if either gap changes
sign, the paper says the gap depends on training length and leads with neither.

### J3 — growth with depth (Pythia, 6 / 12 / 24 layers, three seeds, λ = 1)

| Row | Criterion | Consequence |
|---|---|---|
| **growth stands** | both steps positive, each with a Welch 95% interval above 0 | The section keeps its claim with corrected values. |
| **growth falls** | otherwise | "Grows with depth" leaves the section title, abstract, introduction and conclusion; the series is reported as it is. |

GPT-2-small and the Qwen2 prefix are refit too; a sign that flips is said to have flipped.

### J4 — untrained share (410m and GPT-2-small, L1 dictionaries)

Share = untrained / trained rank-matched gap, averaged over λ = 0.3, 1, 3, 10 as recorded.

| Row | Criterion | Consequence |
|---|---|---|
| **part of the gain is learned** | share < 0.8 on both networks | The corrected shares replace 53% and 44%. |
| **not shown to be learned** | share ≥ 0.8 on either | "About half learned" is withdrawn for that network, and from the abstract if it is the primary one. |

### J5 — the CLT axes (frozen sources, λ_reg grid 0.1–10 for every model and size)

| Claim | Stands if | Otherwise |
|---|---|---|
| CLT ahead at matched rank 32 | SSM − CLT interval below 0 with λ_reg chosen on validation | withdrawn or reversed as the interval says |
| sample-efficiency flip | N = 300 interval above 0 **and** N = 1,244 interval below 0 | withdrawn; the N series is reported as it is |
| SSM dominates the CLT to 19M parameters | SSM rank 64 ≥ CLT rank 32 in test R² | withdrawn |
| per-layer decoder does as well at 4M and 8M | \|difference\| ≤ 0.01 at both | restated with the sign and size found |

### Rebuilt inputs and gates

The 6- and 12-layer stores were not on disk except Pythia-160m's. They are rebuilt from the
recorded configs (`v11_top_confidence.py` for the 70m prompt set, a step once done by hand).
Gate, per model: row counts equal the recorded ones, and the per-layer rank-32 decoder **with the
recorded bias** reproduces its recorded test R² to 2e-3. A model whose gate fails is reported as
a rebuild, not as a correction.

### Not refit

Everything read off the SSM alone: the operator spectrum and state path, the causal test, the
probe, refit stability, checks F, G and H. The SSM's own fit reaches its means at layer 0.

### A speed change

`LowRankSSM.forward` and `ResidualWriteCLT.forward` now split their tensors along depth once.
Outputs and gradients are bit-identical to the indexed form on GPU and CPU
(`tests/test_forward_split.py`), about 6× and 3× faster.

### Amendment to J5, 2026-12-22 (after a toy pass, before any full run)

The toy pass ran out of memory on the rank-64 CLT at batch 256. The recorded rank-64 run had
used batch 64, the recorded rank-16, 32 and 128 runs batch 256. So the recorded comparisons
*across* ranks also mixed step counts, about 3,600 against 900. Seen in the toy pass, with
the fitted bias, batch 64 and four epochs: per-layer 0.729, SSM 0.735, CLT 0.800 at rank 32.

Changed before running:

- **One step budget.** Every frozen-source fit in J5 uses batch 64, with epochs scaled so the
  N = 300, 600 and 1,244 fits take the same ~3,600 steps. One rank-32 run at the recorded batch
  (`clt-410-r32-bs256`) separates the effect of the bias from that of the step count.
- **Grid 0.3–10** (0.3–30 where λ_reg is chosen on validation, 0.1–3 at N = 300 and 600). A
  best point on the edge of its grid is reported as such.
- **A packed CLT** (`PackedResidualWriteCLT`): the same decoders without rows for empty slots,
  about 4× faster. Gate: with the recorded bias and batch it must give the recorded rank-32
  scores at λ_reg = 1 (per-layer 0.7419, SSM 0.7934, CLT 0.8038) to 3e-3.

The J5 criteria are unchanged.

---

## Addendum K, 2026-12-22 — do the SSM-only readouts survive the bias fix?

**Frozen before any of these runs.** Seen by now: check J's L1 cell. The corrected SSM fits
layers 17–23 better than the recorded one (R² +0.02 to +0.03 per layer; 0.880 against 0.864
overall), so the recorded SSM was not a clean fit there either. Addendum J said SSM-only results
need no refit because the SSM reaches its means at layer 0. That was too quick. The structural,
causal and probe results are all read off that fit.

**Procedure.** `scripts/run_v11_fitted_readouts.sh`: the recorded scripts, unchanged apart from
`--bias fitted` in the checkpoint fit, for the MLSAE and trained-L1 dictionaries. The seed-0
checkpoint must give check J's SSM test R² to 1e-4.

| Readout | "Reading stands" if | Otherwise |
|---|---|---|
| K1 refit stability follows the dictionary | pool match@0.7 ≥ 0.9 over L1 and ≤ 0.7 over MLSAE | the abstract's stability sentence is rescoped to the recorded fit |
| K2 state path halves per layer | gap-2 ratio within 0.35–0.60 and τ within 1.0–1.5 on every fit | new values quoted; "halves" goes if outside |
| K3a causal null | none of the six screened candidates per dictionary passes the effect threshold (0.20) with its controls | the null is reported as specific to the recorded fit |
| K3b group effect is magnitude-driven | isotropic norm-matched drop ≥ 0.8 × top-k drop at the first k reaching 0.20 (check H's row) | scoped to the fits where it holds |
| K4 probe | causal state − PCA of the same codes: interval above 0 on both dictionaries; recorded state − feedthrough image: interval not above 0 | the failing half is withdrawn |

If a row holds, the paper keeps the recorded numbers and says the reading was repeated on the
corrected fit, with both values. Not repeated: the gauge analysis, the object-disjoint and
generic-text variants, and the three-dictionary-seed experiment.

---

## Addendum L, 2026-12-22 — J4's statistic fails when the trained gap changes sign

**Written with these seen:** rank-matched gaps on 410m, L1 dictionaries, fitted bias, trained /
untrained: λ = 0.3 +0.0429 / +0.0503; λ = 1 +0.0404 / +0.0485; λ = 3 +0.0361 / +0.0429;
λ = 10 **−0.0108** / not finished. No GPT-2-small value.

**The problem.** J4 averages the ratio untrained / trained over four penalties. The trained gap at
λ = 10 is negative, so its ratio is not a share of anything, and a positive untrained gap there
would pull the average *down*, towards "part of the gain is learned". The criterion did not
foresee a sign change.

**What is done instead.** The literal J4 row is computed and reported. It is not used as a verdict
for a network whose trained gap is not positive at every penalty. For such a network "part of the
gain is learned" is claimed only if the ratio of the mean gaps (`ratio_of_means`, already in the
frozen code) is below 0.8 too. On 410m that is close to decided by what is listed above: it would
take an untrained gap below about −0.055 at λ = 10. The change can only remove the claim, never
create it.

**Also withdrawn if it holds:** "above its state-ablated twin at every sparsity level" for the L1
dictionary. The MLSAE sweep has not run yet.

**Extra analysis, no verdict.** At λ = 10 the SSM's R² falls from 0.872 on its training codes to
0.796 on 100-step held-out codes, the per-layer decoder's from 0.831 to 0.807. Training codes have
had 250 steps, held-out codes 100, so the sparse end of the sweep may measure the step budget.
`scripts/v11_sweep_solved.py` solves the held-out codes of the saved λ = 10 fits (trained and
untrained network, L1; the MLSAE fits at λ = 10 and 30 when they exist) to the duality gap of
check E. Both values are reported.

**Extension, 2026-12-22 12:55.** Seen by now, 100-step / solved: L1 λ = 10 −0.011 / −0.010; untrained
L1 λ = 10 0.000 / +0.027; MLSAE λ = 10 −0.033 / +0.011; MLSAE λ = 30 −0.481 / +0.066 (at λ = 30
100 steps leave the SSM at R² −0.03 against 0.85 on its training codes). The 100-step budget fails
at the sparse end, so every other point of the three sweeps is solved too and the paper shows both
curves. Still no verdict; J1–J4 are read on the 100-step codes as frozen.

**Result, 2026-12-22 13:30** (`runs/2026-12-22-v11e-*-solved`, `v11e-equal-sparsity`). Gains at equal penalty, 100-step / solved:

| λ | MLSAE | trained L1 | untrained L1 |
|---|---|---|---|
| 0.3 | +0.043 / +0.042 | +0.043 / +0.041 | +0.050 / +0.050 |
| 1 | +0.046 / +0.043 | +0.040 / +0.034 | +0.048 / +0.047 |
| 3 | +0.035 / +0.027 | +0.036 / +0.008 | +0.043 / +0.041 |
| 10 | −0.033 / +0.011 | −0.011 / −0.010 | 0.000 / +0.027 |
| 30 | −0.481 / +0.066 | — | — |

J4 on 410m, literal: share 0.89, "not shown to be learned"; ratio of mean gaps 1.31, the same.

**Not foreseen by check E.** Its rows compare the arms at equal penalty. With solved codes the SSM
uses about 1.6 times as many latents as the baseline at λ ≤ 1. At equal L0 (interpolated in log L0,
at the baseline's λ = 1 sparsity) the gain is 0.000 on MLSAE and −0.032 on L1, and +0.028 on the
untrained network. Phase 3's own criterion was reconstruction at matched sparsity, so the paper
says this in §6.1 and the abstract, next to E's literal verdict. The comparison leans against the
SSM (its matching point has the larger penalty) and has no interval.

---

## Addendum M, 2026-12-22 15:10 — the transcoder's last iterate

**Frozen before any run named here, and before the N = 300, N = 600, rank-16 and rank-64 refits of
check J are known.** Seen: the 410m rank-32 refits, all models at N = 1,244 and at the validation
carve-out (SSM − CLT −0.033 and −0.035), GPT-2-small, Pythia-160m, Qwen2.

**The problem.** Every frozen-source fit runs Adam at a constant rate and scores the last iterate.
For the transcoder that iterate is sometimes a spike. Train R² at rank 32, N = 1,244: 0.827, 0.927,
0.900 and **0.237** at λ_reg = 0.3, 1, 3, 10. A smaller penalty cannot fit the training set worse
at the optimum, so 0.827 is a spike too. Qwen2 shows one at λ_reg = 0.3 (0.677 against 0.841 at 1),
the validation run probably two (0.852 at both 10 and 30). The per-layer decoder and the SSM show
none. The recorded v1.0 fits had the same rule.

**Direction.** A spike can only lower the transcoder, and best-of-grid hides part of it. So "CLT
ahead at rank 32" is safe. The other two J5 claims are at risk of standing for the wrong reason: a
spiked transcoder at N = 300 looks like the SSM winning with little data, and a spiked rank-32
transcoder looks like the SSM dominating it.

**Procedure.** `scripts/run_v11_clt_decay.sh`: check J's `clt-410-r32` (λ_reg 1, 3, 10) and
`clt-410-n300` (0.3, 1, 3), all three families, with the rate taken linearly to zero
(`--lr-decay`). Nothing else changes.

| Claim | Stands if | Otherwise |
|---|---|---|
| sample-efficiency flip | J5's rule holds as frozen **and** N = 300 stays above 0 with decay, N = 1,244 below 0 | withdrawn |
| SSM dominates to 19M | SSM rank 64 (check J) ≥ CLT rank 32 with **and** without decay | withdrawn |
| size of the CLT's lead at rank 32 | the two N = 1,244 gaps differ by ≤ 0.005 | both are quoted, and shares of the CLT's gain are given as a range |

The check can only remove claims for the SSM, not add any. The other models, ranks and N = 600 are
not repeated; the paper says so.

**Check I with the recorded bias, 2026-12-22 15:31** (`v11d-coverage-12l`, run on the CPU). 12-layer fit,
100-step codes: +0.102 [+0.094, +0.110] at equal rank, +0.066 at equal parameters. With the fitted bias
(`v11e-mlsae-12l`): +0.028 [+0.022, +0.035] and −0.012 [−0.013, −0.010]. The verdict is read on the
fitted runs (addendum J).

**J5, N = 300, 2026-12-22 15:46** (`v11e-clt-410-n300`). SSM − CLT −0.014 [−0.017, −0.010] (examples
resampled); v1.0 had +0.020. The sample-efficiency flip fails J5's own rule, so it is withdrawn whatever
check M shows. All three families sit on the grid's upper edge (λ_reg = 3).

### Amendment to M, 2026-12-22 18:30 (before any check M run)

**Seen:** N = 300 (the flip fails J5's own rule, −0.014, and no transcoder fit there spiked: train R² 0.967,
0.965, 0.962, 0.953 over the grid); N = 600 (−0.030); rank 16 (−0.058); the rank-64 SSM: **diverged** at λ_reg = 0.3
(R² −5e12), then 0.8235, 0.8183, 0.7974 at 1, 3, 10. Rank-64 transcoder not known.

- **N = 300 with decay is dropped.** Its only use was to test a claim that has already fallen.
- **The rank-64 SSM with decay is added** (λ_reg 0.3, 1, 3), because M as written protects only the transcoder
  from its optimiser. "SSM dominates to 19M" fails J5's rule at 0.8235 against 0.8396, and that verdict is
  final. The decayed SSM is reported beside the decayed rank-32 transcoder. If it is the higher of the two,
  the paper says that the withdrawal depends on the optimiser.

**J, gate for Pythia-70m, 2026-12-22 19:06: FAILED** (`v11e-gate-p70`). With the recorded bias the rebuilt
prompt set gives the per-layer decoder R² 0.8443 against the recorded 0.8497 (tolerance 2e-3). Everything
countable agrees (21,601 candidates, 110 correct, 1,000 rows, 6 layers, 16 active latents per token). The
recorded set was picked by hand and neither the script nor the rows were kept. Row order was tested against the
recorded starting loss (6,843,587): by confidence as rebuilt 6,847,555, candidate order 6,879,359,
ascending 6,838,510, so no plain ordering of these 1,000 rows is the recorded one; the set itself or a mixed
order differs. As fixed above, Pythia-70m is **reported as a rebuild, not as a correction**: its gaps are
valid within the rebuilt set, and its v1.0 values are not set against them as before and after. J3 is
read on the rebuilt set, and the paper says so.

**Check E1 on the recorded MLSAE fits, 2026-12-22 19:23** (`v11d-solver-mlsae`, CPU; all three gates within
1e-5, all solves certified). Solved codes: +0.037 [+0.034, +0.041] at equal rank (recorded budget +0.049),
+0.019 [+0.014, +0.023] at equal parameters (+0.008). Both carry the 0.021 the bias adds at layer 0. The
verdict is read on the fitted runs (addendum J).

**J3, 2026-12-22 19:35: growth stands** (70m on the rebuilt set). Equal rank, three refits: 6L +0.0075 ± 0.0008,
12L +0.0197 ± 0.0028, 24L +0.0427 ± 0.0032; steps +0.012 [+0.006, +0.019] and +0.023 [+0.016, +0.030].
GPT-2-small (12L) +0.048 and the Qwen2 prefix (12L) +0.045 are level with the 24-layer Pythia, so it is a
within-Pythia statement. Equal parameters, 70m: −0.0069 ± 0.0011.

**Check J, summary, 2026-12-22 19:40** (`v11e-summary`; its first run stopped on a wrong field name in the
summary script, no fit was repeated). J1 "dictionary-dependent" (seed-0 cells; the sign also flips between
refits). J2 "gain stands, corrected". J3 "growth stands". J4 "not shown to be learned" on both networks
(410m 0.89, GPT-2-small 2.70). J5: CLT ahead at rank 32 **stands** (−0.035, validation-selected);
sample-efficiency flip **withdrawn** (N = 300 −0.014, N = 600 −0.030, N = 1,244 −0.033); SSM dominates to 19M
**withdrawn** (0.8235 against 0.8396; the rank-16 transcoder, 9.8M, 0.8303); a per-layer decoder does as well at 4M and 8M
**stands** (+0.002, −0.005). SSM − transcoder at rank 16 / 64: −0.058 / −0.022; Pythia-70m −0.014, where the SSM is
level with the per-layer decoder (−0.004 [−0.011, +0.003]).

**Check K, 2026-12-22 20:31, read so far** (`v11f-*`; operator values from a CPU preview of the queued step).

- **K1 holds.** Pool match@0.7 0.962 over L1 (recorded 0.997), 0.293 over MLSAE (0.365).
- **K2 holds.** Gap-2 ratio 0.435, 0.450, 0.458 (MLSAE refits) and 0.487 (L1); τ 1.16, 1.20, 1.20, 1.17 layers.
- **K3a holds.** No candidate passes the effect threshold: largest drop +0.015 (MLSAE, recorded +0.024) and +0.041
  (L1, recorded +0.112). The injection test was not repeated.
- **K3b fails over the MLSAE.** The top-k group first reaches 0.20 at k = 300 (+0.269), where the isotropic direction gives
  +0.191: ratio **0.71**, row "partial"; top − isotropic +0.078 [+0.059, +0.097]. At k = 100 the group gives +0.063
  and the isotropic direction +0.114. Recorded fit: crossing at 100, ratio 0.95. Over L1 it holds: crossing at 100, +0.256
  against +0.213, ratio 0.83, top − isotropic +0.043 [+0.019, +0.068]. As frozen, "magnitude-driven" is **scoped to the
  fits where it holds**. The paper says "mostly", gives all ratios, and says that a direction-specific part is above 0 on
  every fit.
- **Not foreseen, L1.** At k = 100 the drop is 0.256 of a mean clean probability of 0.259, so the ratio is read near
  its ceiling and understates how much more the group does (0.78 at k = 30). The group lowers the example's own answer by 7.0 nats and
  raises other classes' answers by 1.2. The random-direction arms have no log-probabilities on record.
- The verdict sentence `phase4_distributed.py` prints for the MLSAE run ("causally-privileged subspace") is
  not a result: it tests the random direction at k = 100, where the group itself is below threshold.
- **K4, L1 half holds.** Causal state − PCA of the same codes +0.119 [+0.080, +0.159] at mid-depth; recorded state −
  feedthrough image −0.023 [−0.040, −0.005]. MLSAE pending.

**Check H, 2026-12-22 21:33: "partial"** (`v11d-group-l1`, recorded L1 checkpoint; `v11d-summary`). The group reaches 0.20
at k = **10** (+0.231 [+0.196, +0.267]); the isotropic direction gives +0.180 there, ratio **0.78**, difference +0.051
[+0.032, +0.070]. From k = 30 on both sit at the mean clean probability (0.27). At k = 100 the group changes the
example's own answer by −16.4 nats and other classes' answers by −5.3. With check K3b, two of four fits miss the 0.8
rule (0.95 / 0.71 MLSAE recorded / corrected, 0.78 / 0.83 L1), and the group size at threshold is 100 / 300 / 10 / 100. The paper
says "mostly", gives the range, and no longer says "magnitude-driven" of recall in either dictionary.
The summary's `E_solver_budget` rows read "incomplete" because the deep refits ran under check J (`v11e-*-deep`); check E is
read there.

**Schedule, not design:** the check M runner now takes the units it waits for from `V11_WAIT`, so it could overlap with the CPU-only probe.

**Check K, complete, 2026-12-22 21:43.** K4 holds over the MLSAE too (`v11f-probe-mlsae`): causal state − PCA of the same codes
+0.099 [+0.062, +0.137] at mid-depth (recorded +0.052), answers resampled [+0.039, +0.167]; recorded state −
feedthrough image −0.013 [−0.031, +0.006]. L1, answers resampled: [+0.056, +0.192] and [−0.047, 0.000]. K2's queued run (`v11f-operator`) equals the preview.
Of the K rows, K1, K2, K3a and K4 hold; K3b fails over the MLSAE.

**Check M, 2026-12-22 22:08** (`v11g-clt-r32-decay`, `v11g-ssm-r64-decay`). No fit spikes or diverges.

- Rank 32, best of grid, constant rate / rate to zero: per-layer 0.7799 / 0.7845, SSM 0.8063 / 0.8082, transcoder 0.8396 / 0.8483.
  SSM − transcoder −0.0334 / **−0.0401** [−0.0470, −0.0345] (answers resampled). The gaps differ by 0.0067 > 0.005, so **both are quoted** and the
  SSM's share of the transcoder's gain is a range: 37% (rate to zero), 41% (validation-selected), 44%.
- Rank-64 SSM with the rate to zero: 0.8265, 0.8288, 0.8238 at λ_reg = 0.3, 1, 3 (constant: diverged, 0.8235, 0.8183).
  Below the rank-32 transcoder either way (0.8483 / 0.8396), so the withdrawal of "SSM dominates to 19M" does **not** depend on the
  optimiser. The rank-16 transcoder (0.8303, constant rate) was not repeated with decay.

**Note, 2026-12-31 (eleventh review, `runs/v11-scope-checks/memo.md`).** Check K3b's runs also hold the control with random features of the same total activation, which this memo does not mention: at 100 features +0.195 against +0.063 for the co-firing group over the MLSAE, +0.258 against +0.256 over L1, where the draw contains 91% of the same features.
What the memo says of the L1 groups' specificity holds for each of the eight candidates. Over the MLSAE three of the eight groups lower the other classes' answers more than the example's own.

**Correction, 2027-01-01 (fifteenth review, `runs/v11-kernel-checks/memo.md`).** The secondary analysis of check F (rotating one network's updates onto the other's) was read in the paper as pointing to "dynamics that are largely shared up to a change of basis". Its null pairs prompts at random and so mixes templates. A rotation fitted on other prompts of the *same* template keeps as much of the target's own R² as one fitted on the right prompts: 0.864 against 0.868 between the untrained copies, 0.685 against 0.688 and 0.620 against 0.621 between untrained and trained. The rotation matches templates, and the sentence is withdrawn. With template means removed first, the right prompts keep 0.25 from untrained to trained and -0.14 the other way.

**Correction, 2027-01-01 (sixteenth review, `runs/v11-step-checks/memo.md`).** Two readings of ours did not see that the step of the 100-step code refit differs between fits and arms. (1) Check J1, "the sign also flips between refits": the positive sign at equal size over the MLSAE dictionary comes from the recorded step. With a stated step the margin on that fit is +0.0007 (exact) or −0.0017 (common), and the other two fits stay below zero. The row "dictionary-dependent" rested on that sign and on TopK's (+0.0026 recorded; −0.0040 and +0.0012); what is left is that no dictionary gives the state-space model a margin that two stated steps agree on. (2) Check I: more than half of the difference of +0.0139 was read as coming from the per-layer decoder, −0.0078 in the 24-layer fit "although nothing passes between its layers". One step serves the whole stack, so a 24-layer fit refits its early layers with another step than a 12-layer one. With the exact step the per-layer part is −0.0014 and the difference +0.0093; with a common step +0.0033 and +0.0089. The row "coverage adds at fixed targets" stands.
J3 stands (steps +0.0119 [+0.0059, +0.0179] and +0.0218 [+0.0162, +0.0274] exact; +0.0118 and +0.0214 common), and so does J4 (0.91 or 1.03 on Pythia-410m, recorded 0.89; 2.71 or 2.70 on GPT-2-small, recorded 2.70). That the gain turns negative at λ = 10 does not: −0.0103 and +0.0109 exact, +0.0030 and +0.0233 common (MLSAE, L1; recorded −0.0329, −0.0108). Check E's solved codes and its 100-step points were at the exact step already. The numbers and rows above stay as recorded.
