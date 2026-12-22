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
