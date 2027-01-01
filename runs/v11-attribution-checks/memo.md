# v1.1 post-hoc checks Y1–Y9 — controls for the claims that survived checks N–X

**Model:** Pythia-410m-deduped (L=24, D=1024), query-position residuals, N = 1,555
(1,244 train / 311 test, seed 0), unless a row names another store.
**Status:** design, statistics and verdict rows **frozen 2026-12-29, before any run named here
exists**. Everything is **post hoc** relative to the pre-registered protocol (`docs/`,
untouched) and to paper v1.0. Results are appended below under a dated heading; the sections
above them stay as written.

## Why

A sixth whole-paper review found that checks N–X had been applied to the state-space model and not to
the claims left standing beside it:

1. the transcoder's +0.019 at equal size is read as a cross-layer effect, but Δ_ℓ is a function of v_ℓ, so
   earlier codes can only help where the codes of v_ℓ are incomplete; it also rests on one fit per arm;
2. §6 has no baseline that reads v_ℓ itself, and none that only knows the template;
3. H2 has no untrained-network control and no positive control;
4. "follows individual examples" was never separated from "shares template and answer";
5. "not first-order within templates" was never compared with a regression on the state;
6. check N1 could not have come out otherwise under the re-inference protocol, as the paper says itself;
7. `top_features` ranks a *slot index* by its mass summed over layers, although every layer has its own
   dictionary, so it adds up unrelated latents; and the L1/TopK stability contrast was not
   separated from how often the compared latents fire;
8. the causal screen had picked features that are active on nearly every prompt.

## What was already known when this was frozen

The review measured the following in scratch, single runs, no criteria. **These cells are not blind**, and a row
that they decide says so.

- **Y1.** MLSAE codes, ridge, pooled held-out R²: own 0.832, + earlier layers 0.864, + trained L1 of the same layer 0.858, + trained TopK of
  the same layer 0.870 (other weighting: own 0.832, earlier 0.858); state 0.921, state + earlier 0.922, state + own 0.922;
  template lookup 0.693. L1 codes: own 0.843, + earlier 0.861. Untrained L1 codes: 0.783, 0.817, state 0.915.
- **Y3.** The recorded constant-rate fits: transcoder 0.8396 / 0.8388 / 0.8052, rank-312 per-layer decoder 0.8211 (one fit).
- **Y4.** Off-diagonals on 410m: trained −0.53 to −1.89, two untrained networks −0.49 to −0.84; one planted shared
  kernel +0.11 to +0.73. **Decided on 410m.**
- **Y5.** 410m: 76% kept (0.305 of 0.401; 39 cells, 134 test prompts); untrained 84%.
- **Y6.** 410m, ten depths, within templates: lag 1 0.764, lags 1–3 0.803, state 0.800, state + lags 1–5 0.817.
- **Y8.** MLSAE corrected fits: 0.293 as coded, 0.325 with latents ranked as (layer, latent) pairs, 156 of 200 shared. Among the 3,000
  heaviest, match@0.7 is 0.26 for latents firing on ≥ 90% of prompts and 0.62–0.65 for 2–60%. Share of the top-100 source latents firing on
  ≥ 99% of prompts: L1 0.21, MLSAE 0.32, trained TopK 0.90.

**Not seen:** L1 codes with a second dictionary, any GPT-2, Pythia-160m, Pythia-70m or Qwen2 cell; every Adam fit named
below; the template-disjoint and untrained transcoder comparisons; the planted signal (Y7); strata of the L1 and TopK
refits (Y8); the varying candidates (Y9).

A smoke pass ran every script once (one epoch or one outer iteration; the Pythia-70m cell of Y1 and the strata script, on three fits
with different splits, in full). Only exit codes were looked at.

## Checks

Every row needs all of its cells; anything else is "partial" and is reported with its values. Thresholds are in
`layer_dynamics.diagnostics.v11_attribution`. Fits use the exact bias.

### Y1 — what do earlier layers' codes add? (linear, no optimiser)

Per layer, ridge (dual form, penalty and mixing weight chosen on 187 training prompts, then refit) from: own codes; own + all earlier
codes; own + a *second dictionary of the same layer*; the state v_ℓ; v_ℓ + earlier codes; v_ℓ + own codes; and the template's mean update.
Same-layer share S = (gain of the second dictionary) / (gain of all earlier layers). Stores with two dictionaries: 410m (MLSAE, L1, TopK), GPT-2-small (res-jb,
L1). The others report the state and earlier-codes columns.

| Row | Criterion | Consequence |
|---|---|---|
| **more of the input, not other layers** | S ≥ 0.8 in every pair, and earlier codes add to v_ℓ at most 0.2 of what they add to the codes, every store | §6.5, abstract, discussion: the gain from earlier codes makes up for codes that describe v_ℓ incompletely. |
| **other layers add** | S ≤ 0.5 in every pair | The reading "cross-layer" stands beside the caveat. |

**Said regardless of the row**, because it holds by construction: Δ_ℓ is a function of v_ℓ, so no result of this kind can show that an update needs earlier
layers beyond its input; "this speaks for a separate decoder per layer pair" leaves the paper.
The state ridge and the template lookup are added to §6 as baselines whatever they show.

### Y2, Y3 — the transcoder at equal size (frozen codes, Adam, the paper's protocol)

Learning rate to zero in every fit (check M's recipe), penalty chosen by the first fit, three initialisations. Arms: the transcoder at rank 32
(410m: recorded decay fits); a per-layer decoder with its number of parameters; and a per-layer decoder of that size
over *two dictionaries of the same layer* (410m MLSAE + L1; GPT-2-small res-jb + L1).

| | Statistic | Rows |
|---|---|---|
| **Y2** | transcoder − two-dictionary per-layer decoder, mean of three | ≤ 0.01 on both models: **matched by a second look at the same layer**. > 0.01 with the t interval above 0 on both: **its cross-layer terms add beyond it**. |
| **Y3** | transcoder − one-dictionary per-layer decoder, t interval over three | above 0 on both models: **ahead at equal size**; the abstract may state it without "in one fit". Otherwise **not separated**. |

Reported without a row: the constant-rate version on 410m (two more rank-312 fits); one fit per arm on a template-disjoint split at the penalties already
chosen; one fit per arm on the trained and the untrained 410m over their L1 dictionaries.

### Y4 — H2's controls

The paper's cross-band test on 410m (trained, two untrained), GPT-2-small (trained, untrained), and on data in which H2 is true: every depth from ℓ = k
on is generated by the kernel pooled over depths plus that depth's own real residual, taken from another prompt.

| Row | Criterion | Consequence |
|---|---|---|
| **the default for independently drawn layers** | every off-diagonal < 0 on every untrained network, every off-diagonal > 0 on planted data | H2 stays rejected; the paper says that untrained networks fail it as well, so the failure is no finding about training or computation. |
| **needs training** | an untrained network has a non-negative off-diagonal mean, planted > 0 | The reading stands. |
| **test uninformative** | any planted off-diagonal ≤ 0 | The Gate-2 "no" is reported as not established. |

### Y5 — template or individual?

Within-template AR(1) after every depth is drawn from another prompt with the same template *and* answer / real; cells with ≥ 2 training and ≥ 2 test
prompts, 5 draws. 410m, two untrained, GPT-2-small, its untrained copy, Qwen2.
≥ 0.8 on both trained families' first models (410m, GPT-2-small): **shared by answer**. ≤ 0.5: **individual**. In every case "follows individual examples" is replaced by the measured share.

### Y6 — order or observation?

Within templates, ridge at every depth ℓ ≥ 5 from lags 1…k (k = 1, 3, 5), from v_ℓ, and from both. 410m and GPT-2-small.
**A partial view of the state**: v_ℓ alone reaches 0.95 of the best lag fit at ≥ 80% of depths on both, and lags add ≤ 0.02 to it (pooled). Then
"not first-order" becomes a statement about regressions on Δ. Otherwise both facts are given.

### Y7 — can the reconstruction score see cross-layer signal at all?

A positive control. Scrambled depths (nothing links the layers), L1 dictionary; then each update gets an added signal that is a linear function of *earlier*
layers' codes only: an 8-dimensional state, z_{ℓ+1} = 0.5 z_ℓ + (top-8 principal scores of u_ℓ), written into the top-8 principal directions of Δ_ℓ, scaled to a
share q = 0.15 of the update variance at every layer that has an earlier layer with codes (ℓ ≥ 2; layer 0 has none). Arms: per-layer rank 32, SSM rank 32, tied SSM rank 32; re-inferred and frozen codes.

| Row | Criterion | Consequence |
|---|---|---|
| **the score is blind** | frozen: tied − per-layer ≥ 0.5 q; re-inferred: tied − per-layer ≤ 0.2 of that | N1 under re-inference is no evidence against propagation. The paper says that the score cannot tell, and rests what it says about the state on the frozen-code fits. |
| **the score has power** | re-inferred ≥ 0.5 of the frozen gain | N1's zero counts against a cross-layer state on the real data. |
| **control failed** | frozen < 0.5 q | Nothing is concluded. |

### Y8 — which latents, and how often they fire

Latents are ranked as (layer, latent) pairs. Corrected fits, one split, three initialisations, over MLSAE, trained L1 and trained TopK. The paper's
match@0.7 values are replaced by these. Row on the stratum of latents that fire on 2–60% of prompts (all of them, by source codes):
L1 − TopK ≥ 0.5: **the contrast is not a matter of always-on latents**; ≤ 0.2: **confounded with firing rate**; else partial.

### Y9 — a causal screen of features that differ between prompts

Refit-stable (min cosine ≥ 0.7) latents that fire on 100 prompts to 50% of them, ranked by purity over their top 100 prompts and then mass; the first 12 per
dictionary. The pre-registered criteria, unchanged (mean drop ≥ 0.20 on the top 100), for the contribution to the updates; then the latent removed from the state as in check T.
**The null extends to features that vary**: no update drop ≥ 0.20. Otherwise it is **overturned** for those that pass, if controls pass too. The latent's removal is
read by the same threshold and reported separately.

### Reported without a check

The second ratio of addendum E of checks N–X (0.65), left out of the paper although the memo had said it would be given. Purity is computed over a feature's top 10
examples, not 100 as the appendix says. App. J's list of what had been seen before its rows were frozen goes where the rows are quoted.

## Not in scope

No other positions and no new model sizes. Version 1.0's fits are not repeated. No threshold above will be adjusted after the fact.

---

## Addendum A (2026-12-29, before the runs it names)

Y8 replaces the primary model's match@0.7 values. The other models' values (GPT-2-small 0.95, Qwen2 0.81, Pythia-160m 0.38) come from
version 1.0's fits, whose checkpoints are gone, and use the slot ranking too. Descriptive, no row: `v11_refit_strata.py` on the three corrected fits of
each (`2026-12-22-v11e-{gpt2,qwen,p160}-s{0,1,2}`), ranked both ways. These fits differ in the train/test split as well as the initial weights, so their
agreement is a lower bound on that of refits with one split.

Seen when this was written: the Y1 cell of 410m MLSAE, and `v11i-gauge-latents` (0.325 write direction, 0.25 gauge-invariant), which repeats a scratch value listed above.

---

## Results (2026-12-29)

Every named run finished; none failed or was repeated. Verdicts come from `scripts/v11_attribution_summary.py`
(`runs/2026-12-29-v11i-summary/tables/summary.json`), which applies the frozen rows. Brackets are 95% intervals over test prompts unless they say otherwise.

| Check | Row that applies |
|---|---|
| Y1 | **partial**: one cell of nine misses its threshold |
| Y2 | **matched by a second look at the same layer** |
| Y3 | **ahead at equal size** (both models, three initialisations) |
| Y4 | **the default for independently drawn layers** |
| Y5 | **partial** (0.775 and 0.749; the row asked for 0.8) |
| Y6 | **a partial view of the state** |
| Y7 | **the score is blind** |
| Y8 | **confounded with firing rate** |
| Y9 | **extends to features that vary**, with little room to fail over the L1 dictionary (below) |

### Y1

Pooled held-out R² of the ridges. "Share" is S, the second dictionary's gain over that of all earlier layers.

| Store, codes | template | own | + earlier | + second dictionary | v_ℓ | v_ℓ + earlier | S |
|---|---|---|---|---|---|---|---|
| 410m, MLSAE | 0.693 | 0.832 | 0.865 | L1 0.861, TopK 0.873 | 0.921 | 0.922 | 0.86, 1.23 |
| 410m, L1 | 0.693 | 0.843 | 0.865 | MLSAE 0.861, TopK 0.872 | 0.921 | 0.923 | 0.82, 1.33 |
| 410m untrained, L1 | 0.673 | 0.783 | 0.817 | – | 0.915 | 0.919 | – |
| GPT-2-small, res-jb | 0.659 | 0.854 | 0.875 | L1 0.872 | 0.899 | 0.904 | 0.85 |
| GPT-2-small, L1 | 0.659 | 0.814 | 0.839 | res-jb 0.852 | 0.899 | 0.902 | 1.55 |
| GPT-2-small untrained, L1 | 0.226 | 0.618 | 0.665 | – | 0.783 | 0.781 | – |
| Pythia-160m | 0.511 | 0.876 | 0.901 | – | 0.938 | 0.939 | – |
| Pythia-70m | 0.829 | 0.809 | 0.820 | – | 0.933 | 0.934 | – |
| Qwen2-0.5B | 0.831 | 0.826 | 0.847 | – | 0.929 | 0.931 | – |

S ≥ 0.8 in all six pairs. What earlier codes add to v_ℓ is −0.05 to 0.14 of what they add to the codes in eight cells and **0.25 over res-jb**
(allowed: 0.2), so the row is partial. The absolute amount there is +0.005 [0.004, 0.007].
Within templates on 410m the state ridge reaches 0.74, the rank-32 SSM 0.60, the per-layer decoder 0.45 (rank 32) and 0.58 (rank 64); on frozen
codes the transcoder 0.51, the SSM 0.38 and the per-layer decoder of the transcoder's size 0.42 (constant rate).

### Y2, Y3

Sizes are equal over alive latents (19.5M on 410m, 3.9M on GPT-2-small). `n_params` of the transcoder in the tables counts its empty slots too.

| | transcoder | one dictionary | gap (Y3) | two dictionaries | gap (Y2) |
|---|---|---|---|---|---|
| 410m | 0.8484 | 0.8298 | +0.0186 [0.0179, 0.0193] | 0.8566 | −0.0083 [−0.0090, −0.0076] |
| GPT-2-small | 0.8589 | 0.8448 | +0.0140 [0.0137, 0.0144] | 0.8536 | +0.0053 [0.0050, 0.0056] |

Means of three initialisations on one split, with t intervals over them; these leave out the split and the prompts. Per fit, the answer-clustered interval over test
prompts excludes zero in all twelve comparisons. The two-dictionary decoder has more inputs per layer and the same number of parameters (rank 240 and 121).

Without a row:

- Constant rate, 410m: gaps +0.019, +0.017, −0.007 (mean +0.010 ± 0.014). The third is the transcoder fit that ended on a spike (0.805).
- New templates, one fit per arm: transcoder 0.662, one dictionary 0.655 (gap +0.007, answer-clustered [−0.002, 0.014]), two dictionaries 0.678 (gap −0.016 [−0.024, −0.010]).
- L1 codes, 410m: +0.016 [0.012, 0.020]. **Untrained 410m, L1 codes: +0.011 [0.009, 0.013]** (both answer-clustered). An untrained network gives more than half the gain. The best penalty is
  the smallest one tried in both trained L1 arms, so these two are lower bounds.

### Y4

Off-diagonal R² of the cross-band test:

| | off-diagonals | pooled / own kernel (early, middle, late) |
|---|---|---|
| 410m trained | −0.53 to −1.89 | 0.77, 0.74, 0.96 |
| 410m untrained, two | −0.49 to −0.84 | 0.90–0.92 |
| 410m planted | +0.11 to +0.73 | 1.01–1.03 |
| GPT-2-small trained | −1.00 to −2.83 | 0.54, 0.75, 0.97 |
| GPT-2-small untrained | −0.47 to −0.52 | 0.61–0.65 |
| GPT-2-small planted | +0.53 to +1.00 | 1.00–1.02 |

### Y5

| | real | same answer | kept |
|---|---|---|---|
| 410m | 0.401 | 0.311 | 0.775 |
| GPT-2-small | 0.513 | 0.384 | 0.749 |
| Qwen2-0.5B | 0.452 | 0.309 | 0.683 |
| 410m untrained, two | 0.140, 0.137 | 0.117, 0.104 | 0.836, 0.760 |
| GPT-2-small untrained | 0.189 | 0.090 | 0.476 |

### Y6

| | lag 1 | lags 1–3 | lags 1–5 | v_ℓ | v_ℓ + lags | depths where v_ℓ ≥ 0.95 of the best lag fit |
|---|---|---|---|---|---|---|
| 410m | 0.767 | 0.802 | 0.801 | 0.803 | 0.819 | 18 of 19 |
| GPT-2-small | 0.755 | 0.774 | 0.767 | 0.774 | 0.785 | 6 of 7 |

### Y7

| | per-layer r32 | SSM r32 | tied SSM r32 | tied − per-layer |
|---|---|---|---|---|
| frozen, planted | 0.671 | 0.802 | 0.805 | **+0.134** (0.89 of the planted 0.15) |
| frozen, no signal | 0.795 | 0.752 | 0.762 | −0.033 |
| re-inferred, planted | 0.861 | 0.875 | 0.861 | **+0.0002** |
| re-inferred, no signal | 0.839 | 0.873 | 0.839 | −0.0001 |

The re-inference score gives the tied SSM nothing for a signal worth 0.15 of the variance that the same model finds on frozen codes. Re-inferring the codes from the
updates lets the per-layer decoder absorb it.

### Y8

match@0.7 with latents ranked as (layer, latent) pairs; three initialisations, one split.

| | L1 | trained TopK | MLSAE |
|---|---|---|---|
| 100 heaviest | 0.95 | 0.03 | 0.30 |
| share of them firing on ≥ 99% of prompts | 0.23 | 1.00 | 0.34 |
| 200 heaviest | 0.97 | 0.05 | 0.33 |
| 1,000 heaviest | 0.91 | 0.32 | 0.49 |
| **all firing on 2–60% (row)** | **0.59** | **0.66** | 0.71 |
| 100 heaviest of those (no row) | 1.00 | 0.12 | 0.31 |
| all firing on ≥ 90% | 0.79 | 0.06 | 0.26 |

The row says confounded: over all latents of the middle stratum there is no contrast. Among its heaviest there is one, 1.00 against 0.12, and none of those is always on. That line was
computed with the row and carries no criterion.
Addendum A: GPT-2-small 0.86, Qwen2-0.5B 0.82, Pythia-160m 0.35 (top 200, fits that also differ in split). `v11i-gauge-latents`: MLSAE, top 200, 0.325 on write directions, 0.25 on the gauge-invariant
operator column.

### Y9

Twelve candidates per dictionary, all purity 1.00, firing on 15–49% of prompts (pools: 3,616 MLSAE, 2,026 L1).

| | contribution to the updates | latent removed from the state |
|---|---|---|
| MLSAE | −0.035 to +0.015; 0 of 12 reach 0.20 | −0.058 to +0.180; 0 of 12 |
| L1 | −0.096 to +0.137; 0 of 12 | +0.157 to +0.340; **4 of 12** |

**The L1 half has little room to fail.** On the top 100 prompts of ten of its twelve candidates the clean answer probability averages 0.20–0.27, so a mean drop of 0.20 would need nearly all of it
removed. The largest drops relative to the clean probability are 0.46 (layer 15, latent 205), 0.39 (23, 536) and 0.37 (9, 802); for the first and the third they exceed the 95th percentile over
random features of similar mass (0.097 against 0.086 and 0.076 against 0.068). The threshold is not lowered; the paper gives both numbers. The random-feature criterion fails for two L1 candidates (2, 776 and 23, 536), which changes nothing as neither passes on effect.
Removing the latent itself takes away 0.44–0.97 of the clean probability over L1 and at most 0.48 over MLSAE. Of the four that reach 0.20, a random direction of the same size does at most 0.14, 0.06, 0.13 and **0.31** (for the drop of 0.34).

## What changes in the paper

1. The transcoder's gain is reported as reproducible at equal size and **not** as evidence for reads across layers: a second dictionary of the same layer gives as much, and an untrained network gives over half of it.
2. A table of simple baselines (template, ridge on codes, ridge on v_ℓ) opens the comparison of decoders.
3. H2's rejection is no longer read as a finding about computation.
4. "Follows individual examples" goes; three quarters of the within-template part is shared by prompts with the same answer.
5. "Not first-order" is limited to regressions on Δ; the extra lags stand in for v_ℓ.
6. The zero of the tied SSM is no evidence against propagation; what the paper says about the state rests on frozen codes.
7. Refit stability uses the pair ranking, and the L1/TopK contrast is limited to the heaviest latents.
8. The causal null covers features that vary, with the L1 caveat above.

## Correction, 2027-01-01 (fifteenth review)

Check Y5 uses one kernel for all layers, like P2 before it. What it says about how much is shared by prompts with the same answer *inside* one network is a statement about that kernel; with one kernel per layer less is kept (45% on 410m, 53% on GPT-2-small and 45% on Qwen2, on the repaired exchange of check Z2 and cells of three). No comparison between trained and untrained networks may be read off either: `runs/v11-kernel-checks/memo.md`.

## Note, 2027-01-01 (sixteenth review)

The re-inferred margins of check Y7 were scored again with a stated step for every arm (`runs/v11-step-checks/memo.md`): the tied state-space model is at +0.0002 (exact step) or −0.0002 (common) on the planted data, +0.0002 as recorded. The row "the score is blind" stands.

## Correction, 2027-01-01 (seventeenth review, check JJ)

Check Y6 is not cut and stands. Check Y4's band kernels were cut to rank 256; uncut: −0.70 to −2.46 on the trained network, −0.76 to −1.18 and −0.74 to −1.14 on the untrained ones, −0.47 to −0.52 on untrained GPT-2-small, and +0.20 to +0.84 (Pythia-410m) and +0.53 to +1.00 (GPT-2-small) on planted data. Its row stands (`runs/v11-order-checks/memo.md`).
