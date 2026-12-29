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
