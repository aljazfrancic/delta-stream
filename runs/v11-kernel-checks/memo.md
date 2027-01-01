# v1.1 post-hoc check HH — one autoregressive kernel per layer beside the registered one for all layers

**Models:** Pythia-410m-deduped and two untrained copies, GPT-2-small and one untrained copy, Qwen2-0.5B, Pythia-160m and Pythia-70m.
**Status:** measures, rows and code **committed 2026-12-31, before any run named here exists** (one smoke run on Pythia-70m went to a temporary directory). Everything is **post hoc** relative to the pre-registered protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A fifteenth whole-paper review (our own, reviewer-2 reading, 7 findings) found that the registered H1 estimator cannot carry a comparison we have drawn from it in many places. H1 was tested with **one kernel for all target layers**. Its score mixes two things: how well an update is predicted by the one before it, and how alike the layers' maps are. An untrained network draws every layer independently, so one kernel has to fail on it whether or not its updates are predictable. In the trained Pythia-410m a few late layers hold most of the variance, so one kernel can serve them and score well.
"Within templates a trained network's updates are two to three times as predictable" (§3.5, introduction, discussion, conclusion, README) may therefore say how alike the layers are, and not how predictable the updates are. This is **an error of interpretation of ours**, made in check P2 and carried through checks Y5, Z2 and Z5.

The registered H1 and H2 tests stay as they were registered, with their verdicts.

## What was already known when this was written

**Not blind.** The review computed, with one kernel per layer (ridge by GCV, no test prompt used), the point estimates of most cells on all eight networks at one split. Relative to the variance that templates leave: 410m 0.676 trained, 0.542 and 0.532 untrained; GPT-2-small 0.699 and 0.583. As a share of all variance: 0.197, 0.198, 0.180; 0.225 and 0.427. Layers weighted equally: 0.512, 0.536, 0.529; 0.556 and 0.584. On all prompts with 50 directions removed 0.823 against 0.794, and 0.734 against 0.652. On differences of two prompts of a cell 0.157 against 0.136 and 0.140, and 0.133 against 0.254. So **HH1, HH2 and HH3 are known to miss the row "learned"** in at least one cell each; what is open there is which cells hold with intervals.
The review also computed the rotation with same-template pairs on one kernel for all layers (0.688 with the right prompt, 0.685 with another of its template; 0.621 and 0.621 back), so HH10 is known to read "a match of templates" there.
**Known from our own records:** every number with one kernel for all layers; the k = 1 scores per layer of the sublayer writes within templates (medians: MLP 0.488 trained and 0.541 untrained, attention 0.371 and 0.645), which nobody had set against the pooled ones.
**Seen by us while writing the code:** all cells of Pythia-70m at one split (the smoke run).

**Not seen by anybody, as far as we know:** every interval; the difference between networks with intervals; other splits; one kernel per layer on generic text, on the context control, on the object-disjoint split, on new templates, across classes and token positions, and against band kernels; the rotation with one kernel per layer; the sublayer writes pooled and as a share of all variance.

## Estimators and measures

Same inputs (256 principal components of the updates of all layers), intercept per layer, held-out R² about the layer's training mean.

- **shared** — as registered: one kernel, ridge penalty by GCV, the rank (16, 32, 64, 128) with the best test score.
- **layer** — one kernel per target layer. Penalty (19 values, 0.1 to 10⁸) and then rank (16, 32, 64, 128, full) chosen on a random 15% of the *training* prompts, refitted on all of them. The test prompts choose nothing.

Three measures, always together:

1. **of its own variance** — R² relative to the variance of the part under study (for "within templates", what the template means leave), summed over layers;
2. **of all variance** — the same explained variance as a share of the variance of the updates;
3. **layers equal** — the mean of the per-layer R².

Residual and total sums of squares are saved per prompt and layer. Intervals are 95% percentile bootstraps (10,000), once with answers resampled and once with templates. Trained minus untrained is computed on the same test prompts.

**Row of a difference:** *level* if both intervals lie within ±0.05; else *above* or *below* zero if both exclude it; else *open*.

**The per-layer fits must not be overfitted.** Held-out R² cannot be raised by overfitting, and a null says whether the choice of penalty works: with every layer of a prompt's template residual taken from another prompt of its template, and with the layers scrambled over prompts, both estimators must score within ±0.01 of zero or below it. Four further splits and all 1,024 inputs in place of 256 components are reported.

## Rows

| | Statistic | Rows and what the paper may say |
|---|---|---|
| **HH1** | within templates, trained − untrained: three pairs of networks (410m with each untrained copy, GPT-2-small), two estimators, three measures, 0 and 50 directions removed | **learned** only if every cell is *above*; the sentences "partly learned" and "two to three times" stay only then. **Depends on estimator, measure or network** if some are: the paper withdraws the sentences, says which measure gives what, and calls nothing learned. **Not ahead when trained** if none is. |
| **HH2** | the same for all prompts (the registered H1 quantity) | the same rows. A cell that is *below* in GPT-2-small or 410m for the layer estimator: the paper says that the untrained network is at least as predictable there. |
| **HH3** | the same for what follows the individual prompt (differences of two prompts of a template–answer cell, explained variance over the cells' variance), cells of three and of five | the same rows; "six times what it explains on the untrained copies" stays only under **learned**. |
| **HH4** | share of the score kept under the derangement, per network | check P1's rows (≥ 0.8 mostly between templates, ≤ 0.5 mostly within, else partial). The paper gives both estimators. |
| **HH5** | HH1 for the MLP and the attention writes, 0 removed | as HH1. The k* results of Z5 are per layer already and are not touched. |
| **HH6** | the score at each band of layers of one kernel for all layers, over that of one kernel per layer; one and five lags; every store | check R's rows (≥ 0.9 at all bands approximately shared, ≤ 0.5 at all not shared, else partial). |
| **HH7** | kernel fitted without a template and scored on it, over one that has seen it | check P3's rows (≥ 0.8, ≤ 0.5). |
| **HH8** | transfer to another class and between token positions | the rules of checks Q2 and CC2 applied to kernels per layer. A conclusion stands if the row is the same for both estimators, else the paper says that it depends on the estimator. |
| **HH9** | generic text against factual prompts, 50 directions removed, own variance and layers equal | **weaker on generic text** if the factual value lies above the generic one with disjoint intervals on both measures; **depends on the weighting**; **not weaker**. "Six times weaker" stays only as a number of the shared estimator. |
| **HH10** | kernel transfer after a rotation, trained to and from untrained: the rotation fitted on the right prompts minus one fitted on other prompts of the same template | **needs the right prompt** if ahead by at least 0.1 of the target's own R² in every direction and estimator. Else **a match of templates**: "dynamics largely shared up to a change of basis" goes, and the paper draws no conclusion about the kernels. |
| **HH11** | the context control: changed minus neutral preamble | "barely moves" stays only if *level* on both measures with both estimators. |

**Also decided now.** If HH1 and HH3 miss "learned", nothing in H1 is called learned anywhere in the paper. The multiples ("two to three times", "six times") are not replaced by other multiples. The numbers of both estimators stand in one table.

**Gates.** The shared estimator has to repeat the recorded values: Table 2 of the paper (`runs/2026-12-30-v11j-template-*`), the pressure table (`runs/2026-07-09-r13-common-depth-pressure`) including the generic stores, which are collected again, the class and token-position tables, the transfers of check F, and the context control, all to 2e-3.

## Descriptions without a row

The sweep over 0, 1, 5, 20 and 50 removed directions with its exact split (T1, T5) for the layer estimator; the scrambled and the independent-steps nulls; the score on prompts whose answer is not in training. From the same review, and with its numbers known: references for two sanity checks of §5.4 (`scripts/v11_sanity_references.py`): how pure latents drawn at random are, and how much the dictionary's codes alone agree between two halves of the prompts.

## Running

`V11_DATE=2026-12-31 scripts/run_v11_kernel_checks.sh` (collects the generic and context stores, then `scripts/v11_layer_kernels.py` per store, `scripts/v11_layer_transfers.py`, `scripts/v11_kernel_summary.py`). About two hours.

## Results, 2027-01-01

Runs `2026-12-31-v11r-*` (started on 2026-12-31, the last ones finished after midnight; `meta.json` has the times). `2026-12-31-v11r-summary/tables/summary.json` holds every row below with its intervals, `kernels-*/tables/` the per-prompt sums. "Shared" is one kernel for all layers, "layer" one per target layer.

**Gates: all passed.** Largest distance from the recorded values: template tables 3.8 × 10⁻⁸ (80 values), pressure table 6.2 × 10⁻⁸ (30, the generic stores collected again), classes 5.9 × 10⁻⁹ (6), token positions 1.0 × 10⁻⁷ (42), rotated networks 2.0 × 10⁻⁸ (12). The tables of the context control are identical files.

**The layer fits are not overfitted.** With layers exchanged within templates, scrambled over prompts, or replaced by independent steps, they score at most 0.0012 on every store.

| | Result | Row |
|---|---|---|
| HH1 | within templates, trained − untrained: 16 of 36 cells above zero, 7 below, 10 open, 3 level. With the layer estimator 8, 4, 5, 1 of 18. The only group of six cells that is above throughout is the shared estimator relative to the variance the templates leave (+0.16 to +0.31). As a share of all variance the layer estimator has no cell above and four below (GPT-2-small −0.20 and −0.28) | **depends on estimator, measure or network** |
| HH2 | all prompts: 20 above, 11 below, 5 open. With the layer estimator 15 of 18 above (+0.03 to +0.21); the three below are the share of all variance with 50 directions removed (−0.17, −0.17, −0.28). With the shared one 410m is below or open in all 12 cells and GPT-2-small above in 5 of 6 | **depends** |
| HH3 | cells of three: 4 above, 9 below, 8 open, 15 level; none above with the layer estimator. Cells of five: 12 above, 6 below, 9 open, 9 level | **depends** (twice) |
| HH4 | share kept, shared: 92, 100, 100, 88, 57, 70, 54, 93% (410m, two copies, GPT-2-small, copy, Qwen2, 160m, 70m); layer: 75, 75, 77, 73, 32, 55, 54, 89% | shared: mostly between templates on 410m, its copies, GPT-2-small and 70m, else partial. Layer: **mostly between templates only on 70m**, mostly within on the GPT-2 copy, else partial |
| HH5 | MLP, relative to own variance / share of all / layers equal: shared +0.31, +0.08, −0.01 (open); layer +0.21, +0.04 (open), +0.07. Attention: shared +0.06, −0.04, −0.06 (all open); layer −0.11, −0.28, −0.16 (all below) | MLP **depends**; attention **not ahead when trained** |
| HH6 | 410m, one lag: 0.62, 0.61, 0.73 of the layer score at the three bands; five lags: 0.87, 0.82, 0.87 | **partial** (twice). Other stores: approximately shared on 70m, not shared on the GPT-2 copy and the untrained generic store, else partial |
| HH7 | kept on new templates, shared: 78, 93, 94, 75, 74, 83, 80, 58%; layer: 83, 93, 94, 80 (0.795), 88, 83, 84, 46% | layer: **carries**, but partial on GPT-2-small and **template-specific on 70m** |
| HH8 | classes, same class and all templates / other templates / other class: shared 0.46, 0.18, −0.36; layer 0.78, 0.49, −0.16 | shared **partial**, layer **class-specific**: depends on the estimator |
| | token positions, updates, share of the own score: trained shared 0.05, layer 0.15; untrained 0.23, 0.48. Within templates: trained 0.24, 0.21; untrained 0.58, 0.66 | shared **no transfer** (trained, raw), else **partial** |
| HH9 | 50 directions removed, generic against factual: relative to own variance 0.069 against 0.436 (shared), 0.186 against 0.830 (layer); layers equal 0.044 against 0.426, 0.157 against 0.852 | **weaker on generic text**, with both |
| HH10 | trained to and from untrained, updates, 50 directions removed, right prompts against others of the template: shared 0.688 / 0.685 and 0.621 / 0.620; layer 0.373 / 0.362 and 0.379 / 0.365. The two untrained copies between them: 0.868 / 0.864 | **a match of templates** |
| | the same within templates: shared 0.25 / 0.01 to the trained network and −0.14 / −0.51 to the untrained one; layer 0.26 / 0.11 and −0.16 / −0.34 | **needs the right prompt** |
| HH11 | perturbed − neutral: shared −0.019 pooled (level), −0.037 layers equal (below); layer −0.042, −0.061 (below) | **not level**: "barely moves" goes |

**Descriptions.** Four further splits leave every HH1 and HH2 cell with nothing removed that is beyond ±0.05 on its side of zero; the cells near zero (share of all variance) change sign. All 1,024 inputs in place of 256 components, within templates, layer estimator: 0.765 against 0.683 and 0.680 (410m), 0.741 against 0.698 (GPT-2-small). On answers that are not in training: 410m 0.411 (shared) and 0.777 (layer), against 0.521 and 0.865 on the registered split.
**Exchange with a prompt of the same template and answer**, share of the within-template score kept, cells of three: shared 64% (410m), 58% (GPT-2-small), 54% (Qwen2), −9% (160m), −5% (70m); layer 45, 53, 45, 0, 0%. Checks Y5 and Z2 had this for the first three models; that the exchange keeps nothing on the two smallest Pythia models is new.
**Sanity references** (`2026-12-31-v11r-sanity`): 400 pure latents drawn at random have a mean purity of 0.865, the 20 heaviest 0.810 (0.845 counted by slot), prompts drawn at random 0.52. The dictionary's codes alone agree between halves of the prompts at 0.74 (latents) and 0.87 (slots).

**What follows for the paper**, as decided above: HH1 and HH3 miss "learned", so nothing in H1 is called learned; "two to three times" and "six times" go without a replacement; both estimators stand in one table (Table 2, and the table of the differences in App. C). The registered tests and verdicts are unchanged.

## Changed after the freeze

- The SVD of numpy did not converge on one fit of the untrained GPT-2-small store. `v11_kernels` now falls back to LAPACK's `gesvd` in that case (unit test); the store was run again from the start.
- "Of all variance" with 50 directions removed was first divided by the variance after the removal. The summary now divides by the variance of the updates as they are, as the memo says. The cells of 410m had been seen with the first version. `layer_kernels.json` keeps the first version in its own pooled numbers.
- In `sums.csv.gz` the column `layer` is the residual sum of the layer estimator and not a layer index; the summary reads the layer from the order of the rows. Nothing is lost.
- The gates against recorded values are computed in the summary, in a function that was added after the runs.
- The stores were run in several lanes and not by one call of the runner. The runner was started once more at the end and found every step done.

## Said against these results

- With a kernel per layer, relative to its own variance or with layers equal, HH2 puts the trained networks ahead in every cell. A reader who weighs these measures only will find something learned there. The three cells against it are shares of all variance after 50 directions were removed, and the trained networks hold more of their variance in these directions.
- In the cells of five prompts 410m is ahead of its copies on the individual prompt by 0.10 to 0.14 with both weightings that are relative; GPT-2-small is not. The cells of three do not show it for 410m. Few templates have such cells (18 cells of three on 410m).
- The class row of the layer estimator is "class-specific" by the rule, but other templates of the same class also cost it more than a third of the score.
- The rotation needs the right prompt within templates. That is 0.25 out of the target's own 0.38 in one direction and a negative score in the other, so it is no evidence of a shared kernel either.
- The layer estimator has 23 kernels and the shared one has one. The nulls and the held-out choice rule out that the difference is fitted noise. They do not make the two scores comparable as amounts of structure.

**Correction, 2027-01-01.** The fourth point just above misreads the transfer table. Its values are shares of the target's own R², so 0.25 means a quarter of the trained network's own within-template score, and −0.14 a score below zero on the untrained one. The rows and the conclusion do not change.

**Correction, 2027-01-01.** The table of the differences stands in App. M of the paper (Table 25), not in App. C as written under "What follows for the paper".

## Correction, 2027-01-01 (seventeenth review, check JJ)

The estimator with one kernel for all layers is cut to rank 128 by the size of its coefficients, and the cut does not cost every network the same (`runs/v11-order-checks/memo.md`). Every row of this memo for that estimator was read again without the cut: 35 of 38 are the same. The share that a template carries is now "partial" on GPT-2-small (0.76) and "mostly within" on its untrained copy (0.48), and the share kept on new templates is "partial" on Pythia-160m (0.79). Levels change more than rows: 0.60 in place of 0.52 on Pythia-410m, 0.72 in place of 0.63 on GPT-2-small. The estimator with one kernel per layer chose its rank on training prompts, and "no cut" won in all but four of the 980 recorded choices, so its numbers stand.
