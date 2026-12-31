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
