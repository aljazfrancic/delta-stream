# v1.1 post-hoc checks Z1–Z7 — a reference for the scores, and repairs to checks Y1–Y9

**Model:** Pythia-410m-deduped (L=24, D=1024), query-position residuals, N = 1,555
(1,244 train / 311 test, seed 0), unless a row names another store.
**Status:** design, statistics and verdict rows **frozen 2026-12-30, before any run named here
exists**. Everything is **post hoc** relative to the pre-registered protocol (`docs/`, untouched) and to
paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A seventh whole-paper review (reviewer-2 reading, 14 findings) found errors in the last round and one gap that no round had filled:

1. "Δ_ℓ is a function of v_ℓ" is false as we use it. v_ℓ is the state **at the query token**; attention also reads the other positions.
2. The exchange within (template, answer) cells of Y5 was too weak: with two prompts in a cell, the only permutation without a fixed
   point swaps the whole trajectory, and neighbouring depths then still come from one prompt. About half of all neighbouring depths did.
3. "A second dictionary of the same layer recovers as much as the transcoder's other layers" holds on 410m and not on GPT-2-small.
4. The paper says the scores do not show how updates travel, but never measures how they travel.
5. "The score is blind to a planted signal" rests on one planting; its untied arm was run and not reported.
6. The attention/MLP split of §3.6 was never tested within templates.
7. The second dictionaries of Y1–Y3 were trained on the test prompts too.
8. The Granger grid has no template control.

The other findings are about text and figures and need no run.

## What was already known when this was frozen

The review measured the following in scratch, single runs, no criteria. **These cells are not blind**, and a row that they decide says so.

- **Z1.** 410m, 240 pairs: other positions carry 10.3% (halved: 5.2%) of the pooled update variance, 74.7% (halved: 37%) at ℓ=17, 20.4% of the
  pair distance. **Decided on 410m.**
- **Z2.** Kept after a strict exchange, cells ≥ 3: 410m 0.642, GPT-2-small 0.568; cells ≥ 5: 0.418, 0.230; R² of the untrained copies 0.110→0.061 and
  0.156→0.026. Templates, strict: 410m 0.922, GPT-2-small 0.882, Pythia-160m 0.531. **The row is decided: partial.**
- **Z4.** The recorded planting: untied gain +0.0135 with the signal, +0.0341 without; tied +0.0002; frozen codes +0.134.
- **Z6.** With dictionaries that saw the test prompts: 144% (410m) and 62% (GPT-2-small) of the transcoder's lead. At layers 6/12/18 of
  410m an L1 dictionary without the test prompts adds 0.0266 to the MLSAE codes, against 0.0292 with them.
- **Z7.** 410m: raw 111 of 112 cells, centred and scaled 112, exchanged 0. **Decided on 410m.**

**Not seen:** Z3 in any form; Z1 on GPT-2-small and on the untrained network; Z4 beyond the recorded cell; Z5 within templates; Z6 with train-only
dictionaries at the scale of a fit; Z7 on GPT-2-small and the untrained network; Qwen2, Pythia-70m and the untrained networks in the strict template exchange.

A smoke pass ran every script once with small settings, most of them on Pythia-70m. Only exit codes were looked at.
**One statistic was changed before the freeze, on synthetic maps only:** the adjusted correlation of Z3 took additive effects out of plain ranks,
and two maps that shared nothing but their margins still scored 0.4–0.6. It now removes the bend that ranking puts into them (−0.02 to +0.07 on the same maps).

## Checks

Every row needs all of its cells; anything else is "partial" and is reported with its values. Thresholds are in
`layer_dynamics.diagnostics.v11_reference`. Fits use the exact bias.

### Z1 — how much of an update do the other positions set?

Pairs of prompts with one template and one token length. A block is run again with the state at the last position from one prompt and the states at
all other positions from the other. Half the mean squared change of its write is the share of variance those positions carry with the state at the query
held fixed. Control: a block run on its own input must return its own output. Stores: 410m, GPT-2-small, untrained 410m (described only).

| Row | Criterion | Consequence |
|---|---|---|
| **reads elsewhere** | pooled share ≥ 0.02, or ≥ 0.1 at some layer, on both trained networks | The paper says how much of an update the query state leaves open, and lists it as a limitation. |
| **negligible** | below both on both | "Nearly a function of v_ℓ" may stay, as a measurement. |

**Said regardless of the row:** "by construction" leaves the paper everywhere. That earlier updates add nothing to v_ℓ is an empirical, linear result.
Described, no row: held-out R² of ridge on v_ℓ, on v_ℓ and the state at the last subject token, and on v_ℓ and all earlier updates.

### Z2 — the exchange within template and answer, repaired

Every prompt of a cell takes its value at each depth from another prompt, and neighbouring depths never from the same one. That needs three prompts, so cells have
≥ 3 training and ≥ 3 test prompts (≥ 5 reported beside it). Stores: 410m, two untrained copies, GPT-2-small and its untrained copy, Qwen2-0.5B. Rows as in
Y5 on the two trained primary models: ≥ 0.8 kept in both "shared by answer", ≤ 0.5 in both "individual", else partial.
Described, no row: AR(1) on differences of two prompts of a cell, where all that the cell shares cancels, times the share of variance those differences carry.
The exchange within templates (check P1) is repeated the same way on every store; the 93% in the text becomes whatever it gives.

### Z3 — do the scores agree with what the network does?

**Reference.** For layers j < ℓ and a matched pair of prompts: replace only what block j wrote at the last position in block ℓ's input by what it wrote for the
other prompt, run block ℓ again, and take half the squared change of its write, over the variance of Δ_ℓ between such prompts. This is the direct effect
of one update on another. Reported beside it: the same at all positions, and the total effect with every block in between running on.

**Scores**, all within templates: `lag`, the held-out R² of Δ_ℓ from Δ_j alone; `unique`, what Δ_j adds to all other earlier updates; `clt` and `ssm`,
the variance of what the codes of layer j contribute to the prediction at ℓ in the transcoder and the state-space model of §6 (rank 32).
Reading the codes at j as "layer j" is the convention of transcoder circuits; the comparison with block j − 1, whose write the codes at j can already see, is reported too.
**Baselines:** the size of Δ_j alone, and the distance ℓ − j alone. **Ceiling:** the reference on two halves of the pairs.

**Statistics:** rank correlation over pairs, raw and beyond the effects of source, target and distance (`adjusted`); interval over target layers.
On synthetic maps without a link the adjusted value has a standard deviation of 0.07 at 24 layers and 0.17 at 12, so a single cell of GPT-2-small decides little;
the row therefore needs both models. A score **tracks** the reference if raw ≥ 0.6 and adjusted ≥ 0.4, **does not track** it if adjusted ≤ 0.2, else partial.

| Row | Criterion | Consequence |
|---|---|---|
| **a score shows the routes** | one score tracks on both models | The title's question gets a partial yes; the paper names the score and says where the others stop. |
| **no score shows the routes** | no score tracks on either, all at ≤ 0.2 | The answer "no" rests on a measurement and not only on failed controls. |
| **partial** | anything else | Reported per score; no general claim. |

If raw agreement is high and `distance` or `size` alone reaches it, the paper says so. The untrained network is described only. If the halves agree at less than 0.6 adjusted,
the reference is too noisy and no row is read.

### Z4 — is the re-inferred score blind wherever a signal is planted?

As Y7 (codes with scrambled depths, a signal from the layer before added to Δ_ℓ): L1 codes with the signal in principal directions 33–64 at 15% of the variance, and in the
first 32 at 5%; TopK codes with it in directions 1–32 and in 33–64 at 15%; the recorded cell (L1, 1–32, 15%) counts as the fifth. TopK codes without a signal are the
missing reference. Arms: re-inferred state-space models, tied and untied, against the per-layer decoder; the tied one on frozen codes as the control.

| Row | Criterion | Consequence |
|---|---|---|
| **blind wherever we planted** | neither the tied nor the untied gap moves by more than 0.2 of the frozen gain, in all five cells | The sentence stays, with its scope: these five plantings. |
| **it depends on the signal** | one of them moves by more | The sentence names the cells in which the score does see it. |
| **control failed** | frozen codes recover less than half the planted share somewhere | That cell says nothing. |

Reported regardless: the untied arm, including the recorded cell, in which planting a signal **lowered** the gain.

### Z5 — does the attention/MLP split survive within templates?

Streams of attention and MLP writes, trained and untrained 410m, raw and after template means are removed: AR(1), and the smallest order k* per depth that reaches 95% of the best R² (the paper's rule; orders 1, 2, 3, 5, 10, 15, 20).

| Row | Criterion | Consequence |
|---|---|---|
| **the split survives** | within templates, MLP k* = 1 at ≥ 80% of depths and median attention k* ≥ 2 | §3.6 stands, with the control. |
| **raw updates only** | MLP k* = 1 at ≤ 50% of depths | The split is a property of raw updates and leaves the discussion. |

The covariance-matched surrogate that §8 still listed as open is dropped: with independent draws per depth its AR score is zero by algebra, so it cannot inform.

### Z6 — second dictionaries that have not seen the test prompts

L1 dictionaries trained on the training prompts only (410m, random split; 410m, template split; GPT-2-small), otherwise with the recorded recipes. The equal-size
two-dictionary decoders of Y2 and Y3 are fitted again with them (one initialisation; the recorded spread over three is at most a few thousandths), and the linear version of Y1 too.
Share recovered = (two dictionaries − one) / (transcoder − one).

| Row | Criterion | Consequence |
|---|---|---|
| **worth as much** | ≥ 0.8 on both models | "As much as the other layers" stays, for both. |
| **depends on the model** | between | The abstract, §6.5 and the conclusion give both numbers and no general sentence. |
| **not matched** | ≤ 0.5 on both | The reading "more of the same layer is as good" leaves the paper. |

On unseen templates the two-dictionary decoder's lead over the transcoder stands only if the answer-clustered 95% interval excludes zero. New dictionaries replace the recorded ones in the tables whatever they give.

### Z7 — the Granger grid within templates

Twelve or fewer templates with ≥ 30 prompts; updates raw, centred per template, and centred with equal variance per template and depth; each real and after the strict exchange. Stores: 410m, untrained 410m, GPT-2-small.

| Row | Criterion | Consequence |
|---|---|---|
| **holds within templates** | centred and scaled: ≥ 95% of cells significant, ≤ 5% after the exchange, on all three | The grid keeps its sentence, with the control. |
| **partial** | anything else | The sentence is scoped to what passes. |

## Running

`V11_DATE=2026-12-30 scripts/run_v11_reference_checks.sh gpu` and `... cpu`, side by side; then `scripts/v11_reference_summary.py`.
`collect_multipos.py` also checks its states against the store at an absolute tolerance of 1e-3 and exits 1 above it; the store is written either way and Z1 has its own check (1e-3 of the state's norm).

## Results (2026-12-30)

Verdicts are the rows above, applied by `scripts/v11_reference_summary.py` to the saved tables
(`runs/2026-12-30-v11j-summary/tables/summary.json`). Every named run finished; none was repeated.

| Check | Row |
|---|---|
| Z1 | **reads elsewhere** |
| Z2 | **partial** (known before the freeze) |
| Z3 | **partial**; no score tracks the network |
| Z4 | **control failed in one cell of five**; in the other four nothing moves by more than 0.13 of the frozen gain |
| Z5 | **raw updates only** |
| Z6 | **depends on the model**; on new templates **stands** |
| Z7 | **holds within templates** |

### Z1

| Store | Pooled share of the update variance | Largest layer | Share of the variance between paired prompts |
|---|---|---|---|
| 410m | 0.051 | 0.372 (ℓ=17) | 0.204 |
| GPT-2-small | 0.117 | 0.207 (ℓ=9) | 0.419 |
| 410m, untrained | 0.089 | 0.101 (ℓ=17) | 0.300 |

A block run on its own input returned its own output exactly; the network's states agree with the stored ones to 2.9e-4 of their norm at worst.
Ridge, held out, 410m / GPT-2-small: v_ℓ 0.9208 / 0.8988; with the state at the last subject token +0.0007 [−0.0006, +0.0021] / −0.0010 [−0.0035, +0.0015]
(at ℓ=17 of 410m +0.055); with all earlier updates +0.0037 [+0.0030, +0.0045] / +0.0098 [+0.0084, +0.0116].

### Z2

Share of the within-template AR(1) R² that is kept, and the R² explained within a cell by the previous update, as a share of the within-template variance:

| Store | cells ≥ 3 | cells ≥ 5 | individual part, ≥ 3 / ≥ 5 |
|---|---|---|---|
| 410m | 0.637 (18 cells, 90 test prompts) | 0.413 (6) | 0.084 / 0.134 |
| GPT-2-small | 0.579 (15, 80) | 0.226 (6) | 0.068 / 0.106 |
| Qwen2-0.5B | 0.538 (52, 241) | 0.523 (13) | 0.122 / 0.137 |
| 410m, untrained, two draws | 0.555, 0.533 | 0.508, 0.479 | 0.014, 0.014 / 0.020, 0.018 |
| GPT-2-small, untrained | 0.168 | −0.007 | 0.076 / 0.116 |

Template exchange, strict (recorded): 410m 0.921 (0.926), untrained 0.998 and 0.998, GPT-2-small 0.877 (0.878), untrained 0.572, Qwen2 0.700, Pythia-160m 0.536 (0.553), Pythia-70m 0.931. No row of P1 changes.

### Z3

Rank correlation with the direct effect at the query, raw / adjusted with its 95% interval over target layers:

| Map | 410m | GPT-2-small | 410m, untrained |
|---|---|---|---|
| CLT | 0.76 / +0.22 [+0.05, +0.37] | 0.68 / −0.18 [−0.43, +0.08] | 0.84 / +0.22 [+0.11, +0.34] |
| SSM | 0.65 / −0.04 [−0.17, +0.11] | 0.72 / +0.07 [−0.17, +0.39] | — |
| `lag` | 0.29 / +0.26 [+0.04, +0.42] | 0.23 / +0.54 [+0.05, +0.77] | 0.29 / +0.08 [−0.14, +0.29] |
| `unique` | 0.48 / +0.26 [+0.07, +0.42] | 0.69 / +0.30 [−0.05, +0.56] | 0.70 / −0.26 [−0.45, −0.04] |
| size of Δ_j | 0.29 | 0.17 | 0.11 |
| **distance** | **0.81** | **0.91** | 0.79 |
| two halves of the reference | 1.00 / 0.96 | 1.00 / 0.91 | 1.00 / 0.98 |

The clause "if `distance` alone reaches the raw agreement, the paper says so" applies to every score on both trained models.
With the total effect as reference, CLT +0.02 / −0.22, SSM +0.23 / −0.23, `lag` +0.06 / +0.57 (adjusted, 410m / GPT-2-small); with the write exchanged at all positions, `lag` +0.65 [+0.44, +0.78] / +0.48 [+0.20, +0.59],
`unique` +0.52 / +0.31, CLT +0.15 / −0.23, SSM +0.04 / +0.01. Codes at j read as block j − 1: CLT raw 0.86 / 0.87, adjusted −0.06 / +0.08.

*Computed after the results were known, no row:* source, target and distance (with the bend) account for 98.7% (410m) and 99.5% (GPT-2-small) of the variance of the reference's normal scores, so there is
little beyond them for a score to find. Median direct effect at distance 1 and 5: 0.43 and 0.17 (410m), 0.32 and 0.04 (GPT-2-small).

### Z5

| Stream | k* = 1, raw | k* = 1, within templates | median k*, raw / within | AR(1), raw / within |
|---|---|---|---|---|
| MLP | 23 of 23 | 2 of 23 | 1 / 3 | 0.664 / 0.440 |
| attention | 6 of 23 | 1 of 23 | 2 / 3 | 0.498 / 0.222 |
| MLP, untrained | 23 of 23 | 18 of 23 | 1 / 1 | 0.637 / 0.127 |
| attention, untrained | 3 of 23 | 1 of 23 | 2 / 2 | 0.232 / 0.163 |

These are orders on the prompts of the 15 usable templates. On all prompts the recorded attention order rises to 10 at ℓ=22; here it is 5 there.

### Z7

Significant cells, real / after the exchange (three draws):

| Store | raw | centred | centred and scaled |
|---|---|---|---|
| 410m (12 templates, 901 prompts) | 111 / 88, 87, 87 of 112 | 112 / 9, 14, 13 | 112 / 0, 1, 1 |
| 410m, untrained | 112 / 85, 83, 86 | 112 / 11, 10, 10 | 112 / 0, 0, 1 |
| GPT-2-small (15, 881) | 43 / 38, 39, 38 of 43 | 43 / 14, 10, 10 | 43 / 1, 0, 1 |

### Z4

Held-out R² of the SSM minus the rank-32 per-layer decoder. "Move": difference to the same codes without a signal.

| Codes, share, directions | frozen gain (tied) | tied, re-inferred | move / frozen | untied, re-inferred | move / frozen |
|---|---|---|---|---|---|
| L1, none (recorded) | – | −0.0001 | – | +0.0341 | – |
| L1, 0.15, 1–8 (recorded, Y7) | 0.1341 | +0.0002 | 0.002 | +0.0135 | −0.15 |
| L1, 0.15, 33–40 | 0.1322 | +0.0001 | 0.001 | +0.0294 | −0.04 |
| **L1, 0.05, 1–8** | **0.0244** (0.49 of the share; 0.5 asked for) | −0.0001 | 0.001 | +0.0244 | −0.40 |
| TopK, none | – | −0.0153 | – | +0.0151 | – |
| TopK, 0.15, 1–8 | 0.1554 | −0.0241 | −0.06 | +0.0070 | −0.05 |
| TopK, 0.15, 33–40 | 0.1543 | +0.0048 | 0.13 | +0.0316 | 0.11 |

The control misses its threshold in the weak planting, so that cell says nothing and the row "blind wherever we planted", which needs all five, is not granted. The paper says "hardly responds" and names the cell.

*Correction to the design section above:* it speaks of the first 32 directions and of directions 33–64. The code, unchanged since the freeze, plants in **eight** directions, 1–8 or 33–40, as Y7 did.

### Z6

Held-out R², frozen codes, one initialisation; interval over answers; share = (two − one) / (transcoder − one), with the recorded dictionaries in brackets:

| Cell | transcoder | one dictionary | two dictionaries | transcoder − two | share |
|---|---|---|---|---|---|
| 410m | 0.8483 | 0.8298 | 0.8545 (0.8566) | −0.0062 [−0.0085, −0.0044] | **1.33** (1.45) |
| GPT-2-small | 0.8590 | 0.8448 | 0.8534 (0.8536) | +0.0056 [+0.0026, +0.0091] | **0.61** (0.62) |
| 410m, new templates | 0.6620 | 0.6555 | 0.6952 (0.6783) | −0.0333 [−0.0458, −0.0222] | not used |

The interval on new templates excludes zero, so that lead **stands**. The two-dictionary decoder gained there with a dictionary that had not seen the test prompts, the opposite of what a leak does; one fit each, not interpreted.

Ridge, held out, second L1 dictionary against all earlier layers: 410m next to MLSAE +0.0257 [+0.0225, +0.0298] against +0.0330, share **0.78** (0.86); GPT-2-small next to res-jb +0.0177 [+0.0133, +0.0228] against +0.0209, share 0.84 (0.85).
Y1 asked for 0.8 in all six pairs, so its first half no longer holds; its row was *partial* already. The TopK dictionary, and the L1 dictionaries where they are the layer's own codes, were not trained again and have seen the test prompts.

## Correction, 2026-12-31 (ninth review)

The intervals of check Z3 for agreement beyond source, target and distance hold those effects as known and are too narrow. Point values and rows are unchanged. Corrected intervals: `runs/v11-margins-checks/memo.md`.

## Addition, 2026-12-31 (tenth review)

Check Z3 froze "the size of Δ_j alone" as a baseline that the paper would report. The table above has it (0.29, 0.17, 0.11), and the paper did not report it until now. Combined with the size of the target it ranks the direct effects at 0.98 on Pythia-410m and 0.99 on GPT-2-small, ahead of distance and of every score: `runs/v11-size-checks/memo.md`.

## Correction, 2027-01-01 (fifteenth review)

An error of interpretation of ours. Checks Z2 and Z5 use one kernel for all layers where they compare networks. "What follows the individual prompt is six times as strong on 410m as on the untrained copies" (0.08 against 0.014) is a statement about that kernel. With one kernel per layer it is 0.19 against 0.14 on both copies, and 0.15 against 0.25 on GPT-2-small. The paper no longer says that this part is learned on one of two models. The falls of the sublayer writes within templates (Z5: 0.66 to 0.44, 0.50 to 0.22; untrained 0.64 to 0.13, 0.23 to 0.16) have the same limit; the orders k* of Z5 are fitted per layer and stand. Numbers with both estimators: `runs/v11-kernel-checks/memo.md`.

## Note, 2027-01-01 (sixteenth review)

The re-inferred margins of check Z4 were scored again with a stated step for every arm (`runs/v11-step-checks/memo.md`). Planting a signal of 0.15 moves the tied state-space model by at most 11% of what frozen codes credit with the exact step and 5% with a common one (13% as recorded), and the untied model's gain is smaller with the signal than without it in three of four cases under each. The row stands. The margin of −0.0153 that the tied model has over TopK codes without any signal is mostly the step: −0.0041 and −0.0004. So "what one fit can miss" was the wrong explanation for it.

## Correction, 2027-01-01 (seventeenth review, check JJ)

Check Z5 counts layers at which one lag is enough for the sublayer writes, with kernels cut to rank 256 for every number of lags (`runs/v11-order-checks/memo.md`). Uncut: one lag is enough at 1 of 22 layers for the MLP write within templates (median k\* 2, gain +0.064) and at none for the attention write (median 3, +0.103). On raw writes the counts are 19 and 6 of 22. The untrained MLP write has 4 of 22 raw and 1 of 22 within templates, where the table above has 23 and 18 of 23. The row ("raw updates only") rests on the trained writes within templates and is the same without the cut.
