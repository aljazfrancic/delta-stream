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
