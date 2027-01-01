# v1.1 post-hoc check II — one stated step size for the code refit, in every arm of every re-inference comparison

**Models:** Pythia-410m-deduped and an untrained copy, GPT-2-small and an untrained copy, Qwen2-0.5B (12 layers), Pythia-160m and Pythia-70m.
**Status:** comparisons, rules, rows and code **committed 2027-01-01, before any run named here exists** (one smoke run, on two fits whose numbers the review had already given, went to a temporary directory). Everything is **post hoc** relative to the pre-registered protocol (`docs/`, untouched) and to paper v1.0. Results are appended below under a dated heading; the sections above them stay as written.

## Why

A sixteenth whole-paper review (our own, reviewer-2 reading, 11 findings) found that an explanation of ours is wrong. The re-inference protocol refits the codes of the test prompts with 100 proximal-gradient steps of size 1/L. `infer_inputs` finds L by backtracking: it starts at the value the fit ended its own training with, doubles L when the quadratic bound fails, and never lowers it. So L is a power of two times the start, and **two arms of one comparison can refit their test codes with different steps**. 100 steps are far from a solution (check E), so the step moves the score.

The paper says that the codes are refit "identically for both comparison arms" (§5.3), that "all arms are treated identically" (§7), and that the sign of the equal-size margin over the MLSAE dictionary changes between three fits because the train/test split does (§6.1, App. J; `runs/v11-confound-checks/memo.md`, Addendum A). The first two are true of the rule and not of the step. The third is **an error of explanation of ours**: in the review's numbers the sign follows the step.

The recorded numbers are what the protocol gives as it was run, and they stay. What has to be settled is which sentences of the paper are about the decoders and which are about the step.

## What was already known when this was written

**Not blind.** The review rescored five MLSAE fits of Pythia-410m (three splits, two more initialisations), the L1 fit and the TopK fit with one step of 1/4096 or 1/8192 in all arms, with the exact step of each arm, and with solved codes. SSM minus the per-layer decoder of rank 64, as recorded / 1/4096 / exact / solved: +0.0039 / −0.0017 / +0.0007 / +0.0132, +0.0044 / −0.0013 / +0.0010 / +0.0143, +0.0027 / −0.0030 / −0.0008 / +0.0141 (split 0), −0.0076 / −0.0023 / −0.0028 / +0.0035 (split 1), −0.0031 / −0.0039 / −0.0042 / +0.0016 (split 2). L1: −0.0051 / −0.0051 / −0.0050 / −0.0012. TopK: +0.0026 recorded, +0.0012 with the smaller step. At equal rank 0.040 to 0.047 in all 100-step variants over MLSAE; solved 0.043, 0.044, 0.042, 0.033 and 0.031. No intervals.
**Known from our own records:** the 100-step points of check E's solver path (Fig. 14), which are at the exact step: mlsae-s0 +0.0436 and +0.0007, l1-s0 +0.0403 and −0.0050, and the deep and version-1.0 fits.
**Computed while writing this:** L_max of the operators of every saved fit (a property of the fit that says nothing about a score), and that plain and restarted acceleration give the same codes within 100 steps on the first MLSAE fit.

**Not seen by anybody, as far as we know:** every interval; the step's effect on the other penalties, the other splits, the 30-iteration fits, the tied, scrambled and planted fits, the exchanged decoders, the class transfer, the untrained networks, GPT-2-small, Qwen2, Pythia-160m and Pythia-70m.

## Rules for the step

The operators are not touched. Codes start at the SAE's, take 100 accelerated proximal-gradient steps on the same objective, and nothing else differs from the recorded protocol. Implementation: `src/layer_dynamics/diagnostics/v11_step_rule.py` (unit tests in `tests/test_v11_step_rule.py`), runs: `scripts/v11_step_rule.py`.

- **exact** — 1/L_max of each arm's own operators, from power iteration over all code slots (`ReducedLasso`, as in check E). One rule for every arm, no search, no dependence on training.
- **common** — one step for all arms of a family of comparisons: 1/L_c, where L_c is the smallest power of two that is not below the L_max of any arm in the family. A family is one network with one dictionary at one penalty; fits with 30 outer iterations are families of their own.
- **recorded** — the protocol as run, repeated as a gate (R² within 10⁻⁴ of the recorded value).
- **solved** — codes solved to a relative duality gap of 10⁻³, for every fit. This is no step rule and has no row. It is reported beside the others, and a sentence that the solved codes contradict has to say which codes it is about.

## Comparisons and rows

All gaps are differences of held-out R² on the same test prompts. 95% bootstrap intervals (10,000), answers resampled, or templates on the template-disjoint splits. Rescored:

1. **Equal rank and equal size at λ = 1**, for every fit with three arms: Pythia-410m over MLSAE (three splits; three initialisations on one split; object-disjoint; template-disjoint; 30 outer iterations), over L1 (seed 0; dictionary trained without the test prompts; template-disjoint; 30 outer iterations), over TopK; untrained Pythia-410m; Pythia-70m, Pythia-160m, GPT-2-small (res-jb) and Qwen2, three fits each; trained and untrained GPT-2-small over their own L1 dictionaries.
2. **Equal rank at the other penalties**: MLSAE 0.3, 3, 10, 30; L1, untrained L1, GPT-2-small L1, untrained GPT-2-small L1 at 0.3, 3, 10.
3. **Controls at equal rank**: the SSM with a tied output factor (four fits), the scrambled fits (three) and the real fits stopped with them (two), the planted fits (five) and their fits without a signal.
4. **The 24- against the 12-layer fit** on layers 0–11 (check I).
5. **Exchanged decoders** (check O) and **the transfer between relation classes** (check Q1).

Row of a comparison, from `gap_row`. The *sign is determined* if the interval of every fit lies on the same side of zero under both step rules.

| Row | Meaning |
|---|---|
| **unchanged** | sign determined, as recorded, and the (mean) gap within 20% of the recorded one under both rules |
| **smaller**, **larger** | sign determined, as recorded, and more than 20% below (above) under at least one rule; "size not determined" if one of each |
| **sign not determined** | under either rule an interval includes zero, or the fits or rules disagree |
| **sign reversed** | sign determined, and the opposite of the recorded one |

The 20% is a choice made with the review's seven fits known: there the equal-rank gains move by at most 11%, and the equal-size margins by more than 100%.

## Claims

Each sentence of the paper that rests on these comparisons is evaluated under every kind of codes, with the threshold it was first judged by. Row: **holds under both**, **holds under exact (common) only**, **falls under both**.

| | Claim (where) | It holds if |
|---|---|---|
| II1 | At λ = 1 the SSM is ahead of a per-layer decoder of its rank in every variant (§6.1, Table 4) | every interval is above zero |
| II2 | At equal size no mean over three splits is above zero on any model (§6.1, App. N) | the five means are ≤ 0 |
| II3 | Over the L1 dictionaries the decoder of the SSM's size is ahead (§6.1) | the seven intervals are below zero |
| II4 | On Pythia-160m it is ahead in all three fits (§6.1) | three intervals below zero |
| II5 | Over TopK it is slightly behind (§6.1) | the interval is above zero |
| II6 | No entry reaches a third of the equal-rank gain (§6.1, Table 4) | every absolute margin in the table is below a third of the gain beside it |
| II7 | After 30 outer iterations the margin is within 0.002 of zero (§6.1) | both absolute margins ≤ 0.002 |
| II8 | The SSM is ahead at λ = 0.3, 1 and 3 over both dictionaries (§6.1) | six intervals above zero |
| II9 | At λ = 10 it falls behind (§6.1, abstract's scope, §8) | both intervals below zero |
| II10 | At λ = 30, 100 steps no longer give usable codes (§6.1) | the SSM's held-out R² is below 0.5 |
| II11 | The mismatch in sparsity is not doing the work (§6.1, +0.040 at the SSM's L0) | at least 80% of the gain is left with the per-layer sweep interpolated to the SSM's L0 |
| II12 | The gain is what a second set of output dimensions is worth (§6.1) | check N1's row: at most 20% left in all four fits |
| II13 | The refit score hardly responds to a planted cross-layer signal (§6.1) | check Z4's rule: moves ≤ 20% of what frozen codes credit, four strong plantings |
| II14 | In three of these four the untied SSM's gain is smaller with the signal (§6.1) | as it says |
| II15 | With unlinked layers half to all of the gain is left (§6.1) | check N2's row "partial", and no share below the recorded 49% |
| II16 | The gain stays below what 32 more principal components are worth (§6.1) | on all seven networks |
| II17 | The gain grows with depth within Pythia (§6.1, App. N) | check J3's rule |
| II18 | GPT-2-small and the Qwen2 prefix gain as much with 12 layers as Pythia with 24 (§6.1, App. N) | both means ≥ Pythia-410m's and ≥ twice Pythia-160m's |
| II19 | Untrained networks gain at least as much (§6.1, App. N, conclusion) | check J4's rule (share ≥ 0.8 over four penalties) and ahead at λ = 1, both networks |
| II20 | On fixed targets more covered layers add (App. H) | check I's rule |
| II21 | No decoder of Pythia-410m's codes reaches the ridge regression on the layer's input, 0.921 (§6.2) | the best λ = 1 decoder on the random splits is below it |
| II22 | After 100 steps the score does not depend on which feature is which (§6.1) | check O's rule: ≥ 90% kept in six cells |
| II23 | "Class-specific" stays withdrawn for the decomposition (§4.3) | check Q1's rule |

**What the paper does with a row.** A claim that holds under both stays. One that holds under one rule only, or falls, is rewritten to what is left, or goes; the numbers stay and the text says that the step decides. Table 4 gets the numbers under the stated rules beside the recorded ones, which are not replaced. The sentence that the split decides the sign is withdrawn whatever comes out here.

**Not rescored, because no code is refit with a step or the numbers are out of use.** The frozen-source comparisons (§§6.3, 6.4); the fits with solved codes in training and test ("deep"), whose 100-step points were at the exact step already; write directions, operators and state paths, which are read from the operators; the version-1.0 fits with the under-trained bias, which the paper keeps as *uncorrected* numbers only (two of them have exact-step scores in `runs/2026-12-22-v11d-solver-*`). Where states are read from re-inferred codes (§6.7 in part, §6.6), one arm is used and nothing is compared across steps.

**Without a checkpoint.** The Pythia-70m fits of check J were made by a script that saves none, and so were the three class fits of check Q1. Both are fitted again with the recorded seeds and settings and have to repeat their recorded scores (10⁻⁴) before they are rescored.

## Running

`V11_DATE=2027-01-01 scripts/run_v11_step_checks.sh`. `tables/ss_by_prompt.csv.gz` of each run has the sums of squares per fit, arm, codes and test prompt. `scripts/v11_step_summary.py` computes every row.

## Descriptions without a row (added 2027-01-01, after the commit of the criteria; every number was known)

The same review quoted four sets of numbers that were on record or could be read from stored tables. They go through a repository script before they enter the paper (`scripts/v11_recorded_descriptions.py`, run `2027-01-01-v11s-descriptions`), have no rule, and are marked there as added after a review:

- how much the previous update explains of what follows the individual prompt, on all five trained models (the paper had two; `runs/2026-12-31-v11r-summary`);
- the R² of AR(1) *inside* the 50 persistent directions, where the paper had it as a share of all variance (`runs/2026-12-31-v11r-kernels-*`);
- the answer to the question Step 5 of Phase 1 opens with: is an update better predicted from the preceding updates than from the layer's input (`runs/2026-06-22-ph2-step2-410md`, `runs/2026-12-29-v11h-output-dimension`);
- how fast what an earlier layer's codes contribute through the state falls with distance in the frozen-code fits (`pair_contributions.csv` of `2026-12-31-v11l-own-*` and `2026-12-31-v11m-pairs-410-untrained-*`), and by the same measure in the re-inference fits. The paper's "roughly halves per layer" and "reaches further in an untrained network" were read from the re-inference fits only.

## Amendment to the summary (2027-01-01, before any rescoring run had started; only the Pythia-70m refits were running)

The summary script was run once on the *recorded* sums of squares standing in for every kind of codes, to see that it repeats the recorded rows. It did, except for II15: for the second scrambled MLSAE fit it divided by the gain of the fit with the same initial weights (0.48) where check N2's Addendum E had divided by the first fit's gain (0.49). It now divides as Addendum E did, and uses the fit with the same initial weights for the share "each arm against its own like" only, as before. No rule changed.

## Note on the recorded step (2027-01-01, after the MLSAE fits of Pythia-410m had been rescored, before the other fits)

"Why" above names one way in which the recorded step can matter: two arms refit with different steps. A trace of the search on two fits shows a second one, and that the first does not explain split 0. There the SSM's search starts at 1/1024, below the other arms' 1/2048 in L, but the first step already fails the bound, and **all three arms take all their steps at 1/2048**. That is *longer* than 1/L_max of any of them (L_max 2720 to 2902): backtracking tests the bound along its own path only, and accepts a step that is not safe for every code. The long step costs the per-layer decoder of rank 64 about 0.004 (0.8718 against 0.8760 at its exact step) and the SSM 0.001. That is the +0.0039. On split 1 the rank-64 decoder's search ends at 1/4096 and the SSM's at 1/2048, so there the arms do differ, and that is most of the −0.0076. On split 2 all arms use 1/2048 (−0.0031).

So the recorded margin mixes three things: the decoders, steps that differ between arms, and steps longer than 1/L_max that do not cost every arm the same. The summary counts both of the latter over all fits (`fits_ending_on_different_recorded_steps`, `decoders_ending_on_a_step_longer_than_exact`). The two stated rules remove both. No rule or row changes.

## Amendment: which codes are solved (2027-01-01, after every stated-step run, before any new solved result)

The criteria say that the codes of every fit are also solved. One decoder takes two to five minutes on this GPU, which makes about ten hours for 152. The first solve (the SSM of `v11e-mlsae-s0`) repeated the recorded 0.8647 and was stopped after that. Solved codes are no step rule and have no row, so they are now computed for the fits behind Table 4 only: every fit at λ = 1 with three arms. `v11e-mlsae-s0` and `v11e-l1-s0` were solved by check E and are read from there. The other penalties over MLSAE, L1 and untrained L1 codes were solved by addendum L of `runs/v11-protocol-checks/memo.md` (`2026-12-22-v11e-*-solved`). Not solved: the tied, scrambled, planted and early-stopped fits, and GPT-2-small's L1 fits at other penalties.

The same day, after one decoder of Pythia-70m had been solved (R² 0.8591, no gap known): five and a half minutes, no faster than on the large network, because its dictionary is wider. The solved codes are limited further to the fits of Pythia-410m and its untrained copy. For the other networks the paper then says nothing about solved codes.

Added the same day, **after the solved codes of the L1, TopK and untrained fits were known** and while those over the MLSAE ran. Over the trained TopK dictionary the SSM is ahead of the per-layer decoder of its size by 0.018 with solved codes, which is 70% of its gain there. That goes against the paper's reading of the gain at equal size, and the paper has to say so. It also raises the question whether the tied output factor of check N1 still takes the gain away when the codes are solved. So the four tied fits are solved as well (`solved-410-tied`). Reading, set before that run: N1's threshold, at most 20% of the gain left in all four fits. If it fails, the sentence "the gain is what a second set of output dimensions is worth" is limited to the 100-step protocol everywhere. There is no tied fit over the trained TopK dictionary.

Added the same day, before that run and before the tied result: **the trained TopK dictionary with training codes solved further** (`topk-deep`: 400 steps per update instead of 25, all three arms, the command of `2026-12-22-v11e-{mlsae,l1}-deep`). Over the MLSAE and the L1 dictionary such fits exist, and there the per-layer decoder of the SSM's size is ahead when training and test codes are both solved (−0.004, −0.006). Over the trained TopK dictionary, where the SSM's lead with solved test codes is largest, there is none. Reading, set before the run, on the margin at equal size with solved test codes and its answer interval: below zero, the lead is gone as over the other two dictionaries, and the paper says for all three that it belongs to operators trained on unsolved codes; above zero, the SSM has a gain at equal size over this dictionary once codes are solved, and every sentence that says it has none names the exception; otherwise, no lead shown. No claim row depends on it.
