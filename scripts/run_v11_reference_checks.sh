#!/usr/bin/env bash
# v1.1 checks Z1–Z7 (runs/v11-reference-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-30 scripts/run_v11_reference_checks.sh gpu|cpu     # finished steps are skipped
#
# Two lanes that can run side by side (the cpu lane waits for the two stores the gpu lane writes
# first). Then, when both are done:
#   uv run python scripts/v11_reference_summary.py --date 2026-12-30 --out runs/2026-12-30-v11j-summary
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LANE="${1:?gpu or cpu}"
DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-reference-$LANE.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
D410=data/pythia-410m-deduped; T410=$D410/filtered_triples.parquet
MLSAE=$D410/v11c/sources_mlsae.npz; L1=$D410/v11/sources_trained_l1_s0.npz
TOPK=$D410/v11/sources_trained_topk_s0.npz
UN=data/pythia-410m-deduped-untrained; UN1=data/pythia-410m-deduped-untrained-seed1
G=data/gpt2; GU=data/gpt2-untrained; TG=$G/filtered_triples.parquet; Q=data/Qwen/Qwen2-0.5B
P160=data/pythia-160m-deduped; P70=data/pythia-70m-deduped
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out="runs/${DATE}-v11j-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
clt() {  # <name> <config> <options>    frozen-source protocol, rate to zero (as in Y2, Y3)
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs 180 --lr-decay "$@"
}
plant() {  # <name> <sources> <share> <offset>: the re-inference protocol, then frozen codes
  local name="$1" src="$2" q="$3" o="$4"
  step "plant-$name" tables/solver_budget.json $C410 scripts/v11_solver_budget.py --bias fitted \
    --no-solve --split-seed 0 --sources-npz "$src" --scramble-depths --plant-share "$q" \
    --plant-offset "$o" --arms ssm_r32 base_r32 ssm_r32_tied
  [ "$q" = 0 ] || clt "plant-frozen-$name" $C410 --sources-npz "$src" --scramble-depths \
    --plant-share "$q" --plant-offset "$o" --rank 32 --models per_layer_packed ssm_tied --reg-grid 1
}

if [ "$LANE" = gpu ]; then
  # stores for Z5 and Z1's second part, first: the cpu lane needs them
  step streams tables/stream_split_stats.json $C410 scripts/collect_stream_split.py
  step streams-untrained tables/stream_split_stats.json $C410 scripts/collect_stream_split.py --untrained
  step multipos-410 tables/collect_multipos_stats.json $C410 scripts/collect_multipos.py
  step multipos-gpt2 tables/collect_multipos_stats.json $CG scripts/collect_multipos.py
  # Z1, Z3: the network itself
  E=scripts/v11_path_effects.py; K=tables/path_effects.json
  step effects-gpt2 $K $CG $E --h5 $G/residual_stream.h5 --triples $TG
  step effects-410 $K $C410 $E --h5 $D410/residual_stream.h5 --triples $T410
  step effects-410-untrained $K $C410 $E --h5 $UN/residual_stream.h5 --triples $T410 --untrained
  # Z3: what the decoders say about each pair (rank 32, the penalties chosen in Y2 and Y3)
  P="--rank 32 --pair-contributions --models"
  clt pairs-gpt2 $CG --sources-npz $G/sources_resjb.npz $P clt_full ssm --reg-grid 3
  clt pairs-410 $C410 --sources-npz $MLSAE $P clt_full --reg-grid 3
  clt pairs-410-ssm $C410 --sources-npz $MLSAE $P ssm --reg-grid 1
  clt pairs-410-untrained $C410 --h5 $UN/residual_stream.h5 --sources-npz $UN/v11c/sources_trained_l1_s0.npz \
    $P clt_full --reg-grid 3
  # Z6, GPT-2-small: the second dictionary without the test prompts
  A=scripts/train_410m_saes.py; J=tables/sources_trained_l1.json; O="--mode l1 --l1-coeff 0.5 --exclude-test"
  step dict-gpt2 $J $CG $A $O --epochs 2000 --out-npz $G/sources_trained_l1_trainonly.npz
  clt two-gpt2 $CG --sources-npz $G/sources_resjb.npz --extra-sources-npz $G/sources_trained_l1_trainonly.npz \
    --models per_layer_packed --rank 121 --reg-grid 1 3 10
  # Z4: other places, sizes and codes for the planted signal
  plant l1-32-15 $L1 0.15 32
  plant l1-0-05 $L1 0.05 0
  plant topk-none $TOPK 0 0
  plant topk-0-15 $TOPK 0.15 0
  plant topk-32-15 $TOPK 0.15 32
  # Z6, primary model, on both splits
  step dict-410 $J $C410 $A $O --epochs 1000 --out-npz $D410/v11/sources_trained_l1_trainonly.npz
  clt two-410 $C410 --sources-npz $MLSAE --extra-sources-npz $D410/v11/sources_trained_l1_trainonly.npz \
    --models per_layer_packed --rank 240 --reg-grid 0.3 1 3
  step dict-410-tmpl $J $C410 $A $O --epochs 1000 --split-by relation_template \
    --out-npz $D410/v11/sources_trained_l1_trainonly_tmpl.npz
  clt two-410-tmpl $C410 --sources-npz $MLSAE --split-by relation_template --rank 240 --reg-grid 1 \
    --extra-sources-npz $D410/v11/sources_trained_l1_trainonly_tmpl.npz --models per_layer_packed
  touch runs/${DATE}-v11j-dictionaries.done
else
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
  W=scripts/v11_within_template.py; T=scripts/v11_template_confound.py; R=scripts/v11_granger_templates.py
  Y5="--parts answer --strict"; K=tables/within_template.json; KT=tables/template_confound.json
  KG=tables/granger_templates.json; CQ=configs/qwen2-0.5b.yaml; C160=configs/pythia-160m-deduped.yaml
  # four chains of two threads each. Z2 (cells of three, cells of five), P1 again, Z7
  { for m in 3 5; do
      step answer$m-410 $K $C410 $W --h5 $D410/residual_stream.h5 --triples $T410 $Y5 --min-cell $m
      step answer$m-410-untrained $K $C410 $W --h5 $UN/residual_stream.h5 --triples $T410 $Y5 --min-cell $m
      step answer$m-410-untrained-s1 $K $C410 $W --h5 $UN1/residual_stream.h5 --triples $T410 $Y5 --min-cell $m
    done; } &
  { for m in 3 5; do
      step answer$m-gpt2 $K $CG $W --h5 $G/residual_stream.h5 --triples $TG $Y5 --min-cell $m
      step answer$m-gpt2-untrained $K $CG $W --h5 $GU/residual_stream.h5 --triples $TG $Y5 --min-cell $m
      step answer$m-qwen $K $CQ $W --h5 $Q/residual_stream.h5 --triples $Q/filtered_triples.parquet $Y5 --min-cell $m
    done
    step template-gpt2 $KT $CG $T --h5 $G/residual_stream.h5 --triples $TG --strict
    step template-gpt2-untrained $KT $CG $T --h5 $GU/residual_stream.h5 --triples $TG --strict
    step template-p160 $KT $C160 $T --h5 $P160/residual_stream.h5 --triples $P160/filtered_triples.parquet --strict
    step template-p70 $KT configs/pythia-70m.yaml $T --h5 $P70/residual_stream.h5 --triples $P70/filtered_triples.parquet --strict; } &
  { step template-410 $KT $C410 $T --h5 $D410/residual_stream.h5 --triples $T410 --strict
    step template-410-untrained $KT $C410 $T --h5 $UN/residual_stream.h5 --triples $T410 --strict
    step template-410-untrained-s1 $KT $C410 $T --h5 $UN1/residual_stream.h5 --triples $T410 --strict
    step template-qwen $KT $CQ $T --h5 $Q/residual_stream.h5 --triples $Q/filtered_triples.parquet --strict; } &
  { step granger-gpt2 $KG $CG $R --h5 $G/residual_stream.h5 --triples $TG
    step granger-410 $KG $C410 $R --h5 $D410/residual_stream.h5 --triples $T410
    step granger-410-untrained $KG $C410 $R --h5 $UN/residual_stream.h5 --triples $T410; } &
  wait
  # Z3 scores, Z5, Z1 second part: three at a time
  S=scripts/v11_pair_scores.py; KS=tables/pair_scores.csv
  step scores-gpt2 $KS $CG $S --h5 $G/residual_stream.h5 --triples $TG
  step scores-410 $KS $C410 $S --h5 $D410/residual_stream.h5 --triples $T410
  step scores-410-untrained $KS $C410 $S --h5 $UN/residual_stream.h5 --triples $T410
  until [ -f "runs/${DATE}-v11j-multipos-gpt2/tables/collect_multipos_stats.json" ]; do sleep 5; done
  V="scripts/v11_kernel_sharing.py --only-kstar --triples $T410 --kstar-lags 1 2 3 5 10 15 20"
  for w in "" -untrained; do for s in attn mlp; do
    step order-$s$w tables/kstar.json $C410 $V --h5 data/pythia-410m-deduped$w-${s}stream/residual_stream.h5 &
  done; done; wait
  B=scripts/v11_subject_state.py; KB=tables/subject_state.json
  step subject-gpt2 $KB $CG $B --h5 $G/residual_stream.h5 --multipos $G/residual_stream_multipos.h5 --triples $TG
  step subject-410 $KB $C410 $B --h5 $D410/residual_stream.h5 --multipos $D410/residual_stream_multipos.h5 --triples $T410
  # Z6: the linear version, when the dictionaries are there
  until [ -f runs/${DATE}-v11j-dictionaries.done ]; do sleep 20; done
  A=scripts/v11_layer_codes.py; KC=tables/layer_codes.json; N="--jobs 3 --threads 3"
  step codes-gpt2 $KC $CG $A --h5 $G/residual_stream.h5 --triples $TG $N \
    --codes resjb=$G/sources_resjb.npz l1=$G/sources_trained_l1_trainonly.npz
  step codes-410 $KC $C410 $A --h5 $D410/residual_stream.h5 --triples $T410 $N \
    --codes mlsae=$MLSAE l1=$D410/v11/sources_trained_l1_trainonly.npz
fi
echo "=== $(date -Is)  FINISHED $LANE" | tee -a "$LOG"
