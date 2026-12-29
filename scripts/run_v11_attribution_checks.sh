#!/usr/bin/env bash
# v1.1 checks Y1–Y9 (runs/v11-attribution-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-29 scripts/run_v11_attribution_checks.sh gpu|cpu     # finished steps are skipped
#
# Two lanes that can run side by side. Then, when both are done:
#   uv run python scripts/v11_attribution_summary.py --date 2026-12-29 --out runs/2026-12-29-v11i-summary
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LANE="${1:?gpu or cpu}"
DATE="${V11_DATE:-$(date +%F)}"; FIT=2026-12-22; N=2026-12-29      # dates of the fits read here
LOG=runs/v11-attribution-$LANE.log
C410=configs/pythia-410m-deduped.yaml; D410=data/pythia-410m-deduped; T410=$D410/filtered_triples.parquet
MLSAE=$D410/v11c/sources_mlsae.npz; L1=$D410/v11/sources_trained_l1_s0.npz
TOPK=$D410/v11/sources_trained_topk_s0.npz
UN=data/pythia-410m-deduped-untrained; UN1=data/pythia-410m-deduped-untrained-seed1
G=data/gpt2; GU=data/gpt2-untrained; Q=data/Qwen/Qwen2-0.5B
P160=data/pythia-160m-deduped; P70=data/pythia-70m-deduped
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out="runs/${DATE}-v11i-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
fit() {  # <name> <sources> <options>   re-inference protocol, exact bias
  local name="$1" src="$2"; shift 2
  step "$name" tables/solver_budget.json $C410 scripts/v11_solver_budget.py --bias fitted \
    --no-solve --split-seed 0 --sources-npz "$src" "$@"
}
clt() {  # <name> <config> <options>    frozen-source protocol, rate to zero
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs 180 "$@"
}
best() {  # <name> <model>: the penalty its first fit chose
  uv run python - "runs/${DATE}-v11i-$1/tables/lambda_grid.csv" "$2" <<'PY'
import sys
import pandas as pd
t = pd.read_csv(sys.argv[1])
t = t[t["model"] == sys.argv[2]]
print(f"{t.loc[t['test_r2'].idxmax(), 'lambda_reg']:g}")
PY
}

if [ "$LANE" = gpu ]; then
  # Y8, Y9: refits of the SSM over the two trained dictionaries, one split
  for d in l1 topk; do for s in 1 2; do
    [ $d = l1 ] && src=$L1 || src=$TOPK
    fit fixedsplit-$d-s$s $src --arms ssm_r32 --seed $s
  done; done
  for d in l1 topk mlsae; do
    case $d in l1) src=$L1; r=$DATE-v11i ;; topk) src=$TOPK; r=$DATE-v11i ;; *) src=$MLSAE; r=$N-v11h ;; esac
    extra=()
    [ $d != topk ] && extra=(--codes runs/$FIT-v11f-checkpoint-$d/checkpoints/u_infer_full.npy
                             --pool-from runs/$FIT-v11f-checkpoint-$d)
    step strata-$d tables/refit_strata.json $C410 scripts/v11_refit_strata.py --sources-npz $src \
      --checkpoints runs/$FIT-v11e-$d-s0/checkpoints/ssm_r32.pt \
        runs/$r-fixedsplit-$d-s1/checkpoints/ssm_r32.pt runs/$r-fixedsplit-$d-s2/checkpoints/ssm_r32.pt \
      "${extra[@]}"
  done
  for d in mlsae l1; do
    step causal-varying-$d tables/causal_screen.json $C410 scripts/phase4_causal.py \
      --checkpoint-dir runs/$FIT-v11f-checkpoint-$d --n-candidates 12 \
      --pool "runs/${DATE}-v11i-strata-$d/tables/candidate_pool.json"
    if [ $d = l1 ]; then sae=(--sae trained --sources-npz $L1 --weights "${L1%.npz}.weights.pkl")
    else sae=(--sae mlsae --sources-npz $MLSAE); fi
    step reach-varying-$d tables/causal_reach.json $C410 scripts/v11_causal_reach.py "${sae[@]}" \
      --causal-dir "runs/${DATE}-v11i-causal-varying-$d" --size-controls 5
  done
  # Y7: a signal that only earlier layers carry, on scrambled depths
  fit planted-l1 $L1 --scramble-depths --plant-share 0.15 --arms ssm_r32 base_r32 ssm_r32_tied
  fit scrambled-tied-l1 $L1 --scramble-depths --arms ssm_r32_tied
  for q in 0.15 0; do
    clt frozen-planted-$q $C410 --sources-npz $L1 --scramble-depths --plant-share $q --rank 32 --lr-decay \
      --models per_layer_packed ssm ssm_tied --reg-grid 1
  done
  # Y2, Y3: the transcoder against per-layer decoders of its size, over one and two dictionaries
  D="--lr-decay --models"; M="--sources-npz $MLSAE"; R="--sources-npz $G/sources_resjb.npz"
  CG=configs/gpt2-small.yaml
  clt one-410-i0 $C410 $M $D per_layer_packed --rank 312 --reg-grid 0.3 1 3
  clt two-410-i0 $C410 $M --extra-sources-npz $L1 $D per_layer_packed --rank 240 --reg-grid 0.3 1 3 10
  clt clt-gpt2-i0 $CG $R $D clt_full --rank 32 --reg-grid 1 3 10
  clt one-gpt2-i0 $CG $R $D per_layer_packed --rank 168 --reg-grid 1 3 10 30
  clt two-gpt2-i0 $CG $R --extra-sources-npz $G/sources_trained_l1.npz $D per_layer_packed --rank 121 \
    --reg-grid 1 3 10 30
  o=$(best one-410-i0 per_layer_packed); t=$(best two-410-i0 per_layer_packed)
  c=$(best clt-gpt2-i0 clt_full); og=$(best one-gpt2-i0 per_layer_packed); tg=$(best two-gpt2-i0 per_layer_packed)
  for s in 1 2; do
    clt one-410-i$s $C410 $M $D per_layer_packed --rank 312 --reg-grid $o --init-seed $s
    clt two-410-i$s $C410 $M --extra-sources-npz $L1 $D per_layer_packed --rank 240 --reg-grid $t --init-seed $s
    clt clt-gpt2-i$s $CG $R $D clt_full --rank 32 --reg-grid $c --init-seed $s
    clt one-gpt2-i$s $CG $R $D per_layer_packed --rank 168 --reg-grid $og --init-seed $s
    clt two-gpt2-i$s $CG $R --extra-sources-npz $G/sources_trained_l1.npz $D per_layer_packed --rank 121 \
      --reg-grid $tg --init-seed $s
  done
  # reported without a row: constant rate; new templates; the untrained network
  for s in 0 1 2; do
    clt one-410-constant-i$s $C410 $M --models per_layer_packed --rank 312 --reg-grid 1 --init-seed $s
  done
  S="--split-by relation_template"
  clt tmpl-clt $C410 $M $S $D clt_full --rank 32 --reg-grid 3
  clt tmpl-one $C410 $M $S $D per_layer_packed --rank 312 --reg-grid $o
  clt tmpl-two $C410 $M --extra-sources-npz $L1 $S $D per_layer_packed --rank 240 --reg-grid $t
  clt l1-clt $C410 --sources-npz $L1 $D clt_full --rank 32 --reg-grid 1 3 10
  clt l1-one $C410 --sources-npz $L1 $D per_layer_packed --rank 404 --reg-grid 1 3 10
  U="--h5 $UN/residual_stream.h5 --sources-npz $UN/v11c/sources_trained_l1_s0.npz"
  clt untrained-clt $C410 $U $D clt_full --rank 32 --reg-grid 1 3 10
  clt untrained-one $C410 $U $D per_layer_packed --rank 422 --reg-grid 1 3 10
else
  export CUDA_VISIBLE_DEVICES=""
  J="--jobs 3 --threads 3"; A=scripts/v11_layer_codes.py; K=tables/layer_codes.json
  E=runs/$FIT-v11e; T=$N-v11h
  # Y1
  step codes-410-mlsae $K $C410 $A --h5 $D410/residual_stream.h5 --triples $T410 $J \
    --codes mlsae=$MLSAE l1=$L1 topk=$TOPK --fits reinferred=$E-mlsae-s0 frozen=$E-clt-410-r32 \
      size-matched=runs/$T-per-layer-r312 transcoder-decay=runs/$FIT-v11g-clt-r32-decay
  step codes-410-l1 $K $C410 $A --h5 $D410/residual_stream.h5 --triples $T410 $J \
    --codes l1=$L1 mlsae=$MLSAE topk=$TOPK --fits reinferred=$E-l1-s0
  step codes-410-untrained $K $C410 $A --h5 $UN/residual_stream.h5 --triples $T410 $J \
    --codes l1=$UN/v11c/sources_trained_l1_s0.npz
  step codes-gpt2-resjb $K configs/gpt2-small.yaml $A --h5 $G/residual_stream.h5 \
    --triples $G/filtered_triples.parquet $J --codes resjb=$G/sources_resjb.npz l1=$G/sources_trained_l1.npz
  step codes-gpt2-l1 $K configs/gpt2-small.yaml $A --h5 $G/residual_stream.h5 \
    --triples $G/filtered_triples.parquet $J --codes l1=$G/sources_trained_l1.npz resjb=$G/sources_resjb.npz
  step codes-gpt2-untrained $K configs/gpt2-small.yaml $A --h5 $GU/residual_stream.h5 \
    --triples $G/filtered_triples.parquet $J --codes l1=$GU/sources_trained_l1.npz
  step codes-p160 $K configs/pythia-160m-deduped.yaml $A --h5 $P160/residual_stream.h5 \
    --triples $P160/filtered_triples.parquet $J --codes mlsae=$P160/v11c/sources_mlsae.npz
  step codes-qwen $K configs/qwen2-0.5b.yaml $A --h5 $Q/residual_stream.h5 \
    --triples $Q/filtered_triples.parquet $J --codes public=$Q/sources_qwen.npz
  step codes-p70 $K configs/pythia-70m.yaml $A --h5 $P70/residual_stream.h5 \
    --triples $P70/filtered_triples.parquet $J --codes public=hf:EleutherAI/sae-pythia-70m-deduped-32k
  # Y4, Y5, Y6: three at a time, three threads each
  export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
  H=scripts/v11_h2_controls.py; W=scripts/v11_within_template.py; CG=configs/gpt2-small.yaml
  { step h2-410 tables/h2_controls.json $C410 $H --h5 $D410/residual_stream.h5
    step h2-410-planted tables/h2_controls.json $C410 $H --h5 $D410/residual_stream.h5 --plant
    step h2-410-untrained tables/h2_controls.json $C410 $H --h5 $UN/residual_stream.h5
    step h2-410-untrained-s1 tables/h2_controls.json $C410 $H --h5 $UN1/residual_stream.h5; } &
  { step h2-gpt2 tables/h2_controls.json $CG $H --h5 $G/residual_stream.h5
    step h2-gpt2-planted tables/h2_controls.json $CG $H --h5 $G/residual_stream.h5 --plant
    step h2-gpt2-untrained tables/h2_controls.json $CG $H --h5 $GU/residual_stream.h5
    step within-gpt2 tables/within_template.json $CG $W --h5 $G/residual_stream.h5 --triples $G/filtered_triples.parquet
    step within-gpt2-untrained tables/within_template.json $CG $W --h5 $GU/residual_stream.h5 \
      --triples $G/filtered_triples.parquet --parts answer; } &
  { step within-410 tables/within_template.json $C410 $W --h5 $D410/residual_stream.h5 --triples $T410
    step within-410-untrained tables/within_template.json $C410 $W --h5 $UN/residual_stream.h5 --triples $T410 --parts answer
    step within-410-untrained-s1 tables/within_template.json $C410 $W --h5 $UN1/residual_stream.h5 --triples $T410 --parts answer
    step within-qwen tables/within_template.json configs/qwen2-0.5b.yaml $W --h5 $Q/residual_stream.h5 \
      --triples $Q/filtered_triples.parquet --parts answer; } &
  wait
fi
echo "=== $(date -Is)  FINISHED $LANE" | tee -a "$LOG"
