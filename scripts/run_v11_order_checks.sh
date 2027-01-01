#!/usr/bin/env bash
# v1.1 check JJ (runs/v11-order-checks/memo.md, criteria committed before any run).
#
#   V11_DATE=2027-01-01 scripts/run_v11_order_checks.sh              # finished steps are skipped
#
# Three lanes on the CPU (about six hours) and one on the GPU (about two): every regression on
# earlier updates without a rank cut, the ridge from a layer's input cut in three ways, the checks
# with one kernel for all layers without its cut, and the decoders of equal size at a second penalty.
# The steps were run by hand in another order. Their arguments here are the ones in each run's
# meta.json; the memo says which stores left out a part, and why.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11t}"
LOG=runs/$TAG-order.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
C160=configs/pythia-160m-deduped.yaml; C70=configs/pythia-70m.yaml; CQ=configs/qwen2-0.5b.yaml
D=data/pythia-410m-deduped; U=$D-untrained; P=filtered_triples.parquet; Q=data/Qwen/Qwen2-0.5B
failed=runs/$TAG-order.failed; rm -f "$failed"
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" config="$3"; shift 3
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$config" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; touch "$failed"; return 1
  fi
}
both() {  # <name> <config> <store dir> <prompt table or none> <kernel args> [lag args]
  local name="$1" config="$2" store="$3" table="$4" kernel="$5"; shift 5
  local triples=(); [ "$table" = none ] || triples=(--triples "$table")
  step "lags-$name" tables/lag_order.json "$config" scripts/v11_lag_order.py \
    --h5 "$store/residual_stream.h5" "${triples[@]}" "$@"
  # shellcheck disable=SC2086
  step "kernels-$name" tables/layer_kernels.json "$config" scripts/v11_layer_kernels.py --uncut \
    --h5 "$store/residual_stream.h5" "${triples[@]}" $kernel
}

# --- the decoders of equal size at a second penalty (GPU) ----------------------------------------
l0() { uv run python -c "
import sys, pandas as pd
t = pd.read_csv(sys.argv[1] + '/tables/solver_path.csv')
print(t[(t.arm == sys.argv[2]) & (t.codes == 'solved')].l0_of_alive.item())" "$1" "$2"; }
second() {  # <family> <sources> <first run> <arm> <other arm> <above|below> <penalties> <fit args>
  local family="$1" npz="$2" first="$3" arm="$4" other="$5" side="$6" grid="$7" lam name; shift 7
  for lam in $grid; do
    name="size-$family-$arm-$lam"
    step "$name" tables/solver_budget.json $C410 scripts/v11_solver_budget.py --bias fitted \
      --sources-npz "$npz" --arms "$arm" --lambda-l1 "$lam" "$@" || return 1
    if uv run python -c "
import sys
a, b = float(sys.argv[1]), float(sys.argv[2])
sys.exit(0 if (a <= b if sys.argv[3] == 'below' else a >= b) else 1)" \
      "$(l0 "runs/$DATE-$TAG-$name" "$arm")" "$(l0 "$first" "$other")" "$side"; then return 0; fi
  done
}
gpu_lane() {
  local E=runs/2026-12-22-v11e S=$D d npz first
  for d in topk l1 mlsae; do
    case $d in
      mlsae) npz=$S/v11c/sources_mlsae.npz; first=$E-mlsae-deep ;;
      l1) npz=$S/v11/sources_trained_l1_s0.npz; first=$E-l1-deep ;;
      topk) npz=$S/v11/sources_trained_topk_s0.npz; first=runs/2027-01-01-v11s-topk-deep ;;
    esac
    second "$d-deep" "$npz" "$first" base_r64 ssm_r32 below "1.5 2 3" --fit deep
    second "$d-deep" "$npz" "$first" ssm_r32 base_r64 above "0.7 0.5 0.3" --fit deep
  done
  step size-topk-ssm_r32-base_r64-1 tables/solver_budget.json $C410 scripts/v11_solver_budget.py \
    --bias fitted --sources-npz $S/v11/sources_trained_topk_s0.npz --arms ssm_r32 base_r64 \
    --gate $(uv run python -c "
import json
a = json.load(open('$E-topk-s0/tables/solver_budget.json'))['arms']
print(*(f'{k}={a[k]}' for k in ('ssm_r32', 'base_r64')))")
  second topk $S/v11/sources_trained_topk_s0.npz "runs/$DATE-$TAG-size-topk-ssm_r32-base_r64-1" \
    base_r64 ssm_r32 below "1.5 2 3"
  second l1 $S/v11/sources_trained_l1_s0.npz $E-l1-s0 base_r64 ssm_r32 below "1.5 2 3"
  second mlsae $S/v11c/sources_mlsae.npz $E-mlsae-s0 base_r64 ssm_r32 below "1.5 2 3"
  local R=runs/$DATE-$TAG-size
  shopt -s nullglob
  step equal-size tables/equal_size_sparsity.json $C410 scripts/v11_equal_size_sparsity.py \
    --family "MLSAE, training codes solved" $E-mlsae-deep $R-mlsae-deep-* \
    --family "L1, training codes solved" $E-l1-deep $R-l1-deep-* \
    --family "TopK, training codes solved" runs/2027-01-01-v11s-topk-deep $R-topk-deep-* \
    --family "MLSAE" $E-mlsae-s0 $R-mlsae-base_r64-* \
    --family "L1" $E-l1-s0 $R-l1-base_r64-* \
    --family "TopK" $R-topk-ssm_r32-base_r64-1 $R-topk-base_r64-*
}

export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
{ both 410 $C410 $D $D/$P "" --classes --n-boot 200
  both p160 $C160 data/pythia-160m-deduped data/pythia-160m-deduped/$P "" --sets own
  both gpt2 $CG data/gpt2 data/gpt2/$P "" --sets own
  both generic $C410 $D-general none "" --sets own
  both wrapped $C410 $D-context/wrapped $D-context/wrapped/$P --basic --sets own --parts pooled
  both mlp $C410 $D-mlpstream $D/$P "--basic --strip 0" --sets own
  step networks tables/networks.json $C410 scripts/v11_layer_transfers.py networks --uncut \
    --triples $D/$P --h5 $D/residual_stream.h5 \
    --untrained $U/residual_stream.h5 $U-seed1/residual_stream.h5; } &
{ both 410-untrained $C410 $U $D/$P ""
  both p70 $C70 data/pythia-70m-deduped data/pythia-70m-deduped/$P ""
  both gpt2-untrained $CG data/gpt2-untrained data/gpt2/$P ""
  both generic-untrained $C410 $U-general none ""
  both perturbed $C410 $D-context/perturbed $D-context/perturbed/$P --basic --sets own --parts pooled
  both mlp-untrained $C410 $U-mlpstream $D/$P "--basic --strip 0" --sets own --parts layers
  for s in "410 $C410 $D" "gpt2 $CG data/gpt2"; do
    read -r n c d <<<"$s"
    step "lags-$n-planted" tables/lag_order.json "$c" scripts/v11_lag_order.py \
      --h5 "$d/residual_stream.h5" --sets own --plant
  done; } &
again() {  # <medium|large> [lag args]: these two stores had not been kept
  local c="configs/gpt2-$1.yaml" d="data/gpt2-$1"; local n="gpt2-$1"; shift
  step "dataset-$n" tables/stats.json "$c" scripts/build_dataset.py --seed 0 &&
  step "collect-$n" tables/collect_stats.json "$c" scripts/collect_activations.py --seed 0 &&
  step "lags-$n" tables/lag_order.json "$c" scripts/v11_lag_order.py \
    --h5 "$d/residual_stream.h5" --triples "$d/$P" --sets own "$@"
}
{ both 410-untrained-s1 $C410 $U-seed1 $D/$P ""
  both attn $C410 $D-attnstream $D/$P "--basic --strip 0"
  both attn-untrained $C410 $U-attnstream $D/$P "--basic --strip 0" --sets own --parts layers
  both qwen $CQ $Q $Q/$P "" --sets own
  step classes tables/classes.json $C410 scripts/v11_layer_transfers.py classes --uncut \
    --triples $D/$P --h5 $D/residual_stream.h5
  again medium; again large --updates-only
  step ridge tables/ridge_cut.json $C410 scripts/v11_ridge_cut.py --stores \
    410=$D/residual_stream.h5 410-untrained=$U/residual_stream.h5 \
    410-untrained-s1=$U-seed1/residual_stream.h5 gpt2=data/gpt2/residual_stream.h5 \
    gpt2-untrained=data/gpt2-untrained/residual_stream.h5 qwen=$Q/residual_stream.h5 \
    p160=data/pythia-160m-deduped/residual_stream.h5 \
    p70=data/pythia-70m-deduped/residual_stream.h5 generic=$D-general/residual_stream.h5 \
    gpt2-medium=data/gpt2-medium/residual_stream.h5 gpt2-large=data/gpt2-large/residual_stream.h5
  step slot-twins tables/slot_twins.json $C410 scripts/v11_slot_twins.py --dictionaries \
    l1=$D/v11/sources_trained_l1_s0 topk=$D/v11/sources_trained_topk_s0; } &
gpu_lane &
wait
[ -f "$failed" ] || step shared-summary tables/summary.json $C410 scripts/v11_kernel_summary.py \
  --date "$DATE" --tag "$TAG"
[ -f "$failed" ] || step summary tables/summary.json $C410 scripts/v11_order_summary.py \
  --runs "$DATE-$TAG-" --registered runs/2026-12-31-v11r-summary
if [ -f "$failed" ]; then echo "=== $(date -Is)  FINISHED with failures" | tee -a "$LOG"; exit 1; fi
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
