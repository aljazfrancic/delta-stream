#!/usr/bin/env bash
# v1.1 checks CC1 and CC2 (runs/v11-size-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_size_checks.sh                # finished steps are skipped
#
# One lane, about an hour: a simulation on the CPU, then effects, maps and token positions of
# untrained copies on the GPU, then the comparisons on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11m}"
EPOCHS="${V11_EPOCHS:-180}"; CAP="${V11_CAP:-24}"; MAPS="${V11_MAPS:-500}"       # smoke: fewer
LOG=runs/$TAG-size.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
D410=data/pythia-410m-deduped; UN=$D410-untrained; UN1=$D410-untrained-seed1
G=data/gpt2; GU=data/gpt2-untrained; T410=$D410/filtered_triples.parquet
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
effects() {  # <net> <config> <store> <triples> <options>    of an untrained copy, whole states too
  local net="$1" cfg="$2" store="$3" triples="$4"; shift 4
  step "effects-$net" tables/path_effects.json "$cfg" scripts/v11_path_effects.py --entering \
    --untrained --h5 "$store/residual_stream.h5" --triples "$triples" --cap "$CAP" "$@"
}

step coverage tables/size.csv $C410 scripts/v11_size_coverage.py --maps "$MAPS"
effects 410-untrained $C410 $UN $T410
effects 410-untrained-s1 $C410 $UN1 $T410 --init-seed 1
effects gpt2-untrained $CG $GU $G/filtered_triples.parquet
for s in 0 1 2; do                      # the maps of the untrained copy, three fits as elsewhere
  for m in "clt clt_full 3" "ssm ssm 1"; do
    read -r name model grid <<<"$m"
    step "pairs-410-untrained-$name-i$s" tables/baseline_clt.json $C410 \
      scripts/phase4_baseline_clt.py --packed --bias fitted --batch-size 64 --epochs "$EPOCHS" \
      --lr-decay --rank 32 --pair-contributions --h5 $UN/residual_stream.h5 \
      --sources-npz $UN/v11c/sources_trained_l1_s0.npz --init-seed $s --models "$model" \
      --reg-grid "$grid"
  done
done
step multipos-410-untrained tables/collect_multipos_stats.json $C410 scripts/collect_multipos.py \
  --untrained
for d in 410:$D410 410-untrained:$UN; do
  step "tokens-${d%%:*}" tables/token_positions.json $C410 scripts/v11_token_positions.py \
    --h5 "${d#*:}/residual_stream_multipos.h5" --triples $T410
done
step summary tables/summary.json $C410 scripts/v11_size_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
