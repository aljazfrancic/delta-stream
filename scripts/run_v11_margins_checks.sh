#!/usr/bin/env bash
# v1.1 checks BB1 and BB2 (runs/v11-margins-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_margins_checks.sh             # finished steps are skipped
#
# One lane, about an hour: a simulation on the CPU, then the effects and maps on the GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11l}"
EPOCHS="${V11_EPOCHS:-180}"; CAP="${V11_CAP:-24}"; MAPS="${V11_MAPS:-500}"       # smoke: fewer
LOG=runs/$TAG-margins.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
C160=configs/pythia-160m-deduped.yaml; CQ=configs/qwen2-0.5b.yaml
D410=data/pythia-410m-deduped; G=data/gpt2; P160=data/pythia-160m-deduped; Q=data/Qwen/Qwen2-0.5B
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
effects() {  # <net> <config> <data> <options>    direct effects as in AA1, and of whole states
  local net="$1" cfg="$2" data="$3"; shift 3
  step "effects-$net" tables/path_effects.json "$cfg" scripts/v11_path_effects.py --entering \
    --h5 "$data/residual_stream.h5" --triples "$data/filtered_triples.parquet" --cap "$CAP" "$@"
}
maps() {  # <net> <config> <sources> <CLT penalty> <SSM penalty>   the fits of AA1 and AA2 again
  local net="$1" cfg="$2" src="$3" s
  for s in 0 1 2; do
    step "own-$net-clt-i$s" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
      --bias fitted --batch-size 64 --epochs "$EPOCHS" --lr-decay --rank 32 --pair-contributions \
      --own-layer --sources-npz "$src" --init-seed $s --models clt_full --reg-grid "$4"
    step "own-$net-ssm-i$s" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
      --bias fitted --batch-size 64 --epochs "$EPOCHS" --lr-decay --rank 32 --pair-contributions \
      --own-layer --sources-npz "$src" --init-seed $s --models ssm --reg-grid "$5"
  done
}

step coverage tables/coverage.json $C410 scripts/v11_interval_coverage.py --maps "$MAPS"
effects 410 $C410 $D410
effects gpt2 $CG $G
effects p160 $C160 $P160 --store-tol 5e-3
effects qwen $CQ $Q --max-layers 12 --store-tol 2e-2
maps 410 $C410 $D410/v11c/sources_mlsae.npz 3 1
maps gpt2 $CG $G/sources_resjb.npz 3 3
maps p160 $C160 $P160/v11c/sources_mlsae.npz 3 1
maps qwen $CQ $Q/sources_qwen.npz 0.3 0.3
step summary tables/summary.json $C410 scripts/v11_margins_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
