#!/usr/bin/env bash
# v1.1 checks DD1 and DD2 (runs/v11-scope-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_scope_checks.sh               # finished steps are skipped
#
# One lane, under an hour, GPU, then the comparisons on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11n}"
LOG=runs/$TAG-scope.log
C410=configs/pythia-410m-deduped.yaml; D410=data/pythia-410m-deduped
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

for n in "410 pythia-410m-deduped $C410" "gpt2 gpt2 configs/gpt2-small.yaml" \
         "p160 pythia-160m-deduped configs/pythia-160m-deduped.yaml" \
         "qwen Qwen/Qwen2-0.5B configs/qwen2-0.5b.yaml"; do
  read -r net store cfg <<<"$n"
  step "positions-$net" tables/sizes.json "$cfg" scripts/v11_position_sizes.py \
    --triples "data/$store/filtered_triples.parquet" \
    --recorded "runs/2026-12-31-v11l-effects-$net/tables/layers.csv"
done
for d in mlsae l1; do                                         # DD1
  step "group-$d" tables/distributed_control.json $C410 scripts/phase4_distributed.py \
    --checkpoint-dir "runs/2026-12-22-v11f-checkpoint-$d" --skip-single
done
unseen() {  # <seed> <arms...>                                 # DD2, recorded split
  local s="$1"; shift
  step "l1-unseen-s$s" tables/solver_budget.json $C410 scripts/v11_solver_budget.py \
    --bias fitted --no-solve --split-seed 0 --seed "$s" --arms "$@" \
    --sources-npz $D410/v11/sources_trained_l1_trainonly.npz
}
unseen 0 ssm_r32 base_r32 base_r64
unseen 1 ssm_r32
unseen 2 ssm_r32
CK=(); for s in 0 1 2; do CK+=("runs/${DATE}-$TAG-l1-unseen-s$s/checkpoints/ssm_r32.pt"); done
CODES=runs/${DATE}-$TAG-l1-unseen-codes                         # the ranking needs this dictionary's codes
step l1-unseen-codes tables/candidate_pool.json $C410 scripts/phase4_checkpoint.py --bias fitted \
  --sources-npz $D410/v11/sources_trained_l1_trainonly.npz --n-seeds 2
step l1-unseen-gauge tables/gauge_stability.json $C410 scripts/v11_gauge_corrected.py \
  --checkpoints "${CK[@]}" --codes "$CODES/checkpoints/u_infer_full.npy"
step l1-unseen-strata tables/refit_strata.json $C410 scripts/v11_refit_strata.py \
  --checkpoints "${CK[@]}" --codes "$CODES/checkpoints/u_infer_full.npy" \
  --sources-npz $D410/v11/sources_trained_l1_trainonly.npz
step summary tables/summary.json $C410 scripts/v11_scope_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
