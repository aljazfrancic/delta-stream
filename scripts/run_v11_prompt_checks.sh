#!/usr/bin/env bash
# v1.1 check FF1 (runs/v11-prompt-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_prompt_checks.sh              # finished steps are skipped
#
# One lane, under an hour: the ablations on the GPU, the comparisons on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11p}"
LOG=runs/$TAG-prompt.log
C410=configs/pythia-410m-deduped.yaml
step() {  # <name> <done file> <script> <args...>
  local name="$1" done_file="$2"; shift 2
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config $C410 --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}

group() {  # <name> <checkpoint run> <recorded run>
  step "group-$1" tables/groups.json scripts/v11_group_prompts.py --checkpoint-dir "runs/$2" \
    --recorded "runs/$3/tables/distributed_control.json"
}
for d in mlsae l1; do
  group "$d" "2026-12-22-v11f-checkpoint-$d" "2026-12-31-v11n-group-$d"          # corrected fits
done
group mlsae-v10 2026-11-17-v11c-checkpoint-mlsae-410md 2026-06-29-ph4-e1-distributed-410md
group l1-v10 2026-11-17-v11c-checkpoint-l1-410md 2026-12-22-v11d-group-l1        # version 1.0's
step summary tables/summary.json scripts/v11_prompt_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
