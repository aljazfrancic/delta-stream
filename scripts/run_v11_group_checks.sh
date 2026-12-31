#!/usr/bin/env bash
# v1.1 check GG1 (runs/v11-group-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_group_checks.sh               # finished steps are skipped
#
# One lane, about an hour and a half: the ablations on the GPU, the comparisons on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11q}"
LOG=runs/$TAG-group.log
C410=configs/pythia-410m-deduped.yaml
failed=0
step() {  # <name> <done file> <script> <args...>
  local name="$1" done_file="$2"; shift 2
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config $C410 --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; failed=1; return 1
  fi
}

grid() {  # <name> <checkpoint run>
  step "grid-$1" tables/grid.json scripts/v11_group_grid.py --checkpoint-dir "runs/$2" \
    --recorded "runs/2026-12-31-v11p-group-$1"
}
grid mlsae-v10 2026-11-17-v11c-checkpoint-mlsae-410md       # version 1.0's fits
grid l1-v10 2026-11-17-v11c-checkpoint-l1-410md
grid mlsae 2026-12-22-v11f-checkpoint-mlsae                 # corrected fits
grid l1 2026-12-22-v11f-checkpoint-l1
[ "$failed" = 0 ] && step summary tables/summary.json scripts/v11_group_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED, failed=$failed" | tee -a "$LOG"
exit "$failed"
