#!/usr/bin/env bash
# v1.1 checks EE1 and EE2 (runs/v11-length-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_length_checks.sh              # finished steps are skipped
#
# One lane, under an hour: the ablations on the GPU, the probes and the comparisons on the CPU.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11o}"
LOG=runs/$TAG-length.log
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

for d in mlsae l1; do
  step "length-$d" tables/equal_length.json scripts/v11_equal_length.py \
    --checkpoint-dir "runs/2026-12-22-v11f-checkpoint-$d" \
    --recorded "runs/2026-12-31-v11n-group-$d/tables/distributed_control.json"       # EE1
  step "readouts-$d" tables/readouts.json scripts/v11_probe_readouts.py \
    --checkpoint-dir "runs/2026-12-22-v11f-checkpoint-$d" \
    --causal-dir "runs/2026-12-22-v11f-codes-$d" \
    --recorded "runs/2026-12-22-v11f-probe-$d/tables/state_probe_causal.json"        # EE2
done
step summary tables/summary.json scripts/v11_length_summary.py --date "$DATE" --tag "$TAG"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
