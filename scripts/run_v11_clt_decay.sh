#!/usr/bin/env bash
# v1.1 check M: the rank-32 frozen-source fits and the rank-64 SSM with the learning rate
# taken to zero (runs/v11-protocol-checks/memo.md, addendum M and its amendment, frozen
# before any run). Same recipe as check J's clt-410-r32 and clt-410-r64 otherwise.
#
#   V11_DATE=2026-12-22 scripts/run_v11_clt_decay.sh    # finished steps are skipped
#
# Waits for the other GPU queues, so nothing shares the 3 GB card (V11_WAIT: which units).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-clt-decay.log
clt() {  # <name> <options>
  local name="$1"; shift
  local out="runs/${DATE}-v11g-$name"
  if [ -f "$out/tables/baseline_clt.json" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python scripts/phase4_baseline_clt.py --config configs/pythia-410m-deduped.yaml \
      --sources-npz data/pythia-410m-deduped/v11c/sources_mlsae.npz --packed --bias fitted \
      --batch-size 64 --lr-decay "$@" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"
  fi
}
for unit in ${V11_WAIT:-v11-bias v11-readouts v11-protocol}; do
  while systemctl --user is-active --quiet $unit; do sleep 20; done
done
clt clt-r32-decay --rank 32 --epochs 180 --reg-grid 1 3 10
clt ssm-r64-decay --rank 64 --epochs 180 --reg-grid 0.3 1 3 --models ssm
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
