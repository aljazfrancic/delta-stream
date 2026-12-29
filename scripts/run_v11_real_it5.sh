#!/usr/bin/env bash
# v1.1 check N2, addendum E (runs/v11-confound-checks/memo.md): the real MLSAE pair with the second
# scrambled fit's initial weights, stopped at the iterate that fit kept. Waits for the decay refits.
#   V11_DATE=2026-12-29 scripts/run_v11_real_it5.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATE="${V11_DATE:-$(date +%F)}"; LOG=runs/v11-confound-decay.log; name=real-mlsae-i1-it5
while systemctl --user is-active --quiet v11-decay; do sleep 5; done
echo "=== $(date -Is)  START $name" | tee -a "$LOG"
if uv run python scripts/v11_solver_budget.py --config configs/pythia-410m-deduped.yaml \
    --bias fitted --no-solve --arms ssm_r32 base_r32 --outer-iters 5 --seed 1 --split-seed 0 \
    --sources-npz data/pythia-410m-deduped/v11c/sources_mlsae.npz \
    --out "runs/${DATE}-v11h-$name" >"$LOG.$name" 2>&1; then
  echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
else echo "=== $(date -Is)  FAIL  $name" | tee -a "$LOG"; fi
