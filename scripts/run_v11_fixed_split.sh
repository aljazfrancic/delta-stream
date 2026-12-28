#!/usr/bin/env bash
# v1.1 checks N–X, addendum A: two more refits of the three arms on ONE train/test split.
# The "three refits" of check J (and of version 1.0) changed the split together with the
# initial weights. Starts when the GPU lane of run_v11_confound_checks.sh has ended.
#
#   V11_DATE=2026-12-29 scripts/run_v11_fixed_split.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-confound-fixed-split.log
while systemctl --user is-active --quiet v11-confound-gpu; do sleep 20; done
for s in 1 2; do
  out="runs/${DATE}-v11h-fixedsplit-mlsae-s$s"
  [ -f "$out/tables/solver_budget.json" ] && continue
  echo "=== $(date -Is)  START fixedsplit-mlsae-s$s" | tee -a "$LOG"
  uv run python scripts/v11_solver_budget.py --config configs/pythia-410m-deduped.yaml \
    --bias fitted --no-solve --sources-npz data/pythia-410m-deduped/v11c/sources_mlsae.npz \
    --seed $s --split-seed 0 --out "$out" >"$LOG.s$s" 2>&1 \
    && echo "=== $(date -Is)  DONE  fixedsplit-mlsae-s$s" | tee -a "$LOG" \
    || echo "=== $(date -Is)  FAIL  fixedsplit-mlsae-s$s (see $LOG.s$s)" | tee -a "$LOG"
done
