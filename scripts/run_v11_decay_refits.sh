#!/usr/bin/env bash
# v1.1 check X1, addendum D (runs/v11-confound-checks/memo.md): the primary model's rank-32 SSM and
# transcoder refit with the learning rate taken to zero, so no fit ends on a spike.
# Waits for the other GPU units first.
#   V11_DATE=2026-12-29 scripts/run_v11_decay_refits.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATE="${V11_DATE:-$(date +%F)}"; LOG=runs/v11-confound-decay.log
for u in v11-confound-gpu v11-fixed-split v11-scrambled-rerun; do
  while systemctl --user is-active --quiet $u; do sleep 10; done
done
for s in 1 2; do
  for arm in "ssm 1" "clt_full 3"; do                 # model, penalty chosen by check M's fit
    set -- $arm
    name="clt-410-decay-$1-i$s"; out="runs/${DATE}-v11h-$name"
    [ -f "$out/tables/baseline_clt.json" ] && continue
    echo "=== $(date -Is)  START $name" | tee -a "$LOG"
    if uv run python scripts/phase4_baseline_clt.py --config configs/pythia-410m-deduped.yaml \
        --packed --bias fitted --batch-size 64 --epochs 180 --lr-decay --rank 32 --models "$1" \
        --reg-grid "$2" --init-seed "$s" \
        --sources-npz data/pythia-410m-deduped/v11c/sources_mlsae.npz --out "$out" \
        >"$LOG.$name" 2>&1; then echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
    else echo "=== $(date -Is)  FAIL  $name" | tee -a "$LOG"; fi
  done
done
