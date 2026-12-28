#!/usr/bin/env bash
# v1.1 check N2, amended (runs/v11-confound-checks/memo.md, Addendum B): the scrambled fits again,
# keeping the iterate with the lowest training loss. Waits for the other GPU units first.
#   V11_DATE=2026-12-29 scripts/run_v11_scrambled_rerun.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-confound-scrambled-rerun.log
D=data/pythia-410m-deduped; MLSAE=$D/v11c/sources_mlsae.npz; L1=$D/v11/sources_trained_l1_s0.npz
while systemctl --user is-active --quiet v11-confound-gpu \
  || systemctl --user is-active --quiet v11-fixed-split; do sleep 10; done
fit() {  # <name> <sources> <options>
  local name="$1" src="$2" out="runs/${DATE}-v11h-$1"; shift 2
  [ -f "$out/tables/solver_budget.json" ] && { echo "=== skip $name (done)" | tee -a "$LOG"; return 0; }
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python scripts/v11_solver_budget.py --bias fitted --no-solve --sources-npz "$src" \
      --arms ssm_r32 base_r32 --config configs/pythia-410m-deduped.yaml --out "$out" "$@" \
      >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else echo "=== $(date -Is)  FAIL  $name" | tee -a "$LOG"; return 1; fi
}
kept() {  # <run name>: iterate of the state-space arm with the lowest training loss
  uv run python -c 'import json,sys
h = json.load(open(sys.argv[1]))["train_loss"]["ssm_r32"][1:]
h = [x if x == x else float("inf") for x in h]
print(1 + h.index(min(h)))' "runs/${DATE}-v11h-$1/tables/solver_budget.json"
}
matched() {  # <dictionary> <sources> <scrambled run>
  local b; b=$(kept "$3") || return 1
  [ "$b" -lt 10 ] && fit "real-$1-it$b" "$2" --outer-iters "$b"
}
fit scrambled-mlsae-best "$MLSAE" --scramble-depths --keep-best && matched mlsae "$MLSAE" scrambled-mlsae-best
if [ ! -f "runs/${DATE}-v11h-scrambled-l1/tables/solver_budget.json" ] || [ "$(kept scrambled-l1)" -lt 10 ]; then
  fit scrambled-l1-best "$L1" --scramble-depths --keep-best && matched l1 "$L1" scrambled-l1-best
fi
fit scrambled-mlsae-best-i1 "$MLSAE" --scramble-depths --keep-best --seed 1 --split-seed 0
