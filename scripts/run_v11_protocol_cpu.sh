#!/usr/bin/env bash
# v1.1 checks E and I, CPU lane: the two solver steps of run_v11_protocol_checks.sh that need
# no language model, run on the CPU once the check J CPU lane is done. Same step names,
# commands, gates and output directories, so the GPU queue skips whatever is finished here.
#
#   V11_DATE=2026-12-22 scripts/run_v11_protocol_cpu.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
renice -n 10 $$ >/dev/null
CFG=configs/pythia-410m-deduped.yaml
DATE="${V11_DATE:-$(date +%F)}"
SRC_MLSAE=data/pythia-410m-deduped/v11c/sources_mlsae.npz
CK_MLSAE=runs/2026-11-17-v11c-checkpoint-mlsae-410md
LOG=runs/v11-protocol-checks.log
r2() { uv run python - "$1" "$2" <<'P'
import json, sys
print(json.load(open(sys.argv[1]))["gate3"][sys.argv[2]])
P
}
step() {  # <run dir name> <done file> <command...>
  local name="$1" done_file="$2"; shift 2
  local out="runs/${DATE}-v11d-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name (CPU)" | tee -a "$LOG"
  if uv run python "$@" --config "$CFG" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
while systemctl --user is-active --quiet v11-bias-cpu; do sleep 20; done

R32_M=runs/2026-07-03-r0-gate3-ci-mlsae/tables/r0_bootstrap_ci.json
R64_M=runs/2026-07-04-r9b-gate3-ci-rank64/tables/r0_bootstrap_ci.json
step coverage-12l tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_MLSAE" --n-layers 12 --marks 0 100 --max-steps 100
step solver-mlsae tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_MLSAE" --ssm-checkpoint "$CK_MLSAE" \
  --gate ssm_r32="$(r2 $R32_M ssm_test_r2)" base_r32="$(r2 $R32_M baseline_test_r2)" \
         base_r64="$(r2 $R64_M baseline_test_r2)"
