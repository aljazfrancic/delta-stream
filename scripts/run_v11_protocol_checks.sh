#!/usr/bin/env bash
# v1.1 post-hoc checks E–I (runs/v11-protocol-checks/memo.md, criteria frozen before any run).
#
#   scripts/run_v11_protocol_checks.sh --smoke    # every step at toy settings (git-ignored)
#   scripts/run_v11_protocol_checks.sh            # the full run; finished steps are skipped
#   V11_DATE=2026-12-22 scripts/run_v11_protocol_checks.sh    # resume another day
#
# Detached:  systemd-run --user --unit=v11-protocol --working-directory="$PWD" \
#              --setenv=PATH="$PATH" bash scripts/run_v11_protocol_checks.sh
#
# Two lanes: GPU steps one after another, CPU-only steps beside them. A failed step is
# logged and the rest continue. Nothing recorded is touched.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CFG=configs/pythia-410m-deduped.yaml
D=data/pythia-410m-deduped
DATE="${V11_DATE:-$(date +%F)}"
SRC_MLSAE=$D/v11c/sources_mlsae.npz
SRC_L1=$D/v11/sources_trained_l1_s0.npz
CK_MLSAE=runs/2026-11-17-v11c-checkpoint-mlsae-410md
CK_L1=runs/2026-11-17-v11c-checkpoint-l1-410md
UN1=data/pythia-410m-deduped-untrained-seed1/residual_stream.h5
LOG=runs/v11-protocol-checks.log
rundir() { echo "runs/${DATE}-v11d-$1"; }
SOLVE=(); GROUP=()
PREFIX=(--marks 0 100 --max-steps 100)      # check I is read on the 100-step codes only
if [ "${1:-}" = --smoke ]; then
  LOG=runs/v11d-smoke.log
  rundir() { echo "runs/v11d-smoke/$1"; }
  SOLVE=(--outer-iters 1 --max-steps 200 --marks 0 100 --deep-steps 10 --n-boot 200 --gate-tol 9)
  PREFIX=("${SOLVE[@]}")
  GROUP=(--n-examples 4 --pool-candidates 2)
fi
mkdir -p runs

r2() { uv run python - "$1" "$2" <<'P'
import json, sys
print(json.load(open(sys.argv[1]))["gate3"][sys.argv[2]])
P
}
step() {  # <run dir name> <done file> <command...>
  local name="$1" done_file="$2"; shift 2
  local out; out=$(rundir "$name")
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$CFG" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}

step untrained-seed1 tables/t4_collect_stats.json scripts/phase4_t4_untrained.py \
  --source factual --seed 1 --out-h5 "$UN1"

( # CPU lane
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
  renice -n 10 $BASHPID >/dev/null
  step alive-params tables/alive_params.csv scripts/v11_alive_params.py
  step band-gain tables/band_gain.json scripts/v11_band_gain.py \
    --recorded-csv runs/2026-06-22-ph2-step1-410md/tables/rank_robustness.csv
  step seed-transfer tables/seed_transfer.json scripts/v11_seed_transfer.py \
    --trained $D/residual_stream.h5 \
    --untrained data/pythia-410m-deduped-untrained/residual_stream.h5 "$UN1" \
    --recorded-json runs/2026-11-17-v11c-kernel-transfer-410md/tables/kernel_transfer.json
) &
CPU=$!

R32_M=runs/2026-07-03-r0-gate3-ci-mlsae/tables/r0_bootstrap_ci.json
R64_M=runs/2026-07-04-r9b-gate3-ci-rank64/tables/r0_bootstrap_ci.json
R32_L=runs/2026-07-03-r0-gate3-ci-l1/tables/r0_bootstrap_ci.json
R64_L=runs/2026-11-17-v11c-pm-ci-l1-r64/tables/r0_bootstrap_ci.json
step solver-l1 tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_L1" --ssm-checkpoint "$CK_L1" "${SOLVE[@]}" \
  --gate ssm_r32="$(r2 $R32_L ssm_test_r2)" base_r32="$(r2 $R32_L baseline_test_r2)" \
         base_r64="$(r2 $R64_L baseline_test_r2)"
step solver-mlsae tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_MLSAE" --ssm-checkpoint "$CK_MLSAE" "${SOLVE[@]}" \
  --gate ssm_r32="$(r2 $R32_M ssm_test_r2)" base_r32="$(r2 $R32_M baseline_test_r2)" \
         base_r64="$(r2 $R64_M baseline_test_r2)"
step coverage-12l tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_MLSAE" --n-layers 12 "${PREFIX[@]}"
step group-l1 tables/distributed_control.json scripts/phase4_distributed.py \
  --checkpoint-dir "$CK_L1" --skip-single "${GROUP[@]}"
step deep-l1 tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_L1" --fit deep "${SOLVE[@]}"
step deep-mlsae tables/solver_budget.json scripts/v11_solver_budget.py \
  --sources-npz "$SRC_MLSAE" --fit deep "${SOLVE[@]}"
wait $CPU
step summary tables/protocol_summary.json scripts/v11_protocol_summary.py --runs "$(rundir '')"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
