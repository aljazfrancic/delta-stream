#!/usr/bin/env bash
# v1.1 check K: the SSM-only readouts repeated on the SSM fit with an exact bias
# (runs/v11-protocol-checks/memo.md, addendum K, frozen before any run).
#
#   V11_DATE=2026-12-22 scripts/run_v11_fitted_readouts.sh    # finished steps are skipped
#
# Waits for the check J unit, so the two never share the 3 GB GPU. The probes are CPU-only
# and run beside the GPU lane.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"
CFG=configs/pythia-410m-deduped.yaml
LOG=runs/v11-fitted-readouts.log
rundir() { echo "runs/${DATE}-v11f-$1"; }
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
while systemctl --user is-active --quiet v11-bias; do sleep 20; done

src() { case "$1" in l1) echo data/pythia-410m-deduped/v11/sources_trained_l1_s0.npz ;;
                     *) echo data/pythia-410m-deduped/v11c/sources_mlsae.npz ;; esac; }
for d in l1 mlsae; do
  ck=$(rundir checkpoint-$d)
  step checkpoint-$d tables/candidate_pool.json scripts/phase4_checkpoint.py \
    --sources-npz "$(src $d)" --rank 32 --lambda-l1 1.0 --outer-iters 10 --bias fitted || continue
  step causal-$d tables/causal_screen.json scripts/phase4_causal.py --checkpoint-dir "$ck"
  step group-$d tables/distributed_control.json scripts/phase4_distributed.py \
    --checkpoint-dir "$ck" --skip-single
  step codes-$d tables/causal_codes.json scripts/v11_causal_codes.py \
    --checkpoint-dir "$ck" --sources-npz "$(src $d)" &&
    { CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 step probe-$d tables/state_probe_causal.json \
        scripts/v11_probe_causal.py --checkpoint-dir "$ck" \
        --causal-dir "$(rundir codes-$d)" --sources-npz "$(src $d)" & }
done
J="runs/${DATE}-v11e"
step operator tables/aL_stats.json scripts/phase4_aL_operator.py \
  --l1-ckpt "$J-l1-s0/checkpoints/ssm_r32.pt" \
  --mlsae-ckpts "$J-mlsae-s0/checkpoints/ssm_r32.pt" "$J-mlsae-s1/checkpoints/ssm_r32.pt" \
    "$J-mlsae-s2/checkpoints/ssm_r32.pt"
wait
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
