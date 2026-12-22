#!/usr/bin/env bash
# v1.1 check J, CPU lane: the 12-layer steps of run_v11_fitted_bias.sh, run beside the GPU
# lane. Same step names, commands and output directories, so the GPU lane skips whatever is
# finished here. The rest stays on the GPU; the 6-layer model needs too much memory here.
# Model runs and dictionary training borrow the GPU, once enough of it is free.
#
#   V11_DATE=2026-12-22 scripts/run_v11_fitted_bias_cpu.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
renice -n 10 $$ >/dev/null
DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-fitted-bias-cpu.log
rundir() { echo "runs/${DATE}-v11e-$1"; }
step() {  # <run dir name> <done file> <config> <command...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out; out=$(rundir "$name")
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
clt() {
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs 180 --reg-grid 0.3 1 3 10 "$@"
}
on_gpu() {  # <free MiB needed> <step arguments...>
  local need="$1"; shift
  while [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -lt "$need" ]; do
    sleep 5
  done
  CUDA_VISIBLE_DEVICES=0 step "$@"
}
gate() {  # <name> <config> <sources> <recorded gate3 run>
  local rec
  rec=$(uv run python - "$4" <<'P'
import json, sys
rows = json.load(open(f"{sys.argv[1]}/tables/gate3_pareto.json"))["rows"]
print(next(r["test_r2"] for r in rows if r["variant"] == "baseline" and r["lambda_l1"] == 1))
P
  )
  step "gate-$1" tables/solver_budget.json "$2" scripts/v11_solver_budget.py --sources-npz "$3" \
    --arms base_r32 --no-solve --gate base_r32="$rec" --gate-tol 2e-3
}
CG=configs/gpt2-small.yaml; DG=data/gpt2; DGU=data/gpt2-untrained
CQ=configs/qwen2-0.5b.yaml; DQ=data/Qwen/Qwen2-0.5B
C160=configs/pythia-160m-deduped.yaml; M160=data/pythia-160m-deduped/v11c/sources_mlsae.npz

if [ ! -f $DG/residual_stream.h5 ]; then
  step gpt2-dataset tables/stats.json $CG scripts/build_dataset.py
  step gpt2-collect tables/collect_stats.json $CG scripts/collect_activations.py
fi
[ -f $DG/sources_resjb.npz ] || step gpt2-sources tables/sources_mlsae.json $CG \
  scripts/build_410m_sources.py --suite resjb
gate gpt2 $CG $DG/sources_resjb.npz runs/2026-06-25-xm-gpt2-gate3
for s in 0 1 2; do
  step gpt2-s$s tables/solver_budget.json $CG scripts/v11_solver_budget.py --bias fitted \
    --sources-npz $DG/sources_resjb.npz --seed $s --no-solve
done
clt clt-gpt2 $CG --sources-npz $DG/sources_resjb.npz --rank 32
clt clt-p160 $C160 --sources-npz $M160 --rank 32

# GPT-2-small's own L1 dictionaries, trained and untrained network
[ -f $DGU/residual_stream.h5 ] || step gpt2-untrained tables/t4_collect_stats.json $CG \
  scripts/phase4_t4_untrained.py --source factual
for net in gpt2 gpt2-untrained; do
  [ -f data/$net/sources_trained_l1.npz ] || on_gpu 900 train-l1-$net \
    tables/sources_trained_l1.json $CG scripts/train_410m_saes.py --mode l1 --l1-coeff 0.5 \
    --h5 data/$net/residual_stream.h5 --out-npz data/$net/sources_trained_l1.npz
done
if [ ! -f $DQ/residual_stream.h5 ]; then
  on_gpu 2300 qwen-dataset tables/stats.json $CQ scripts/build_dataset.py
  on_gpu 2300 qwen-collect tables/collect_stats.json $CQ scripts/collect_activations.py
fi
[ -f $DQ/sources_qwen.npz ] || step qwen-sources tables/sources_mlsae.json $CQ \
  scripts/build_410m_sources.py --suite qwen --max-layers 12
gate qwen $CQ $DQ/sources_qwen.npz runs/2026-06-28-xm-qwen-gate3
for s in 0 1 2; do
  step qwen-s$s tables/solver_budget.json $CQ scripts/v11_solver_budget.py --bias fitted \
    --sources-npz $DQ/sources_qwen.npz --seed $s --no-solve
done
clt clt-qwen $CQ --sources-npz $DQ/sources_qwen.npz --rank 32
for net in gpt2 gpt2-untrained; do
  for lam in 1 0.3 3 10; do
    arms=(ssm_r32 base_r32); [ $lam = 1 ] && arms+=(base_r64)
    step $net-l1-lam$lam tables/solver_budget.json $CG scripts/v11_solver_budget.py \
      --bias fitted --sources-npz data/$net/sources_trained_l1.npz \
      --h5 data/$net/residual_stream.h5 --lambda-l1 $lam --arms "${arms[@]}" --no-solve
  done
done
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
