#!/usr/bin/env bash
# v1.1 check J: every SSM / per-layer / CLT comparison refit with the bias at its exact
# minimiser (runs/v11-protocol-checks/memo.md, addendum J, frozen before any run).
#
#   scripts/run_v11_fitted_bias.sh --smoke    # every step at toy settings (git-ignored)
#   V11_DATE=2026-12-22 scripts/run_v11_fitted_bias.sh    # full run; finished steps are skipped
#
# Detached:  systemd-run --user --unit=v11-bias --working-directory="$PWD" \
#              --setenv=PATH="$PATH" --setenv=V11_DATE=2026-12-22 \
#              bash scripts/run_v11_fitted_bias.sh
#
# One GPU lane. A failed step is logged and the rest continue. Nothing recorded is touched;
# the 6- and 12-layer stores are rebuilt under data/ (git-ignored) if they are missing.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

DATE="${V11_DATE:-$(date +%F)}"
LOG=runs/v11-fitted-bias.log
rundir() { echo "runs/${DATE}-v11e-$1"; }
TOY=(); TOYC=(); TOYG=(); TOYS=()
if [ "${1:-}" = --smoke ]; then
  LOG=runs/v11e-smoke.log
  rundir() { echo "runs/v11e-smoke/$1"; }
  TOY=(--outer-iters 1 --max-steps 200 --marks 0 100 --deep-steps 10 --n-boot 200 --gate-tol 9)
  TOYC=(--epochs 2 --reg-grid 1 --n-boot 200); TOYG=(--outer-iters 1); TOYS=(--epochs 20)
fi
mkdir -p runs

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
fit() {  # <name> <config> <sources> [options]: SSM r32, per-layer r32 and r64, fitted bias
  local name="$1" cfg="$2" src="$3"; shift 3
  step "$name" tables/solver_budget.json "$cfg" scripts/v11_solver_budget.py \
    --bias fitted --sources-npz "$src" "$@" "${TOY[@]}"
}
clt() {  # <name> <config> [options]: frozen-source family, fitted bias, one step budget
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs 180 --reg-grid 0.3 1 3 10 "$@" "${TOYC[@]}"
}
recorded_r2() {  # <gate3 run dir> : recorded per-layer rank-32 test R² at λ = 1
  uv run python - "$1" <<'P'
import json, sys
rows = json.load(open(f"{sys.argv[1]}/tables/gate3_pareto.json"))["rows"]
print(next(r["test_r2"] for r in rows if r["variant"] == "baseline" and r["lambda_l1"] == 1))
P
}

C410=configs/pythia-410m-deduped.yaml; D410=data/pythia-410m-deduped
MLSAE=$D410/v11c/sources_mlsae.npz
L1=$D410/v11/sources_trained_l1_s0.npz
TOPK=$D410/v11/sources_trained_topk_s0.npz
UN=data/pythia-410m-deduped-untrained
UN_L1=$UN/v11c/sources_trained_l1_s0.npz
C160=configs/pythia-160m-deduped.yaml; M160=data/pythia-160m-deduped/v11c/sources_mlsae.npz
C70=configs/pythia-70m.yaml; D70=data/pythia-70m-deduped; SAE70=EleutherAI/sae-pythia-70m-deduped-32k
CG=configs/gpt2-small.yaml; DG=data/gpt2; DGU=data/gpt2-untrained
CQ=configs/qwen2-0.5b.yaml; DQ=data/Qwen/Qwen2-0.5B

# --- J1, J2: the headline cells, then refits and the controls built on them ---
fit l1-s0 $C410 $L1
fit mlsae-s0 $C410 $MLSAE
for s in 1 2; do fit mlsae-s$s $C410 $MLSAE --seed $s --no-solve; done
fit untrained-l1 $C410 $UN_L1 --h5 $UN/residual_stream.h5 --no-solve
for s in 0 1 2; do fit p160-s$s $C160 $M160 --seed $s --no-solve; done
fit topk-s0 $C410 $TOPK --no-solve
fit mlsae-objsplit $C410 $MLSAE --split-by object --no-solve
fit mlsae-12l $C410 $MLSAE --n-layers 12 --no-solve
fit l1-long $C410 $L1 --no-solve --outer-iters 30
fit mlsae-long $C410 $MLSAE --no-solve --outer-iters 30
fit l1-deep $C410 $L1 --fit deep
fit mlsae-deep $C410 $MLSAE --fit deep

# --- λ sweep (Pareto figure) and the untrained share ---
for lam in 0.3 3 10; do
  fit l1-lam$lam $C410 $L1 --lambda-l1 $lam --arms ssm_r32 base_r32 --no-solve
  fit untrained-l1-lam$lam $C410 $UN_L1 --h5 $UN/residual_stream.h5 --lambda-l1 $lam \
    --arms ssm_r32 base_r32 --no-solve
done
for lam in 0.3 3 10 30; do
  fit mlsae-lam$lam $C410 $MLSAE --lambda-l1 $lam --arms ssm_r32 base_r32 --no-solve
done

# --- J5: the frozen-source family on the primary model ---
# (the first run is the gate: recorded bias and batch must give the recorded scores)
step gate-clt tables/baseline_clt.json $C410 scripts/phase4_baseline_clt.py --packed \
  --sources-npz $MLSAE --rank 32 --epochs 180 --reg-grid 1 "${TOYC[@]}"
clt clt-410-r32-bs256 $C410 --sources-npz $MLSAE --rank 32 --batch-size 256
clt clt-410-r32-val $C410 --sources-npz $MLSAE --rank 32 --val-frac 0.15 \
  --reg-grid 0.3 1 3 10 30
clt clt-410-r32 $C410 --sources-npz $MLSAE --rank 32
clt clt-410-n300 $C410 --sources-npz $MLSAE --rank 32 --n-train 300 --epochs 720 \
  --reg-grid 0.1 0.3 1 3
clt clt-410-n600 $C410 --sources-npz $MLSAE --rank 32 --n-train 600 --epochs 360 \
  --reg-grid 0.1 0.3 1 3
clt clt-410-r16 $C410 --sources-npz $MLSAE --rank 16
clt clt-410-pl128 $C410 --sources-npz $MLSAE --rank 128 --models per_layer
clt clt-410-r64 $C410 --sources-npz $MLSAE --rank 64
clt clt-p160 $C160 --sources-npz $M160 --rank 32

# --- rebuild the other stores, gate them on the recorded bias, refit ---
gate() {  # <name> <config> <sources> <recorded gate3 run>
  step "gate-$1" tables/solver_budget.json "$2" scripts/v11_solver_budget.py --sources-npz "$3" \
    --arms base_r32 --no-solve --gate base_r32="$(recorded_r2 "$4")" --gate-tol 2e-3 "${TOY[@]}"
}
if [ ! -f $D70/residual_stream.h5 ]; then
  step p70-dataset tables/stats.json $C70 scripts/build_dataset.py
  step p70-top1000 tables/stats.json $C70 scripts/v11_top_confidence.py
  step p70-collect tables/collect_stats.json $C70 scripts/collect_activations.py
fi
R70=runs/2026-06-24-ph3-gate3-70md
step gate-p70 tables/gate3_pareto.json $C70 scripts/gate3_pareto.py --sae-repo $SAE70 \
  --variants baseline --lambdas 1 "${TOYG[@]}"
echo "    gate-p70: recorded per-layer rank-32 R² $(recorded_r2 $R70)" | tee -a "$LOG"
for s in 0 1 2; do
  step p70-s$s tables/gate3_pareto.json $C70 scripts/gate3_pareto.py --sae-repo $SAE70 \
    --bias fitted --lambdas 1 --seed $s "${TOYG[@]}"
  step p70-r64-s$s tables/gate3_pareto.json $C70 scripts/gate3_pareto.py --sae-repo $SAE70 \
    --bias fitted --lambdas 1 --seed $s --rank 64 --variants baseline "${TOYG[@]}"
done
clt clt-p70 $C70 --sae-repo $SAE70 --rank 32

if [ ! -f $DG/residual_stream.h5 ]; then
  step gpt2-dataset tables/stats.json $CG scripts/build_dataset.py
  step gpt2-collect tables/collect_stats.json $CG scripts/collect_activations.py
fi
[ -f $DG/sources_resjb.npz ] || step gpt2-sources tables/sources_mlsae.json $CG \
  scripts/build_410m_sources.py --suite resjb
gate gpt2 $CG $DG/sources_resjb.npz runs/2026-06-25-xm-gpt2-gate3
for s in 0 1 2; do fit gpt2-s$s $CG $DG/sources_resjb.npz --seed $s --no-solve; done
clt clt-gpt2 $CG --sources-npz $DG/sources_resjb.npz --rank 32

if [ ! -f $DQ/residual_stream.h5 ]; then
  step qwen-dataset tables/stats.json $CQ scripts/build_dataset.py
  step qwen-collect tables/collect_stats.json $CQ scripts/collect_activations.py
fi
[ -f $DQ/sources_qwen.npz ] || step qwen-sources tables/sources_mlsae.json $CQ \
  scripts/build_410m_sources.py --suite qwen --max-layers 12
gate qwen $CQ $DQ/sources_qwen.npz runs/2026-06-28-xm-qwen-gate3
for s in 0 1 2; do fit qwen-s$s $CQ $DQ/sources_qwen.npz --seed $s --no-solve; done
clt clt-qwen $CQ --sources-npz $DQ/sources_qwen.npz --rank 32

# --- J4 on GPT-2-small: its own L1 dictionaries, trained and untrained network ---
[ -f $DGU/residual_stream.h5 ] || step gpt2-untrained tables/t4_collect_stats.json $CG \
  scripts/phase4_t4_untrained.py --source factual
for net in gpt2 gpt2-untrained; do
  src=data/$net/sources_trained_l1.npz
  [ "${#TOYS[@]}" -gt 0 ] && src=data/$net/smoke_sources_trained_l1.npz
  [ -f $src ] || step train-l1-$net tables/sources_trained_l1.json $CG \
    scripts/train_410m_saes.py --mode l1 --l1-coeff 0.5 --h5 data/$net/residual_stream.h5 \
    --out-npz $src "${TOYS[@]}"
  for lam in 1 0.3 3 10; do
    arms=(ssm_r32 base_r32); [ $lam = 1 ] && arms+=(base_r64)
    fit $net-l1-lam$lam $CG $src --h5 data/$net/residual_stream.h5 --lambda-l1 $lam \
      --arms "${arms[@]}" --no-solve
  done
done
step summary tables/fitted_bias_summary.json $C410 scripts/v11_fitted_bias_summary.py --runs "$(rundir "")"
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
