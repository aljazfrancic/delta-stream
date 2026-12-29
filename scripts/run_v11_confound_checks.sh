#!/usr/bin/env bash
# v1.1 checks N–X (runs/v11-confound-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-28 scripts/run_v11_confound_checks.sh gpu|cpu    # finished steps are skipped
#
# Two lanes that can run side by side: "gpu" (one job at a time on the 3 GB card) and "cpu".
# The summary step reads whatever exists; run it once more when both lanes are done:
#   uv run python scripts/v11_confound_summary.py --date 2026-12-28 --out runs/2026-12-28-v11h-summary
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LANE="${1:?gpu or cpu}"
DATE="${V11_DATE:-$(date +%F)}"
FIT=2026-12-22                                    # date of the fitted-bias runs read here
LOG=runs/v11-confound-$LANE.log
C410=configs/pythia-410m-deduped.yaml; D410=data/pythia-410m-deduped
MLSAE=$D410/v11c/sources_mlsae.npz; L1=$D410/v11/sources_trained_l1_s0.npz
UN=data/pythia-410m-deduped-untrained/residual_stream.h5
UN1=data/pythia-410m-deduped-untrained-seed1/residual_stream.h5
Q=data/Qwen/Qwen2-0.5B; P160=data/pythia-160m-deduped; P70=data/pythia-70m-deduped
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out="runs/${DATE}-v11h-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
fit() {  # <name> <sources> <options>   re-inference protocol, exact bias
  local name="$1" src="$2"; shift 2
  step "$name" tables/solver_budget.json $C410 scripts/v11_solver_budget.py --bias fitted \
    --no-solve --sources-npz "$src" "$@"
}
clt() {  # <name> <config> <options>    frozen-source protocol, as in check J
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs 180 "$@"
}

if [ "$LANE" = gpu ]; then
  # N: the state path without its own output dimensions; data without cross-layer structure
  for s in 0 1 2; do fit tied-mlsae-s$s $MLSAE --arms ssm_r32_tied --seed $s; done
  fit tied-l1-s0 $L1 --arms ssm_r32_tied
  # diverged on 2026-12-29; repeated by run_v11_scrambled_rerun.sh (memo, Addendum B)
  # fit scrambled-mlsae $MLSAE --arms ssm_r32 base_r32 --scramble-depths
  fit scrambled-l1 $L1 --arms ssm_r32 base_r32 --scramble-depths
  clt frozen-tied $C410 --sources-npz $MLSAE --rank 32 --models ssm_tied --reg-grid 0.3 1 3 10
  # O: latents with each other's decoders
  for d in mlsae l1; do
    [ $d = l1 ] && src=$L1 || src=$MLSAE
    step shuffled-$d tables/shuffled_latents.json $C410 scripts/v11_shuffled_latents.py \
      --fit-dir runs/$FIT-v11e-$d-s0 --sources-npz $src --lambdas 1 3 10 30
  done
  # P: the reconstruction gaps on templates neither arm was fit on
  fit tmplsplit-mlsae $MLSAE --split-by relation_template
  fit tmplsplit-l1 $L1 --split-by relation_template
  # Q: the decomposition on another class, intercept refit
  step crossclass tables/crossclass.json $C410 scripts/phase4_crossclass.py \
    --sources-npz $MLSAE --rank 32 --lambda-l1 1.0 --outer-iters 10 --bias fitted --refit-bias 4
  # T: what the causal screen could have seen
  step reach-mlsae tables/causal_reach.json $C410 scripts/v11_causal_reach.py --sae mlsae \
    --causal-dir runs/$FIT-v11f-causal-mlsae --sources-npz $MLSAE
  step reach-l1 tables/causal_reach.json $C410 scripts/v11_causal_reach.py --sae trained \
    --causal-dir runs/$FIT-v11f-causal-l1 --sources-npz $L1 --weights ${L1%.npz}.weights.pkl
  # X: the transcoder's lead over refits, then a per-layer decoder of its size
  for s in 1 2; do
    r="--rank 32 --models ssm clt_full --init-seed $s"
    clt clt-p70-i$s configs/pythia-70m.yaml --sae-repo EleutherAI/sae-pythia-70m-deduped-32k \
      $r --reg-grid 1
    clt clt-p160-i$s configs/pythia-160m-deduped.yaml --sources-npz $P160/v11c/sources_mlsae.npz \
      $r --reg-grid 1 3
    clt clt-gpt2-i$s configs/gpt2-small.yaml --sources-npz data/gpt2/sources_resjb.npz \
      $r --reg-grid 3
    clt clt-qwen-i$s configs/qwen2-0.5b.yaml --sources-npz $Q/sources_qwen.npz $r --reg-grid 0.3 3
    clt clt-410-i$s $C410 --sources-npz $MLSAE $r --reg-grid 1
  done
  clt per-layer-r312 $C410 --sources-npz $MLSAE --rank 312 --models per_layer \
    --reg-grid 0.3 1 3 10
else
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${V11_THREADS:-5}"
  T410=$D410/filtered_triples.parquet
  step output-dimension tables/output_dimension.json $C410 scripts/v11_output_dimension.py \
    --stores p410=$D410/residual_stream.h5 p410-untrained=$UN p410-untrained-s1=$UN1 \
      p160=$P160/residual_stream.h5 p70=$P70/residual_stream.h5 gpt2=data/gpt2/residual_stream.h5 \
      gpt2-untrained=data/gpt2-untrained/residual_stream.h5 qwen=$Q/residual_stream.h5:12 \
    --with-layer0 gpt2 gpt2-untrained --ridge p410
  tmpl() {  # <name> <store> <prompt table>
    step "template-$1" tables/template_confound.json $C410 scripts/v11_template_confound.py \
      --h5 "$2" --triples "$3"
  }
  tmpl p410 $D410/residual_stream.h5 $T410
  tmpl p410-untrained $UN $T410
  tmpl p410-untrained-s1 $UN1 $T410
  tmpl gpt2 data/gpt2/residual_stream.h5 data/gpt2/filtered_triples.parquet
  tmpl gpt2-untrained data/gpt2-untrained/residual_stream.h5 data/gpt2/filtered_triples.parquet
  tmpl p160 $P160/residual_stream.h5 $P160/filtered_triples.parquet
  tmpl p70 $P70/residual_stream.h5 $P70/filtered_triples.parquet
  tmpl qwen $Q/residual_stream.h5 $Q/filtered_triples.parquet
  step sharing tables/kernel_sharing.json $C410 scripts/v11_kernel_sharing.py \
    --h5 $D410/residual_stream.h5 --triples $T410
  step granger-reference tables/granger_reference.json $C410 scripts/v11_granger_reference.py \
    --triples $T410 --stores trained=$D410/residual_stream.h5 untrained-s0=$UN untrained-s1=$UN1
  for d in l1 mlsae; do
    step probe-templates-$d tables/probe_templates.json $C410 scripts/v11_probe_templates.py \
      --checkpoint-dir runs/$FIT-v11f-checkpoint-$d --causal-dir runs/$FIT-v11f-codes-$d \
      --triples $T410
  done
fi
echo "=== $(date -Is)  FINISHED $LANE" | tee -a "$LOG"
