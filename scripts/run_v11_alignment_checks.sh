#!/usr/bin/env bash
# v1.1 checks AA1–AA6 (runs/v11-alignment-checks/memo.md, frozen before any run).
#
#   V11_DATE=2026-12-30 scripts/run_v11_alignment_checks.sh gpu|cpu     # finished steps are skipped
#
# Two lanes that can run side by side: the primary model on the GPU, the smaller ones on the CPU
# (its last step waits for one dictionary from the gpu lane). Then, when both are done:
#   uv run python scripts/v11_alignment_summary.py --date 2026-12-30 --out runs/2026-12-30-v11k-summary
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
LANE="${1:?gpu or cpu}"
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11k}"
EPOCHS="${V11_EPOCHS:-180}"; DICT="${V11_DICT_EPOCHS:-}"; CAP="${V11_CAP:-24}"   # smoke: shorter
LOG=runs/$TAG-alignment-$LANE.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
C160=configs/pythia-160m-deduped.yaml; CQ=configs/qwen2-0.5b.yaml
D410=data/pythia-410m-deduped; G=data/gpt2; P160=data/pythia-160m-deduped; Q=data/Qwen/Qwen2-0.5B
MLSAE=$D410/v11c/sources_mlsae.npz; L1=$D410/v11/sources_trained_l1_trainonly.npz
RES=$G/sources_resjb.npz; GL1=$G/sources_trained_l1_trainonly.npz
NEW=$D410/v11/sources_trained_l1_trainonly_split1.npz; GNEW=$G/sources_trained_l1_trainonly_split1.npz
if [ -n "$DICT" ]; then NEW=${NEW%.npz}_smoke.npz; GNEW=${GNEW%.npz}_smoke.npz; fi
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" cfg="$3"; shift 3
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$cfg" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; return 1
  fi
}
clt() {  # <name> <config> <options>    frozen-source protocol, rate to zero (as in Y2, Y3, Z6)
  local name="$1" cfg="$2"; shift 2
  step "$name" tables/baseline_clt.json "$cfg" scripts/phase4_baseline_clt.py --packed \
    --bias fitted --batch-size 64 --epochs "$EPOCHS" --lr-decay "$@"
}
best() {  # <name> <model>: the penalty the validation prompts chose
  uv run python - "runs/${DATE}-$TAG-$1/tables/baseline_clt.json" "$2" <<'P'
import json, sys
print(next(r["lambda_reg"] for r in json.load(open(sys.argv[1]))["rows"] if r["model"] == sys.argv[2]))
P
}
one="--models per_layer_packed"; full="--models clt_full --rank 32"
V="--val-frac 0.15 --refit"; P=--pair-contributions
fits() {  # <net> <config> <first dictionary> <second> <ranks: one two swapped both> <grid>
  local n="$1" c="$2" a="$3" b="$4" r1="$5" r2="$6" rs="$7" rb="$8" grid="$9" s
  # AA3, AA6: the recorded split, penalty chosen on validation prompts (also gates the refits)
  clt clt-$n-s0 $c --sources-npz $a $full $V $P --reg-grid 1 3 10
  clt one-$n-s0 $c --sources-npz $a $one --rank $r1 $V --reg-grid $grid
  clt two-$n-s0 $c --sources-npz $a --extra-sources-npz $b $one --rank $r2 $V --reg-grid $grid
  # AA4: the pair turned round, then both dictionaries for both arms
  clt clt-$n-swap $c --sources-npz $b $full $V --reg-grid 0.3 1 3
  clt one-$n-swap $c --sources-npz $b $one --rank $rs $V --reg-grid 0.3 1 3
  clt clt-$n-both $c --sources-npz $a --extra-sources-npz $b $full $V --reg-grid 1 3 10
  clt one-$n-both $c --sources-npz $a --extra-sources-npz $b $one --rank $rb $V --reg-grid $grid
  # AA3: two more random splits at those penalties
  local lc lo; lc=$(best clt-$n-s0 clt_full); lo=$(best one-$n-s0 per_layer_packed)
  for s in 1 2; do
    clt clt-$n-s$s $c --sources-npz $a $full --seed $s --init-seed 0 --reg-grid $lc
    clt one-$n-s$s $c --sources-npz $a $one --rank $r1 --seed $s --init-seed 0 --reg-grid $lo
  done
}

if [ "$LANE" = gpu ]; then
  E=scripts/v11_path_effects.py; K=tables/path_effects.json
  step effects-p160 $K $C160 $E --h5 $P160/residual_stream.h5 --triples $P160/filtered_triples.parquet \
    --cap $CAP --store-tol 5e-3
  fits 410 $C410 $MLSAE $L1 312 240 405 334 "0.3 1 3"
  # AA1, AA2: two more initialisations of each map (the first ones: this lane and check Z3)
  for s in 1 2; do
    clt pairs-410-clt-i$s $C410 --sources-npz $MLSAE $full $P --init-seed $s --reg-grid 3
    clt pairs-410-ssm-i$s $C410 --sources-npz $MLSAE --models ssm --rank 32 $P --init-seed $s --reg-grid 1
  done
  # AA5: two more template-disjoint splits, at the penalties of the recorded one
  for s in 1 2; do
    T="--split-by relation_template --seed $s --init-seed 0"
    clt tmpl-clt-s$s $C410 --sources-npz $MLSAE $full $T --reg-grid 3
    clt tmpl-one-s$s $C410 --sources-npz $MLSAE $one --rank 312 $T --reg-grid 1
  done
  # AA3: second dictionaries for split 1, trained without its test prompts
  A=scripts/train_410m_saes.py; J=tables/sources_trained_l1.json; O="--mode l1 --l1-coeff 0.5 --exclude-test --seed 1"
  step dict-gpt2-s1 $J $CG $A $O --epochs ${DICT:-2000} --out-npz $GNEW
  touch runs/${DATE}-$TAG-dictionary.done
  step dict-410-s1 $J $C410 $A $O --epochs ${DICT:-1000} --out-npz $NEW
  clt two-410-s1 $C410 --sources-npz $MLSAE --extra-sources-npz $NEW $one --rank 240 \
    --seed 1 --init-seed 0 --reg-grid "$(best two-410-s0 per_layer_packed)"
else
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${V11_THREADS:-3}" OPENBLAS_NUM_THREADS="${V11_THREADS:-3}"
  S=scripts/v11_pair_scores.py; KS=tables/pair_scores.csv
  { fits gpt2 $CG $RES $GL1 168 121 183 164 "1 3 10"
    for s in 1 2; do
      clt pairs-gpt2-i$s $CG --sources-npz $RES --models clt_full ssm --rank 32 $P --init-seed $s --reg-grid 3
    done; } &
  { step effects-qwen tables/path_effects.json $CQ scripts/v11_path_effects.py --max-layers 12 \
      --h5 $Q/residual_stream.h5 --triples $Q/filtered_triples.parquet --cap $CAP --store-tol 2e-2
    for s in 0 1 2; do
      clt pairs-qwen-i$s $CQ --sources-npz $Q/sources_qwen.npz --models clt_full ssm --rank 32 $P \
        --init-seed $s --reg-grid 0.3
    done; } &
  { for s in 0 1 2; do
      clt pairs-p160-clt-i$s $C160 --sources-npz $P160/v11c/sources_mlsae.npz $full $P --init-seed $s --reg-grid 3
      clt pairs-p160-ssm-i$s $C160 --sources-npz $P160/v11c/sources_mlsae.npz --models ssm --rank 32 $P \
        --init-seed $s --reg-grid 1
    done
    step scores-p160 $KS $C160 $S --h5 $P160/residual_stream.h5 --triples $P160/filtered_triples.parquet \
      --jobs 2 --threads 2
    step scores-qwen $KS $CQ $S --h5 $Q/residual_stream.h5 --triples $Q/filtered_triples.parquet \
      --max-layers 12 --jobs 2 --threads 2; } &
  wait
  until [ -f runs/${DATE}-$TAG-dictionary.done ]; do sleep 20; done
  clt two-gpt2-s1 $CG --sources-npz $RES --extra-sources-npz $GNEW $one --rank 121 \
    --seed 1 --init-seed 0 --reg-grid "$(best two-gpt2-s0 per_layer_packed)"
fi
echo "=== $(date -Is)  FINISHED $LANE" | tee -a "$LOG"
