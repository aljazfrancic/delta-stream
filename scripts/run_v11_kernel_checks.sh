#!/usr/bin/env bash
# v1.1 check HH (runs/v11-kernel-checks/memo.md, criteria committed before any run).
#
#   V11_DATE=2026-12-31 scripts/run_v11_kernel_checks.sh              # finished steps are skipped
#
# First the three stores that are not kept on disk are collected again (GPU, three minutes and the
# lag grid of the context control), then everything on the CPU in three lanes, about two hours.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11r}"
LOG=runs/$TAG-kernels.log
C410=configs/pythia-410m-deduped.yaml; CG=configs/gpt2-small.yaml
D=data/pythia-410m-deduped; U=$D-untrained; T=filtered_triples.parquet
failed=runs/$TAG-kernels.failed; rm -f "$failed"
step() {  # <name> <done file> <config> <script> <args...>
  local name="$1" done_file="$2" config="$3"; shift 3
  local out="runs/${DATE}-$TAG-$name"
  if [ -f "$out/$done_file" ]; then echo "=== skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "=== $(date -Is)  START $name" | tee -a "$LOG"
  if uv run python "$@" --config "$config" --out "$out" >"$LOG.$name" 2>&1; then
    echo "=== $(date -Is)  DONE  $name" | tee -a "$LOG"
  else
    echo "=== $(date -Is)  FAIL  $name (see $LOG.$name)" | tee -a "$LOG"; touch "$failed"; return 1
  fi
}
kernels() {  # <name> <config> <store dir> <prompt table or none> [more]
  local name="$1" config="$2" store="$3" table="$4"; shift 4
  local triples=(); [ "$table" = none ] || triples=(--triples "$table")
  step "kernels-$name" tables/layer_kernels.json "$config" scripts/v11_layer_kernels.py \
    --h5 "$store/residual_stream.h5" "${triples[@]}" "$@"
}
transfer() { local name="$1" part="$2"; shift 2
  step "$name" "tables/$part.json" $C410 scripts/v11_layer_transfers.py "$part" --triples $D/$T "$@"; }

step collect-generic tables/collect_general_stats.json $C410 scripts/collect_general_text.py
step collect-generic-untrained tables/t4_collect_stats.json $C410 scripts/phase4_t4_untrained.py --source generic
step context tables/step5_context_stats.json $C410 scripts/step5_context_null.py --save-stores $D-context

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
{ kernels 410 $C410 $D $D/$T
  kernels gpt2 $CG data/gpt2 data/gpt2/$T
  kernels gpt2-untrained $CG data/gpt2-untrained data/gpt2/$T
  kernels generic $C410 $D-general none
  kernels generic-untrained $C410 $U-general none
  transfer networks networks --h5 $D/residual_stream.h5 \
    --untrained $U/residual_stream.h5 $U-seed1/residual_stream.h5; } &
{ kernels 410-untrained $C410 $U $D/$T
  kernels p160 configs/pythia-160m-deduped.yaml data/pythia-160m-deduped data/pythia-160m-deduped/$T
  kernels p70 configs/pythia-70m.yaml data/pythia-70m-deduped data/pythia-70m-deduped/$T
  kernels wrapped $C410 $D-context/wrapped $D-context/wrapped/$T --basic
  kernels perturbed $C410 $D-context/perturbed $D-context/perturbed/$T --basic
  transfer positions-trained positions --multipos $D/residual_stream_multipos.h5
  transfer positions-untrained positions --multipos $U/residual_stream_multipos.h5
  transfer classes classes --h5 $D/residual_stream.h5; } &
{ kernels 410-untrained-s1 $C410 $U-seed1 $D/$T
  kernels qwen configs/qwen2-0.5b.yaml data/Qwen/Qwen2-0.5B data/Qwen/Qwen2-0.5B/$T
  for w in mlp attn; do
    kernels $w $C410 $D-${w}stream $D/$T --basic --strip 0
    kernels $w-untrained $C410 $U-${w}stream $D/$T --basic --strip 0
  done; } &
wait
step sanity tables/sanity_references.json $C410 scripts/v11_sanity_references.py --triples $D/$T \
  --checkpoint-dir runs/2026-12-22-v11f-checkpoint-mlsae --codes $D/v11c/sources_mlsae.npz
[ -f "$failed" ] || step summary tables/summary.json $C410 scripts/v11_kernel_summary.py --date "$DATE" --tag "$TAG"
if [ -f "$failed" ]; then echo "=== $(date -Is)  FINISHED with failures" | tee -a "$LOG"; exit 1; fi
echo "=== $(date -Is)  FINISHED" | tee -a "$LOG"
