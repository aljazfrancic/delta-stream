#!/usr/bin/env bash
# v1.1 check II (runs/v11-step-checks/memo.md, criteria committed before any run).
#
#   V11_DATE=2027-01-01 scripts/run_v11_step_checks.sh              # finished steps are skipped
#
# Every saved fit of the re-inference protocol is scored again with one stated step rule, on the
# GPU and one job at a time: about an hour for the three rules, three for the solved codes of
# Pythia-410m's fits behind Table 4, an hour and a half for the fits that had no checkpoint
# (Pythia-70m, the class transfer), and half an hour for the fit over the trained TopK dictionary
# whose training codes are solved far further (400 steps per update).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DATE="${V11_DATE:-$(date +%F)}"; TAG="${V11_TAG:-v11s}"
LOG=runs/$TAG-steps.log
C410=configs/pythia-410m-deduped.yaml; C70=configs/pythia-70m.yaml; CG=configs/gpt2-small.yaml
S70=data/pythia-70m-deduped/$TAG/sources_eleuther.npz
failed=runs/$TAG-steps.failed; rm -f "$failed"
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
E=runs/2026-12-22-v11e; H=runs/2026-12-29-v11h; Y=runs/2026-12-29-v11i
Z=runs/2026-12-30-v11j; N=runs/2026-12-31-v11n
score() {  # <name> <config> <families...>: the three step rules, or the solved codes
  local name="$1" config="$2"; shift 2
  if [ "$MODE" = solved ]; then set -- "$@" --codes solved; fi
  step "$MODE-$name" tables/step_rule.json "$config" scripts/v11_step_rule.py "$@"
}
all_fits() {
  score 410-mlsae $C410 \
    --family mlsae $E-mlsae-s{0,1,2} $H-fixedsplit-mlsae-s{1,2} $H-tied-mlsae-s{0,1,2} \
      $E-mlsae-objsplit $H-tmplsplit-mlsae $H-scrambled-mlsae-best{,-i1} $H-real-mlsae-it6 \
      $H-real-mlsae-i1-it5 $E-mlsae-12l \
    --family mlsae-long $E-mlsae-long --family mlsae-0.3 $E-mlsae-lam0.3 \
    --family mlsae-3 $E-mlsae-lam3 --family mlsae-10 $E-mlsae-lam10 \
    --family mlsae-30 $E-mlsae-lam30
  score 410-l1 $C410 \
    --family l1 $E-l1-s0 $H-tied-l1-s0 $N-l1-unseen-s0 $H-tmplsplit-l1 $H-scrambled-l1 \
      $Y-scrambled-tied-l1 $Y-planted-l1 $Z-plant-l1-{0-05,32-15} \
    --family l1-long $E-l1-long --family l1-0.3 $E-l1-lam0.3 --family l1-3 $E-l1-lam3 \
    --family l1-10 $E-l1-lam10
  score 410-topk $C410 --family topk $E-topk-s0 $Z-plant-topk-{none,0-15,32-15}
  score 410-untrained $C410 --family untrained $E-untrained-l1 \
    --family untrained-0.3 $E-untrained-l1-lam0.3 --family untrained-3 $E-untrained-l1-lam3 \
    --family untrained-10 $E-untrained-l1-lam10
  score p160 configs/pythia-160m-deduped.yaml --family p160 $E-p160-s{0,1,2}
  score gpt2 $CG --family gpt2 $E-gpt2-s{0,1,2}
  score gpt2-l1 $CG --family gpt2-l1 $E-gpt2-l1-lam1 --family gpt2-l1-0.3 $E-gpt2-l1-lam0.3 \
    --family gpt2-l1-3 $E-gpt2-l1-lam3 --family gpt2-l1-10 $E-gpt2-l1-lam10
  score gpt2-untrained $CG --family gpt2-untrained $E-gpt2-untrained-l1-lam1 \
    --family gpt2-untrained-0.3 $E-gpt2-untrained-l1-lam0.3 \
    --family gpt2-untrained-3 $E-gpt2-untrained-l1-lam3 \
    --family gpt2-untrained-10 $E-gpt2-untrained-l1-lam10
  score qwen configs/qwen2-0.5b.yaml --family qwen $E-qwen-s{0,1,2}
  score p70 $C70 --family p70 runs/$DATE-$TAG-fit-p70-s{0,1,2}
}

solved_fits() {  # Pythia-410m's fits behind Table 4; mlsae-s0 and l1-s0 are on record
  MODE=solved
  score 410-l1 $C410 --family l1 $N-l1-unseen-s0 $H-tmplsplit-l1 --family l1-long $E-l1-long
  score 410-topk $C410 --family topk $E-topk-s0
  score 410-untrained $C410 --family untrained $E-untrained-l1
  score 410-mlsae $C410 --family mlsae $E-mlsae-s{1,2} $H-fixedsplit-mlsae-s{1,2} \
    $E-mlsae-objsplit $H-tmplsplit-mlsae --family mlsae-long $E-mlsae-long
  score 410-tied $C410 --family mlsae $H-tied-mlsae-s{0,1,2} --family l1 $H-tied-l1-s0
}

# --- fits that had no checkpoint; each has to repeat its recorded scores ------------------------
step sources-p70 tables/sources_mlsae.json $C70 scripts/build_410m_sources.py --suite eleuther \
  --out-npz $S70
recorded() { uv run python -c "
import json, sys
r = json.load(open(sys.argv[1] + '/tables/gate3_pareto.json'))['rows']
print({x['variant']: x['test_r2'] for x in r}[sys.argv[2]])" "$1" "$2"; }
for s in 0 1 2; do
  step fit-p70-s$s tables/solver_budget.json $C70 scripts/v11_solver_budget.py --seed $s \
    --bias fitted --no-solve --sources-npz $S70 --gate ssm_r32="$(recorded $E-p70-s$s ssm)" \
    base_r32="$(recorded $E-p70-s$s baseline)" base_r64="$(recorded $E-p70-r64-s$s baseline)"
done
MODE=step; all_fits
for d in mlsae:4096 l1:8192; do
  src=$([ "${d%:*}" = l1 ] && echo v11/sources_trained_l1_s0 || echo v11c/sources_mlsae)
  for rule in exact "${d#*:}"; do
    step "shuffled-${d%:*}$([ "$rule" = exact ] || echo -common)" tables/shuffled_latents.json \
      $C410 scripts/v11_shuffled_latents.py --fit-dir $E-${d%:*}-s0 \
      --sources-npz data/pythia-410m-deduped/$src.npz --step "$rule"
  done
done
step crossclass tables/crossclass.json $C410 scripts/phase4_crossclass.py --rank 32 \
  --sources-npz data/pythia-410m-deduped/v11c/sources_mlsae.npz --lambda-l1 1.0 \
  --outer-iters 10 --bias fitted --refit-bias 4 --steps exact 4096
solved_fits
step topk-deep tables/solver_budget.json $C410 scripts/v11_solver_budget.py --bias fitted \
  --sources-npz data/pythia-410m-deduped/v11/sources_trained_topk_s0.npz --fit deep
step summary tables/summary.json $C410 scripts/v11_step_summary.py --runs "$DATE-$TAG-"
[ ! -f "$failed" ]
