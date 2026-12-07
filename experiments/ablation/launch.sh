#!/usr/bin/env bash
# Extended experiments within a $50 budget (Claude API, Message Batches at half price).
# Ablations on UMR 2.0 use a fixed seeded sample of 100 test sentences per language (--limit 100; the same
# sentences in every condition), compared pairwise with the main runs on those sentences.
# Submit: launch.sh <stage>.  Collect (waits for each batch): NOWAIT= launch.sh <stage>. Every command resumes.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT/code"
export HF_HOME="${HF_HOME:-$REPO_ROOT/.hf-cache}"
D="${UMR_DATA_DIR:-$REPO_ROOT/data}/dataset_native"
LOW="arapaho kukama navajo sanapana"; TRANS="arapaho kukama navajo"
O=claude-opus-5-5; S=claude-sonnet-5-5; H=claude-haiku-5-5
gen() {  # gen <outdir> <lang> [options...]
  local out=$1 lang=$2; shift 2
  local tests=all; [ "$lang" = english ] && tests=paper
  python eval_docexcluded.py generate --lang "$lang" --tests $tests --gold native --data-dir $D \
    --backend anthropic --batch ${NOWAIT---no-wait} --output-dir ../outputs/$out "$@" 2>&1 | grep -v -e Loading -e Warning
}
STAGE=${1:-1}
if [ "$STAGE" = 1 ]; then
  # number of examples, all sentences (k=1 and k=3 for three languages were submitted first)
  for L in english $LOW; do gen api_opus55/ablation_k $L --model $O --k 1; gen api_opus55/ablation_k $L --model $O --k 3; done
  cd ..
  st() { python experiments/shared_task/run_api.py --batch ${NOWAIT---no-wait} "$@" 2>&1 | grep -v -e Loading -e Warning; }
  st --out api_opus55/shared_task_runs --run 1 cs la it                 # remaining shared-task languages
  st --out api_opus55/shared_task_clean --run 1 --pool clean en          # English, clean training files only
  st --out api_haiku55/shared_task --run 1 --model $H arp nv zh en cs la it
fi
if [ "$STAGE" = 2 ]; then
  N="--limit 100"
  for L in english $LOW; do gen api_opus55/ablation_k $L --model $O --k 5 $N; done
  for L in $TRANS; do gen api_opus55/ablation_retriever $L --model $O --key translation $N; done
  for L in english $LOW; do gen api_opus55/ablation_retriever $L --model $O --encoder bm25 --key native $N; done
  for f in 0.1 0.25; do for L in english $LOW; do gen api_opus55/ablation_pool $L --model $O --pool-frac $f $N; done; done
  for L in $LOW; do gen api_opus55/ablation_xling $L --model $O --xling $N; done
  for L in english $LOW; do gen api_opus55/effort_low_sample $L --model $O --effort low $N; done
  for L in english $LOW; do gen api_sonnet55/main_sample $L --model $S $N; done
fi
