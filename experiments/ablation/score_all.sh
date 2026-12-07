#!/usr/bin/env bash
# Score every ablation run (same options as launch.sh), then write ABLATION_SUMMARY.json.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT/code"
D="${UMR_DATA_DIR:-$REPO_ROOT/data}/dataset_native"
LOW="arapaho kukama navajo sanapana"; TRANS="arapaho kukama navajo"
FAILED=0
sc() {  # sc <outdir> <lang> [options...]
  local out=$1 lang=$2; shift 2
  local tests=all; [ "$lang" = english ] && tests=paper
  if ! python eval_docexcluded.py score --lang "$lang" --tests $tests --gold native --data-dir "$D" \
    --output-dir "../outputs/$out" "$@"; then
    echo "ERROR: failed scoring $out $lang $*" >&2
    FAILED=1
  fi
}
for L in english $LOW; do sc api_opus55/ablation_k $L --k 1; sc api_opus55/ablation_k $L --k 3; done
N="--limit 100"
for L in english $LOW; do sc api_opus55/ablation_k $L --k 5 $N; done
for L in $TRANS; do sc api_opus55/ablation_retriever $L --key translation $N; done
for L in english $LOW; do sc api_opus55/ablation_retriever $L --encoder bm25 --key native $N; done
for f in 0.1 0.25; do for L in english $LOW; do sc api_opus55/ablation_pool $L --pool-frac $f $N; done; done
for L in $LOW; do sc api_opus55/ablation_xling $L --xling $N; done
for L in english $LOW; do sc api_opus55/effort_low_sample $L $N; done
for L in english $LOW; do sc api_sonnet55/main_sample $L $N; done
cd "$REPO_ROOT" && python experiments/ablation/summarize.py
exit $FAILED
