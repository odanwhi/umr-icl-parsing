#!/usr/bin/env bash
# Rescore the shared-task Smatch++ analyses after the gold reader started applying the two source-format fixes
# (13 gold graphs: cs 9, en 2, it 2). Run from github-release/. Old results are kept in analysis/_before_gold_repair/.
set -euo pipefail
PY="${PYTHON:-python3}"
A=experiments/analysis
S=experiments/shared_task
mkdir -p $A/_before_gold_repair
for f in $A/FINE_GRAINED.json $A/per_sentence_shared.jsonl $A/SHARED_STATS.json $A/FIGURE_DATA.json \
         $S/RESULT.json $S/RESULT_systems.json; do
  [ -f "$f" ] && cp "$f" $A/_before_gold_repair/
done
mkdir -p outputs/api_opus55/shared_task_runs/r1_all
cp outputs/api_opus55/shared_task/{arp,nv,zh,en}_raw.jsonl outputs/api_opus55/shared_task_runs/r1/{cs,la,it}_raw.jsonl \
   outputs/api_opus55/shared_task_runs/r1_all/
$PY $S/compare.py
$PY $S/compare_systems.py opus=outputs/api_opus55/shared_task \
  qwen=outputs/open_qwen/shared_task/r1,outputs/open_qwen/shared_task/r2,outputs/open_qwen/shared_task/r3 \
  deepseek=outputs/open_deepseek/shared_task/r1,outputs/open_deepseek/shared_task/r2,outputs/open_deepseek/shared_task/r3
$PY $A/fine_grained.py opus=outputs/api_opus55/shared_task_runs/r1_all haiku=outputs/api_haiku55/shared_task/r1 \
  deepseek=outputs/open_deepseek/shared_task/r1,outputs/open_deepseek/shared_task/r2,outputs/open_deepseek/shared_task/r3 \
  qwen=outputs/open_qwen/shared_task/r1,outputs/open_qwen/shared_task/r2,outputs/open_qwen/shared_task/r3 \
  opus_clean=outputs/api_opus55/shared_task_clean/r1
$PY $A/shared_stats.py
echo DONE
