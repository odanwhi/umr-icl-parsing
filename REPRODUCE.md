# Reproducing Every Experiment in the Paper

This guide lists the exact commands, model checkpoints, API routes, costs, and solver settings needed to reproduce every table and figure in:

> **In-Context UMR Parsing with Retrieved Examples: A Comparison with Fine-Tuned Parsers and a Second Annotator**

All paths resolve through `code/paths.py`. By default, upstream data live under `./data/raw/` and built datasets under `./data/dataset_native/`. To point at an existing directory elsewhere, export `UMR_DATA_DIR=/path/to/data`.

## 1. Environment & Solver Pin

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-score.txt
```

- **ILP solver pin (`cbcbox==2.935`):** Aggregate Smatch++ scores do not depend on the CBC build, but per-category F1 counts in `experiments/analysis/fine_grained.py` do when multiple variable mappings tie for optimal F1. Pinning `cbcbox==2.935` reproduces the fine-grained table exactly (`requirements-lock.txt` records the complete package set).
- **Perl 5:** Required only for the official UMR scorer (`compare_umr.pl`, `micro_average.pl`).
- **API keys (only if re-running LLM generation):** Copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY` and `OPENROUTER_API_KEY`.

## 2. Prepare Upstream Data

Download UMR 2.0, UMR 2.2, and `umrtools` as described in [`data/README.md`](data/README.md), then run:

```bash
bash scripts/prepare_data.sh
```

This builds `data/dataset_native/` strictly from the official UMR 2.0 release (using `data/english_manifest.jsonl`, which stores only the `(source_file, sent_id)` list of the 3,025 English sentences, and applying the two source-format repairs for missing slash space and trailing alignment comments to gold/example graphs, never to parser outputs) and generates the Chinese twice-annotated split under `experiments/human_zh/`.

## 3. Model Settings and Routes

| Model | Model ID / Route | Settings |
|---|---|---|
| Claude Opus 5.5 | `claude-opus-5-5` (Claude API / Message Batches) or `anthropic/claude-opus-5.5` (OpenRouter→Anthropic, no fallbacks) | reasoning effort `medium`; no temperature; max 16,000 output tokens |
| Claude Sonnet 5.5 | `claude-sonnet-5-5` (Claude API, Message Batches) | same as Claude Opus 5.5 (design choices) |
| Claude Haiku 5.5 | `claude-haiku-5-5` (Claude API, Message Batches) | same as Claude Opus 5.5 |
| DeepSeek-V4.1-Flash | `deepseek/deepseek-v4.1-flash-1017` (OpenRouter) | parsing: temperature 0, effort `medium`; alignment: temperature 0, reasoning disabled |
| Qwen3-235B-A22B-Instruct-2507 | `qwen/qwen3-235b-a22b-2507` (OpenRouter) | temperature 0 (UMR 2.0: no system prompt, max 4,000 output tokens) |

Five Claude API requests that failed when credit ran out (1 Navajo random, 1 Arapaho no-translation, 1 Kukama no-translation, 2 English unfiltered-release) were completed through OpenRouter→Anthropic with identical prompt and effort.

## 4. Zero-Cost Verification from Released Outputs

To verify all headline tables from the released parser outputs with **zero API calls**:

```bash
python3 scripts/verify_all_tables.py                 # full Smatch++ & table verification
python3 scripts/verify_all_tables.py --run-official  # also runs Perl official juːmæʧ rescoring (--reuse-alignments)
```

To also rescore the official `juːmæʧ` main metric using the released `align_out.jsonl` files (zero aligner API calls):

```bash
# Example: Opus on arp, nv, zh, en
python3 experiments/shared_task/official_eval.py \
  outputs/api_opus55/shared_task/arp_raw.jsonl,outputs/api_opus55/shared_task/nv_raw.jsonl,outputs/api_opus55/shared_task/zh_raw.jsonl,outputs/api_opus55/shared_task/en_raw.jsonl \
  opus55 --reuse-alignments

# Example: Opus on cs, la, it
UMR_LANGS="cs la it" python3 experiments/shared_task/official_eval.py \
  outputs/api_opus55/shared_task_runs/r1/cs_raw.jsonl,outputs/api_opus55/shared_task_runs/r1/la_raw.jsonl,outputs/api_opus55/shared_task_runs/r1/it_raw.jsonl \
  opus55_new3 --reuse-alignments
```

## 5. Full Regeneration Commands (With LLM Calls)

### Shared-Task Comparison (7 Languages)

```bash
python3 experiments/shared_task/run.py arp nv zh en
python3 experiments/shared_task/run_api.py --batch --out api_opus55/shared_task_runs --run 1 cs la it
python3 experiments/shared_task/run_api.py --batch --out api_opus55/shared_task_clean --run 1 --pool clean en cs
python3 experiments/shared_task/run_api.py --batch --out api_haiku55/shared_task --run 1 --model claude-haiku-5-5 arp nv zh en cs la it

for r in 1 2 3; do
  python3 experiments/shared_task/run_open.py qwen/qwen3-235b-a22b-2507 qwen $r arp nv zh en
  python3 experiments/shared_task/run_open.py deepseek/deepseek-v4.1-flash-1017 deepseek $r arp nv zh en
  python3 experiments/shared_task/run_api.py --backend openrouter --model deepseek/deepseek-v4.1-flash-1017 --out open_deepseek/shared_task --run $r cs la it
  python3 experiments/shared_task/run_api.py --backend openrouter --model qwen/qwen3-235b-a22b-2507 --out open_qwen/shared_task --run $r cs la it
done
```

### Five UMR 2.0 Languages and SETUP

```bash
D="${UMR_DATA_DIR:-$PWD/data}/dataset_native"
for L in arapaho kukama navajo sanapana; do
  python3 code/eval_docexcluded.py generate --lang $L --tests all --gold native --data-dir "$D" \
    --backend anthropic --model claude-opus-5-5 --effort medium --repeats 3 --output-dir outputs/api_opus55/main
done
python3 code/eval_docexcluded.py generate --lang english --tests paper --gold native --data-dir "$D" \
  --backend anthropic --model claude-opus-5-5 --effort medium --repeats 3 --output-dir outputs/api_opus55/main
# Comparison conditions: add --examples random | --no-translation | --k 0
# Zero-cost SETUP paired-bootstrap verification from released per-sentence scores:
python3 code/score_setup_native.py --from-saved-scores
# Live SETUP rescoring (after running the released BiBL checkpoint to outputs/setup/setup_stage1_preds.jsonl):
python3 code/score_setup_native.py
```

**Reproducing SETUP predictions from scratch:** Clone `https://github.com/ACNLPlab/UMR_Parsing` (`BiBL/`), download the released BiBL checkpoint (Google Drive id `1eoxzvzaRXxgC79mCXmb_W6sfcCYFKZyo`, md5 prefix `cc83a829de30a6a0`, base model `facebook/bart-large`), run in a Python 3.8 + `torch==1.10.0` + `transformers==2.11.0` environment with `python bin/predict_amrs.py --beam-size 3 --batch-size 100 --penman-linearization --use-pointer-tokens`, and save the 300 test predictions as `outputs/setup/setup_stage1_preds.jsonl` (`{"i", "sentence", "pred_stage1"}`). Because raw SETUP outputs are not redistributed here, `outputs/setup/setup_per_sentence_scores.json` ships the 300 numeric per-sentence Smatch++ scores so the 3-run paired bootstrap (`76.9` vs `73.9`, `−2.9`, `p = 0.0024`) can be verified at zero cost.

### Chinese Second Annotator

```bash
python3 experiments/human_zh/prepare.py
for D in a b; do
  python3 code/eval_docexcluded.py generate --lang chinese --gold native --data-dir experiments/human_zh/data_$D \
    --indices experiments/human_zh/indices_$D.json --backend openrouter-anthropic --model anthropic/claude-opus-5.5 \
    --effort medium --repeats 3 --output-dir outputs/api_opus55/human_zh_$D
done
python3 experiments/human_zh/compare.py
```

### Design Choices (Ablations)

```bash
bash experiments/ablation/launch.sh 1
bash experiments/ablation/launch.sh 2
bash experiments/ablation/score_all.sh
python3 experiments/ablation/summarize.py
```

### English Annotation Style (UMR-Style vs. Whole Pool)

```bash
python3 code/eval_docexcluded.py generate --lang english --gold native --data-dir "${UMR_DATA_DIR:-$PWD/data}/dataset_native" \
  --indices experiments/human_alt/alt_indices.json --backend openrouter-anthropic --model anthropic/claude-opus-5.5 \
  --effort medium --repeats 3 --output-dir outputs/api_opus55/human_alt
python3 experiments/human_alt/umr_style_examples.py
python3 experiments/human_alt/compare.py
```

### Fine-Grained Analysis & Figures

```bash
python3 experiments/analysis/fine_grained.py \
  opus=outputs/api_opus55/shared_task_runs/r1_all \
  haiku=outputs/api_haiku55/shared_task/r1 \
  deepseek=outputs/open_deepseek/shared_task/r1,outputs/open_deepseek/shared_task/r2,outputs/open_deepseek/shared_task/r3 \
  qwen=outputs/open_qwen/shared_task/r1,outputs/open_qwen/shared_task/r2,outputs/open_qwen/shared_task/r3 \
  opus_clean=outputs/api_opus55/shared_task_clean/r1
python3 experiments/analysis/shared_stats.py
python3 experiments/analysis/make_figures.py
```

## 6. Measured API Costs (October–November 2026 Prices)

- Shared task (`arp, nv, zh, en`, 649 sentences): Opus ~$16 (1 run), DeepSeek-V4.1-Flash $4.40 (3 runs), Qwen3-235B $1.19 (3 runs), alignment ~$0.08/run.
- Second annotator (Chinese, 2 × 30 sentences × 3 runs): ~$6.
- Annotation style (English, 135 sentences, 3 + 1 runs): ~$10.
- Extended runs (`cs, la, it`, clean pools, Haiku shared task, design-choice ablations; Claude Message Batches half price): $44.10 (Czech clean pool: $3.83); OpenRouter open-weight runs + alignment: ~$4.
