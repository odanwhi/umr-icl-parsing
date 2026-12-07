# In-Context UMR Parsing with Retrieved Examples

Code, prompts, raw parser outputs, and scoring scripts for:

> **In-Context UMR Parsing with Retrieved Examples: A Comparison with Fine-Tuned Parsers and a Second Annotator**  
> Danhwi Oh and Changgyun Kim (Kangwon National University)

## What Is Included

This standalone repository contains everything needed to reproduce every table and figure in the paper without external parent-directory dependencies:

- `prompts/` — Exact system, parser, and node–token aligner prompts used in the paper.
- `code/` — Sentence-encoder retrieval, document-excluded evaluation, dataset builder, and centralized path configuration (`code/paths.py`).
- `experiments/` — All five experimental suites reported in the paper:
  - `shared_task/` — UMR 2.2 seven-language comparison against Orange and Sema (Smatch++ and official `juːmæʧ`).
  - `human_zh/` — Chinese twice-annotated second-annotator comparison.
  - `human_alt/` — English UMR-style vs. whole-pool annotation-style comparison.
  - `ablation/` — Design-choice ablations (number of examples, BM25, retrieval by translation, pool size, cross-lingual pool, reasoning effort, model choice).
  - `analysis/` — Fine-grained triple-category F1, paired bootstrap statistics, and figure generation.
- `outputs/` — Raw model outputs (`pred_raw`, `response`, metadata, and node–token alignments `align_out.jsonl`) so every score in the paper can be recomputed at **zero API cost**.
- `scripts/` — `prepare_data.sh` (rebuilds local datasets from official UMR releases) and `verify_all_tables.py` (one-command zero-cost verification of headline tables).

## Quick Start (Zero-Cost Score Verification)

1. **Install dependencies** (Python 3.11+ recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt -r requirements-score.txt
   ```
   *(Note: `requirements-score.txt` pins `cbcbox==2.935` so ILP tie-breaking in fine-grained category scores matches the paper exactly; see [`REPRODUCE.md`](REPRODUCE.md).)*

2. **Download official UMR releases** (see [`data/README.md`](data/README.md)):
   - UMR 2.0 (`http://hdl.handle.net/11234/1-5902`) → `data/raw/umr_2.0/`
   - UMR 2.2 (`http://hdl.handle.net/11234/1-6132`) → `data/raw/umr_2.2/`
   - Official scorer `umrtools` (`https://github.com/ufal/umrtools`) → `data/raw/umr_tools/`

3. **Build local datasets and verify all headline tables (no API keys required):**
   ```bash
   bash scripts/prepare_data.sh
   python3 scripts/verify_all_tables.py
   ```

For full end-to-end regeneration commands (including LLM API calls, model checkpoints, and measured costs), see **[`REPRODUCE.md`](REPRODUCE.md)**.

## Data Licensing & Compliance

- **Code (`code/`, `experiments/`, `scripts/`):** MIT License (see [`LICENSE`](LICENSE)).
- **No non-English UMR text or gold graphs are redistributed here.** Arapaho, Chinese, Kukama, Navajo, and Sanapana in UMR 2.0/2.2 are licensed under **CC BY-NC-ND 4.0** (NoDerivatives), and Czech under **CC BY-NC-SA 4.0**. Accordingly:
  - Non-English files under `outputs/` contain **only** our parser's outputs (`pred_raw`, `response`, alignment spans) and sentence indices/metadata (`gold_raw` and `sentence` fields are stripped).
  - Official shared-task `.umr` files are not redistributed; `official_eval.py --reuse-alignments` reconstructs them locally from your official UMR 2.2 download.
  - English UMR 2.0 data is licensed under **CC BY-SA 4.0** (attribution: Bonn et al., 2024).

If you use UMR data, please cite Bonn et al. (2024), *Building a broad infrastructure for Uniform Meaning Representations*, LREC-COLING 2024, pp. 2537–2547.

## Contact

- Danhwi Oh — Department of AI Software, Kangwon National University (`daniel08@kangwon.ac.kr`)
- Changgyun Kim (corresponding author) — Department of Advanced AI Engineering, Kangwon National University (`tiockdrbs@kangwon.ac.kr`)
