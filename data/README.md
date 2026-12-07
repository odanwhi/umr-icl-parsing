# Upstream Data Placement

Because non-English UMR releases are licensed under CC BY-NC-ND 4.0 (Arapaho, Chinese, Kukama, Navajo, Sanapana) and CC BY-NC-SA 4.0 (Czech), upstream corpora are **not** redistributed in this repository.

Download the official releases and place them under `data/raw/` (or set `UMR_DATA_DIR` to a directory with the same layout):

1. **UMR 2.0** (`http://hdl.handle.net/11234/1-5902`)
   - Extract to `data/raw/umr_2.0/<lang>/umr_data/*.umr` (for `english`, `arapaho`, `navajo`, `kukama`, `sanapana`, `chinese`).
2. **UMR 2.2 — Shared Task** (`http://hdl.handle.net/11234/1-6132`)
   - Extract to `data/raw/umr_2.2/` so that `data/raw/umr_2.2/test-gold/`, `training-clean/`, `training-dirty/`, and `system-outputs/` exist.
3. **Official UMR Scorer (`umrtools`)** (`https://github.com/ufal/umrtools`)
   - Place `compare_umr.pl`, `micro_average.pl`, and `validate.py` under `data/raw/umr_tools/`.

Then run:

```bash
bash scripts/prepare_data.sh
```
