"""Centralized repository paths.

Defaults keep everything self-contained under this repository (./data/...).
Set UMR_DATA_DIR to point at an external directory containing:
  - raw/umr_2.0/<lang>/umr_data/*.umr   (or raw_data/umr_2.0/...)
  - raw/umr_2.2/...                     (or raw_data/umr_2.2_download/extracted/uniform-meaning-representation-2.2)
  - raw/umr_tools/{compare_umr.pl,micro_average.pl}  (or raw_data/umr_tools)
  - dataset_native/<lang>/...
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("UMR_DATA_DIR", REPO_ROOT / "data")).resolve()
OUTPUTS_DIR = REPO_ROOT / "outputs"
EMB_CACHE = Path(os.environ.get("UMR_EMB_CACHE", REPO_ROOT / ".emb-cache")).resolve()
FIGURES_DIR = Path(os.environ.get("UMR_FIGURES_DIR", REPO_ROOT / "figures")).resolve()


def _pick(*candidates: Path) -> Path:
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


UMR20_RAW = _pick(
    DATA_DIR / "raw" / "umr_2.0",
    DATA_DIR / "raw_data" / "umr_2.0",
)
UMR22_RAW = _pick(
    DATA_DIR / "raw" / "umr_2.2",
    DATA_DIR / "raw_data" / "umr_2.2_download" / "extracted" / "uniform-meaning-representation-2.2",
)
UMR_TOOLS = _pick(
    DATA_DIR / "raw" / "umr_tools",
    DATA_DIR / "raw_data" / "umr_tools",
)
DATASET_NATIVE = DATA_DIR / "dataset_native"
SETUP_PREDS = _pick(
    OUTPUTS_DIR / "setup" / "setup_stage1_preds.jsonl",
    DATA_DIR / "rerun" / "results" / "setup_stage1_preds.jsonl",
)
