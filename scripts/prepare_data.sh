#!/usr/bin/env bash
# Rebuild native UMR 2.0 datasets and the Chinese twin-annotation split from official releases.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
DATA_DIR="${UMR_DATA_DIR:-$ROOT/data}"

UMR20="$DATA_DIR/raw/umr_2.0"
if [ ! -d "$UMR20" ] && [ -d "$DATA_DIR/raw_data/umr_2.0" ]; then
  UMR20="$DATA_DIR/raw_data/umr_2.0"
fi
if [ ! -d "$UMR20" ]; then
  echo "ERROR: UMR 2.0 directory not found at $UMR20 (see data/README.md)" >&2
  exit 1
fi

OUT="$DATA_DIR/dataset_native"
echo "Building native UMR 2.0 datasets into $OUT ..."
"$PY" "$ROOT/code/build_native_datasets.py" --raw-dir "$UMR20" -o "$OUT"
"$PY" "$ROOT/code/build_native_datasets.py" --raw-dir "$UMR20" -o "$OUT" --langs chinese

echo "Preparing Chinese twice-annotated split (experiments/human_zh) ..."
"$PY" "$ROOT/experiments/human_zh/prepare.py"
echo "Done."
