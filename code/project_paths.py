"""Compatibility shim forwarding to paths.py."""
from paths import REPO_ROOT as ROOT, OUTPUTS_DIR as OUTPUTS, DATASET_NATIVE
DATASET = DATASET_NATIVE / "english"
RESULTS = ROOT / "results"
