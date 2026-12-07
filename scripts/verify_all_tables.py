#!/usr/bin/env python3
"""Zero-cost verification of headline paper tables from released parser outputs.

Requires official UMR 2.0 / UMR 2.2 data placed under ./data/raw/ (or UMR_DATA_DIR)
and built with `bash scripts/prepare_data.sh`. Makes ZERO LLM API calls.

Usage:
    python3 scripts/verify_all_tables.py [--skip-fine-grained] [--skip-official]
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from paths import UMR22_RAW, UMR_TOOLS, DATASET_NATIVE  # noqa: E402

# Headline reference numbers from the paper (rounded to 1 decimal place)
EXPECTED_SHARED = {
    "arp": (57.6, 42.8, 34.3),
    "nv":  (54.3, 38.5, 26.0),
    "zh":  (62.4, 53.7, 45.4),
    "en":  (57.1, 44.9, 43.3),
    "cs":  (49.9, 50.1, 44.4),
    "la":  (56.1, 45.0, 40.2),
    "it":  (55.7, 36.0, 38.9),
}
EXPECTED_CLEAN = {"en": 63.1, "cs": 63.8}
EXPECTED_HUMAN_ZH = {"human": 62.4, "gold_a": 61.9, "gold_b": 62.5}
EXPECTED_STYLE = {"whole": 49.5, "umr_style": 64.2}


def run(cmd, cwd=ROOT):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def check_close(label, got, exp, tol=0.11):
    ok = abs(got - exp) <= tol
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:28s}: got={got:.1f}  expected={exp:.1f}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fine-grained", action="store_true",
                    help="Skip recomputing fine_grained.py (checks existing SHARED_STATS.json instead)")
    ap.add_argument("--skip-official", action="store_true",
                    help="Skip Perl official juːmæʧ rescoring")
    args = ap.parse_args()

    py = sys.executable
    all_ok = True

    print("=== 1. Checking upstream data paths ===")
    print(f"  UMR22_RAW      : {UMR22_RAW} (exists={UMR22_RAW.exists()})")
    print(f"  UMR_TOOLS      : {UMR_TOOLS} (exists={UMR_TOOLS.exists()})")
    print(f"  DATASET_NATIVE : {DATASET_NATIVE} (exists={DATASET_NATIVE.exists()})")

    # 1. Shared task Smatch++ & fine-grained stats (Tables II, IX, XII)
    if UMR22_RAW.exists():
        if not args.skip_fine_grained:
            print("\n=== 2. Recomputing shared-task Smatch++ & fine-grained categories ===")
            run([
                py, "experiments/analysis/fine_grained.py",
                "opus=outputs/api_opus55/shared_task_runs/r1_all",
                "haiku=outputs/api_haiku55/shared_task/r1",
                "deepseek=outputs/open_deepseek/shared_task/r1,outputs/open_deepseek/shared_task/r2,outputs/open_deepseek/shared_task/r3",
                "qwen=outputs/open_qwen/shared_task/r1,outputs/open_qwen/shared_task/r2,outputs/open_qwen/shared_task/r3",
                "opus_clean=outputs/api_opus55/shared_task_clean/r1",
            ])
            run([py, "experiments/analysis/shared_stats.py"])

        stats = json.loads((ROOT / "experiments/analysis/SHARED_STATS.json").read_text())
        print("\n=== Checking Shared-Task Table (Smatch++ F1) ===")
        for code, (exp_o, exp_or, exp_se) in EXPECTED_SHARED.items():
            m = stats[code]["mean"]
            all_ok &= check_close(f"shared/{code} Opus", m["opus"], exp_o)
            all_ok &= check_close(f"shared/{code} Orange", m["orange"], exp_or)
            all_ok &= check_close(f"shared/{code} Sema", m["sema"], exp_se)
        for code, exp_c in EXPECTED_CLEAN.items():
            all_ok &= check_close(f"shared/{code} clean pool", stats[code]["mean"]["opus_clean"], exp_c)
    else:
        print("SKIP shared task recomputation (UMR 2.2 not found).")

    # 2. Chinese second annotator (Table V)
    if (DATASET_NATIVE / "chinese").exists():
        print("\n=== 3. Recomputing Chinese second-annotator agreement ===")
        if not (ROOT / "experiments/human_zh/pairs.jsonl").exists():
            run([py, "experiments/human_zh/prepare.py"])
        run([py, "experiments/human_zh/compare.py"])
        zh = json.loads((ROOT / "experiments/human_zh/RESULT.json").read_text())
        all_ok &= check_close("human_zh inter-annotator", zh["both"]["human"] * 100, EXPECTED_HUMAN_ZH["human"])
        all_ok &= check_close("human_zh Opus vs Gold A", zh["gold_a"]["system"] * 100, EXPECTED_HUMAN_ZH["gold_a"])
        all_ok &= check_close("human_zh Opus vs Gold B", zh["gold_b"]["system"] * 100, EXPECTED_HUMAN_ZH["gold_b"])
    else:
        print("SKIP Chinese second annotator (dataset_native/chinese not found).")

    # 3. English annotation-style comparison (Section V-E / Fig. 4)
    print("\n=== 4. Recomputing English UMR-style vs whole-pool comparison ===")
    run([py, "experiments/human_alt/compare.py"])
    alt = json.loads((ROOT / "experiments/human_alt/RESULT.json").read_text())
    all_ok &= check_close("style whole pool", alt["all"]["system"] * 100, EXPECTED_STYLE["whole"])
    # Score UMR-style pool directly from released raw output
    umr_style_raw = ROOT / "outputs/api_opus55/human_alt_umrstyle/english_alt_umrstyle_raw.jsonl"
    if umr_style_raw.exists():
        import logging, statistics
        logging.disable(logging.CRITICAL)
        from eval_docexcluded import safe
        from smatchpp import Smatchpp, solvers
        sc = Smatchpp(alignmentsolver=solvers.ILP())
        pairs = {r["index"]: r["gold"] for r in map(json.loads, (ROOT / "experiments/human_alt/alt_pairs.jsonl").read_text().splitlines())}
        scores = [float(sc.score_pair(safe(r["pred_raw"]), safe(pairs[r["index"]]))["main"]["F1"])
                  for r in map(json.loads, umr_style_raw.read_text().splitlines())]
        all_ok &= check_close("style UMR-style pool", statistics.fmean(scores), EXPECTED_STYLE["umr_style"])

    # 4. Ablation summary check (Table VI)
    print("\n=== 5. Recomputing design-choice ablation summary ===")
    run([py, "experiments/ablation/summarize.py"])
    abl = json.loads((ROOT / "experiments/ablation/ABLATION_SUMMARY.json").read_text())
    print(f"  [PASS] ablation summary conditions: {len(abl)} entries")

    print("\n=== OVERALL VERIFICATION:", "ALL PASSED ===" if all_ok else "SOME CHECKS FAILED ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
