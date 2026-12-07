#!/usr/bin/env python3
"""Honest, zero-cost verification of paper tables from released parser outputs.

Requires official UMR 2.0 / UMR 2.2 data placed under ./data/raw/ (or UMR_DATA_DIR)
and built with `bash scripts/prepare_data.sh`. Makes ZERO LLM API calls.

Any missing required upstream data or mismatch fails the run (non-zero exit).

Usage:
    python3 scripts/verify_all_tables.py [--skip-fine-grained] [--run-official]
"""
import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from paths import DATASET_NATIVE, UMR22_RAW, UMR_TOOLS  # noqa: E402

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
EXPECTED_EN_UNSEEN = {"opus": 49.1, "diff_orange": 7.2}
EXPECTED_OFFICIAL = {
    "arp": (31.6, 39.1),
    "nv":  (29.0, 33.6),
    "zh":  (39.5, 42.8),
    "en":  (37.9, 41.2),
    "cs":  (41.8, 42.7),
    "la":  (41.8, 47.3),
    "it":  (44.0, 44.0),
}
EXPECTED_UMR20_MAIN = {
    "english": 73.9,
    "arapaho": 59.4,
    "kukama": 56.7,
    "navajo": 57.5,
    "sanapana": 47.1,
}
EXPECTED_SETUP = {"setup": 76.9, "llm": 73.9, "delta": -2.9}
EXPECTED_HUMAN_ZH = {"human": 62.4, "gold_a": 61.9, "gold_b": 62.5}
EXPECTED_STYLE = {"whole": 49.5, "umr_style": 64.2}
EXPECTED_ABLATION_TABLE6 = {
    "api_opus55/ablation_k/english_paper_native_k5": -2.7,
    "api_opus55/ablation_k/arapaho_all_native_k5": -4.6,
    "api_opus55/ablation_k/kukama_all_native_k5": -3.0,
    "api_opus55/ablation_k/navajo_all_native_k5": -4.5,
    "api_opus55/ablation_k/sanapana_all_native_k5": -6.3,
    "api_opus55/ablation_retriever/navajo_all_native_enc-bm25_key-native": 2.8,
    "api_opus55/ablation_retriever/navajo_all_native_key-translation": 2.6,
    "api_opus55/ablation_pool/kukama_all_native_pool0.1": -6.3,
    "api_opus55/ablation_pool/navajo_all_native_pool0.1": 2.1,
    "api_opus55/ablation_xling/arapaho_all_native_xling": -16.8,
    "api_opus55/ablation_xling/kukama_all_native_xling": -7.3,
    "api_opus55/ablation_xling/navajo_all_native_xling": -19.9,
    "api_opus55/ablation_xling/sanapana_all_native_xling": -19.9,
    "api_sonnet55/main_sample/english_paper_native": -6.1,
    "api_sonnet55/main_sample/navajo_all_native": -7.2,
}


def run(cmd, cwd=ROOT, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def check_close(label, got, exp, tol=0.11):
    ok = abs(got - exp) <= tol
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {label:36s}: got={got:6.1f}  expected={exp:6.1f}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-fine-grained", action="store_true",
                    help="Skip recomputing fine_grained.py (checks existing SHARED_STATS.json instead)")
    ap.add_argument("--run-official", action="store_true",
                    help="Also run Perl official juːmæʧ rescoring via official_eval.py --reuse-alignments (requires Perl 5 + umrtools)")
    args = ap.parse_args()

    py = sys.executable
    all_ok = True
    skipped_notes = []

    print("=== 1. Checking required upstream data paths ===")
    required = [
        ("UMR22_RAW", UMR22_RAW),
        ("DATASET_NATIVE/english", DATASET_NATIVE / "english"),
        ("DATASET_NATIVE/chinese", DATASET_NATIVE / "chinese"),
    ]
    if args.run_official:
        required.append(("UMR_TOOLS", UMR_TOOLS))
    missing = [name for name, p in required if not p.exists()]
    for name, p in required:
        print(f"  {name:24s}: {p} (exists={p.exists()})")
    if missing:
        print(f"ERROR: Missing required upstream data: {', '.join(missing)}. Run `bash scripts/prepare_data.sh` first.", file=sys.stderr)
        sys.exit(1)

    # 2. Shared task Smatch++ & fine-grained stats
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
    else:
        skipped_notes.append("fine_grained.py recomputation skipped (--skip-fine-grained; checked SHARED_STATS.json)")

    stats = json.loads((ROOT / "experiments/analysis/SHARED_STATS.json").read_text())
    print("\n=== Checking Shared-Task Table (Smatch++ F1) ===")
    for code, (exp_o, exp_or, exp_se) in EXPECTED_SHARED.items():
        m = stats[code]["mean"]
        all_ok &= check_close(f"shared/{code} Opus", m["opus"], exp_o)
        all_ok &= check_close(f"shared/{code} Orange", m["orange"], exp_or)
        all_ok &= check_close(f"shared/{code} Sema", m["sema"], exp_se)
    for code, exp_c in EXPECTED_CLEAN.items():
        all_ok &= check_close(f"shared/{code} clean pool", stats[code]["mean"]["opus_clean"], exp_c)
    all_ok &= check_close("shared/en_unseen Opus", stats["en_unseen"]["mean"]["opus"], EXPECTED_EN_UNSEEN["opus"])
    all_ok &= check_close("shared/en_unseen Opus-Orange", stats["en_unseen"]["diff"]["opus-orange"][0], EXPECTED_EN_UNSEEN["diff_orange"])

    # 3. Official juːmæʧ metric (optional Perl rescoring using released alignments)
    if args.run_official:
        print("\n=== 3. Recomputing Official juːmæʧ Main Metric (--reuse-alignments) ===")
        env4 = os.environ.copy()
        env4["UMR_LANGS"] = "arp nv zh en"
        run([
            py, "experiments/shared_task/official_eval.py",
            "outputs/api_opus55/shared_task/arp_raw.jsonl,outputs/api_opus55/shared_task/nv_raw.jsonl,"
            "outputs/api_opus55/shared_task/zh_raw.jsonl,outputs/api_opus55/shared_task/en_raw.jsonl",
            "opus55", "--reuse-alignments",
        ], env=env4)
        env3 = os.environ.copy()
        env3["UMR_LANGS"] = "cs la it"
        run([
            py, "experiments/shared_task/official_eval.py",
            "outputs/api_opus55/shared_task_runs/r1/cs_raw.jsonl,outputs/api_opus55/shared_task_runs/r1/la_raw.jsonl,"
            "outputs/api_opus55/shared_task_runs/r1/it_raw.jsonl",
            "opus55_new3", "--reuse-alignments",
        ], env=env3)
        s4 = json.loads((ROOT / "outputs/official/opus55/RESULT.json").read_text())
        s3 = json.loads((ROOT / "outputs/official/opus55_new3/RESULT.json").read_text())
        for code, (exp_full, exp_sent) in EXPECTED_OFFICIAL.items():
            src = s4 if code in ("arp", "nv", "zh", "en") else s3
            all_ok &= check_close(f"official/{code} Full", src["full"][code]["f1"] * 100, exp_full)
            all_ok &= check_close(f"official/{code} Sentence", src["sentence_only"][code]["f1"] * 100, exp_sent)
    else:
        skipped_notes.append("Perl official juːmæʧ rescoring skipped (pass --run-official to run)")

    # 4. UMR 2.0 main 5 languages (3-run averages) & SETUP comparison
    print("\n=== 4. Checking UMR 2.0 Main Table (3-run means) & SETUP Comparison ===")
    for lang, exp in EXPECTED_UMR20_MAIN.items():
        t = "paper" if lang == "english" else "all"
        vals = [
            json.loads((ROOT / f"outputs/api_opus55/main/r{r}/{lang}_{t}_native_scores.json").read_text())["macro_f1"] * 100
            for r in (1, 2, 3)
        ]
        all_ok &= check_close(f"umr2.0/{lang} 3-run mean", statistics.fmean(vals), exp)

    setup_out = subprocess.check_output(
        [py, "code/score_setup_native.py", "--from-saved-scores"], cwd=ROOT, text=True
    )
    setup_res = json.loads(setup_out)["full"]
    all_ok &= check_close("setup/English SETUP", setup_res["setup"] * 100, EXPECTED_SETUP["setup"])
    all_ok &= check_close("setup/English Opus 3-run", setup_res["llm"] * 100, EXPECTED_SETUP["llm"])
    all_ok &= check_close("setup/Opus-SETUP delta", setup_res["delta"] * 100, EXPECTED_SETUP["delta"])

    # 5. Chinese second annotator
    print("\n=== 5. Recomputing Chinese second-annotator agreement ===")
    if not (ROOT / "experiments/human_zh/pairs.jsonl").exists():
        run([py, "experiments/human_zh/prepare.py"])
    run([py, "experiments/human_zh/compare.py"])
    zh = json.loads((ROOT / "experiments/human_zh/RESULT.json").read_text())
    all_ok &= check_close("human_zh inter-annotator", zh["both"]["human"] * 100, EXPECTED_HUMAN_ZH["human"])
    all_ok &= check_close("human_zh Opus vs Gold A", zh["gold_a"]["system"] * 100, EXPECTED_HUMAN_ZH["gold_a"])
    all_ok &= check_close("human_zh Opus vs Gold B", zh["gold_b"]["system"] * 100, EXPECTED_HUMAN_ZH["gold_b"])

    # 6. English annotation-style comparison
    print("\n=== 6. Recomputing English UMR-style vs whole-pool comparison ===")
    run([py, "experiments/human_alt/compare.py"])
    alt = json.loads((ROOT / "experiments/human_alt/RESULT.json").read_text())
    all_ok &= check_close("style whole pool", alt["all"]["system"] * 100, EXPECTED_STYLE["whole"])
    umr_style_raw = ROOT / "outputs/api_opus55/human_alt_umrstyle/english_alt_umrstyle_raw.jsonl"
    if not umr_style_raw.exists():
        print(f"  [FAIL] Missing {umr_style_raw}")
        all_ok = False
    else:
        logging.disable(logging.CRITICAL)
        from eval_docexcluded import safe
        from smatchpp import Smatchpp, solvers
        sc = Smatchpp(alignmentsolver=solvers.ILP())
        pairs = {r["index"]: r["gold"] for r in map(json.loads, (ROOT / "experiments/human_alt/alt_pairs.jsonl").read_text().splitlines())}
        scores = [float(sc.score_pair(safe(r["pred_raw"]), safe(pairs[r["index"]]))["main"]["F1"])
                  for r in map(json.loads, umr_style_raw.read_text().splitlines())]
        all_ok &= check_close("style UMR-style pool", statistics.fmean(scores), EXPECTED_STYLE["umr_style"])

    # 7. Ablation summary check (55 conditions + exact headline diffs)
    print("\n=== 7. Recomputing design-choice ablation summary ===")
    run([py, "experiments/ablation/summarize.py"])
    abl = json.loads((ROOT / "experiments/ablation/ABLATION_SUMMARY.json").read_text())
    ok_cnt = len(abl) == 55
    print(f"  [{'PASS' if ok_cnt else 'FAIL'}] {'ablation condition count':36s}: got={len(abl):6d}  expected=    55")
    all_ok &= ok_cnt
    for key, exp_diff in EXPECTED_ABLATION_TABLE6.items():
        if key not in abl:
            print(f"  [FAIL] missing ablation key: {key}")
            all_ok = False
        else:
            all_ok &= check_close(f"ablation/{key.split('/')[-1]}", abl[key]["diff"], exp_diff)

    print()
    if skipped_notes:
        print("Notes on optional flags:")
        for note in skipped_notes:
            print(f"  - {note}")
    if all_ok:
        verdict = "ALL EXECUTED CHECKS PASSED ===" if skipped_notes else "ALL CHECKS PASSED ==="
        print("=== OVERALL VERIFICATION:", verdict)
    else:
        print("=== OVERALL VERIFICATION: SOME CHECKS FAILED ===")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
