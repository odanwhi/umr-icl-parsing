#!/usr/bin/env python3
"""Compare SETUP's Stage-1 English predictions against the 3-run Claude Opus 5.5 API average
on the 300 English UMR 2.0 test sentences, with paired bootstrap tests.

Modes:
  1. Default (live scoring): reads SETUP predictions from outputs/setup/setup_stage1_preds.jsonl
     (or $SETUP_PREDS) and scores both SETUP and the 3 Opus runs against DATASET_NATIVE/english.
  2. --from-saved-scores (zero-cost): verifies the paired bootstrap directly from the released
     per-sentence numeric scores (outputs/setup/setup_per_sentence_scores.json) and the 3-run
     Opus per-sentence scores (outputs/api_opus55/main/r{1,2,3}/english_paper_native_scores.json).
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

from paths import DATASET_NATIVE, REPO_ROOT, SETUP_PREDS

MAIN_DIR = REPO_ROOT / "outputs" / "api_opus55" / "main"
SAVED_SETUP_SCORES = REPO_ROOT / "outputs" / "setup" / "setup_per_sentence_scores.json"


def paired(a, b, seed=0):
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / len(boots)
    return dict(delta=sum(d) / len(d), ci=[boots[249], boots[9749]], p=p)


def from_saved_scores():
    if not SAVED_SETUP_SCORES.exists():
        sys.exit(f"Saved SETUP per-sentence scores not found: {SAVED_SETUP_SCORES}")
    setup_data = json.loads(SAVED_SETUP_SCORES.read_text(encoding="utf-8"))
    runs = [
        json.loads((MAIN_DIR / f"r{r}" / "english_paper_native_scores.json").read_text(encoding="utf-8"))["per_sentence"]
        for r in (1, 2, 3)
    ]
    ids = sorted(runs[0], key=int)
    s_full = [setup_data["full"]["per_sentence_setup"][i] for i in ids]
    m_full = [statistics.fmean(run[i] for run in runs) for i in ids]
    full_stats = paired(m_full, s_full)
    result = {
        "full": {
            "setup": statistics.fmean(s_full),
            "llm": statistics.fmean(m_full),
            **full_stats,
        },
        "setup_core_mean": statistics.fmean(setup_data["without_aspect_modal_refer"]["per_sentence_setup"][i] for i in ids),
        "n": len(ids),
        "source": "outputs/setup/setup_per_sentence_scores.json + outputs/api_opus55/main/r1..r3",
    }
    print(json.dumps(result, indent=2))
    return result


def live_score(preds_path: Path):
    if not preds_path.exists():
        sys.exit(
            f"SETUP raw predictions not found at {preds_path}.\n"
            "Generate them with the released BiBL checkpoint (see REPRODUCE.md) or run with --from-saved-scores."
        )
    from eval_docexcluded import CORE, load, safe
    from nl2umr_pipeline import to_llm_umr
    from smatchpp import Smatchpp, solvers

    scorer = Smatchpp(alignmentsolver=solvers.ILP())

    def f1(pred, gold, config=None):
        try:
            if config:
                pred, gold = to_llm_umr(pred, **config), to_llm_umr(gold, **config)
            return float(scorer.score_pair(safe(pred), safe(gold))["main"]["F1"]) / 100.0
        except Exception:
            return 0.0

    sentences, golds = load("english", DATASET_NATIVE, True)[:2]
    run_rows = [
        {r["index"]: r for r in map(json.loads, (MAIN_DIR / f"r{k}" / "english_paper_native_raw.jsonl").read_text(encoding="utf-8").splitlines())}
        for k in (1, 2, 3)
    ]
    setup = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines()]
    test = sorted(run_rows[0])
    if [sentences[i].strip() for i in test] != [r["sentence"].strip() for r in setup]:
        sys.exit("SETUP predictions are not aligned with the 300 test sentences")

    out = {}
    for name, config in (("full", None), ("core", CORE)):
        s = [f1(r["pred_stage1"], golds[i], config) for i, r in zip(test, setup)]
        m = [statistics.fmean(f1(run[i]["pred_raw"], golds[i], config) for run in run_rows) for i in test]
        out[name] = dict(setup=statistics.fmean(s), llm=statistics.fmean(m), **paired(m, s))
    (MAIN_DIR / "SETUP_COMPARISON.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from-saved-scores", action="store_true",
                    help="Verify paired bootstrap from released numeric per-sentence SETUP scores and 3 Opus runs")
    ap.add_argument("--setup-preds", type=Path, default=SETUP_PREDS,
                    help="Path to setup_stage1_preds.jsonl for live Smatch++ rescoring")
    args = ap.parse_args()
    if args.from_saved_scores:
        from_saved_scores()
    else:
        live_score(args.setup_preds)


if __name__ == "__main__":
    main()
