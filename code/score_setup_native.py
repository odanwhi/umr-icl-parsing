#!/usr/bin/env python3
"""Score the released SETUP checkpoint's Stage-1 output against the original UMR 2.0 English gold
on the same 300 sentences as outputs/native_opus55/english_paper_native, with paired bootstrap tests."""
import json, random, sys
from pathlib import Path
from smatchpp import Smatchpp, solvers
from eval_docexcluded import CORE, load, safe
from nl2umr_pipeline import to_llm_umr

ROOT = Path(__file__).resolve().parents[2]
from paths import SETUP_PREDS as PREDS, DATASET_NATIVE  # noqa: E402
OUT = Path(__file__).resolve().parents[1] / "outputs/native_opus55"
scorer = Smatchpp(alignmentsolver=solvers.ILP())


def f1(pred, gold, config=None):
    try:
        if config:
            pred, gold = to_llm_umr(pred, **config), to_llm_umr(gold, **config)
        return float(scorer.score_pair(safe(pred), safe(gold))["main"]["F1"]) / 100.0
    except Exception:
        return 0.0


def paired(a, b, seed=0):
    rng = random.Random(seed); d = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / len(boots)
    return dict(delta=sum(d) / len(d), ci95=[boots[249], boots[9749]], p_two_sided=p)


sentences, golds = load("english", DATASET_NATIVE, True)[:2]
llm = [json.loads(l) for l in (OUT / "english_paper_native_raw.jsonl").read_text(encoding="utf-8").splitlines()]
llm = {r["index"]: r for r in llm}
setup = [json.loads(l) for l in PREDS.read_text(encoding="utf-8").splitlines()]
test = sorted(llm)
if [sentences[i].strip() for i in test] != [r["sentence"].strip() for r in setup]:
    sys.exit("SETUP predictions are not aligned with the 300 test sentences")

rows = {}
for name, config in (("full", None), ("without_aspect_modal_refer", CORE)):
    s = [f1(r["pred_stage1"], golds[i], config) for i, r in zip(test, setup)]
    m = [f1(llm[i]["pred_raw"], golds[i], config) for i in test]
    rows[name] = dict(setup=sum(s) / len(s), llm=sum(m) / len(m), llm_minus_setup=paired(m, s),
                      per_sentence_setup={str(i): v for i, v in zip(test, s)})
result = dict(n=len(test), gold="native", setup_checkpoint="released BiBL checkpoint, Stage-1 output unconverted", **rows)
(OUT / "english_paper_native_setup_scores.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: ({a: b for a, b in v.items() if a != "per_sentence_setup"} if isinstance(v, dict) else v)
                  for k, v in result.items()}, indent=1))
