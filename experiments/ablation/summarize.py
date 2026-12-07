"""Paired comparison of every ablation run with the main condition on the same sentences.

For each <x>_scores.json written by `eval_docexcluded.py score` under the ablation output directories, take its
sentences, the mean Smatch++ of the three main runs on these sentences (outputs/api_opus55/main/r1-r3), and
report: n, ablation F1, main F1, difference with a paired bootstrap 95% interval (10,000 resamples), parse rate.
Writes ABLATION_SUMMARY.json next to this script.
"""
import json, random, statistics
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "outputs"
DIRS = ["api_opus55/ablation_k", "api_opus55/ablation_retriever", "api_opus55/ablation_pool", "api_opus55/ablation_xling",
        "api_opus55/effort_low_sample", "api_sonnet55/main_sample", "api_opus55/k0", "api_opus55/random",
        "api_opus55/notrans", "api_haiku55/main"]


def main_scores(lang):
    t = "paper" if lang == "english" else "all"
    runs = [json.loads((OUT / f"api_opus55/main/r{r}/{lang}_{t}_native_scores.json").read_text())["per_sentence"] for r in (1, 2, 3)]
    return {i: statistics.fmean(run[i] for run in runs) for i in runs[0]}


def boot(d, n=10000):
    rng = random.Random(0)
    m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(100 * m[int(.025 * n)], 1), round(100 * m[int(.975 * n)], 1)]


def run():
    res = {}
    cache = {}
    for d in DIRS:
        for f in sorted((OUT / d).glob("*_scores.json")):
            s = json.loads(f.read_text())
            lang = s["lang"]
            main = cache.setdefault(lang, main_scores(lang))
            ids = [i for i in s["per_sentence"] if i in main]
            a = [s["per_sentence"][i] for i in ids]
            b = [main[i] for i in ids]
            res[f"{d}/{f.name[:-12]}"] = dict(lang=lang, n=len(ids), f1=round(100 * statistics.fmean(a), 1),
                                              main=round(100 * statistics.fmean(b), 1),
                                              diff=round(100 * statistics.fmean(x - y for x, y in zip(a, b)), 1),
                                              ci95=boot([x - y for x, y in zip(a, b)]), parse_rate=s["parse_rate"])
    (HERE / "ABLATION_SUMMARY.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:70s} n={v['n']:4d} {v['f1']:5.1f} vs {v['main']:5.1f}  {v['diff']:+5.1f} {v['ci95']}")


if __name__ == "__main__":
    run()
