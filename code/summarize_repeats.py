#!/usr/bin/env python3
"""Drafting tables from repeated API runs (outputs/<run>/r1, r2, ...): per language the mean over runs of
macro F1, its range, a document-bootstrap interval of the run-averaged per-sentence F1, and the edit-effort
view (exact, >=80, additions, deletions, effort, helps) averaged over runs. No API calls.

Usage: summarize_repeats.py <run dir> [<run dir> ...] -o summary.json
"""
import argparse, json, logging, random, statistics
from pathlib import Path

from eval_docexcluded import safe

logging.getLogger("smatchpp").setLevel(logging.ERROR)
TAGS = ["english_paper_native", "arapaho_all_native", "kukama_all_native", "navajo_all_native", "sanapana_all_native"]


def doc_bootstrap(values, docs, n=10000, seed=0):
    by = {}
    for v, d in zip(values, docs):
        by.setdefault(d, []).append(v)
    groups = list(by.values()); rng = random.Random(seed); boots = []
    for _ in range(n):
        pick = [x for g in rng.choices(groups, k=len(groups)) for x in g]
        boots.append(sum(pick) / len(pick))
    boots.sort()
    return boots[int(.025 * n)], boots[int(.975 * n) - 1]


def main():
    from smatchpp import Smatchpp, solvers
    scorer = Smatchpp(alignmentsolver=solvers.ILP())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--suffix", default="", help="file tag suffix of an ablation, e.g. _k0, _random, _notrans")
    args = parser.parse_args()
    result = {}
    for tag in TAGS:
        name = tag + args.suffix
        runs = [sorted(r.glob(f"r*/{name}_raw.jsonl")) or [r / f"{name}_raw.jsonl"] for r in args.runs]
        files = [f for fs in runs for f in fs if f.exists()]
        if not files:
            continue
        per_run = []
        for f in files:
            rows = {}
            for rec in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
                p = r = f1 = 0.0
                if rec["pred_raw"]:
                    try:
                        m = scorer.score_pair(safe(rec["pred_raw"]), safe(rec["gold_raw"]))["main"]
                        p, r, f1 = m["Precision"] / 100, m["Recall"] / 100, m["F1"] / 100
                    except Exception:
                        pass
                add, dele = (1 - r, r * (1 - p) / p if p else 0.0) if r else (1.0, 0.0)
                rows[rec["index"]] = dict(f1=f1, add=add, dele=dele, doc=rec["source_file"])
            per_run.append(rows)
        ids = sorted(set.intersection(*[set(r) for r in per_run]))
        mean_f1 = [statistics.mean(r[i]["f1"] for r in per_run) for i in ids]
        docs = [per_run[0][i]["doc"] for i in ids]
        macro = [statistics.mean(r[i]["f1"] for i in ids) for r in per_run]

        def avg(key):
            return statistics.mean(statistics.mean(r[i][key] for i in ids) for r in per_run)
        effort = [[r[i]["add"] + r[i]["dele"] for i in ids] for r in per_run]
        result[tag] = dict(
            runs=len(per_run), n=len(ids), f1_runs=macro, f1_mean=statistics.mean(macro), f1_range=max(macro) - min(macro),
            ci95_doc=doc_bootstrap(mean_f1, docs), documents=len(set(docs)),
            exact=statistics.mean(sum(r[i]["f1"] >= .9999 for i in ids) / len(ids) for r in per_run),
            at_least_80=statistics.mean(sum(r[i]["f1"] >= .8 for i in ids) / len(ids) for r in per_run),
            additions=avg("add"), deletions=avg("dele"), effort=statistics.mean(statistics.mean(e) for e in effort),
            effort_median=statistics.mean(statistics.median(e) for e in effort),
            helps=statistics.mean(sum(x < 1 for x in e) / len(e) for e in effort),
            effort_half_deletion=statistics.mean(statistics.mean(r[i]["add"] + .5 * r[i]["dele"] for i in ids) for r in per_run),
            effort_double_deletion=statistics.mean(statistics.mean(r[i]["add"] + 2 * r[i]["dele"] for i in ids) for r in per_run),
            per_sentence_mean_f1={str(i): v for i, v in zip(ids, mean_f1)})
        print(tag, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in result[tag].items()
                               if k not in ("per_sentence_mean_f1",)}), flush=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
