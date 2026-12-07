"""Compare Claude drafts with a second human annotation of the same English sentences.

Four English documents of UMR 2.0 appear twice with different full annotations (alt_pairs.jsonl).
The benchmark keeps one version as gold; here the other version is scored against that gold like a
system, with the same scorer as the drafts (Smatch++ ILP, unparsable graph = 0).
"""
import json, logging, random, statistics, sys
from pathlib import Path

logging.getLogger("smatchpp").setLevel(logging.ERROR)
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from eval_docexcluded import safe  # noqa: E402
from smatchpp import Smatchpp, solvers  # noqa: E402

scorer = Smatchpp(alignmentsolver=solvers.ILP())
RUNS = HERE.parents[1] / "outputs" / "api_opus55" / "human_alt"
NAME = "english_paper_native_alt_indices_raw.jsonl"


def f1(pred, gold):
    if not pred:
        return 0.0
    try:
        return float(scorer.score_pair(safe(pred), safe(gold))["main"]["F1"]) / 100.0
    except Exception:
        return 0.0


pairs = {r["index"]: r for r in map(json.loads, (HERE / "alt_pairs.jsonl").read_text().splitlines())}
runs = [{r["index"]: r for r in map(json.loads, (RUNS / f"r{k}" / NAME).read_text().splitlines())} for k in (1, 2, 3)]
ids = sorted(i for i in pairs if all(i in run for run in runs))

rows = []
for i in ids:
    p = pairs[i]
    sys_f = [f1(run[i]["pred_raw"], p["gold"]) for run in runs]
    rows.append(dict(index=i, doc=p["source_file"], words=len(p["sentence"].split()),
                     human=f1(p["alt_graph"], p["gold"]), system=statistics.fmean(sys_f), system_runs=sys_f,
                     system_vs_alt=statistics.fmean(f1(run[i]["pred_raw"], p["alt_graph"]) for run in runs)))


def boot(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return [round(means[int(0.025 * n)], 4), round(means[int(0.975 * n)], 4)], sum(m <= 0 for m in means) / n


def summary(sub):
    d = [r["system"] - r["human"] for r in sub]
    ci, p_le0 = boot(d)
    return dict(n=len(sub), human=round(statistics.fmean(r["human"] for r in sub), 4),
                system=round(statistics.fmean(r["system"] for r in sub), 4),
                system_run_means=[round(statistics.fmean(r["system_runs"][k] for r in sub), 4) for k in range(3)],
                diff=round(statistics.fmean(d), 4), ci95=ci, share_boot_le0=p_le0,
                system_vs_alt=round(statistics.fmean(r["system_vs_alt"] for r in sub), 4),
                system_ge_human=sum(r["system"] >= r["human"] for r in sub))


out = dict(all=summary(rows),
           human_not_identical=summary([r for r in rows if r["human"] < 0.99995]),
           by_document={d: summary([r for r in rows if r["doc"] == d]) for d in sorted({r["doc"] for r in rows})},
           missing=sorted(set(pairs) - set(ids)))
print(json.dumps(out, indent=1))
(HERE / "RESULT.json").write_text(json.dumps(out, indent=1))
(HERE / "per_sentence.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
