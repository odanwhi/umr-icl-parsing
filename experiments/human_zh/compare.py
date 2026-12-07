"""Chinese twin annotations: score Claude drafts and the other human annotation against each version."""
import json, logging, random, statistics, sys
from pathlib import Path
logging.disable(logging.CRITICAL)
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from eval_docexcluded import safe, CORE, to_llm_umr  # noqa: E402
from smatchpp import Smatchpp, solvers  # noqa: E402
sc = Smatchpp(alignmentsolver=solvers.ILP())
OUT = HERE.parents[1] / "outputs/api_opus55"


def f1(p, g, core=False):
    if not p:
        return 0.0
    try:
        if core:
            p, g = to_llm_umr(p, **CORE), to_llm_umr(g, **CORE)
        return float(sc.score_pair(safe(p), safe(g))["main"]["F1"]) / 100
    except Exception:
        return 0.0


def boot(d, n=10000):
    rng = random.Random(0); m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(m[int(.025 * n)], 4), round(m[int(.975 * n)], 4)]


pairs = [json.loads(l) for l in (HERE / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]
res, rows = {}, []
for d in ("a", "b"):
    runs = [{r["index"]: r for r in map(json.loads, (OUT / f"human_zh_{d}/r{k}/chinese_paper_native_indices_{d}_raw.jsonl").read_text(encoding="utf-8").splitlines())} for k in (1, 2, 3)]
    for p in (p for p in pairs if p["direction"] == d):
        i = p["index"]
        if "sentence" in runs[0][i]:
            assert runs[0][i]["sentence"] == p["sentence"]
        rows.append(dict(direction=d, doc=p["source_file"], human=f1(p["alt_graph"], p["gold"]),
                         system=statistics.fmean(f1(r[i]["pred_raw"], p["gold"]) for r in runs),
                         runs=[f1(r[i]["pred_raw"], p["gold"]) for r in runs],
                         human_core=f1(p["alt_graph"], p["gold"], True),
                         system_core=statistics.fmean(f1(r[i]["pred_raw"], p["gold"], True) for r in runs),
                         parsed=sum(bool(r[i]["pred_raw"]) for r in runs)))


def summ(sub):
    m = lambda k: round(statistics.fmean(r[k] for r in sub), 4)
    return dict(n=len(sub), human=m("human"), system=m("system"), diff=round(m("system") - m("human"), 4),
                ci95=boot([r["system"] - r["human"] for r in sub]),
                run_means=[round(statistics.fmean(r["runs"][k] for r in sub), 4) for k in range(3)],
                human_core=m("human_core"), system_core=m("system_core"),
                core_ci95=boot([r["system_core"] - r["human_core"] for r in sub]),
                system_ge_human=sum(r["system"] >= r["human"] for r in sub), parsed=sum(r["parsed"] for r in sub))


res = dict(both=summ(rows), **{f"gold_{d}": summ([r for r in rows if r["direction"] == d]) for d in "ab"},
           by_doc={doc: summ([r for r in rows if r["doc"] == doc]) for doc in sorted({r["doc"] for r in rows})})
print(json.dumps(res, indent=1))
(HERE / "RESULT.json").write_text(json.dumps(res, indent=1))
