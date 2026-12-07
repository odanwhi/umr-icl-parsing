"""Sentence-level Smatch++ on the shared-task test sets for several systems, runs averaged per sentence,
with paired bootstrap intervals for each system minus Orange (the stronger shared-task system on Smatch).

usage: compare_systems.py NAME=DIR1[,DIR2,...] [NAME=...]
  each DIR holds <code>_raw.jsonl (rows: file, i, pred_raw)
"""
import glob, json, random, statistics, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from score_smatch import R, f1, graphs, gold_graphs  # noqa: E402

CODES = ["arp", "nv", "zh", "en"]


def boot(d, n=10000):
    rng = random.Random(0); m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(100 * m[int(.025 * n)], 1), round(100 * m[int(.975 * n)], 1)]


systems = {}
for arg in sys.argv[1:]:
    name, dirs = arg.split("=", 1)
    systems[name] = dirs.split(",")

res = {}
for code in CODES:
    gold, orange = {}, {}
    for g in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))):
        n = Path(g).name
        G, O = gold_graphs(g), graphs(R / f"system-outputs/orange/{n}")
        for i, gg in enumerate(G):
            gold[(n, i)] = gg; orange[(n, i)] = f1(O[i] if i < len(O) else "", gg)
    res[code] = {"orange": round(100 * statistics.fmean(orange.values()), 1)}
    for name, dirs in systems.items():
        runs = []
        for d in dirs:
            p = Path(d) / f"{code}_raw.jsonl"
            rows = {(r["file"], r["i"]): r for r in map(json.loads, open(p))} if p.exists() else {}
            runs.append({k: f1((rows.get(k) or {}).get("pred_raw") or "", g) for k, g in gold.items()})
        per = {k: statistics.fmean(r[k] for r in runs) for k in gold}
        parsed = [sum(bool(((json.loads(l)).get("pred_raw"))) for l in open(Path(d) / f"{code}_raw.jsonl")) for d in dirs
                  if (Path(d) / f"{code}_raw.jsonl").exists()]
        res[code][name] = dict(f1=round(100 * statistics.fmean(per.values()), 1),
                               runs=[round(100 * statistics.fmean(r.values()), 1) for r in runs],
                               minus_orange=boot([per[k] - orange[k] for k in gold]),
                               parsed=parsed, n=len(gold))
print(json.dumps(res, indent=1))
(HERE / "RESULT_systems.json").write_text(json.dumps(res, indent=1))
