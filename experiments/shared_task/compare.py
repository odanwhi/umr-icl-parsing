"""Claude drafts vs the two shared-task systems on the same test sentences, sentence-level Smatch++ (ILP).
Paired bootstrap over sentences for Claude minus each team. English is also reported without the test
sentences that occur verbatim in the shared-task training data."""
import glob, json, random, statistics, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run import LANG, R, read  # noqa: E402
from score_smatch import f1, graphs, gold_graphs  # noqa: E402

OUT = HERE.parents[1] / "outputs/api_opus55/shared_task"
key = lambda s: " ".join(s.split()).lower()


def boot(d, n=10000):
    rng = random.Random(0); m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(m[int(.025 * n)], 4), round(m[int(.975 * n)], 4)]


res = {}
for code in sys.argv[1:] or ["arp", "nv", "zh", "en"]:
    path = OUT / f"{code}_raw.jsonl"
    if not path.exists():
        continue
    ours = {(r["file"], r["i"]): r for r in map(json.loads, path.read_text().splitlines())}
    seen = {key(s) for sub in ("training-clean", "training-dirty") for f in glob.glob(str(R / sub / LANG[code] / "*.umr")) for s, _ in read(f)}
    rows = []
    for gold in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))):
        name = Path(gold).name
        G = gold_graphs(gold); T = read(gold)
        teams = {t: graphs(R / f"system-outputs/{t}/{name}") for t in ("orange", "sema")}
        for i, g in enumerate(G):
            if (name, i) not in ours:
                continue
            row = dict(sentence=T[i][0], in_training=key(T[i][0]) in seen and len(T[i][0].split()) >= 3,
                       claude=f1(ours[(name, i)]["pred_raw"], g))
            for t, S in teams.items():
                row[t] = f1(S[i] if i < len(S) else "", g)
            rows.append(row)

    def summ(sub):
        m = lambda k: round(statistics.fmean(r[k] for r in sub), 4)
        return dict(n=len(sub), claude=m("claude"), orange=m("orange"), sema=m("sema"),
                    claude_minus_orange=boot([r["claude"] - r["orange"] for r in sub]),
                    claude_minus_sema=boot([r["claude"] - r["sema"] for r in sub]),
                    parsed=sum(bool(ours_r["pred_raw"]) for ours_r in ours.values()))
    res[code] = summ(rows)
    if code == "en":
        res["en_not_in_training"] = summ([r for r in rows if not r["in_training"]])
print(json.dumps(res, indent=1))
(HERE / "RESULT.json").write_text(json.dumps(res, indent=1))
