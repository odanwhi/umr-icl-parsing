"""Paired bootstrap intervals and sentence-length breakdown from per_sentence_shared.jsonl (fine_grained.py).

Writes SHARED_STATS.json: for every language and every pair (system, reference) the mean difference in Smatch++
points with a 95% paired bootstrap interval over sentences (10,000 resamples), and mean F1 by length bucket.
English is also reported without the test sentences that occur verbatim in the training files.
"""
import glob, json, random, statistics, sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared_task"))
from run import R, read  # noqa: E402

LANG = dict(arp="arapaho", nv="navajo", en="english", zh="chinese", cs="czech", la="latin", it="italian")
BUCKETS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]
PAIRS = [("opus", "orange"), ("opus", "sema"), ("haiku", "orange"), ("haiku", "sema"), ("deepseek", "orange"),
         ("deepseek", "sema"), ("qwen", "orange"), ("opus_clean", "opus"), ("opus_clean", "orange"), ("opus_clean", "sema"), ("opus", "deepseek"),
         ("opus", "haiku")]


def boot(d, n=10000):
    rng = random.Random(0)
    m = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return [round(100 * m[int(.025 * n)], 1), round(100 * m[int(.975 * n)], 1)]


def main():
    rows = [json.loads(l) for l in (HERE / "per_sentence_shared.jsonl").read_text().splitlines()]
    by = defaultdict(dict)
    tokens = {}
    for r in rows:
        by[(r["lang"], r["system"])][(r["file"], r["i"])] = r["f1"]
        tokens[(r["file"], r["i"])] = r["tokens"]
    key = lambda s: " ".join(s.split()).lower()
    seen = {key(s) for sub in ("training-clean", "training-dirty") for f in glob.glob(str(R / sub / "english" / "*.umr")) for s, _ in read(f)}
    unseen = set()
    for g in sorted(glob.glob(str(R / "test-gold/en-*.umr"))):
        for i, (s, _) in enumerate(read(g)):
            if not (key(s) in seen and len(s.split()) >= 3):
                unseen.add((Path(g).name, i))
    out = {}
    langs = sorted({l for l, _ in by}, key=list(LANG).index)
    for lang in langs + ["en_unseen"]:
        base = "en" if lang == "en_unseen" else lang
        systems = {s: v for (l, s), v in by.items() if l == base}
        res = dict(mean={}, diff={}, length={})
        for s, v in systems.items():
            ids = [k for k in v if lang != "en_unseen" or k in unseen]
            res["mean"][s] = round(100 * statistics.fmean(v[k] for k in ids), 1)
            res["n"] = len(ids)
            for lo, hi in BUCKETS:
                b = [v[k] for k in ids if lo <= tokens[k] <= hi]
                if b:
                    res["length"].setdefault(f"{lo}-{hi}", {})[s] = [round(100 * statistics.fmean(b), 1), len(b)]
        for a, b in PAIRS:
            if a in systems and b in systems:
                ids = [k for k in systems[a] if lang != "en_unseen" or k in unseen]
                d = [systems[a][k] - systems[b][k] for k in ids]
                res["diff"][f"{a}-{b}"] = [round(100 * statistics.fmean(d), 1)] + boot(d)
        out[lang] = res
        print(lang, res["n"], res["mean"], {k: v for k, v in res["diff"].items()})
    (HERE / "SHARED_STATS.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
