"""Chinese: two documents are annotated twice in separate files (0015/0019, 0010/0020).
For each direction, the twin files are removed from the dataset (so the other annotation of the same
sentence can never be an example) and the shared sentences of the kept files become the test set."""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
import sys
sys.path.insert(0, str(HERE.parents[1] / "code"))
from paths import DATASET_NATIVE
SRC = DATASET_NATIVE / "chinese"
TWINS = [("chinese_umr-0015.umr", "chinese_umr-0019.umr"), ("chinese_umr-0010.umr", "chinese_umr-0020.umr")]
sents = SRC.joinpath("sentences.txt").read_text(encoding="utf-8").splitlines()
graphs = SRC.joinpath("umr_graphs.txt").read_text(encoding="utf-8").splitlines()
metas = [json.loads(l) for l in SRC.joinpath("metadata.jsonl").read_text(encoding="utf-8").splitlines()]
k = lambda s: " ".join(s.split())
by = {}
for s, g, m in zip(sents, graphs, metas):
    by.setdefault(m["source_file"], {}).setdefault(k(s), g)
pairs = []
for direction in ("a", "b"):
    keep = [a if direction == "a" else b for a, b in TWINS]
    drop = {b if direction == "a" else a for a, b in TWINS}
    rows = [(s, g, m) for s, g, m in zip(sents, graphs, metas) if m["source_file"] not in drop]
    out = HERE / f"data_{direction}" / "chinese"; out.mkdir(parents=True, exist_ok=True)
    out.joinpath("sentences.txt").write_text("".join(r[0] + "\n" for r in rows), encoding="utf-8")
    out.joinpath("umr_graphs.txt").write_text("".join(r[1] + "\n" for r in rows), encoding="utf-8")
    out.joinpath("metadata.jsonl").write_text("".join(json.dumps(r[2], ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    twin = {a: b for a, b in TWINS} | {b: a for a, b in TWINS}
    idx = []
    for i, (s, g, m) in enumerate(rows):
        f = m["source_file"]
        if f in keep and k(s) in by.get(twin[f], {}):
            idx.append(i)
            pairs.append(dict(direction=direction, index=i, sentence=s, source_file=f, gold=g, alt_file=twin[f], alt_graph=by[twin[f]][k(s)]))
    (HERE / f"indices_{direction}.json").write_text(json.dumps(idx))
    print(direction, "dataset", len(rows), "tests", len(idx))
(HERE / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
