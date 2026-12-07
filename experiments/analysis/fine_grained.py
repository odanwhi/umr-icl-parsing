"""Fine-grained evaluation of shared-task sentence graphs, in the spirit of Damonte et al. (2017).

Every triple that Smatch++ scores is put in one category, and each category is scored with the optimal variable
mapping of the main score (ILP), micro-averaged over the sentences of a language:
  concepts        :instance triples          root      the :root triple
  names           :opN triples of name nodes  negation  :polarity triples
  participant     participant roles (:ARGn, :actor, :undergoer, :theme, ...)
  non-participant all other relations between nodes
  aspect, modal-strength, refer-person, refer-number: the attribute triples
Also writes per-sentence Smatch++ for every system with sentence length, for the length analysis.

usage: fine_grained.py SYSTEM=DIR[,DIR...] ...   (DIRs hold <code>_raw.jsonl; several DIRs = runs, first used for tuples)
Orange and Sema are always included from the UMR 2.2 release.
"""
import glob, json, re, statistics, sys
from collections import Counter
from pathlib import Path

import penman

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "shared_task"))
from run import R, read  # noqa: E402
from score_smatch import f1 as smatch, graphs, gold_graphs as read_gold  # noqa: E402

CODES = ["arp", "nv", "zh", "en", "cs", "la", "it"]
PARTICIPANT = re.compile(r"^:(ARG\d|actor|undergoer|theme|recipient|experiencer|stimulus|force|causer|goal|start|"
                         r"instrument|affectee|companion|material|source|cause|beneficiary|place|destination)$")
ATTRS = ["aspect", "modal-strength", "refer-person", "refer-number"]
CATS = ["concepts", "root", "names", "negation", "participant", "non-participant"] + ATTRS


from smatchpp import Smatchpp, solvers  # noqa: E402
from eval_docexcluded import safe  # noqa: E402
SP = Smatchpp(alignmentsolver=solvers.ILP())


def category(rel, src_concept, tgt):
    if rel == ":instance":
        return "concepts"
    if rel == ":root":
        return "root"
    if rel == ":polarity":
        return "negation"
    if re.match(r"^:op\d+$", rel) and src_concept == "name":
        return "names"
    if rel[1:] in ATTRS:
        return rel[1:]
    if PARTICIPANT.match(rel):
        return "participant"
    return "non-participant"


def matched_counts(pred, gold):
    """Per-category counts (pred triples, gold triples, matched triples) under the optimal Smatch++ alignment
    (ILP), so that every category is scored with the variable mapping of the main score."""
    from collections import Counter
    P, G, M = Counter(), Counter(), Counter()
    try:
        g2 = SP.graph_standardizer.standardize(SP.graph_reader.string2graph(safe(gold)))
    except Exception:
        return P, G, M
    try:
        g1 = SP.graph_standardizer.standardize(SP.graph_reader.string2graph(safe(pred))) if pred and pred.startswith("(") else []
    except Exception:
        g1 = []
    if not g1:
        g1 = []
    T1, T2, v1, v2 = SP.graph_pair_preparer.prepare_get_vars(g1, g2) if g1 else ([], SP.graph_pair_preparer.prepare_get_vars(g2, g2)[1], set(), set())
    c1 = {a: b for a, r, b in T1 if r == ":instance"}
    c2 = {a: b for a, r, b in T2 if r == ":instance"}
    cat1 = [category(r, c1.get(a), b) for a, r, b in T1]
    cat2 = [category(r, c2.get(a), b) for a, r, b in T2]
    for c in cat1:
        P[c] += 1
    for c in cat2:
        G[c] += 1
    if not T1:
        return P, G, M
    al, vi, _ = SP.graph_aligner.align(T1, T2, v1, v2)
    idx2 = {i: v for v, i in vi.items() if v in v2}
    mapping = {v: idx2.get(int(al[vi[v]])) for v in v1 if vi[v] < len(al) and int(al[vi[v]]) >= 0}
    gold_left = Counter(zip(T2, cat2))
    for t, c in zip(T1, cat1):
        a, r, b = t
        mt = (mapping.get(a, a), r, mapping.get(b, b) if b in v1 else b)
        if gold_left[(mt, c)] > 0:
            gold_left[(mt, c)] -= 1
            M[c] += 1
    return P, G, M


def micro(counts):
    """counts: list of (P, G, M) Counters -> {category: F1 in percent, or None without gold or pred triples}."""
    out = {}
    for c in CATS:
        p = sum(x[0][c] for x in counts); g = sum(x[1][c] for x in counts); m = sum(x[2][c] for x in counts)
        if p + g == 0:
            out[c] = None
            continue
        pr, rc = m / p if p else 0, m / g if g else 0
        out[c] = round(100 * 2 * pr * rc / (pr + rc), 1) if pr + rc else 0.0
        out[c + "_gold"] = g
    return out


def main():
    systems = {}
    for arg in sys.argv[1:]:
        name, dirs = arg.split("=", 1)
        systems[name] = [Path(d) for d in dirs.split(",")]
    result, per_sentence = {}, []
    for code in CODES:
        golds = sorted(glob.glob(str(R / f"test-gold/{code}-*.umr")))
        if not golds:
            continue
        keys, gold_graphs, sentences = [], [], []
        for path in golds:
            name = Path(path).name
            G = read_gold(path)  # the gold reader of compare.py, so Smatch++ matches the paper's tables
            for i, (s, _) in enumerate(read(path)):
                keys.append((name, i)); gold_graphs.append(G[i]); sentences.append(s)
        preds = {}
        for team in ("orange", "sema"):
            by = {}
            for path in golds:
                name = Path(path).name
                sysfile = R / f"system-outputs/{team}/{name}"
                G = graphs(sysfile) if sysfile.exists() else []
                for i in range(len(read(path))):
                    by[(name, i)] = " ".join(G[i].split()) if i < len(G) else ""
            preds[team] = [[by[k] for k in keys]]
        for sysname, dirs in systems.items():
            runs = []
            for d in dirs:
                f = d / f"{code}_raw.jsonl"
                if not f.exists():
                    continue
                rows = {(r["file"], r["i"]): r.get("pred_raw") or "" for r in map(json.loads, f.read_text().splitlines())}
                if all(k in rows for k in keys):
                    runs.append([rows[k] for k in keys])
            if runs:
                preds[sysname] = runs
        result[code] = {}
        for sysname, runs in preds.items():
            cats = micro([matched_counts(p, g) for p, g in zip(runs[0], gold_graphs)])
            scores = [statistics.fmean(smatch(p, g) for p in (run[j] for run in runs)) for j, g in enumerate(gold_graphs)]
            cats["smatch"] = round(100 * statistics.fmean(scores), 1)
            cats["runs"] = len(runs)
            result[code][sysname] = cats
            for j, sc in enumerate(scores):
                per_sentence.append(dict(lang=code, file=keys[j][0], i=keys[j][1], system=sysname,
                                         tokens=len(sentences[j].split()), f1=sc))
        print(code, json.dumps({s: v["smatch"] for s, v in result[code].items()}), flush=True)
    (HERE / "FINE_GRAINED.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    (HERE / "per_sentence_shared.jsonl").write_text("\n".join(json.dumps(r) for r in per_sentence) + "\n")


if __name__ == "__main__":
    main()
