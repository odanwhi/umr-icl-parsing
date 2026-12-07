#!/usr/bin/env python3
"""Table 5 diagnostics of drafts against gold, ignoring structure: mean number of concept nodes in gold and
prediction, multiset F1 of concept names and of role labels, and the share of sentences whose root concept
matches. Unreadable outputs count as empty graphs. Usage: diagnostics.py <raw.jsonl> [...]"""
import json, sys
from collections import Counter

import penman


def parts(graph):
    try:
        g = penman.decode(graph)
    except Exception:
        return Counter(), Counter(), None, 0
    concepts = Counter(t for _, _, t in g.instances())
    roles = Counter(r for _, r, _ in g.edges() + g.attributes())
    root = next((t for v, _, t in g.instances() if v == g.top), None)
    return concepts, roles, root, len(g.instances())


def f1(pred, gold):
    overlap = sum((pred & gold).values())
    p = overlap / sum(pred.values()) if pred else 0.0
    r = overlap / sum(gold.values()) if gold else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        n = len(rows); acc = dict(gold=0, pred=0, concept=0., role=0., root=0)
        for row in rows:
            gc, gr, groot, gn = parts(row["gold_raw"])
            pc, pr, proot, pn = parts(row["pred_raw"]) if row["pred_raw"] else (Counter(), Counter(), None, 0)
            acc["gold"] += gn; acc["pred"] += pn
            acc["concept"] += f1(pc, gc); acc["role"] += f1(pr, gr); acc["root"] += proot is not None and proot == groot
        print(json.dumps(dict(file=path, n=n, gold=round(acc["gold"] / n, 1), pred=round(acc["pred"] / n, 1),
                              concept=round(100 * acc["concept"] / n, 1), role=round(100 * acc["role"] / n, 1),
                              root=round(100 * acc["root"] / n, 1))))


if __name__ == "__main__":
    main()
