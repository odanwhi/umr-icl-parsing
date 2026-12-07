#!/usr/bin/env python3
"""Root-concept mismatches of drafts against gold (Section 5.4): how many involve an abstract concept, and the
most common gold/draft root pairs. Usage: root_mismatch.py <raw.jsonl>"""
import json, re, sys
from collections import Counter

import penman

ABSTRACT = {"and", "or", "multi-sentence", "but", "person", "thing", "name"}


def root(graph):
    try:
        g = penman.decode(graph)
        return next(c for v, _, c in g.instances() if v == g.top)
    except Exception:
        return None


def abstract(concept):
    return concept is not None and (bool(re.search(r"-9\d$", concept)) or concept in ABSTRACT
                                    or concept.endswith("-entity") or concept.endswith("-quantity"))


rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
pairs = [(root(r["gold_raw"]), root(r["pred_raw"]) if r["pred_raw"] else None) for r in rows]
mismatch = [(g, p) for g, p in pairs if g != p]
print(json.dumps(dict(sentences=len(rows), mismatches=len(mismatch),
                      neither_abstract=sum(not abstract(g) and not abstract(p) for g, p in mismatch),
                      top_pairs=Counter(f"{g} -> {p}" for g, p in mismatch).most_common(5),
                      gold_root_counts=Counter(g for g, _ in pairs).most_common(5)), ensure_ascii=False, indent=1))
