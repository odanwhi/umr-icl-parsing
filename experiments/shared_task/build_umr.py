"""Write official-format .umr files from sentence graphs, using the gold test files as the template
(same sentence blocks, tokens and meta lines). Alignments come from heur_align.py unless given.

build(gold_path, graphs, out_path, keep_gold_doc=False)
  graphs: list of PENMAN strings, one per sentence (None/'' = empty graph)
"""
import re
from heur_align import align

SEP = "#" * 80


def rename_vars(graph, n):
    """Rename every variable to s{n}x{k} so variables are unique in the document."""
    vs = re.findall(r"\((\S+)\s*/", graph)
    mapping = {v: f"s{n}x{k + 1}" for k, v in enumerate(dict.fromkeys(vs))}
    def sub(m):
        # a token right after "/" is a concept, even when it equals a variable name, e.g. (i / i)
        if graph[:m.start()].rstrip().endswith("/"):
            return m.group(0)
        return mapping.get(m.group(0), m.group(0))
    # replace whole-token occurrences of old variables (definitions and re-entrancies)
    return re.sub(r"(?<![\w\-\"])(" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")(?![\w\-])",
                  sub, graph) if mapping else graph


def build(gold_path, graphs, out_path, keep_gold_doc=False, rename=True, alignments=None):
    text = open(gold_path, encoding="utf-8").read()
    blocks = text.split(SEP)
    out, k = [], 0
    for b in blocks:   # the first block can already be a sentence (en-0000 has no leading separator)
        if "# sentence level graph:" not in b:
            out.append(b); continue
        n = k + 1
        head = b[:b.index("# sentence level graph:")]
        words = re.search(r"^Words:[ \t]*(.*)$", head, re.M).group(1).split()
        g = graphs[k] if k < len(graphs) else ""
        g = (rename_vars(" ".join(g.split()), n) if rename else " ".join(g.split())) if g and g.startswith("(") else ""
        al = (alignments[k] if alignments is not None and k < len(alignments) and alignments[k] else align(g, words)) if g else []
        doc = re.search(r"# document level annotation:\s*\n(.*?)\s*$", b, re.S)
        doc_block = doc.group(1).strip() if (keep_gold_doc and doc) else f"(s{n}s0 / sentence)"
        # one empty line between blocks; two would end the sentence (an empty graph must not add a line)
        body = ("# sentence level graph:\n" + (g + "\n" if g else "") + "\n# alignment:\n" +
                "".join(f"{v}: {a}\n" for v, a in al) + "\n# document level annotation:\n" + doc_block + "\n\n\n")
        out.append(head + body)
        k += 1
    open(out_path, "w", encoding="utf-8").write(SEP.join(out))
    return k
