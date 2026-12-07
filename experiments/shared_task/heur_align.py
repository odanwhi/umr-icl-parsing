"""Rule-based node-token alignment for a UMR sentence graph.

A node is aligned to the tokens whose lower-cased form equals its concept without sense suffix, or shares a
prefix of at least 4 characters with it; :op strings of name nodes align to their tokens; person/thing nodes
with :refer-person are aligned to a matching pronoun token. Everything else is 0-0.
"""
import re

PRON = {("1st", "singular"): {"i", "me", "my", "mine", "myself"}, ("1st", "plural"): {"we", "us", "our", "ours"},
        ("2nd", "singular"): {"you", "your", "yours"}, ("2nd", "plural"): {"you", "your", "yours"},
        ("3rd", "singular"): {"he", "him", "his", "she", "her", "hers", "it", "its"},
        ("3rd", "plural"): {"they", "them", "their", "theirs"}}


def nodes(graph):
    """(var, concept, attribute dict, list of :opN strings) for each node in a PENMAN string."""
    out = []
    for m in re.finditer(r"\((\S+)\s*/\s*([^\s()]+)", graph):
        var, concept = m.group(1), m.group(2)
        depth, i, own = 1, m.end(), ""
        while i < len(graph) and depth:
            c = graph[i]
            depth += (c == "(") - (c == ")")
            if depth == 1:
                own += c
            i += 1
        attrs = dict(re.findall(r":([\w-]+)\s+([^\s():]+)", own))
        ops = re.findall(r':op\d+\s+"([^"]+)"', own)
        out.append((var, concept, attrs, ops))
    return out


def align(graph, tokens):
    low = [t.lower() for t in tokens]
    used, res = set(), []
    for var, concept, attrs, ops in nodes(graph):
        base = re.sub(r"-\d+$", "", concept.strip('"')).lower()
        hit = []
        if ops:
            hit = [j for j, t in enumerate(low) for o in ops if t == o.lower()]
        elif "refer-person" in attrs and concept in ("person", "thing"):
            cand = PRON.get((attrs.get("refer-person"), attrs.get("refer-number")), set())
            hit = [j for j, t in enumerate(low) if t in cand and j not in used][:1]
        elif base and not base.endswith("-91") and base not in ("and", "or", "person", "thing", "name", "event", "but"):
            hit = [j for j, t in enumerate(low) if t == base] or \
                  [j for j, t in enumerate(low) if len(base) >= 4 and len(t) >= 4 and (t.startswith(base[:4]) or base.startswith(t[:4]))]
            hit = [j for j in hit if j not in used][:1] or hit[:1]
        used.update(hit)
        res.append((var, ", ".join(f"{j + 1}-{j + 1}" for j in sorted(set(hit))) if hit else "0-0"))
    return res
