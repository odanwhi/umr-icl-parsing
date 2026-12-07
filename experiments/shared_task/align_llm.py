"""Node-token alignment for UMR sentence graphs with an LLM (second call after parsing).

For each sentence the model sees the numbered tokens, the graph, and eight aligned examples from the
shared-task clean training files of the language, and writes one 'variable: start-end' line per node.

usage: align_llm.py MODEL IN.jsonl OUT.jsonl [--workers N]
  IN.jsonl rows need: file, i, sentence (tokens joined by spaces), graph
"""
import argparse, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from dotenv import load_dotenv

HERE = Path(__file__).parent
load_dotenv(HERE.parents[1] / ".env")
sys.path.insert(0, str(HERE.parents[1] / "code"))
from paths import UMR22_RAW as R  # noqa: E402
LANG = dict(arp="arapaho", nv="navajo", en="english", zh="chinese", cs="czech", la="latin", it="italian")
# where the aligned examples come from: the clean training files of the language, except Latin (only dirty
# files) and Italian (no training data; English clean files)
SOURCE = dict(la=("training-dirty", "latin"), it=("training-clean", "english"))

INSTRUCTION = """# UMR node-token alignment

For the input sentence and its UMR sentence graph, align every node variable to the tokens it comes from.
Tokens are numbered from 1. Write one line per variable in the order of the graph: `variable: start-end`,
with several ranges separated by commas, and `0-0` when no token corresponds (e.g. abstract concepts).
Follow the alignment practice of the examples. Output only the alignment lines.
"""


def examples(code, k=8):
    """First k short, fully aligned sentences of the clean training files of the language."""
    out = []
    sub, lang = SOURCE.get(code, ("training-clean", LANG[code]))
    for f in sorted((R / sub / lang).glob("*.umr")):
        for b in f.read_text(encoding="utf-8").split("#" * 80):
            w = re.search(r"^Words:[ \t]*(.*)$", b, re.M)
            g = re.search(r"# sentence level graph:\s*\n(.*?)\n\s*\n# alignment:\s*\n(.*?)(?:\n\s*\n|\Z)", b, re.S)
            if not (w and g):
                continue
            toks, graph, al = w.group(1).split(), " ".join(g.group(1).split()), g.group(2).strip()
            if 4 <= len(toks) <= 14 and al and len(graph) < 600:
                out.append((toks, graph, al))
            if len(out) == k:
                return out
    return out


def numbered(toks):
    return " ".join(f"{j + 1}:{t}" for j, t in enumerate(toks))


def prompt(code, toks, graph):
    p = INSTRUCTION + "\n## EXAMPLES\n\n"
    for t, g, a in EX[code]:
        p += f"Tokens: {numbered(t)}\nGraph: {g}\nAlignment:\n{a}\n\n"
    return p + f"## INPUT\nTokens: {numbered(toks)}\nGraph: {graph}\nAlignment:\n"


def call(model, text, attempts=3):
    body = {"model": model, "max_tokens": 4000, "temperature": 0, "messages": [{"role": "user", "content": text}]}
    if model.startswith("anthropic/"):
        body = {k: v for k, v in body.items() if k != "temperature"} | {"provider": {"order": ["Anthropic"], "allow_fallbacks": False},
                                                                       "reasoning": {"effort": "medium"}}
    else:
        body["reasoning"] = {"enabled": False}   # reasoning models otherwise spend the whole budget thinking
    h = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    for _ in range(attempts):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=h, json=body, timeout=300)
            r.raise_for_status(); d = r.json()
            return d["choices"][0]["message"].get("content") or "", d.get("usage", {})
        except Exception:
            continue
    return None, None


def parse(text, graph):
    vs = re.findall(r"\((\S+)\s*/", graph)
    got = dict(re.findall(r"^\s*(\S+?):\s*([0-9, -]+)\s*$", text or "", re.M))
    return [(v, re.sub(r"\s+", "", got.get(v, "0-0")).replace(",", ", ")) for v in vs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    EX = {c: examples(c) for c in LANG}
    rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]
    out = Path(a.out); done = {(r["file"], r["i"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [r for r in rows if (r["file"], r["i"]) not in done and r.get("graph", "").startswith("(")]
    print(dict(todo=len(todo), done=len(done)), flush=True)

    def one(r):
        code = r["file"].split("-")[0]
        text, usage = call(a.model, prompt(code, r["sentence"].split(), r["graph"]))
        return dict(file=r["file"], i=r["i"], alignment=parse(text, r["graph"]) if text is not None else None, raw=text, usage=usage)

    fail = 0
    with ThreadPoolExecutor(a.workers) as ex, out.open("a", encoding="utf-8") as f:
        for res in ex.map(one, todo):
            if res["alignment"] is None:
                fail += 1; continue
            f.write(json.dumps(res, ensure_ascii=False) + "\n"); f.flush()
    print(dict(saved=len(out.read_text().splitlines()), failed=fail), flush=True)
