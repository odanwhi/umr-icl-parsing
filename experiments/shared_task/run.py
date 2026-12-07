"""Draft the DMR 2026 shared-task test sentences (UMR 2.2 test-gold) under the participants' conditions:
examples come only from the shared-task training files (clean + dirty) of the language, the input is the
tokenized sentence without translation, and the prompt, model and k=15 are those of eval_docexcluded.py.

usage: run.py LANG_CODE [LANG_CODE ...]      (arp nv en zh)
"""
import glob, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from dotenv import load_dotenv  # noqa: E402
from build_native_datasets import repair  # noqa: E402
from eval_docexcluded import PROMPT_NATIVE, ROOT, build_prompt, call_openrouter_anthropic, extract_umr  # noqa: E402
from nl2umr_pipeline import Retriever  # noqa: E402

load_dotenv(ROOT / ".env")
from paths import UMR22_RAW as R  # noqa: E402
LANG = dict(arp="arapaho", nv="navajo", en="english", zh="chinese", cs="czech", la="latin")
MODEL = "anthropic/claude-opus-5.5"


def read(path):
    """(tokens, graph) for every sentence block; graph may be '' when the block has none."""
    out = []
    for block in Path(path).read_text(encoding="utf-8").split("#" * 80):
        words = re.search(r"^Words:[ \t]*(.*)$", block, re.MULTILINE)
        if not words:
            continue
        graph = re.search(r"# sentence level graph:\s*\n(.*?)(?:\n# alignment:|\n# document level|\Z)", block, re.DOTALL)
        out.append((" ".join(words.group(1).split()), repair(" ".join(graph.group(1).split())) if graph else ""))
    return out


def run(code):
    lang = LANG[code]
    pool = [(s, g) for sub in ("training-clean", "training-dirty") for f in sorted(glob.glob(str(R / sub / lang / "*.umr")))
            for s, g in read(f) if s and g.startswith("(")]
    tests = [(Path(f).name, i, s, g) for f in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))) for i, (s, g) in enumerate(read(f))]
    out = HERE.parents[1] / f"outputs/api_opus55/shared_task/{code}_raw.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["file"], r["i"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [t for t in tests if (t[0], t[1]) not in done]
    print(dict(lang=code, pool=len(pool), tests=len(tests), todo=len(todo)), flush=True)
    if not todo:
        return
    retriever = Retriever("all-mpnet-base-v2" if code == "en" else "paraphrase-multilingual-mpnet-base-v2")
    retriever.index([s for s, _ in pool], [g for _, g in pool])
    queries = retriever.model.encode([t[2] for t in todo], normalize_embeddings=True, show_progress_bar=False)

    def one(t, q):
        sim = retriever.train_emb @ q
        top = sim.argsort()[::-1][:15]
        prompt = build_prompt(PROMPT_NATIVE, [(retriever.train_sents[j], retriever.train_umrs[j], float(sim[j])) for j in top], t[2], None)
        response, usage = call_openrouter_anthropic(prompt, MODEL, "medium")
        return dict(file=t[0], i=t[1], sentence=t[2], gold_raw=t[3], response=response, usage=usage,
                    pred_raw=extract_umr(response) if response else None, max_example_similarity=float(sim[top[0]]))

    failed = 0
    with ThreadPoolExecutor(1) as ex, out.open("a") as f:
        for row in ex.map(lambda a: one(*a), zip(todo, queries)):
            if row["usage"] is None:
                failed += 1
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    print(dict(lang=code, saved=len(out.read_text().splitlines()), failed=failed), flush=True)


if __name__ == "__main__":
    for code in sys.argv[1:]:
        run(code)
