"""Same 135 sentences, same prompt and model, but the 15 examples come only from English documents
annotated in UMR style (pronouns as person + :refer-person), never from the sentence's own document.
Tests whether the low scores on these documents come from the AMR-style examples retrieval returns."""
import json, re, statistics, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from dotenv import load_dotenv  # noqa: E402
from eval_docexcluded import (PROMPT_NATIVE, ROOT, build_prompt, call_openrouter_anthropic,  # noqa: E402
                              extract_umr, load, paper_split)
from nl2umr_pipeline import Retriever  # noqa: E402

load_dotenv(ROOT / ".env")
from paths import DATASET_NATIVE
sentences, golds, docs, _ = load("english", DATASET_NATIVE, native=True)
pron = re.compile(r"/ (i|you|he|she|it|we|they|me|him|her|us|them)\)")
count = defaultdict(lambda: [0, 0])
for g, d in zip(golds, docs):
    count[d][0] += ":refer-person" in g
    count[d][1] += bool(pron.search(g))
umr_docs = {d for d, (r, p) in count.items() if r > p}
train = set(paper_split("english", len(sentences))[0])
tests = json.loads((HERE / "alt_indices.json").read_text())
pool = [i for i in range(len(sentences)) if docs[i] in umr_docs and (i in train or i in tests)]

retriever = Retriever("all-mpnet-base-v2")
retriever.index([sentences[i] for i in pool], [golds[i] for i in pool])
queries = retriever.model.encode([sentences[i] for i in tests], normalize_embeddings=True, show_progress_bar=False)
out = HERE.parents[1] / "outputs/api_opus55/human_alt_umrstyle/english_alt_umrstyle_raw.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
done = {json.loads(l)["index"] for l in out.read_text().splitlines()} if out.exists() else set()


def one(i, q):
    sim = retriever.train_emb @ q
    allowed = [j for j in sim.argsort()[::-1] if docs[pool[j]] != docs[i]][:15]
    prompt = build_prompt(PROMPT_NATIVE, [(retriever.train_sents[j], retriever.train_umrs[j], float(sim[j])) for j in allowed],
                          sentences[i], None)
    response, usage = call_openrouter_anthropic(prompt, "anthropic/claude-opus-5.5", "medium")
    return dict(index=i, sentence=sentences[i], source_file=docs[i], gold_raw=golds[i], response=response, usage=usage,
                pred_raw=extract_umr(response) if response else None, example_indices=[pool[j] for j in allowed])


print(dict(umr_docs=len(umr_docs), pool=len(pool), tests=len(tests), todo=len(set(tests) - done)), flush=True)
with ThreadPoolExecutor(1) as ex, out.open("a") as f:
    for row in ex.map(lambda a: one(*a), [(i, q) for i, q in zip(tests, queries) if i not in done]):
        if row["usage"] is None:
            continue
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
print("saved", len(out.read_text().splitlines()))
