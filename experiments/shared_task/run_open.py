"""Same shared-task setting as run.py (same retrieval, prompt, k=15, training files only, no translation),
with an open-weight model through OpenRouter.

usage: run_open.py MODEL TAG RUN LANG_CODE [LANG_CODE ...]
  e.g. run_open.py deepseek/deepseek-v4.1-flash-1017 deepseek 1 arp nv zh en
Writes outputs/open_<TAG>/shared_task/r<RUN>/<code>_raw.jsonl
"""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).parent
model, tag, run_id, codes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.argv = [sys.argv[0]]                      # run.py executes its CLI on import otherwise
sys.path.insert(0, str(HERE))
from run import LANG, R, read  # noqa: E402
import glob  # noqa: E402
from eval_docexcluded import PROMPT_NATIVE, build_prompt, extract_umr  # noqa: E402
from nl2umr_pipeline import Retriever  # noqa: E402

SYSTEM = "You are a semantic annotation system. Follow the instructions in the user message exactly and output only what it asks for."


def call(prompt, attempts=3):
    body = {"model": model, "max_tokens": 16000, "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    if "deepseek" in model:
        body["reasoning"] = {"effort": "medium"}          # comparable to Opus with effort medium
    h = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    for k in range(attempts):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=h, json=body, timeout=600)
            r.raise_for_status(); d = r.json()
            return d["choices"][0]["message"].get("content") or "", d.get("usage", {}), d.get("provider")
        except Exception:
            time.sleep(5 * (k + 1))
    return None, None, None


def run(code):
    lang = LANG[code]
    pool = [(s, g) for sub in ("training-clean", "training-dirty") for f in sorted(glob.glob(str(R / sub / lang / "*.umr")))
            for s, g in read(f) if s and g.startswith("(")]
    tests = [(Path(f).name, i, s, g) for f in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))) for i, (s, g) in enumerate(read(f))]
    out = HERE.parents[1] / f"outputs/open_{tag}/shared_task/r{run_id}/{code}_raw.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["file"], r["i"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    todo = [t for t in tests if (t[0], t[1]) not in done]
    print(dict(model=model, run=run_id, lang=code, pool=len(pool), todo=len(todo)), flush=True)
    if not todo:
        return
    retriever = Retriever("all-mpnet-base-v2" if code == "en" else "paraphrase-multilingual-mpnet-base-v2")
    retriever.index([s for s, _ in pool], [g for _, g in pool])
    queries = retriever.model.encode([t[2] for t in todo], normalize_embeddings=True, show_progress_bar=False)

    def one(t, q):
        sim = retriever.train_emb @ q
        top = sim.argsort()[::-1][:15]
        prompt = build_prompt(PROMPT_NATIVE, [(retriever.train_sents[j], retriever.train_umrs[j], float(sim[j])) for j in top], t[2], None)
        text, usage, provider = call(prompt)
        return dict(file=t[0], i=t[1], sentence=t[2], gold_raw=t[3], response=text, usage=usage, provider=provider,
                    model=model, pred_raw=extract_umr(text) if text else None)

    failed = 0
    with ThreadPoolExecutor(6) as ex, out.open("a") as f:
        for row in ex.map(lambda a: one(*a), zip(todo, queries)):
            if row["usage"] is None:
                failed += 1; continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
    print(dict(lang=code, saved=len(out.read_text().splitlines()), failed=failed), flush=True)


from dotenv import load_dotenv  # noqa: E402
load_dotenv(HERE.parents[1] / ".env")
for c in codes:
    run(c)
