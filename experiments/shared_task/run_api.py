"""Shared-task runs through the Claude API, for every test language and the design variants of the paper.

Same conditions as run.py (tokenized sentence without translation, prompt PROMPT_NATIVE, k nearest
examples by the paper's encoders), with these options:
  --pool all     clean + dirty training files of the language (the participants' data; run.py)
  --pool clean   only the clean training files
  Italian has no training data; its pool is always the clean training files of all other languages.
  --model, --effort, --run N (outputs/<out>/rN/<code>_raw.jsonl), --batch (Message Batches API, half price).

usage: run_api.py --out api_opus55/shared_task_runs --run 2 [--batch [--no-wait]] arp nv zh en cs la it
"""
import argparse, glob, hashlib, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "code"))
from dotenv import load_dotenv  # noqa: E402
from eval_docexcluded import (PROMPT_NATIVE, ROOT, anthropic_params, build_prompt, call_anthropic,  # noqa: E402
                              extract_umr, parse_reply)
from run import R, read  # noqa: E402

load_dotenv(ROOT / ".env")
LANG = dict(arp="arapaho", nv="navajo", en="english", zh="chinese", cs="czech", la="latin", it="italian")
from paths import EMB_CACHE as CACHE  # noqa: E402


def pool_of(code, which):
    if code == "it":
        subs, langs = ("training-clean",), [p.name for p in sorted((R / "training-clean").iterdir())]
    else:
        subs, langs = (("training-clean", "training-dirty") if which == "all" else ("training-clean",)), [LANG[code]]
    return [(s, g, f"{Path(f).parent.name}/{Path(f).name}") for sub in subs for lang in langs
            for f in sorted(glob.glob(str(R / sub / lang / "*.umr"))) for s, g in read(f) if s and g.startswith("(")]


def encode(model, name, texts):
    """Sentence embeddings, cached on disk (the Czech pool has 160,000 sentences)."""
    h = hashlib.sha1((name + "\n" + "\n".join(texts)).encode()).hexdigest()[:16]
    path = CACHE / f"{name.split('/')[-1]}_{h}.npy"
    if path.exists():
        return np.load(path)
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=len(texts) > 5000, batch_size=128)
    CACHE.mkdir(exist_ok=True)
    np.save(path, emb)
    return emb


def call_openrouter(prompt, model, attempts=3):
    """Same request as run_open.py: temperature 0, reasoning effort medium for DeepSeek."""
    import os, requests
    body = {"model": model, "max_tokens": 16000, "temperature": 0,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
    if "deepseek" in model:
        body["reasoning"] = {"effort": "medium"}
    h = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}
    for k in range(attempts):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=h, json=body, timeout=600)
            r.raise_for_status(); d = r.json()
            u = d.get("usage", {})
            return (d["choices"][0]["message"].get("content") or ""), dict(
                input=u.get("prompt_tokens", 0), output=u.get("completion_tokens", 0), cost=u.get("cost"),
                provider=d.get("provider"), model=d.get("model"), via="openrouter")
        except Exception:
            time.sleep(5 * (k + 1))
    return None, None


SYSTEM = ("You are a semantic annotation system. Follow the instructions in the user message exactly "
          "and output only what it asks for.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("langs", nargs="+")
    ap.add_argument("--out", required=True, help="directory under outputs/")
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--pool", choices=["all", "clean"], default="all")
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--backend", choices=["anthropic", "openrouter"], default="anthropic",
                    help="openrouter: open-weight models with the settings of run_open.py (temperature 0)")
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    models = {}
    for code in args.langs:
        out = HERE.parents[1] / "outputs" / args.out / f"r{args.run}" / f"{code}_raw.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        tests = [(Path(f).name, i, s, g) for f in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))) for i, (s, g) in enumerate(read(f))]
        done = {(r["file"], r["i"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
        todo = [t for t in tests if (t[0], t[1]) not in done]
        state = out.with_name(f"{code}_batch.json")
        print(dict(lang=code, tests=len(tests), todo=len(todo), out=str(out)), flush=True)
        if not todo and not state.exists():
            continue
        pool = pool_of(code, args.pool)
        name = "all-mpnet-base-v2" if code == "en" else "paraphrase-multilingual-mpnet-base-v2"
        model = models.setdefault(name, SentenceTransformer(name, device="cpu"))
        emb = encode(model, name, [s for s, _, _ in pool])
        queries = model.encode([t[2] for t in todo], normalize_embeddings=True, show_progress_bar=False)

        def prepare(t, q):
            sim = emb @ q
            top = np.argsort(-sim)[:args.k]
            prompt = build_prompt(PROMPT_NATIVE, [(pool[j][0], pool[j][1], float(sim[j])) for j in top], t[2], None)
            row = dict(file=t[0], i=t[1], sentence=t[2], gold_raw=t[3], model=args.model, effort=args.effort, pool=args.pool,
                       pool_size=len(pool), examples=[pool[j][2] for j in top], max_example_similarity=float(sim[top[0]]))
            return prompt, row

        prepared = [prepare(t, q) for t, q in zip(todo, queries)]
        if args.batch:
            import anthropic
            client = anthropic.Anthropic()
            if state.exists():
                info = json.loads(state.read_text())
            else:
                b = client.messages.batches.create(requests=[dict(custom_id=f"{code}_{n}", params=anthropic_params(p, args.model, args.effort))
                                                             for n, (p, _) in enumerate(prepared)])
                info = dict(id=b.id, keys=[[r["file"], r["i"]] for _, r in prepared])
                state.write_text(json.dumps(info))
            print(dict(lang=code, batch=info["id"], requests=len(info["keys"])), flush=True)
            if args.no_wait and client.messages.batches.retrieve(info["id"]).processing_status != "ended":
                continue
            while client.messages.batches.retrieve(info["id"]).processing_status != "ended":
                time.sleep(60)
            rows = {(r["file"], r["i"]): r for _, r in prepared}
            ok = 0
            with out.open("a") as f:
                for res in client.messages.batches.results(info["id"]):
                    n = int(res.custom_id.rsplit("_", 1)[1])
                    key = tuple(info["keys"][n])
                    if res.result.type != "succeeded" or key not in rows:
                        continue
                    response, usage = parse_reply(res.result.message, None, batch=True)
                    f.write(json.dumps(dict(rows[key], response=response, usage=usage,
                                            pred_raw=extract_umr(response) if response else None), ensure_ascii=False) + "\n")
                    ok += 1
            state.unlink()
            print(dict(lang=code, saved=ok, of=len(info["keys"])), flush=True)
            continue

        def one(pr):
            prompt, row = pr
            if args.backend == "openrouter":
                response, usage = call_openrouter(prompt, args.model)
            else:
                response, usage = call_anthropic(prompt, args.model, args.effort)
            return dict(row, response=response, usage=usage, pred_raw=extract_umr(response) if response else None)

        failed = 0
        with ThreadPoolExecutor(args.workers) as ex, out.open("a") as f:
            for row in ex.map(one, prepared):
                if row["usage"] is None:
                    failed += 1
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
        print(dict(lang=code, saved=len(out.read_text().splitlines()), failed=failed), flush=True)


if __name__ == "__main__":
    main()
