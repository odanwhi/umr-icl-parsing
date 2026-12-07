#!/usr/bin/env python3
"""Document-excluded retrieval: no in-context example shares the test sentence's source file.

Reuses the paper's test sentences (--tests paper) or every sentence, leave-one-document-out
(--tests all, non-English only). Prompt, model, k and scoring are the published ones; only
the retrieval pool changes. `score` needs no API and also re-scores the published outputs
of the same sentences for a paired comparison.

--gold native uses the unconverted UMR 2.0 graphs (build_native_datasets.py) as examples
and gold, with a prompt that states no conventions and with unnormalized Smatch++.
--no-translation withholds the English translation from retrieval and from the prompt.
"""
import argparse
import json
import logging
import os
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from convention_normalizer import to_llm_umr
from nl2umr_pipeline import (PROMPT_CONVENTIONS, V_SAFE, Retriever, build_prompt,
                            call_opus47, extract_umr, load_dataset, load_lang_metadata)
from project_paths import DATASET, OUTPUTS, RESULTS, ROOT
from run_experiment import MAIN_MODEL

logging.getLogger("smatchpp").setLevel(logging.ERROR)
PAPER_N = {"english": 300, "english_full": 300, "kukama": 50}
PROMPT_NATIVE = """# UMR Sentence-Level Graph Generation

Write the Uniform Meaning Representation (UMR) sentence-level graph of the input sentence in
PENMAN notation. Follow the annotation practice of the examples exactly: their role labels,
concept naming and sense suffixes, and attributes such as :aspect, :modal-strength,
:refer-person and :refer-number.

CRITICAL: Output ONLY {"umr": "(...)"}. No reasoning.
"""
CORE = dict(drop_aspect=True, drop_modal=True, drop_refer=True, norm_pronouns=False, use_mod_for_inverse=False,
            strip_00=False, unify_theme=False)


def safe(graph):
    """Smatch++ misreads apostrophes in concept names (e.g. Sanapana annav'a'ak); rename them on both sides."""
    return graph.replace("'", "_q1_").replace("\u2019", "_q2_").replace("\u2018", "_q3_")


CLI_SYSTEM = ("You are a semantic annotation system. Follow the instructions in the user message exactly "
              "and output only what it asks for.")


def call_claude_cli(prompt, model, attempts=3):
    """Headless Claude Code call with no tools, no settings and a fixed system prompt (no sampling control)."""
    command = ["claude", "-p", "--model", model, "--system-prompt", CLI_SYSTEM, "--tools", "", "--setting-sources", "",
               "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"]
    for _ in range(attempts):
        try:
            done = subprocess.run(command, input=prompt, capture_output=True, text=True, timeout=300, cwd="/tmp")
            reply = json.loads(done.stdout)
            if not reply.get("is_error") and reply.get("result"):
                return reply["result"]
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            pass
    return None


def call_anthropic(prompt, model, effort, cache=False, attempts=3):
    """Claude API call. Current models take no temperature, so we pin the model and effort and record usage.
    No refusal fallback: a fallback would silently switch the drafting model, so a refusal counts as no output."""
    import anthropic
    client = anthropic.Anthropic()
    for _ in range(attempts):
        try:
            reply = client.messages.create(**anthropic_params(prompt, model, effort, cache))
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError):
            continue
        return parse_reply(reply, reply._request_id)
    return None, None


def call_openrouter_anthropic(prompt, model, effort, attempts=3):
    """The Claude API conditions through OpenRouter: same system prompt and effort, no temperature,
    routed to Anthropic only. Returns (text, usage); usage is None when the call itself failed."""
    import requests
    body = {"model": model, "max_tokens": 16000, "reasoning": {"effort": effort},
            "provider": {"order": ["Anthropic"], "allow_fallbacks": False},
            "messages": [{"role": "system", "content": CLI_SYSTEM}, {"role": "user", "content": prompt}]}
    headers = {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}
    for _ in range(attempts):
        try:
            reply = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=body, timeout=300)
            reply.raise_for_status()
            data = reply.json()
            choice = data["choices"][0]
        except Exception:
            continue
        u = data.get("usage", {})
        usage = dict(input=u.get("prompt_tokens", 0), output=u.get("completion_tokens", 0), cache_write=0, cache_read=0,
                     stop_reason=choice.get("finish_reason"), model=data.get("model"), provider=data.get("provider"),
                     request_id=data.get("id"), via="openrouter")
        return (choice["message"].get("content") or None), usage
    return None, None


def anthropic_params(prompt, model, effort, cache=False):
    return dict(model=model, max_tokens=16000, system=CLI_SYSTEM, output_config={"effort": effort},
                messages=[{"role": "user", "content": [dict(
                    type="text", text=prompt, **({"cache_control": {"type": "ephemeral"}} if cache else {}))]}])


def parse_reply(reply, request_id, batch=False):
    usage = dict(input=reply.usage.input_tokens, output=reply.usage.output_tokens,
                 cache_write=reply.usage.cache_creation_input_tokens or 0, cache_read=reply.usage.cache_read_input_tokens or 0,
                 stop_reason=reply.stop_reason, model=reply.model, request_id=request_id, batch=batch)
    text = "".join(block.text for block in reply.content if block.type == "text")
    return (text or None), usage


def run_batch(args, prepared, stream):
    """Message Batches API (50% price): one request per sentence; the batch id is kept so a rerun resumes it.
    Requests that error or expire are not written, so the next run submits them again."""
    import time
    import anthropic
    client = anthropic.Anthropic()
    state = args.output_dir / f"{tag(args)}_batch.json"
    if state.exists():
        batch_id = json.loads(state.read_text())["id"]
    else:
        batch = client.messages.batches.create(requests=[
            dict(custom_id=str(i), params=anthropic_params(prompt, args.model, args.effort)) for i, (prompt, _) in prepared.items()])
        batch_id = batch.id
        state.write_text(json.dumps(dict(id=batch_id, requests=len(prepared))))
    print(json.dumps(dict(batch=batch_id, requests=len(prepared))), flush=True)
    if args.no_wait:
        return
    while (batch := client.messages.batches.retrieve(batch_id)).processing_status != "ended":
        time.sleep(60)
    written = failed = 0
    for result in client.messages.batches.results(batch_id):
        i = int(result.custom_id)
        if i not in prepared or result.result.type != "succeeded":
            failed += 1
            continue
        response, usage = parse_reply(result.result.message, None, batch=True)
        row = dict(prepared[i][1], pred_raw=extract_umr(response) if response else None, response=response, usage=usage)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n"); written += 1
    stream.flush(); state.unlink()
    print(f"{args.lang}: batch saved {written}/{len(prepared)}" + (f", {failed} to resubmit" if failed else ""), flush=True)


def tag(args):
    return f"{args.lang}_{args.tests}" + ("_native" if args.gold == "native" else "") + ("_notrans" if args.no_translation else "") + ("" if args.k == 15 else f"_k{args.k}") + ("_random" if args.examples == "random" else "") + (f"_{args.indices.stem}" if args.indices else "") + extra_tag(args)


def extra_tag(args):
    """Suffixes of the design ablations; empty for the main condition, so earlier file names stay valid."""
    t = ""
    if getattr(args, "encoder", None):
        t += "_enc-" + args.encoder.split("/")[-1]
    if getattr(args, "key", "default") != "default":
        t += f"_key-{args.key}"
    if getattr(args, "pool_frac", None):
        t += f"_pool{args.pool_frac:g}"
    if getattr(args, "xling", False):
        t += "_xling"
    return t


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) over lower-cased word tokens; same interface as Retriever."""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    @staticmethod
    def tokens(text):
        import re
        return re.findall(r"\w+", (text or "").lower())

    def index(self, keys, sentences, umrs):
        import math
        from collections import Counter
        self.train_sents, self.train_umrs = sentences, umrs
        self.docs = [Counter(self.tokens(k)) for k in keys]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(t for d in self.docs for t in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query):
        import numpy as np
        q = self.tokens(query)
        out = np.zeros(len(self.docs))
        for j, (d, L) in enumerate(zip(self.docs, self.lens)):
            s = 0.0
            for t in q:
                f = d.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out[j] = s
        return out


class DenseRetriever:
    """Sentence-encoder retrieval whose index key may differ from the example sentence (e.g. its translation)."""

    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name, device="cpu")
        self.prefix = "query: " if "e5" in name else ""

    def encode(self, texts):
        return self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False,
                                 batch_size=64)

    def index(self, keys, sentences, umrs):
        self.train_sents, self.train_umrs = sentences, umrs
        self.train_emb = self.encode(keys)

    def scores(self, query_emb):
        return self.train_emb @ query_emb


def load(lang, data_dir, native=False):
    directory = DATASET if lang == "english" and not native else Path(data_dir) / lang
    sentences, golds = load_dataset(directory)
    metas = load_lang_metadata(directory)
    if len(metas) != len(sentences):
        raise ValueError("Document exclusion requires aligned metadata")
    return sentences, golds, [m["source_file"] for m in metas], [m.get("english_translation") for m in metas]


def paper_split(lang, total, seed=42):
    """Index form of the published splits (run_experiment.py / the multilingual runner)."""
    rng = random.Random(seed)
    if lang == "english":
        indices = list(range(total)); rng.shuffle(indices)
        test = sorted(indices[:min(300, total // 5)])
    else:
        test = rng.sample(range(total), min(PAPER_N.get(lang, 100), total // 2))
    held_out = set(test)
    return [i for i in range(total) if i not in held_out], test


def plan(lang, data_dir, tests, native=False, no_translation=False, indices=None):
    sentences, golds, docs, engs = load(lang, data_dir, native)
    if no_translation:
        engs = [None] * len(sentences)
    train, test = paper_split(lang, len(sentences))
    if indices:  # an explicit list of test sentences; the pool stays the same, minus each sentence's own document
        test = json.loads(Path(indices).read_text())
    elif tests == "all":
        if lang == "english":
            raise ValueError("--tests all is the leave-one-document-out setting for non-English data")
        train = test = list(range(len(sentences)))
    return sentences, golds, docs, engs, train, test


def subsample_pool(lang, train, frac):
    """Nested random subsets of the pool: one seeded order per language, of which a fraction is kept."""
    order = list(train)
    random.Random(f"pool/{lang}").shuffle(order)
    return sorted(order[:max(1, round(frac * len(order)))])


XLING_LANGS = ["english", "arapaho", "kukama", "navajo", "sanapana"]


def xling_pool(lang, data_dir):
    """Examples from the other UMR 2.0 languages only (no sentence of the test language)."""
    out = []
    for other in XLING_LANGS:
        if other == lang:
            continue
        s, g, d, e = load(other, data_dir, True)
        out += list(zip(s, g, d, e))
    return out


def generate(args):
    sentences, golds, docs, engs, train, test = plan(args.lang, args.data_dir, args.tests, args.gold == "native", args.no_translation, args.indices)
    out = args.output_dir / f"{tag(args)}_raw.jsonl"
    outs = [out] if args.repeats == 1 else [args.output_dir / f"r{k}" / out.name for k in range(1, args.repeats + 1)]
    if args.limit:  # pilot runs: fix the seeded sample FIRST so resuming never shifts the sample set
        test = sorted(random.Random(f"pilot/{args.lang}").sample(test, min(args.limit, len(test))))
    done = set.intersection(*[{json.loads(line)["index"] for line in o.read_text(encoding="utf-8").splitlines()} if o.exists() else set()
                              for o in outs])
    todo = [i for i in test if i not in done]
    print(json.dumps(dict(lang=args.lang, tests=args.tests, pool=len(train), test=len(test),
                          todo=len(todo), model=args.model, output=str(out))), flush=True)
    if args.dry_run or not todo:
        return
    if args.backend == "anthropic":
        import anthropic  # fail before any work if the SDK is missing
    if args.backend == "openrouter" and not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY or use --dry-run")
    native = args.gold == "native"
    template = PROMPT_NATIVE if native else PROMPT_CONVENTIONS
    if args.pool_frac:
        train = subsample_pool(args.lang, train, args.pool_frac)
    # pool entries: (sentence, graph, document, translation); "train" indexes them from here on
    if args.xling:
        pool = xling_pool(args.lang, args.data_dir)
    else:
        pool = [(sentences[j], golds[j] if native else to_llm_umr(golds[j], **V_SAFE), docs[j], engs[j]) for j in train]
    pool_ids = list(range(len(pool))) if args.xling else list(train)
    pool_docs = [p[2] for p in pool]
    english = args.lang.startswith("english")

    def key_of(sentence, translation):
        """Text that represents a sentence in retrieval. default: the translation if any, else the sentence
        (pool entries are always indexed by their sentence); native: the sentence; translation: the
        translation for both query and pool, falling back to the sentence."""
        if args.key == "native":
            return sentence
        return translation or sentence

    pool_keys = [key_of(p[0], p[3]) if args.key == "translation" else p[0] for p in pool]
    query_keys = [key_of(sentences[i], engs[i]) for i in todo]
    if args.encoder == "bm25":
        retriever = BM25()
        retriever.index(pool_keys, [p[0] for p in pool], [p[1] for p in pool])
        queries = query_keys
        similarity_of = retriever.scores
    else:
        name = args.encoder or ("all-mpnet-base-v2" if english or args.key == "translation" else "paraphrase-multilingual-mpnet-base-v2")
        retriever = DenseRetriever(name)
        retriever.index(pool_keys, [p[0] for p in pool], [p[1] for p in pool])
        queries = retriever.encode(query_keys)
        similarity_of = retriever.scores

    def prepare(i, query, repeat=1):
        similarity = similarity_of(query)
        allowed = [j for j in similarity.argsort()[::-1] if pool_docs[j] != docs[i]][:args.k]
        if args.examples == "random":  # same pool and number of examples, drawn without regard to similarity
            candidates = sorted(j for j in range(len(pool)) if pool_docs[j] != docs[i])
            allowed = sorted(random.Random(f"{args.lang}/{i}").sample(candidates, min(args.k, len(candidates))), key=lambda j: -similarity[j])
        examples = [(retriever.train_sents[j], retriever.train_umrs[j], float(similarity[j])) for j in allowed]
        prompt = build_prompt(template, examples, sentences[i], engs[i])
        return prompt, dict(index=i, sentence=sentences[i], source_file=docs[i], gold_raw=golds[i], pred_raw=None, response=None,
                            model=args.model, backend=args.backend, examples=len(examples), example_indices=[pool_ids[j] for j in allowed], pool_size=len(pool),
                            max_example_similarity=max(e[2] for e in examples) if examples else None, usage=None,
                            effort=args.effort if args.backend in ("anthropic", "openrouter-anthropic") else None, examples_mode=args.examples, repeat=repeat)

    def one(i, query, repeat=1):
        prompt, row = prepare(i, query, repeat)
        usage = None
        if args.backend == "openrouter-anthropic":
            response, usage = call_openrouter_anthropic(prompt, args.model, args.effort)
        elif args.backend == "anthropic":
            # repeats of one sentence send the same prompt back to back, so calls 2.. read it from the cache
            response, usage = call_anthropic(prompt, args.model, args.effort, cache=args.repeats > 1)
        else:
            response = (call_claude_cli(prompt, args.model) if args.backend == "claude-cli"
                        else call_opus47(prompt, model=args.model, max_tokens=4000))
        return dict(row, pred_raw=extract_umr(response) if response else None, response=response, usage=usage)

    def repeated(i, query):
        return [one(i, query, k) for k in range(1, args.repeats + 1)]

    for o in outs:
        o.parent.mkdir(parents=True, exist_ok=True)
    streams = [o.open("a", encoding="utf-8") for o in outs]
    if args.batch:
        if args.backend != "anthropic" or args.repeats != 1:
            raise ValueError("--batch needs --backend anthropic and --repeats 1")
        run_batch(args, {i: prepare(i, q) for i, q in zip(todo, queries)}, streams[0])
        return
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(repeated, i, q) for i, q in zip(todo, queries)]
        for count, future in enumerate(as_completed(futures), 1):
            rows = future.result()
            if args.backend in ("anthropic", "openrouter-anthropic") and any(row["usage"] is None for row in rows):
                failed += 1  # the API call itself failed (not a refusal): leave the sentence for the next run
                continue
            for stream, row in zip(streams, rows):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n"); stream.flush()
            if count % 25 == 0 or count == len(todo):
                print(f"{args.lang}: saved {count - failed}/{len(todo)}" + (f", {failed} failed calls to retry" if failed else ""), flush=True)


def published(lang, sentences, test):
    """Published predictions for the paper's test sentences, keyed by dataset index."""
    if lang == "english":
        records = [json.loads(s) for s in (RESULTS / "main300_v2_raw.jsonl").read_text(encoding="utf-8").splitlines()]
        found = {test[r["i"]]: r["pred_raw"] for r in records if sentences[test[r["i"]]] == r["sentence"]}
    else:
        names = sorted(RESULTS.glob(f"eval_{lang}_conventions_v_safe_*.json"))
        path = next((p for p in names if "methodA" in p.name), names[0] if names else None)
        if path is None:
            return {}
        by_sentence = {r["sentence"]: r["pred"] for r in json.loads(path.read_text(encoding="utf-8"))["results"]}
        found = {i: by_sentence[sentences[i]] for i in test if sentences[i] in by_sentence}
    return found


def score(args):
    import penman
    from smatchpp import Smatchpp, solvers
    scorer = Smatchpp(alignmentsolver=solvers.ILP())
    sentences, golds, docs, engs, train, test = plan(args.lang, args.data_dir, args.tests, args.gold == "native", args.no_translation, args.indices)
    paper_test = paper_split(args.lang, len(sentences))[1]
    if args.limit:  # the seeded sample that generate drew when no sentence had been saved yet
        test = sorted(random.Random(f"pilot/{args.lang}").sample(test, min(args.limit, len(test))))
    raw = args.output_dir / f"{tag(args)}_raw.jsonl"
    records = {r["index"]: r for r in map(json.loads, raw.read_text(encoding="utf-8").splitlines())}
    if set(records) != set(test):
        raise ValueError(f"{len(set(test) - set(records))} test sentences have no output yet")

    native = args.gold == "native"

    def f1(pred, gold, config=None):
        if not pred:
            return 0.0
        try:
            if native and config is None:
                return float(scorer.score_pair(safe(pred), safe(gold))["main"]["F1"]) / 100.0
            config = config or V_SAFE
            pred, gold = to_llm_umr(pred, **config), to_llm_umr(gold, **config)
            if native:
                pred, gold = safe(pred), safe(gold)
            return float(scorer.score_pair(pred, gold)["main"]["F1"]) / 100.0
        except Exception:
            return 0.0

    new = {i: f1(records[i]["pred_raw"], golds[i]) for i in test}
    core = sum(f1(records[i]["pred_raw"], golds[i], CORE) for i in test) / len(test) if native else None
    old_predictions = {} if native or args.no_translation else published(args.lang, sentences, paper_test)
    paired = [i for i in paper_test if i in old_predictions and i in new]
    old = {i: f1(old_predictions[i], golds[i]) for i in paired}
    rng = random.Random(0); deltas = [new[i] - old[i] for i in paired]
    boots = sorted(sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(10000)) if deltas else []
    by_doc = {}
    for i in test:
        by_doc.setdefault(docs[i], []).append(new[i])
    def _penman_ok(pred):
        if not pred:
            return False
        try:
            penman.decode(safe(pred) if native else pred)
            return True
        except Exception:
            return False

    result = dict(lang=args.lang, tests=args.tests, gold=args.gold, translation=not args.no_translation,
                  n=len(test), macro_f1=sum(new.values()) / len(test),
                  macro_f1_without_aspect_modal_refer=core,
                  parse_rate=sum(_penman_ok(records[i]["pred_raw"]) for i in test) / len(test),
                  nonempty_output_rate=sum(bool(records[i]["pred_raw"]) for i in test) / len(test),
                  fewer_than_k_examples=sum(records[i]["examples"] < args.k for i in test),
                  by_document={d: dict(n=len(v), macro_f1=sum(v) / len(v)) for d, v in sorted(by_doc.items())},
                  paired=dict(n=len(paired),
                              published_sentence_split_f1=sum(old.values()) / len(paired) if paired else None,
                              document_excluded_f1=sum(new[i] for i in paired) / len(paired) if paired else None,
                              delta=sum(deltas) / len(deltas) if deltas else None,
                              delta_ci95=[boots[249], boots[9749]] if boots else None,
                              p_two_sided=(2 * min(sum(b <= 0 for b in boots), sum(b >= 0 for b in boots)) / len(boots)) if boots else None),
                  per_sentence={str(i): new[i] for i in test})
    dest = args.output_dir / f"{tag(args)}_scores.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_sentence"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "score"])
    parser.add_argument("--lang", required=True)
    parser.add_argument("--tests", choices=["paper", "all"], default="paper")
    parser.add_argument("--data-dir", type=Path, help="Regenerated non-English data, or native datasets with --gold native")
    parser.add_argument("--gold", choices=["converted", "native"], default="converted")
    parser.add_argument("--no-translation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS / "docexcluded")
    parser.add_argument("--model", default=MAIN_MODEL)
    parser.add_argument("--backend", choices=["openrouter", "claude-cli", "anthropic", "openrouter-anthropic"], default="openrouter")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], default="medium",
                        help="anthropic backend only; recorded in every output row")
    parser.add_argument("--examples", choices=["nearest", "random"], default="nearest")
    parser.add_argument("--batch", action="store_true", help="anthropic backend: Message Batches API at half price")
    parser.add_argument("--no-wait", action="store_true", help="with --batch: submit (or check) and exit; rerun to collect")
    parser.add_argument("--repeats", type=int, default=1, help="calls per sentence, written to <output-dir>/r1, r2, ...")
    parser.add_argument("--indices", type=Path, help="JSON list of dataset indices to use as test sentences instead of the split")
    parser.add_argument("--limit", type=int, help="generate only this many sentences (seeded sample), for pilots")
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--encoder", help="sentence-transformers model name, or bm25 (default: the paper's encoders)")
    parser.add_argument("--key", choices=["default", "native", "translation"], default="default",
                        help="retrieval key: default = query by translation if any, pool by sentence")
    parser.add_argument("--pool-frac", type=float, help="keep this fraction of the pool (nested seeded subsets)")
    parser.add_argument("--xling", action="store_true", help="examples only from the other UMR 2.0 languages")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    try:
        (generate if args.stage == "generate" else score)(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
