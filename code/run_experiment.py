#!/usr/bin/env python3
"""Run the released English v2 protocols; --dry-run uses no model or API."""
import argparse
import hashlib
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from convention_normalizer import to_llm_umr
from nl2umr_pipeline import (PROMPT_CONVENTIONS, PROMPT_V3, V_SAFE, Retriever,
                            build_prompt, call_opus47, extract_umr, load_dataset,
                            load_lang_metadata, split_train_test)
from project_paths import DATASET, OUTPUTS, ROOT

# Model identifiers recorded by the original runs; --model can override them.
MAIN_MODEL = "anthropic/claude-opus-5"
MODELS = {"gpt56": "openai/gpt-5.6-sol",
          "deepseek": "deepseek/deepseek-v4-pro",
          "gemma": "google/gemma-4-26b-a4b-it"}
ABLATIONS = ["zeroshot", "random15", "kmeans15", *MODELS, "docsplit"]
CONDITIONS = ["main300", "noconv300", "dynamic100", *ABLATIONS]


def prepare_condition(name, dataset=DATASET, n=None, seed=42):
    """Keep the 300-sentence holdout fixed when selecting a smaller test set."""
    sentences, golds = load_dataset(Path(dataset))
    if name == "docsplit":
        metas = load_lang_metadata(Path(dataset))
        if len(metas) != len(sentences):
            raise ValueError("Document split requires aligned metadata")
        groups = defaultdict(list)
        for i, meta in enumerate(metas):
            groups[meta["source_file"]].append(i)
        docs = list(groups)
        random.Random(seed).shuffle(docs)
        test_idx = []
        for doc in docs:
            if len(test_idx) >= 300:
                break
            test_idx.extend(groups[doc])
        held_out = set(test_idx)
        train_idx = [i for i in range(len(sentences)) if i not in held_out]
        train_s = [sentences[i] for i in train_idx]
        train_u = [golds[i] for i in train_idx]
        test_s = [sentences[i] for i in test_idx]
        test_u = [golds[i] for i in test_idx]
    else:
        train_s, train_u, test_s, test_u = split_train_test(
            sentences, golds, test_size=300, seed=seed)
    n = n if n is not None else (300 if name in ("main300", "noconv300") else 100)
    if not train_s or not 1 <= n <= len(test_s):
        raise ValueError(f"Need a nonempty retrieval pool and 1 <= n <= {len(test_s)}")
    if n < len(test_s):
        idx = sorted(random.Random(seed + 1).sample(range(len(test_s)), n))
        test_s = [test_s[i] for i in idx]
        test_u = [test_u[i] for i in idx]
    return train_s, train_u, test_s, test_u


def kmeans_examples(train_s, train_u, k, seed):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans
    candidates = [(s, u) for s, u in zip(train_s, train_u)
                  if 5 <= len(s.split()) <= 25 and 50 <= len(u) <= 400]
    if len(candidates) < k:
        raise ValueError("Too few eligible examples for K-means")
    embeddings = SentenceTransformer("all-mpnet-base-v2").encode(
        [s for s, _ in candidates], show_progress_bar=False, convert_to_numpy=True)
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(embeddings)
    selected = []
    for cluster in range(k):
        mask = km.labels_ == cluster
        if mask.any():
            distances = np.linalg.norm(embeddings[mask] - km.cluster_centers_[cluster], axis=1)
            i = np.where(mask)[0][distances.argmin()]
            selected.append((*candidates[i], 0.0))
    return selected


def example_provider(name, train_s, train_u, k, seed, exemplars_path=None):
    if name == "zeroshot":
        return lambda sentence: []
    if name == "random15":
        # v2 sampled from the full retrieval pool, without the old length filter.
        idx = random.Random(seed).sample(range(len(train_s)), k)
        examples = [(train_s[i], train_u[i], 0.0) for i in idx]
    elif name == "kmeans15":
        if exemplars_path:
            saved = json.loads(Path(exemplars_path).read_text(encoding="utf-8"))
            examples = [(e["sent"], e["umr"], 0.0) if isinstance(e, dict)
                        else (e[0], e[1], 0.0) for e in saved]
            pool = set(zip(train_s, train_u))
            if len(examples) != k or any((s, u) not in pool for s, u, _ in examples):
                raise ValueError("Saved exemplars must belong to this training split")
        else:
            examples = kmeans_examples(train_s, train_u, k, seed)
    else:
        retriever = Retriever("all-mpnet-base-v2")
        retriever.index(train_s, train_u)
        return lambda sentence: retriever.retrieve(sentence, k=k)
    return lambda sentence: examples


def load_checkpoint(path, test_s, test_u):
    """Refuse mixed splits and duplicate records when resuming a run."""
    done = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        i = record["i"]
        if (not isinstance(i, int) or i in done or not 0 <= i < len(test_s)
                or record["sentence"] != test_s[i] or record["gold_raw"] != test_u[i]):
            raise ValueError(f"Incompatible checkpoint record {i!r} in {path}")
        done[i] = record
    return done


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def run_condition(name, args):
    train_s, train_u, test_s, test_u = prepare_condition(
        name, args.dataset, args.n, args.seed)
    model = args.model or MODELS.get(name, MAIN_MODEL)
    max_tokens = args.max_tokens or (8000 if name == "deepseek" else 4000)
    ckpt = args.output_dir / f"{name}_v2_raw.jsonl"
    if not 1 <= args.k <= len(train_s):
        raise ValueError("k must be between 1 and the retrieval pool size")
    summary = dict(condition=name, model=model, train=len(train_s), test=len(test_s),
                   dataset=str(args.dataset), output=str(ckpt))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.dry_run:
        return

    config = dict(condition=name, model=model, max_tokens=max_tokens,
                  seed=args.seed, k=args.k, temperature=0.0,
                  data_sha256=digest([train_s, train_u, test_s, test_u]),
                  exemplars_sha256=(hashlib.sha256(args.exemplars_path.read_bytes()).hexdigest()
                                     if args.exemplars_path else None),
                  code_sha256=digest([
                      (ROOT / "code" / f).read_text(encoding="utf-8")
                      for f in ("run_experiment.py", "nl2umr_pipeline.py",
                                "convention_normalizer.py")]))
    config_path = ckpt.with_name(f"{name}_v2_config.json")
    if ckpt.exists() and not config_path.exists():
        raise ValueError("Checkpoint has no run configuration; choose a new --output-dir")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run configuration changed; choose a new --output-dir")
    done = load_checkpoint(ckpt, test_s, test_u)
    todo = [i for i in range(len(test_s)) if i not in done]
    if not todo:
        print(f"{name}: all {len(done)} records already saved", flush=True)
        return
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("Set OPENROUTER_API_KEY or use --dry-run")

    prompt_template = PROMPT_V3 if name == "noconv300" else PROMPT_CONVENTIONS
    exemplars = train_u if name == "noconv300" else [to_llm_umr(u, **V_SAFE) for u in train_u]
    get_examples = example_provider(name, train_s, exemplars, args.k,
                                    args.seed, args.exemplars_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    def one(i):
        prompt = build_prompt(prompt_template, get_examples(test_s[i]), test_s[i])
        response = call_opus47(prompt, model=model, max_tokens=max_tokens)
        pred = extract_umr(response)
        return dict(i=i, sentence=test_s[i], gold_raw=test_u[i], pred_raw=pred,
                    response=response, model=model,
                    status="ok" if pred else ("parse_error" if response else "api_error"))

    with ckpt.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(one, i) for i in todo]
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if count % 10 == 0 or count == len(todo):
                print(f"{name}: saved {count}/{len(todo)} new records", flush=True)


def main(argv=None, default_conditions=None, legacy_retrieval=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditions", nargs="*", help=", ".join(CONDITIONS) + ", all")
    if legacy_retrieval:
        parser.add_argument("--mode", required=True, choices=["zero", "random"])
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--model", help="Override the historical model identifier")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--exemplars-path", type=Path, help="Optional saved K-means examples")
    parser.add_argument("--dry-run", action="store_true", help="Inspect splits; no API or model loading")
    args = parser.parse_args(argv)
    conditions = args.conditions or default_conditions or ["main300"]
    if legacy_retrieval:
        conditions = ["zeroshot" if args.mode == "zero" else "random15"]
    if conditions == ["all"]:
        conditions = ["main300", "noconv300", *ABLATIONS]
    if any(c not in CONDITIONS for c in conditions) or args.workers < 1:
        parser.error("Unknown condition or invalid --workers")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    load_dotenv(ROOT / ".env")
    try:
        for name in conditions:
            run_condition(name, args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
