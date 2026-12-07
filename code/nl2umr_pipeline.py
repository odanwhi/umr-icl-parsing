#!/usr/bin/env python3
"""NL2UMR Pipeline — 통합 핵심 라이브러리.

핵심 컴포넌트:
- Dataset loading + train/test split
- Embedding retrieval (mpnet)
- v_safe prompt builder (conventions in prompt)
- OpenRouter API caller (Opus 4.7)
- LLM-UMR converter integration
"""
import os, re, json, time, random
from pathlib import Path
from typing import List, Tuple, Optional
import requests
import penman

from convention_normalizer import to_llm_umr


# ===== v_safe config =====

V_SAFE = dict(
    drop_aspect=True, drop_modal=True, drop_refer=True,
    norm_pronouns=True, use_mod_for_inverse=True,
    strip_00=True, unify_theme=True,
)

V_SAFE_STRICT = dict(
    drop_aspect=True, drop_modal=True, drop_refer=True,
    norm_pronouns=True, use_mod_for_inverse=True,
    strip_00=True,  # unify_theme=False
)

V_MAX = dict(
    drop_aspect=True, drop_modal=True, drop_refer=True,
    norm_pronouns=True, use_mod_for_inverse=True,
    strip_00=True, unify_theme=True,
    unify_patient=True, unify_agent=True, unify_modifier=True,
    drop_meta=True, unify_op=True, canonicalize_discourse=True,
)


# ===== Prompts =====

# v_safe convention-based prompt (no post-hoc needed if gold pre-normalized)
PROMPT_CONVENTIONS = """# UMR Stage-0 Graph Generation

CRITICAL: Output ONLY {"umr": "(...)"}. No explanation.

## CONVENTIONS (follow EXACTLY)

### Pronouns — use BARE form (no person/refer expansion)
- I → (i / i),  you → (y / you),  he → (h / he),  she → (s / she)
- it → (i / it),  we → (w / we),  they → (t / they)
- DO NOT use (p / person :refer-person 3rd :refer-number singular)

### Predicates — NO sense suffix
- Use bare lemma: "run", "big", "sure"
- DO NOT use: run-00, big-00, sure-00, eat-01, have-91

### Inverse role modifications — use :mod (not :X-of)
- "running water" → (w / water :mod (r / run))
- "broken vase" → (v / vase :mod (b / break))

### DO NOT include these fields
- :aspect, :modal-strength
- :refer-person, :refer-number, :refer-sel
- :wiki, :quote (skip), :mode interrogative/imperative

### Discourse predicates — canonical forms
- "X but Y" → (c / contrast :theme X :co-theme Y)
- "X because Y" → (c / cause :causer Y :theme X)
- "if X then Y" → (h / condition :theme Y :condition X)

### Patient role — prefer :theme
- Default: use :theme
- Use :undergoer ONLY for clear change-of-state (burned, broken, melted)

### Standard roles
- Physical action: :actor + :theme
- Speech/cognition: :causer + :theme
- Perception: :experiencer + :stimulus
- Motion: :theme + :goal/:source

## OUTPUT
{"umr": "(...)"}
"""

# Original v3 prompt (post-hoc normalization 방식)
PROMPT_V3 = """# UMR Stage-0 Graph Generation

CRITICAL: Output ONLY {"umr": "(...)"}. No reasoning.

## ROLE SELECTION (prevent :theme overuse)

| Verb type          | Agent role   | Patient/object role |
|--------------------|--------------|---------------------|
| Physical action    | :actor       | :undergoer          |
| Mental/Speech      | :causer      | :undergoer/:theme   |
| Perception         | :experiencer | :stimulus           |
| Motion/Transfer    | :theme       | :goal/:source       |
| Adjective/State    | —            | :theme              |

Examples:
- "he broke the vase" → :actor (he), :undergoer (vase)
- "she said hello"    → :causer (she), :theme (hello)
- "I see a tree"      → :experiencer (I), :stimulus (tree)
- "go to school"      → :theme (person), :goal (school)

## INVERSE ROLES (-of) — USE FOR EVENT MODIFIERS

When a modifier IS a verb/event, use X-of instead of :mod:
- "running water" → (w / water :actor-of (r / run-00))
- "broken window"  → (w / window :undergoer-of (b / break-00))

## DISCOURSE

- Quoted speech: (s / say-00 :actor SPEAKER :undergoer CONTENT :quote s)
- "But/However"  → (h / have-concession-00 :concession MAIN)
- "if": (h / have-condition-00 :theme MAIN :condition COND)
- "because/so": (c / cause-00 :causer CAUSE :theme EFFECT)
- "and" coord:  (a / and :op1 X :op2 Y)

## BASICS

- Predicates: verb-00, adjective-00
- Pronouns: (i / i), (h / he), (s / she), (t / they), (i / it), (w / we), (y / you)
- Negation: :polarity -
- Questions: :mode interrogative with :polarity (a / umr-unknown)
- Named entity: (p / person :name (n / name :op1 "First" :op2 "Last"))

## OUTPUT
{"umr": "(...)"}
"""


def build_prompt(prompt_template: str, examples: List[Tuple[str, str, float]],
                 sentence: str, eng_translation: Optional[str] = None) -> str:
    """Build full prompt with examples + target sentence."""
    prompt = prompt_template + "\n## EXAMPLES (similar sentences from corpus)\n\n"
    for sent, umr, _ in examples:
        prompt += (f'Input: {json.dumps(sent, ensure_ascii=False)}\n'
                   f'Output: {json.dumps({"umr": umr}, ensure_ascii=False)}\n\n')

    prompt += '## INPUT SENTENCE\n'
    if eng_translation:
        prompt += (f'Sentence: {json.dumps(sentence, ensure_ascii=False)}\n'
                   f'English meaning: {json.dumps(eng_translation, ensure_ascii=False)}')
    else:
        prompt += json.dumps(sentence, ensure_ascii=False)
    return prompt


# ===== Dataset =====

def load_dataset(dataset_dir: Path) -> Tuple[List[str], List[str]]:
    """Load (sentences, gold UMRs)."""
    with open(dataset_dir / "sentences.txt", encoding="utf-8") as f:
        sents = [l.strip() for l in f if l.strip()]
    with open(dataset_dir / "umr_graphs.txt", encoding="utf-8") as f:
        umrs = [l.strip() for l in f if l.strip()]
    if not sents or len(sents) != len(umrs):
        raise ValueError(f"Unaligned or empty dataset {dataset_dir}: "
                         f"{len(sents)} sentences, {len(umrs)} graphs")
    return sents, umrs


def load_lang_metadata(dataset_dir: Path) -> List[dict]:
    """Load metadata.jsonl for English translations etc."""
    path = dataset_dir / "metadata.jsonl"
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path)]


def split_train_test(sentences, gold_umrs, test_size=300, seed=42):
    """Reproducible train/test split."""
    n = len(sentences)
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    test_size = min(test_size, n // 5)
    test_idx = set(indices[:test_size])
    train_idx = [i for i in range(n) if i not in test_idx]
    return (
        [sentences[i] for i in train_idx],
        [gold_umrs[i] for i in train_idx],
        [sentences[i] for i in sorted(test_idx)],
        [gold_umrs[i] for i in sorted(test_idx)],
    )


# ===== Embedding Retrieval =====

class Retriever:
    """Multilingual mpnet retriever."""

    def __init__(self, model_name='all-mpnet-base-v2', device='cpu'):
        # Offline tools and --dry-run do not need torch or model weights.
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.train_sents = None
        self.train_umrs = None
        self.train_emb = None

    def index(self, sentences: List[str], umrs: List[str]):
        self.train_sents = sentences
        self.train_umrs = umrs
        self.train_emb = self.model.encode(sentences, normalize_embeddings=True,
                                            show_progress_bar=False)

    def retrieve(self, query: str, k: int = 15) -> List[Tuple[str, str, float]]:
        q_emb = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.train_emb @ q_emb
        top_k = sims.argsort()[::-1][:k]
        return [(self.train_sents[i], self.train_umrs[i], float(sims[i])) for i in top_k]


# ===== LLM API =====

def call_opus47(prompt: str, api_key: str = None, max_tokens: int = 4000,
                temperature: float = 0.0, max_retries: int = 3,
                model: str = "anthropic/claude-opus-4.7") -> Optional[str]:
    """Call OpenRouter Opus 4.7 (or other model)."""
    if api_key is None:
        api_key = os.environ.get("OPENROUTER_API_KEY")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post("https://openrouter.ai/api/v1/chat/completions",
                                 headers=headers, json=data, timeout=180)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  API error: {e}")
                return None
    return None


# ===== UMR extraction =====

def valid_umr(graph: str) -> bool:
    """Whether the value is exactly one syntactically valid PENMAN graph."""
    if not isinstance(graph, str) or not graph.strip():
        return False
    try:
        graphs = list(penman.iterdecode(graph))
        return len(graphs) == 1 and bool(graphs[0].instances())
    except (penman.exceptions.PenmanError, ValueError, IndexError):
        return False


def extract_umr(response: str) -> Optional[str]:
    """Decode JSON first, then accept quoted-string-aware bare PENMAN."""
    if not isinstance(response, str) or not response.strip():
        return None

    # JSON may be fenced or preceded by prose. Decode its escapes before
    # parsing PENMAN. Never salvage a nested fragment from an invalid umr.
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', response):
        try:
            data, _ = decoder.raw_decode(response, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and "umr" in data:
            graph = data["umr"]
            return graph.strip() if valid_umr(graph) else None

    match = re.search(r'\(\s*[^\s()/]+\s*/\s*[^\s()]+', response)
    if not match:
        return None
    start = match.start()
    depth = 0
    quoted = False
    escaped = False
    for i in range(start, len(response)):
        c = response[i]
        if escaped:
            escaped = False
        elif quoted and c == '\\':
            escaped = True
        elif c == '"':
            quoted = not quoted
        elif not quoted:
            if c == '(':
                depth += 1
            elif c == ')':
                depth -= 1
                if depth == 0:
                    graph = response[start:i + 1]
                    return graph if valid_umr(graph) else None
    return None


# ===== Pipeline =====

def parse_sentence(sentence: str,
                   retriever: Retriever,
                   prompt_template: str = PROMPT_CONVENTIONS,
                   eng_translation: Optional[str] = None,
                   k: int = 15,
                   api_key: str = None,
                   model: str = "anthropic/claude-opus-4.7") -> Optional[str]:
    """Full pipeline: sentence → UMR."""
    examples = retriever.retrieve(eng_translation or sentence, k=k)
    prompt = build_prompt(prompt_template, examples, sentence, eng_translation)
    response = call_opus47(prompt, api_key=api_key, model=model)
    return extract_umr(response)
