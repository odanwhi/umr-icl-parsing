#!/usr/bin/env python3
"""Parse multilingual UMR files into (sentence, gold UMR, language) tuples."""
import re
import json
import argparse
from pathlib import Path
from collections import Counter


# ARG → Stage-0 role fallback (when no SemLink available)
ARG_FALLBACK = {
    "ARG0": "actor",
    "ARG1": "undergoer",
    "ARG2": "theme",
    "ARG3": "recipient",
    "ARG4": "beneficiary",
    "ARG5": "theme",
}


def stage1_to_stage0(graph: str, lang_semlink: dict = None) -> str:
    """Stage-1 → Stage-0 conversion.

    각 verb별 정확한 ARG → general role 매핑을 적용.

    Algorithm (using regex, no penman dependency):
      For each "(var / predicate-NN ..." block:
        1. Identify the predicate (with sense)
        2. Find this verb's mapping in lang_semlink (or generic)
        3. Apply ARG → role only WITHIN this verb's argument structure
    """
    # VN role → Stage-0 mapping
    VN_TO_STAGE0 = {
        "agent": "actor", "patient": "undergoer", "theme": "theme",
        "experiencer": "experiencer", "stimulus": "stimulus",
        "recipient": "recipient", "source": "source", "goal": "goal",
        "location": "place", "instrument": "instrument", "cause": "causer",
        "result": "result", "attribute": "attribute", "co-agent": "companion",
        "co-patient": "co-theme", "co-theme": "co-theme", "topic": "theme",
        "asset": "theme", "material": "material", "product": "result",
        "trajectory": "path", "initial_location": "source",
        "destination": "goal", "value": "value", "extent": "extent",
        "time": "time", "manner": "manner", "purpose": "purpose",
        "predicate": "domain", "pivot": "pivot", "beneficiary": "beneficiary",
    }

    def get_mapping_for_predicate(pred_with_sense: str) -> dict:
        """ARG → Stage-0 role mapping for a predicate."""
        if lang_semlink and pred_with_sense in lang_semlink:
            vn_mapping = lang_semlink[pred_with_sense]
            return {arg: VN_TO_STAGE0.get(role.lower(), role.lower())
                    for arg, role in vn_mapping.items()}
        return ARG_FALLBACK

    # Find all predicate occurrences with their balanced subgraph
    # Pattern: (var / predicate-NN ...
    pred_pattern = re.compile(r'\(\s*\w+\s*/\s*([^\s\)/]+?-\d{2})\b')

    # 각 predicate의 위치를 찾고, 자식 ARG 매핑 추적
    # Tracking: 각 ARG가 어느 predicate의 자식인지 알아야 함
    # 단순화: 각 verb별 매핑을 적용 (전역 ARG → role substitution과 다름)

    # Strategy: traverse graph, find each (var / pred) and process its ARGs
    # Working depth-first

    out = []
    i = 0
    stack = []  # (var, predicate_mapping) tuples

    while i < len(graph):
        c = graph[i]
        if c == '(':
            # Check if this is a node start
            m = re.match(r'\(\s*(\w+)\s*/\s*([^\s\)]+)', graph[i:])
            if m:
                var = m.group(1)
                concept = m.group(2)
                # Get mapping for this predicate
                mapping = get_mapping_for_predicate(concept)
                stack.append(mapping)
                out.append(graph[i:i+m.end()])
                i += m.end()
                continue
            out.append(c)
            i += 1
        elif c == ')':
            if stack:
                stack.pop()
            out.append(c)
            i += 1
        elif c == ':':
            # Check if this is ARG-N
            m = re.match(r':(ARG\d)\b(-of\b)?', graph[i:])
            if m:
                arg = m.group(1)
                of_suffix = m.group(2) or ''
                # Find mapping from CURRENT context (top of stack = parent predicate)
                mapping = stack[-1] if stack else ARG_FALLBACK
                role = mapping.get(arg, ARG_FALLBACK.get(arg, 'theme'))
                out.append(f':{role}{of_suffix}')
                i += m.end()
                continue
            out.append(c)
            i += 1
        else:
            out.append(c)
            i += 1

    graph = ''.join(out)

    # Strip predicate sense numbers: predicate-NN[N] → predicate-00
    graph = re.sub(r'(\w+)-(\d{2,3})\b', r'\1-00', graph)

    # Normalize variable names (s16l → l, etc.)
    var_map = {}
    for match in re.finditer(r'\b(s\d+)([a-z]\w*)\b', graph):
        full_var = match.group(0)
        short_var = match.group(2)
        if full_var not in var_map:
            var_map[full_var] = short_var

    # Handle collisions
    used = {}
    for full, short in sorted(var_map.items()):
        if short in used and used[short] != full:
            i = 2
            while f"{short}{i}" in used:
                i += 1
            var_map[full] = f"{short}{i}"
            used[f"{short}{i}"] = full
        else:
            used[short] = full

    # Apply (longest first)
    for full in sorted(var_map, key=len, reverse=True):
        graph = re.sub(rf'\b{re.escape(full)}\b', var_map[full], graph)

    # Linearize whitespace
    graph = ' '.join(graph.split())
    return graph


def parse_umr_file(filepath: Path, lang_semlink: dict = None):
    """Parse a single .umr file. Extract (sentence, English translation, graph)."""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    blocks = content.split('################################################################################')
    results = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        # Extract sentence (Words: line)
        words_match = re.search(r'^Words:\s*(.+)$', block, re.MULTILINE)
        if not words_match:
            continue
        sentence = ' '.join(words_match.group(1).split())

        # Extract English translation (if present, e.g. Arapaho format)
        eng_trans = None
        trans_match = re.search(r'Translation\(English\):\s*(.+)$', block, re.MULTILINE)
        if trans_match:
            eng_trans = trans_match.group(1).strip()

        # Extract sentence level graph
        graph_match = re.search(
            r'# sentence level graph:\s*\n((?:\([^#]+?))\n\n# alignment:',
            block, re.DOTALL
        )
        if not graph_match:
            graph_match = re.search(
                r'# sentence level graph:\s*\n((?:\(.+?))\n\n',
                block, re.DOTALL
            )
        if not graph_match:
            continue

        graph_raw = ' '.join(graph_match.group(1).strip().split())

        # Convert Stage-1 → Stage-0 (use lang_semlink if provided)
        graph_s0 = stage1_to_stage0(graph_raw, lang_semlink=lang_semlink)

        results.append({
            'sentence': sentence,
            'english_translation': eng_trans,
            'graph_raw': graph_raw,
            'graph_stage0': graph_s0,
            'source_file': filepath.name,
        })

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lang', required=True, help='Language directory name (chinese, arapaho, ...)')
    parser.add_argument('--data-dir', default='raw_data/umr_2.0')
    parser.add_argument('--output', '-o', default='multilingual')
    parser.add_argument('--min-words', type=int, default=2)
    parser.add_argument('--max-words', type=int, default=80)
    args = parser.parse_args()

    lang_dir = Path(args.data_dir) / args.lang / 'umr_data'
    if not lang_dir.exists():
        print(f"Error: {lang_dir} does not exist")
        return

    # 자동: per-language SemLink (LLM 번역 기반) 로드
    lang_semlink = None
    semlink_path = Path("raw_data/semlink") / f"{args.lang}_semlink.json"
    if semlink_path.exists():
        with open(semlink_path) as f:
            data = json.load(f)
            lang_semlink = data.get('mappings', {})
        print(f"Loaded per-language SemLink: {len(lang_semlink)} mappings ({semlink_path})")
    else:
        print(f"No per-language SemLink found at {semlink_path}, using ARG_FALLBACK only")

    print(f"Parsing {args.lang} from {lang_dir}...")
    all_data = []
    for umr_file in sorted(lang_dir.glob('*.umr')):
        try:
            data = parse_umr_file(umr_file, lang_semlink=lang_semlink)
            all_data.extend(data)
        except Exception as e:
            print(f"  Error parsing {umr_file.name}: {e}")

    print(f"  Parsed: {len(all_data)} sentences from {len(list(lang_dir.glob('*.umr')))} files")

    # Filter by length and graph validity
    filtered = []
    for d in all_data:
        words = d['sentence'].split()
        if len(words) < args.min_words or len(words) > args.max_words:
            continue
        # Skip if graph doesn't start with (
        if not d['graph_stage0'].startswith('('):
            continue
        # Check balanced parens
        depth = 0
        valid = True
        for c in d['graph_stage0']:
            if c == '(': depth += 1
            elif c == ')': depth -= 1
            if depth < 0:
                valid = False; break
        if not valid or depth != 0:
            continue
        filtered.append(d)

    print(f"  After filtering: {len(filtered)}")

    # Save
    out_dir = Path(args.output) / args.lang
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'sentences.txt', 'w', encoding='utf-8') as f:
        for d in filtered:
            f.write(d['sentence'] + '\n')
    with open(out_dir / 'umr_graphs.txt', 'w', encoding='utf-8') as f:
        for d in filtered:
            f.write(d['graph_stage0'] + '\n')
    with open(out_dir / 'metadata.jsonl', 'w', encoding='utf-8') as f:
        for d in filtered:
            f.write(json.dumps({
                'sentence': d['sentence'],
                'english_translation': d.get('english_translation'),
                'source_file': d['source_file'],
            }, ensure_ascii=False) + '\n')

    print(f"Saved to {out_dir}/")
    # Stats
    print(f"  Avg words/sent: {sum(len(d['sentence'].split()) for d in filtered) / len(filtered):.1f}")
    has_eng = sum(1 for d in filtered if d.get('english_translation'))
    print(f"  Has English translation: {has_eng}/{len(filtered)}")


if __name__ == "__main__":
    main()
