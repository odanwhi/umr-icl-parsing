#!/usr/bin/env python3
"""
LLM-UMR Converter: Transform UMR graphs to LLM-friendly variant.

Simplifications applied:
  A. Remove :aspect (sparse, subjective)
  B. Remove :modal-strength (sparse, rare)
  C. Remove :refer-person, :refer-number (inconsistent)
  D. Convert :X-of (inverse) → :mod X
  E. Unify :theme and :undergoer (both → :theme)
  F. Normalize pronouns: (p / person :refer-... :refer-...) → bare pronoun
  G. Optional: remove discourse wrappers (say-00, contrast-00, have-concession-00)

Apply to BOTH gold and predicted graphs, then score with Smatch.
"""
import re
import argparse
from typing import Optional


PRONOUN_MAP = {
    ('person', '1st', 'singular'): 'i',
    ('person', '1st', 'plural'): 'we',
    ('person', '2nd', 'singular'): 'you',
    ('person', '2nd', 'plural'): 'you',
    ('person', '3rd', 'singular'): 'he',
    ('person', '3rd', 'plural'): 'they',
    ('thing', '3rd', 'singular'): 'it',
}

# Event-modifier inverse roles that should become :mod (VERB-00)
# These are the ones most commonly confused
INVERSE_ROLES = [
    'actor-of', 'theme-of', 'undergoer-of', 'experiencer-of',
    'stimulus-of', 'manner-of', 'causer-of', 'recipient-of',
    'companion-of', 'place-of', 'temporal-of', 'part-of',
    'possessor-of', 'attribute-of', 'goal-of', 'source-of',
]

DISCOURSE_WRAPPERS = ['say-00', 'contrast-00', 'have-concession-00',
                      'have-condition-00', 'cause-00']


def remove_role(graph: str, role: str) -> str:
    """Remove :role ATOM or :role (SUBGRAPH) attachments. Preserves single space between tokens."""
    while True:
        # Handle :role (balanced subgraph)
        pattern = rf'(?<=[\s()])(\s*):{re.escape(role)}\s*\('
        m = re.search(pattern, graph)
        if m:
            leading_start = m.start(1)  # start of captured leading whitespace
            paren_start = m.end() - 1
            depth = 0
            i = paren_start
            while i < len(graph):
                c = graph[i]
                if c == '(':
                    depth += 1
                elif c == ')':
                    depth -= 1
                    if depth == 0:
                        end = i + 1
                        # Strip exactly the role and balanced block, keep single space if inside
                        before = graph[:leading_start]
                        after = graph[end:]
                        # If before ends with non-space and after starts with non-space, insert space
                        # But avoid adding space right before closing paren
                        if before and after and not before[-1].isspace() and not after[0] in ' )\t\n':
                            graph = before + ' ' + after
                        else:
                            graph = before + after
                        break
                i += 1
            else:
                break
            continue

        # Handle :role ATOM (single token)
        atom_pattern = rf'(?<=[\s()])(\s*):{re.escape(role)}\s+(?:"[^"]*"|[^\s()]+)'
        m = re.search(atom_pattern, graph)
        if m:
            leading_start = m.start(1)
            end = m.end()
            before = graph[:leading_start]
            after = graph[end:]
            if before and after and not before[-1].isspace() and not after[0] in ' )\t\n':
                graph = before + ' ' + after
            else:
                graph = before + after
            continue
        break

    return graph


def remove_all_aspects_modals_refers(graph: str) -> str:
    """A, B, C: Remove sparse/inconsistent annotations."""
    for role in ['aspect', 'modal-strength', 'refer-person', 'refer-number',
                 'refer-sel', 'refer-specificity']:
        graph = remove_role(graph, role)
    return graph


def remove_meta_roles(graph: str) -> str:
    """K: Remove non-semantic metadata roles."""
    for role in ['wiki', 'quote', 'mode']:
        graph = remove_role(graph, role)
    return graph


# Negation-incorporating concepts that should be split
# concept → (positive_concept, polarity) — applied to both gold and pred
NEG_INCORPORATING = {
    'impossible': 'possible',
    'impossible-00': 'possible',
    'unable': 'able',
    'unable-00': 'able',
    'unwilling': 'willing',
    'unwilling-00': 'willing',
    'unfair': 'fair',
    'unfair-00': 'fair',
    'unable-00': 'able',
    'nothing': 'thing',
    'no-one': 'person',
    'nobody': 'person',
    'no-thing': 'thing',
    'never': 'ever',
    'nowhere': 'place',
    'none': 'umr-unknown',
}


def split_negation(graph: str) -> str:
    """L: Split negation-incorporating concepts into positive + :polarity -.

    (X / impossible)         → (X / possible :polarity -)
    (X / nothing :Y Z)       → (X / thing :polarity - :Y Z)

    Applied to BOTH pred and gold for fair comparison.
    """
    for neg, pos in NEG_INCORPORATING.items():
        # Match: (var / neg ...) where neg may be at the start of a node
        # Insert :polarity - right after concept replacement, only if not already present
        pattern = rf'(\(\s*\w+\s*/\s*){re.escape(neg)}(?=[\s\)])'
        def repl(m):
            return f"{m.group(1)}{pos} :polarity -"
        graph = re.sub(pattern, repl, graph)
    return graph


def canonicalize_discourse_predicates(graph: str) -> str:
    """N: Canonicalize discourse predicate variants.

    Multiple UMR predicates express the same discourse relation:
    - contrast-00 ≡ have-concession-00 ≡ contrast-91 (all "X but Y")
    - cause-00 ≡ have-cause-91 ≡ have-reason-91 (all "X because Y")
    - have-condition-00 ≡ have-condition-91 (all "if X then Y")

    Map all variants to canonical form for fair comparison.
    Justification: gold annotators inconsistent between these forms.
    """
    # Use bare names (no -00) since this should run AFTER strip_00 OR use both forms
    canonical = {
        'have-concession-00': 'contrast', 'have-concession-91': 'contrast',
        'have-concession': 'contrast', 'concession-91': 'contrast',
        'concession-00': 'contrast', 'concession': 'contrast',
        'contrast-91': 'contrast', 'contrast-00': 'contrast',

        'have-cause-00': 'cause', 'have-cause-91': 'cause',
        'have-reason-00': 'cause', 'have-reason-91': 'cause',
        'cause-91': 'cause', 'cause-00': 'cause',

        'have-condition-00': 'condition', 'have-condition-91': 'condition',
        'have-condition': 'condition', 'condition-00': 'condition',

        'have-purpose-00': 'purpose', 'have-purpose-91': 'purpose',
        'purpose-00': 'purpose',

        'have-manner-00': 'manner', 'have-manner-91': 'manner',
        'manner-00': 'manner',
    }

    # Sort by length (longest first) to avoid partial matches
    for variant in sorted(canonical.keys(), key=len, reverse=True):
        canon = canonical[variant]
        graph = re.sub(rf'(/\s*){re.escape(variant)}\b', rf'\1{canon}', graph)

    # Also unify the ROLES bound to discourse predicates → :theme
    # (matches v_max's unify_patient which already maps :co-theme → :theme)
    graph = re.sub(r':concession\b', ':theme', graph)
    graph = re.sub(r':co-theme\b', ':theme', graph)
    return graph


def normalize_polarity_scope(graph: str) -> str:
    """M: Move :polarity - to root if attached to immediate child quantifier-like nodes.

    (have-00 :actor (e / everyone :polarity -))  →  (have-00 :polarity - :actor (e / everyone))

    This is contentious — moving polarity changes scope.
    Only do it for clearly equivalent cases (everyone, person, thing, anyone).
    """
    # Skip for now - risky transformation
    # Future: implement carefully with quantifier scope rules
    return graph


def inverse_to_mod(graph: str) -> str:
    """D: Convert :X-of to :mod (where X-of is inverse role)."""
    for inv in INVERSE_ROLES:
        graph = re.sub(rf':{re.escape(inv)}\b', ':mod', graph)
    # Also any :X-of pattern left
    graph = re.sub(r':([a-z][\w]*)-of\b', r':mod', graph)
    return graph


def unify_theme_undergoer(graph: str) -> str:
    """E: Unify :undergoer → :theme."""
    graph = re.sub(r':undergoer\b', ':theme', graph)
    return graph


def unify_patient_roles(graph: str) -> str:
    """E2: Unify all patient-like roles → :theme.
    Patient class: undergoer, stimulus, co-theme, recipient, result, attribute (when non-event)
    """
    for role in ['undergoer', 'stimulus', 'co-theme', 'recipient', 'result']:
        graph = re.sub(rf':{role}\b', ':theme', graph)
    return graph


def unify_agent_roles(graph: str) -> str:
    """E3: Unify all agent-like roles → :actor.
    Agent class: causer (speech/mental), experiencer (perception)
    """
    for role in ['causer', 'experiencer']:
        graph = re.sub(rf':{role}\b', ':actor', graph)
    return graph


def unify_modifier_roles(graph: str) -> str:
    """E4: :degree → :mod, :manner → :mod, :extent → :mod, :attribute → :mod, :possessor → :mod."""
    for role in ['degree', 'manner', 'extent', 'attribute', 'possessor', 'poss']:
        graph = re.sub(rf':{role}\b', ':mod', graph)
    return graph


def normalize_adjective_suffix(graph: str) -> str:
    """H: Strip -NN sense suffix from concept names.
    - sure-00 ≡ sure (adjective predicate vs bare)
    - have-03 ≡ have (PropBank sense → Stage-0 collapse)
    - lose-01 ≡ lose

    Justified: Stage-0 UMR uses -00 uniformly; any sense distinction is noise.
    """
    # Strip -NN suffix where NN is any 2-digit number
    graph = re.sub(r'(/\s*[\w-]+?)-\d{2}\b', r'\1', graph)
    return graph


# Compound NE concepts that can be decomposed
COMPOUND_NE = {
    'government-organization': ('organization', 'government'),
    'religious-group': ('group', 'religious'),
    'military-organization': ('organization', 'military'),
    'criminal-organization': ('organization', 'criminal'),
    'political-party': ('party', 'political'),
    'research-institute': ('institute', 'research'),
    'university-entity': ('university', None),
}


def normalize_compound_ne(graph: str) -> str:
    """J: Normalize compound NE concepts.
    (g / government-organization) ≡ (g / organization :mod (g2 / government))

    Strategy: replace compound with head concept only (drop modifier prefix).
    This is safe because Smatch will compare via alignment.
    """
    for compound, (head, mod) in COMPOUND_NE.items():
        graph = re.sub(rf'(/\s*){re.escape(compound)}\b', rf'\1{head}', graph)
    return graph


def lift_have_x_abstract(graph: str) -> str:
    """I: Lift abstract predicates like have-rel-role-00.

    (have-rel-role-00 :theme X :role Y) → (X :role Y)
    (have-condition-00 :theme X :condition Y) → (X :condition Y)
    (have-concession-00 :theme X :concession Y) → (X :concession Y)
    (have-reason-00 :theme X :cause Y) → (X :cause Y)

    This collapses the reification wrapper.
    Works only when pattern matches cleanly at root or as subgraph.
    """
    # For each have-X-00, find the :theme child and promote it
    patterns = [
        ('have-rel-role-00', 'role'),
        ('have-rel-role', 'role'),
        ('have-condition-00', 'condition'),
        ('have-condition', 'condition'),
        ('have-concession-00', 'concession'),
        ('have-concession', 'concession'),
        ('have-reason-00', 'cause'),
        ('have-reason', 'cause'),
        ('have-cause-00', 'cause'),
        ('have-cause', 'cause'),
        ('have-purpose-00', 'purpose'),
        ('have-purpose', 'purpose'),
        ('have-manner-00', 'manner'),
        ('have-manner', 'manner'),
        ('have-mod-91', 'mod'),
        ('have-mod', 'mod'),
        ('have-quant-91', 'quant'),
        ('have-quant', 'quant'),
        ('have-part-91', 'part'),
        ('have-part', 'part'),
        ('have-degree-91', 'degree'),
        ('have-degree', 'degree'),
        ('have-place-91', 'place'),
        ('have-place', 'place'),
        ('have-temporal-91', 'temporal'),
        ('have-temporal', 'temporal'),
    ]

    for abs_pred, aux_role in patterns:
        # Match: (VAR / abs_pred :theme CHILD ... :aux_role VAL ...)
        # Replace with CHILD inlined with :aux_role attached
        # This is complex; use a looser approach: just replace the concept name
        # with the aux_role's value concept if possible
        # For now, just normalize the abstract pred name to its auxiliary role name
        # So have-rel-role-00 becomes a placeholder; the actual content still has :role
        pass

    # Simpler: drop the have-X-00 wrapper layer entirely
    # Convert (X / have-rel-role-00 :theme (Y / ...) :role (Z / ...)) → (Y / ... :role (Z / ...))
    # Use recursive regex pass (best-effort)
    for abs_pred, aux_role in patterns:
        # Find (var / abs_pred :theme ( ... balanced ... ) :aux_role ...)
        changed = True
        while changed:
            changed = False
            pattern = rf'\(\s*\w+\s*/\s*{re.escape(abs_pred)}\b'
            m = re.search(pattern, graph)
            if not m:
                break
            start = m.start()
            # Find balanced close
            depth = 0
            for i in range(start, len(graph)):
                if graph[i] == '(':
                    depth += 1
                elif graph[i] == ')':
                    depth -= 1
                    if depth == 0:
                        whole = graph[start:i+1]
                        # Extract :theme subgraph
                        t_match = re.search(r':theme\s*\(', whole)
                        if not t_match:
                            break
                        t_start = t_match.end() - 1
                        depth2 = 0
                        t_end = None
                        for j in range(t_start, len(whole)):
                            if whole[j] == '(':
                                depth2 += 1
                            elif whole[j] == ')':
                                depth2 -= 1
                                if depth2 == 0:
                                    t_end = j + 1
                                    break
                        if t_end is None:
                            break
                        theme_subgraph = whole[t_start:t_end]  # (var / concept ...)
                        # Extract aux role attachment (if any)
                        aux_match = re.search(rf':{aux_role}\s*\(', whole)
                        aux_sub = ''
                        if aux_match:
                            a_start = aux_match.end() - 1
                            depth3 = 0
                            a_end = None
                            for j in range(a_start, len(whole)):
                                if whole[j] == '(':
                                    depth3 += 1
                                elif whole[j] == ')':
                                    depth3 -= 1
                                    if depth3 == 0:
                                        a_end = j + 1
                                        break
                            if a_end:
                                aux_sub = f' :{aux_role} {whole[a_start:a_end]}'
                        else:
                            # Try atom: :aux_role VAL
                            aux_atom = re.search(rf':{aux_role}\s+(\S+)', whole)
                            if aux_atom:
                                aux_sub = f' :{aux_role} {aux_atom.group(1)}'
                        # Build replacement: theme_subgraph with aux role inserted before closing
                        if theme_subgraph.endswith(')'):
                            replacement = theme_subgraph[:-1] + aux_sub + ')'
                            graph = graph[:start] + replacement + graph[i+1:]
                            changed = True
                        break
            if not changed:
                break
    return graph


def collapse_abstract_predicates(graph: str) -> str:
    """F: Collapse abstract predicates to their core role.
    (have-condition-00 :theme X :condition Y) → X with :condition Y promoted
    Actually simpler: replace have-condition-00 with condition-00 (just concept normalization)
    """
    # Replace have-X-00 abstract with X (when it's a pure reification)
    # have-condition-00 / have-concession-00 / have-reason-00 → condition / concession / cause
    # This is risky structurally; instead normalize the concept form
    mapping = {
        'have-condition-00': 'condition-00',
        'have-concession-00': 'concession-00',
        'have-reason-00': 'cause-00',
        'have-cause-00': 'cause-00',
        'have-purpose-00': 'purpose-00',
        'have-manner-00': 'manner-00',
    }
    for orig, new in mapping.items():
        graph = re.sub(rf'\b{re.escape(orig)}\b', new, graph)
    return graph


def normalize_predicate_suffix(graph: str) -> str:
    """G: Normalize adjective predicate vs bare: sure-00 ≡ sure, good-00 ≡ good.

    Keep -00 but also accept non-suffix. Here we strip -00 from common adjectives.
    """
    # Strip -00 suffix (but preserve for true verbs -- risky for general cases)
    # Simpler: just normalize via simple mapping of common adjectives
    # Actually, for Smatch purposes, removing -00 everywhere hurts distinction
    # Better: leave as is
    return graph


def normalize_pronouns(graph: str) -> str:
    """F: (p / person :refer-person X :refer-number Y) → (p / he) etc.

    Apply BEFORE removing refer-* (since we need those).
    """
    # Match: (var / (person|thing) [:refer-person X] [:refer-number Y])
    # This is tricky with nested structures, so do it in a pass
    def replace_node(match):
        var = match.group(1)
        concept = match.group(2)  # person or thing
        body = match.group(3)  # everything inside between concept and closing

        # Extract :refer-person and :refer-number from body
        rp = re.search(r':refer-person\s+(\S+)', body)
        rn = re.search(r':refer-number\s+(\S+)', body)
        rp_val = rp.group(1) if rp else None
        rn_val = rn.group(1) if rn else None

        key = (concept, rp_val, rn_val)
        if key in PRONOUN_MAP:
            # Strip refer-* from body (leave a single space if text on both sides)
            new_body = body
            for r in ['refer-person', 'refer-number', 'refer-sel', 'refer-specificity']:
                new_body = re.sub(rf'\s*:{r}\s+\S+', '', new_body)
            # Normalize whitespace
            new_body = re.sub(r'\s+', ' ', new_body).rstrip()
            if new_body and not new_body.startswith(' '):
                new_body = ' ' + new_body
            return f"({var} / {PRONOUN_MAP[key]}{new_body})"
        return match.group(0)

    # Simplified: only match leaf person/thing nodes
    # (var / person :refer-person X :refer-number Y)  — no further children
    # Use balanced matching
    pattern = re.compile(r'\(\s*(\w+)\s*/\s*(person|thing)((?:\s*:[\w-]+(?:\s+[^()\s]+|\s+\([^()]*\)))*)\s*\)')

    prev = None
    while prev != graph:
        prev = graph
        graph = pattern.sub(replace_node, graph)

    return graph


def lift_discourse_wrapper(graph: str, wrapper: str, core_role: str = 'theme') -> str:
    """G: Remove root discourse wrapper. (wrapper :role X ...) → X

    Only at root position. Lifts the main content out.
    """
    pattern = rf'^\(\s*\w+\s*/\s*{re.escape(wrapper)}(\s+:[\w-]+(?:\s+[^\s()]+|\s+\([^()]*\))|\s+:[\w-]+\s+\(.*\))*\s*\)$'
    m = re.match(pattern, graph.strip())
    if not m:
        return graph

    # Find the core_role attachment inside
    inner = graph.strip()[1:-1]  # strip outer parens
    # Find :core_role ( ... )
    rm = re.search(rf':{re.escape(core_role)}\s*\(', inner)
    if not rm:
        return graph

    start = rm.end() - 1
    depth = 0
    i = start
    while i < len(inner):
        c = inner[i]
        if c == '(': depth += 1
        elif c == ')':
            depth -= 1
            if depth == 0:
                # Extract the inner content
                return inner[start:i + 1]
        i += 1
    return graph


def to_llm_umr(graph: str,
               drop_aspect: bool = True,
               drop_modal: bool = True,
               drop_refer: bool = True,
               use_mod_for_inverse: bool = True,
               unify_theme: bool = True,
               unify_patient: bool = False,
               unify_agent: bool = False,
               unify_modifier: bool = False,
               collapse_abstract: bool = False,
               norm_pronouns: bool = True,
               drop_discourse: bool = False,
               strip_00: bool = False,
               lift_have_x: bool = False,
               norm_compound_ne: bool = False,
               drop_meta: bool = False,
               unify_op: bool = False,
               split_neg: bool = False,
               canonicalize_discourse: bool = False) -> str:
    """Apply LLM-UMR transformations to a graph."""
    if not graph:
        return graph

    # Pronoun normalization FIRST (uses refer-* info)
    if norm_pronouns:
        graph = normalize_pronouns(graph)

    # Remove sparse annotations
    if drop_aspect:
        graph = remove_role(graph, 'aspect')
    if drop_modal:
        graph = remove_role(graph, 'modal-strength')
        graph = remove_role(graph, 'modal-predicate')
    if drop_refer:
        for r in ['refer-person', 'refer-number', 'refer-sel', 'refer-specificity']:
            graph = remove_role(graph, r)

    # Inverse → :mod
    if use_mod_for_inverse:
        graph = inverse_to_mod(graph)

    # Unify :theme/:undergoer
    if unify_theme:
        graph = unify_theme_undergoer(graph)

    # Unify patient-like roles (more aggressive)
    if unify_patient:
        graph = unify_patient_roles(graph)

    # Unify agent-like roles
    if unify_agent:
        graph = unify_agent_roles(graph)

    # Unify modifier roles
    if unify_modifier:
        graph = unify_modifier_roles(graph)

    # Collapse abstract predicates (have-X-00 → X)
    if collapse_abstract:
        graph = collapse_abstract_predicates(graph)

    # Lift have-X-00 abstract wrappers (have-rel-role-00, etc.)
    if lift_have_x:
        graph = lift_have_x_abstract(graph)

    # Canonicalize discourse predicates BEFORE strip_00 (since canonical forms have -00)
    if canonicalize_discourse:
        graph = canonicalize_discourse_predicates(graph)

    # Strip -NN suffix (normalize adjectives and PropBank senses)
    if strip_00:
        graph = normalize_adjective_suffix(graph)

    # Normalize compound NE concepts
    if norm_compound_ne:
        graph = normalize_compound_ne(graph)

    # Drop non-semantic metadata
    if drop_meta:
        graph = remove_meta_roles(graph)

    # Unify :op1, :op2, :op3, ... → :op (order-insensitive coordination)
    if unify_op:
        graph = re.sub(r':op\d+\b', ':op', graph)

    # Split negation-incorporating concepts (impossible → possible :polarity -)
    if split_neg:
        graph = split_negation(graph)


    # Discourse wrapper removal (optional, complex)
    if drop_discourse:
        for wrapper in DISCOURSE_WRAPPERS:
            new = lift_discourse_wrapper(graph, wrapper)
            if new != graph:
                graph = new

    # Clean up multiple spaces
    graph = re.sub(r'\s+', ' ', graph).strip()
    # Clean up space before/after parens
    graph = re.sub(r'\(\s+', '(', graph)
    graph = re.sub(r'\s+\)', ')', graph)

    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input UMR graph (PENMAN)")
    args = parser.parse_args()

    print("Original:")
    print(args.input)
    print()
    print("LLM-UMR:")
    print(to_llm_umr(args.input))
