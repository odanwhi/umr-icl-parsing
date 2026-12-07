#!/usr/bin/env python3
"""Datasets with the unconverted UMR 2.0 sentence graphs as gold (no Stage-1-to-Stage-0 step).

English keeps the 3,025 benchmark sentences and their order; the other languages keep the
sentences and order of regenerate_multilingual/parse_multilingual.py, so published splits
select the same sentences. Only the gold graph differs: it is the released annotation.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import penman
from paths import REPO_ROOT
from parse_multilingual import parse_umr_file

SEPARATOR = "#" * 80
DEFAULT_ENGLISH_MANIFEST = REPO_ROOT / "data" / "english_manifest.jsonl"


def repair(graph):
    """Two source-format defects, no content change: a trailing '# alignment' comment when the release
    has no blank line after the graph, and a missing space around '/' in '(var/ concept' (Smatch++
    cannot read it)."""
    graph = re.sub(r"\s*# alignment:.*$", "", graph)
    return re.sub(r"\((\w+)\s*/\s*(?=\S)", r"(\1 / ", graph)


def english(raw_dir, manifest=DEFAULT_ENGLISH_MANIFEST):
    """Rebuild the 3,025 English sentences and native UMR graphs strictly from the official UMR 2.0
    release using only the (source_file, sent_id) manifest (no pre-built dataset dependency)."""
    wanted = [json.loads(s) for s in Path(manifest).read_text(encoding="utf-8").splitlines() if s.strip()]
    entries = {}
    for name in sorted({m["source_file"] for m in wanted}):
        for block in (raw_dir / "english" / "umr_data" / name).read_text(encoding="utf-8").split(SEPARATOR):
            sent_id = re.search(r"sent_id\s*=\s*(\S+)", block)
            if not sent_id:
                continue
            sm = re.search(r"^Sentence:\s*(.+)$", block, re.M)
            if sm:
                sentence = " ".join(sm.group(1).split())
            else:
                wm = re.search(r"^Words:\s*(.+)$", block, re.M)
                sentence = " ".join(wm.group(1).split()) if wm else ""
            graph = re.search(r"# sentence level graph:\s*\n(\(.+?)\n\s*\n", block + "\n\n", re.DOTALL)
            if graph:
                entries.setdefault((name, sent_id.group(1)), (sentence, " ".join(graph.group(1).split())))
    rows = []
    for meta in wanted:
        sentence, graph = entries[(meta["source_file"], meta["sent_id"])]
        rows.append(dict(sentence=sentence, graph=graph,
                         meta=dict(meta, english_translation=None)))
    return rows


def other(raw_dir, lang, min_words=2, max_words=80):
    rows = []
    for path in sorted((raw_dir / lang / "umr_data").glob("*.umr")):
        for d in parse_umr_file(path):
            graph = d["graph_raw"]
            if not min_words <= len(d["sentence"].split()) <= max_words or not graph.startswith("("):
                continue
            depth = 0
            for c in graph:
                depth += (c == "(") - (c == ")")
                if depth < 0:
                    break
            if depth == 0:
                rows.append(dict(sentence=d["sentence"], graph=graph,
                                 meta=dict(sentence=d["sentence"], english_translation=d["english_translation"],
                                           source_file=d["source_file"])))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True, help="UMR 2.0 root with <lang>/umr_data")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--langs", nargs="+", default=["english", "arapaho", "navajo", "sanapana", "kukama"])
    args = parser.parse_args()
    for lang in args.langs:
        # english_full: every English sentence graph of the release, without the 3,025-sentence filter
        rows = english(args.raw_dir) if lang == "english" else other(args.raw_dir, "english" if lang == "english_full" else lang)
        for row in rows:
            row["graph"] = repair(row["graph"])
        unparsable = 0
        for row in rows:
            try:
                penman.decode(row["graph"])
            except Exception:
                unparsable += 1
        out = args.output / lang; out.mkdir(parents=True, exist_ok=True)
        (out / "sentences.txt").write_text("".join(r["sentence"] + "\n" for r in rows), encoding="utf-8")
        (out / "umr_graphs.txt").write_text("".join(r["graph"] + "\n" for r in rows), encoding="utf-8")
        (out / "metadata.jsonl").write_text("".join(json.dumps(r["meta"], ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(json.dumps(dict(lang=lang, sentences=len(rows), documents=len({r["meta"]["source_file"] for r in rows}),
                              penman_unparsable=unparsable)), flush=True)
