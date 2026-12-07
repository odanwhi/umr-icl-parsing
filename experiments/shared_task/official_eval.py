"""Official-metric evaluation of parser outputs on the shared-task test set.

1. rename graph variables to s{n}x{k} (unique per document, as the format requires)
2. align nodes to tokens with align_llm.py (one aligner for every system)
3. write official .umr files (gold file as template, empty document-level block)
4. score with compare_umr.pl and micro_average.pl (juːmæʧ), with and without document-level relations

usage: official_eval.py RAW.jsonl[,RAW2.jsonl...] NAME [--aligner MODEL]
  RAW rows: file, i, pred_raw   (outputs of run.py or run_open.py)
"""
import argparse, glob, json, os, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from build_umr import build, rename_vars  # noqa: E402

sys.path.insert(0, str(HERE.parents[1] / "code"))
from paths import UMR22_RAW as R, UMR_TOOLS as T  # noqa: E402
OUT = HERE.parents[1] / "outputs/official"
LANGS = os.environ.get("UMR_LANGS", "arp nv zh en").split()   # e.g. UMR_LANGS="cs la it"


def readable(graph):
    """True if the PENMAN string parses and its brackets balance (the official reader rejects the file otherwise)."""
    import penman
    depth = 0
    for c in graph:
        depth += (c == "(") - (c == ")")
        if depth < 0:
            return False
    if depth != 0:
        return False
    try:
        penman.decode(graph)
        return True
    except Exception:
        return False


def clean_span(span, n):
    """Keep only well-formed token ranges inside the sentence; swap reversed ones; 0-0 if nothing is left."""
    out = []
    for part in str(span).split(","):
        m = re.fullmatch(r"\s*(\d+)-(\d+)\s*", part)
        if not m:
            continue
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        if a >= 1 and b <= n:
            out.append(f"{a}-{b}")
    return ", ".join(out) if out else "0-0"


def score(sysdir, tag, extra=()):
    res = {}
    env = dict(os.environ, LC_ALL="C.UTF-8")
    for code in LANGS:
        tsvs = []
        for g in sorted(glob.glob(str(R / f"test-gold/{code}-*.umr"))):
            n = Path(g).name
            out = sysdir / f"{n}.{tag}.tsv"
            r = subprocess.run(["perl", str(T / "compare_umr.pl"), "GOLD", g, "SYS", str(sysdir / n), "--tsv", *extra],
                               capture_output=True, text=True, env=env)
            out.write_text(r.stdout)
            if "juːmæʧ" not in r.stdout:   # the scorer rejects a whole file on one bad sentence; never average silently
                raise RuntimeError(f"scorer failed on {n}: " + "; ".join(l for l in r.stderr.splitlines() if "FATAL" in l)[:300])
            tsvs.append(str(out))
        avg = subprocess.run(["perl", str(T / "micro_average.pl"), *tsvs], capture_output=True, text=True, env=env).stdout
        line = [l for l in avg.splitlines() if "juːmæʧ" in l][-1].split("\t")
        res[code] = dict(p=float(line[6]), r=float(line[7]), f1=float(line[8]))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("name")
    ap.add_argument("--aligner", default="deepseek/deepseek-v4.1-flash-1017")
    ap.add_argument("--zero-alignments", action="store_true",
                    help="align every node to 0-0 instead of calling the aligner (the check with alignments removed)")
    ap.add_argument("--reuse-alignments", action="store_true",
                    help="rescore with the align_out.jsonl already in the work directory (no aligner calls)")
    a = ap.parse_args()
    work = OUT / a.name; work.mkdir(parents=True, exist_ok=True)
    rows = {}
    for p in a.raw.split(","):
        for r in map(json.loads, open(p, encoding="utf-8")):
            rows[(r["file"], r["i"])] = r
    # 1. rename variables and write the aligner input
    tokens = {}
    for g in glob.glob(str(R / "test-gold/*.umr")):
        n = Path(g).name
        if n.split("-")[0] in LANGS:
            ws = re.findall(r"^Words:[ \t]*(.*)$", open(g, encoding="utf-8").read(), re.M)
            for i, w in enumerate(ws):
                tokens[(n, i)] = " ".join(w.split())
    renamed = {}
    with open(work / "align_in.jsonl", "w", encoding="utf-8") as f:
        for (n, i), toks in sorted(tokens.items()):
            pred = (rows.get((n, i)) or {}).get("pred_raw") or ""
            g = rename_vars(" ".join(pred.split()), i + 1) if pred.startswith("(") else ""
            if g and not readable(g):
                g = ""          # unreadable output = empty graph (scores zero), as in the paper's scoring rule
            renamed[(n, i)] = g
            f.write(json.dumps(dict(file=n, i=i, sentence=toks, graph=g), ensure_ascii=False) + "\n")
    # 2. align
    if a.zero_alignments:
        with open(work / "align_out.jsonl", "w", encoding="utf-8") as f:
            for (n, i), g in sorted(renamed.items()):
                f.write(json.dumps(dict(file=n, i=i, alignment=[[v, "0-0"] for v in dict.fromkeys(re.findall(r"\((\S+)\s*/", g))]),
                                   ensure_ascii=False) + "\n")
    elif a.reuse_alignments:
        if not (work / "align_out.jsonl").exists():
            raise FileNotFoundError(
                f"--reuse-alignments requested, but cached alignments not found at {work / 'align_out.jsonl'}. "
                "Refusing to call the live aligner API under --reuse-alignments."
            )
    else:
        subprocess.run([sys.executable, str(HERE / "align_llm.py"), a.aligner, str(work / "align_in.jsonl"),
                        str(work / "align_out.jsonl"), "--workers", "8"], check=True)
    out_rows = [json.loads(l) for l in open(work / "align_out.jsonl")]
    need = sum(1 for g in renamed.values() if g)
    got = sum(1 for r in out_rows if r.get("alignment") is not None)
    if got < 0.95 * need:   # e.g. an expired API key: never fall back silently for most of the sentences
        raise RuntimeError(f"aligner returned alignments for {got} of {need} graphs; check the API key and rerun")
    al = {(r["file"], r["i"]): [(v, clean_span(sp, len(tokens[(r["file"], r["i"])].split()))) for v, sp in r["alignment"]]
          for r in out_rows if r.get("alignment") is not None}
    # 3. write official files
    sysdir = work / "umr"; sysdir.mkdir(exist_ok=True)
    for g in glob.glob(str(R / "test-gold/*.umr")):
        n = Path(g).name
        if n.split("-")[0] not in LANGS:
            continue
        k = sum(1 for key in tokens if key[0] == n)
        build(g, [renamed[(n, i)] for i in range(k)], str(sysdir / n), rename=False,
              alignments=[al.get((n, i)) for i in range(k)])
    # 4. score
    result = dict(full=score(sysdir, "full"), sentence_only=score(sysdir, "sent", ["--no-document-level"]))
    (work / "RESULT.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
