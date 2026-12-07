"""Sentence-level Smatch++ (ILP) of shared-task outputs against the UMR 2.2 gold test files.
Reads the '# sentence level graph:' block of every sentence; empty or unreadable graph = 0."""
import glob, json, logging, re, statistics, sys
from collections import defaultdict
from pathlib import Path
logging.disable(logging.CRITICAL)
sys.path.insert(0, str(Path(__file__).parents[2] / "code"))
from eval_docexcluded import safe  # noqa: E402
from build_native_datasets import repair  # noqa: E402
from smatchpp import Smatchpp, solvers  # noqa: E402
sc = Smatchpp(alignmentsolver=solvers.ILP())
from paths import UMR22_RAW as R  # noqa: E402


def graphs(path):
    out = []
    for block in Path(path).read_text(encoding="utf-8").split("#" * 80):
        m = re.search(r"# sentence level graph:\s*\n(.*?)(?:\n# alignment:|\Z)", block, re.DOTALL)
        if m is not None or "# :: snt" in block:
            out.append(" ".join(m.group(1).split()) if m else "")
    return [g for g in out]


def gold_graphs(path):
    """Gold graphs with the two source-format fixes of build_native_datasets.repair (missing space in '(var/ concept',
    trailing '# alignment' comment), as for UMR 2.0. Only gold is repaired, never a system output."""
    return [repair(g) if g else g for g in graphs(path)]


def f1(p, g):
    if not p or not p.startswith("("):
        return 0.0
    try:
        return float(sc.score_pair(safe(p), safe(g))["main"]["F1"]) / 100
    except Exception:
        return 0.0


def score(system_dir):
    by = defaultdict(list)
    for gold in sorted(glob.glob(str(R / "test-gold/*.umr"))):
        name = Path(gold).name; lang = name.split("-")[0]
        G = gold_graphs(gold); S = graphs(Path(system_dir) / name) if (Path(system_dir) / name).exists() else []
        S = S + [""] * (len(G) - len(S))
        by[lang] += [f1(s, g) for s, g in zip(S, G)]
    res = {l: dict(n=len(v), f1=round(statistics.fmean(v), 4)) for l, v in sorted(by.items())}
    res["macro_over_languages"] = round(statistics.fmean(v["f1"] for v in res.values()), 4)
    return res


if __name__ == "__main__":
    systems = sys.argv[1:] or [str(R / "system-outputs/orange"), str(R / "system-outputs/sema")]
    print(json.dumps({Path(s).name: score(s) for s in systems}, indent=1))
