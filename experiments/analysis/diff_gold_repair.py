"""List every shared-task number whose one-decimal rounding changed after the gold repair.
Compares analysis/_before_gold_repair/{SHARED_STATS,FINE_GRAINED}.json with the current files."""
import json
from pathlib import Path

HERE = Path(__file__).parent
B = HERE / "_before_gold_repair"


def walk(a, b, path=""):
    if isinstance(a, dict):
        for k in a:
            if k in b:
                yield from walk(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from walk(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        ra, rb = round(a, 1), round(b, 1)   # both files are in points already
        if ra != rb:
            yield path, ra, rb


for name in ("SHARED_STATS.json", "FINE_GRAINED.json"):
    old, new = json.loads((B / name).read_text()), json.loads((HERE / name).read_text())
    changes = list(walk(old, new))
    print(f"== {name}: {len(changes)} rounded values changed")
    for p, a, b in changes:
        print(f"{p}\t{a} -> {b}")
