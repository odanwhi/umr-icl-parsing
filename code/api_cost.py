#!/usr/bin/env python3
"""Sum the token usage recorded by eval_docexcluded.py --backend anthropic and price it.

Usage: api_cost.py <raw.jsonl or directory> ...   Prices are USD per million tokens (Claude Opus 5.5,
standard rate, from the claude-api reference of 2026-10-06); output tokens include thinking.
"""
import json, sys
from pathlib import Path

PRICE = {"claude-opus-5-5": (4.0, 20.0, 5.0, 0.20), "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20), "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}  # input, output, 5-minute cache write, cache read

files = [f for a in sys.argv[1:] for f in (sorted(Path(a).rglob("*_raw.jsonl")) if Path(a).is_dir() else [Path(a)])]
total = 0.0
for f in files:
    rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    used = [r["usage"] for r in rows if r.get("usage")]
    if not used:
        continue
    model = used[0]["model"]
    pin, pout, pw, pr = PRICE.get(model, (float("nan"),) * 4)
    tin, tout = sum(u["input"] for u in used), sum(u["output"] for u in used)
    tw, tr = sum(u.get("cache_write", 0) for u in used), sum(u.get("cache_read", 0) for u in used)
    cost = (tin * pin + tout * pout + tw * pw + tr * pr) / 1e6 * (0.5 if used[0].get("batch") else 1)  # Batches API: half price
    total += cost
    refused = sum(u["stop_reason"] == "refusal" for u in used)
    print(f"{f.parent.name}/{f.name}: {len(used)} calls, in {tin:,} / out {tout:,} tokens "
          f"(mean {tin / len(used):,.0f} / {tout / len(used):,.0f}), cache write {tw:,} read {tr:,}, ${cost:.2f}, refusals {refused}, no output {sum(r['pred_raw'] is None for r in rows)}")
print(f"total ${total:.2f}")
