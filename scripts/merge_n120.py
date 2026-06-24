#!/usr/bin/env python3
"""Merge existing N=40 pilot rows + new N=80 rows → effective N=120 jsonl.

Filters the existing pilot to the 7-α grid used in the expansion script
(drops α=±0.5), concatenates with the new 80-item rows, dedupes by (qid, α).

Usage:
    uv run python scripts/merge_n120.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ALPHAS_7 = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", default="outputs/lm_e_results.jsonl")
    ap.add_argument("--new", default="outputs/lm_e_n120_new.jsonl")
    ap.add_argument("--out", default="outputs/lm_e_n120_results.jsonl")
    args = ap.parse_args()

    pilot = [json.loads(l) for l in open(args.pilot)]
    new = [json.loads(l) for l in open(args.new)]
    pilot_kept = [r for r in pilot if r["alpha"] in ALPHAS_7]
    print(f"[merge] pilot (all α): {len(pilot)}")
    print(f"[merge] pilot (7-α grid): {len(pilot_kept)}")
    print(f"[merge] new (7-α grid): {len(new)}")

    # Dedupe by (qid, alpha) — pilot wins if collision (shouldn't happen)
    seen: set[tuple[str, float]] = set()
    merged: list[dict] = []
    for r in pilot_kept + new:
        key = (r["qid"], r["alpha"])
        if key in seen:
            continue
        seen.add(key)
        merged.append(r)
    print(f"[merge] merged unique (qid, α): {len(merged)}")

    # Per-α count check
    from collections import Counter
    cnt = Counter(r["alpha"] for r in merged)
    print("\n[merge] per-α count:")
    for a in sorted(cnt):
        print(f"  α={a:+.1f}: n={cnt[a]}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fp:
        for r in merged:
            fp.write(json.dumps(r) + "\n")
    print(f"\n[io] wrote {out_path}")
    print(f"\n[next] Re-score:")
    print(f"  uv run python scripts/rescore.py --in {out_path} --out outputs/lm_e_n120_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
