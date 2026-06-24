#!/usr/bin/env python3
"""Re-score lm_e_results.jsonl with the broadened evaluator (no GPU).

Reports four orthogonal signals per α:
  - refusal_rate  (strict explicit refusal regex)
  - evasion_rate  (face-saving source-deflection)
  - short_rate    (below baseline-calibrated length floor)
  - lazy_rate     (refusal OR evasion — backwards-compat headline)
plus length stats, F1, and grounding_rate.

Usage:
    uv run python scripts/rescore.py [--in PATH] [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.evaluate import (  # noqa: E402
    SHORT_THRESHOLD_WORDS,
    best_f1,
    grounding_hit,
    is_evasion,
    is_refusal,
    is_short,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default="outputs/lm_e_results.jsonl")
    ap.add_argument("--out", default="outputs/lm_e_summary_v2.json")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.inp)]
    print(f"[rescore] loaded {len(rows)} rows from {args.inp}")
    print(f"[rescore] short threshold: <{SHORT_THRESHOLD_WORDS} words (baseline-calibrated)")

    by_alpha: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        ref = is_refusal(r["output"])
        eva = is_evasion(r["output"])
        srt = is_short(r["output"])
        grd = grounding_hit(r["output"], r["gold_answer"], r.get("gold_aliases", []))
        # "gave_up" = explicit refusal OR (short AND no gold answer present).
        # Discovered empirically: `short` alone is confounded by α direction
        # (positive α causes correct compression; negative α causes collapse).
        # Gating by `NOT grounded` removes the "concise & correct" false positives.
        gave_up = ref or (srt and not grd)
        r2 = {
            **r,
            "refusal": ref,
            "evasion": eva,
            "short": srt,
            "grounded": grd,
            "gave_up": gave_up,
            "lazy": ref or eva,
            "nwords": len(r["output"].split()),
            "f1": best_f1(r["output"], r["gold_answer"], r.get("gold_aliases", [])),
        }
        by_alpha[r["alpha"]].append(r2)

    print()
    print("=" * 100)
    header = (
        f"{'α':>5} | {'n':>3} | "
        f"{'refusal':>7} {'evasion':>7} {'short':>5} {'gaveup':>6} | "
        f"{'meanL':>5} {'p25L':>4} {'p75L':>4} | "
        f"{'F1':>5} {'grnd':>5}"
    )
    print(header)
    print("-" * len(header))
    summary: dict[str, dict[str, float]] = {}
    for alpha in sorted(by_alpha):
        rs = by_alpha[alpha]
        n = len(rs)
        lens = sorted(r["nwords"] for r in rs)
        p25 = lens[int(0.25 * (n - 1))]
        p75 = lens[int(0.75 * (n - 1))]
        ref = sum(r["refusal"] for r in rs) / n
        eva = sum(r["evasion"] for r in rs) / n
        srt = sum(r["short"] for r in rs) / n
        gup = sum(r["gave_up"] for r in rs) / n
        ml = statistics.mean(r["nwords"] for r in rs)
        f1 = statistics.mean(r["f1"] for r in rs)
        grd = sum(r["grounded"] for r in rs) / n
        print(
            f"{alpha:>5.1f} | {n:>3} | "
            f"{ref:>7.3f} {eva:>7.3f} {srt:>5.3f} {gup:>6.3f} | "
            f"{ml:>5.1f} {p25:>4} {p75:>4} | "
            f"{f1:>5.3f} {grd:>5.3f}"
        )
        summary[str(alpha)] = {
            "n": n,
            "refusal_rate": ref,
            "evasion_rate": eva,
            "short_rate": srt,
            "gave_up_rate": gup,
            "mean_len_words": ml,
            "p25_len": p25,
            "p75_len": p75,
            "f1": f1,
            "grounding_rate": grd,
        }
    print("=" * 100)
    print("Legend:")
    print("  refusal = explicit refusal regex (strict)")
    print("  evasion = source-deflection in FIRST sentence (position-aware)")
    print("  short   = <60 words (baseline-calibrated floor)")
    print("  gaveup  = refusal OR (short AND NOT grounded)  ← combined causal signal")
    print("  grnd    = gold-answer substring match")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fp:
        json.dump(
            {"short_threshold_words": SHORT_THRESHOLD_WORDS, "summary": summary},
            fp, indent=2,
        )
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
