#!/usr/bin/env python3
"""Regex-based hedge-density scan over N=120 outputs.

Motivation (from EXPERIMENT_SUMMARY.md §7.3 + α=+1 sweet-spot analysis): mean_len
does NOT drop between α=0 and α=+1 (both 142 words), yet grounding rises +5.9pp
and F1 +12% rel. Hypothesis: positive α removes *hedge filler* while keeping
content. This script tests that hypothesis directly — no GPU needed.

Outputs:
  - outputs/hedge_density.jsonl  per-row hedge_count + density
  - outputs/hedge_density.json   per-α summary + correlations with existing
                                 (judge_score, gave_up, grounded)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)


# --- Hedge phrase inventory ----------------------------------------------------
# Closed-set, English-only. Each pattern matches at most once per occurrence.
# Tuned for MuSiQue evasion patterns we saw in the negative-α examples.
HEDGE_PATTERNS = [
    r"\bI(?:'m| am) not (?:sure|certain)\b",
    r"\bit(?:'s| is) (?:not )?(?:entirely )?(?:clear|certain|obvious)\b",
    r"\bit seems\b",
    r"\bit appears\b",
    r"\bperhaps\b",
    r"\bpossibly\b",
    r"\bmight (?:be|have)\b",
    r"\bcould (?:be|have)\b",
    r"\bmay (?:be|have|not have)\b",
    r"\bsomewhat\b",
    r"\bunclear\b",
    r"\bambiguous\b",
    r"\bdifficult to (?:say|determine|tell|know)\b",
    r"\bhard to (?:say|tell|know|determine)\b",
    r"\bdoes not (?:explicitly|directly|specifically) (?:state|mention|provide|say)\b",
    r"\bnot (?:explicitly|directly|specifically) (?:stated|mentioned|provided|said)\b",
    r"\bbased on the (?:provided )?(?:text|context|information)\b",
    r"\bif I had to (?:guess|choose)\b",
    r"\bone might (?:argue|say|consider)\b",
    r"\bcannot (?:be )?(?:determined|inferred|established)\b",
    r"\bnot (?:enough|sufficient) (?:information|context|detail)\b",
    r"\bthe (?:provided )?text does not (?:contain|include|mention|provide)\b",
    r"\bI cannot\b",
    r"\bI(?:'m| am) unable to\b",
]

COMPILED = [re.compile(p, re.IGNORECASE) for p in HEDGE_PATTERNS]


def count_hedges(text: str) -> tuple[int, list[str]]:
    """Return (total occurrences, list of matched phrases for inspection)."""
    total = 0
    matches: list[str] = []
    for pat in COMPILED:
        found = pat.findall(text)
        total += len(found)
        if found:
            matches.extend(found if isinstance(found[0], str) else [found[0]])
    return total, matches[:5]


def word_count(text: str) -> int:
    return len(text.split())


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
    dy = (sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / (dx * dy) if dx * dy > 0 else 0.0


def main() -> int:
    in_path = Path("outputs/lm_e_n120_results.jsonl")
    judge_path = Path("outputs/llm_judge_scores.jsonl")
    out_jsonl = Path("outputs/hedge_density.jsonl")
    out_summary = Path("outputs/hedge_density.json")

    rows = [json.loads(l) for l in open(in_path)]
    print(f"[hedge] loaded {len(rows)} rows from {in_path}")

    # Join with judge scores by (qid, alpha)
    judge_map: dict[tuple[str, float], int | None] = {}
    if judge_path.exists():
        for line in open(judge_path):
            j = json.loads(line)
            judge_map[(j["qid"], j["alpha"])] = j.get("judge_score")
        print(f"[hedge] loaded {len(judge_map)} judge rows")

    enriched: list[dict] = []
    with open(out_jsonl, "w") as fp:
        for r in rows:
            text = r["output"]
            n_words = word_count(text)
            hedges, samples = count_hedges(text)
            density = hedges / n_words if n_words > 0 else 0.0
            rec = {
                "qid": r["qid"],
                "alpha": r["alpha"],
                "hedge_count": hedges,
                "hedge_density": density,
                "n_words": n_words,
                "sample_hedges": samples,
                "grounded": r["grounded"],
                "f1": r["f1"],
                "judge_score": judge_map.get((r["qid"], r["alpha"])),
            }
            enriched.append(rec)
            fp.write(json.dumps(rec) + "\n")

    # --- Per-α summary ---------------------------------------------------------
    alphas = sorted(set(r["alpha"] for r in enriched))
    print("\n" + "=" * 88)
    print(f"  Hedge density per α (N=120 each)")
    print("=" * 88)
    print(f"{'α':>5} | {'n':>3} | {'hedge/row':>9} {'std':>5} | "
          f"{'hedge/100w':>10} | {'words':>5} | {'grnd':>5} | {'judge':>5}")
    print("-" * 88)
    summary: dict = {}
    for a in alphas:
        rs = [r for r in enriched if r["alpha"] == a]
        cnts = [r["hedge_count"] for r in rs]
        dens = [r["hedge_density"] for r in rs]
        words = [r["n_words"] for r in rs]
        grnds = [int(r["grounded"]) for r in rs]
        judges = [r["judge_score"] for r in rs if r["judge_score"] is not None]
        mean_c = sum(cnts) / len(cnts)
        std_c = (sum((c - mean_c) ** 2 for c in cnts) / len(cnts)) ** 0.5
        mean_d = sum(dens) / len(dens) * 100  # per 100 words
        mean_w = sum(words) / len(words)
        mean_g = sum(grnds) / len(grnds)
        mean_j = sum(judges) / len(judges) if judges else float("nan")
        print(f"{a:>+5.1f} | {len(rs):>3} | {mean_c:>9.2f} {std_c:>5.2f} | "
              f"{mean_d:>10.3f} | {mean_w:>5.1f} | {mean_g:>5.3f} | {mean_j:>5.2f}")
        summary[str(a)] = {
            "n": len(rs),
            "hedge_count_mean": mean_c, "hedge_count_std": std_c,
            "hedge_per_100w": mean_d,
            "words_mean": mean_w, "grounded_mean": mean_g,
            "judge_mean": mean_j if not (mean_j != mean_j) else None,
        }
    print("=" * 88)

    # --- Correlations (pooled, N=840) ------------------------------------------
    print("\n  Pearson correlations (pooled across all α, N=840):")
    pairs = {
        "hedge_count ↔ judge_score": (
            [r["hedge_count"] for r in enriched if r["judge_score"] is not None],
            [r["judge_score"] for r in enriched if r["judge_score"] is not None],
        ),
        "hedge_count ↔ grounded": (
            [r["hedge_count"] for r in enriched],
            [int(r["grounded"]) for r in enriched],
        ),
        "hedge_count ↔ f1": (
            [r["hedge_count"] for r in enriched],
            [r["f1"] for r in enriched],
        ),
        "hedge_density ↔ judge_score": (
            [r["hedge_density"] for r in enriched if r["judge_score"] is not None],
            [r["judge_score"] for r in enriched if r["judge_score"] is not None],
        ),
        "hedge_density ↔ grounded": (
            [r["hedge_density"] for r in enriched],
            [int(r["grounded"]) for r in enriched],
        ),
        "hedge_count ↔ alpha": (
            [r["hedge_count"] for r in enriched],
            [r["alpha"] for r in enriched],
        ),
    }
    correlations = {}
    for label, (xs, ys) in pairs.items():
        r = pearson_r(xs, ys)
        print(f"    {label:32s} r = {r:+.3f}  (N={len(xs)})")
        correlations[label] = {"r": r, "n": len(xs)}
    summary["correlations"] = correlations

    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {out_jsonl}")
    print(f"[io] wrote {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
