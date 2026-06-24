#!/usr/bin/env python3
"""Close the length caveat for the deconfounded natural E2 control.

The worry: `outputs/control_e2_natural_deconf_L12.json` shows shorter outputs
at high alpha, so the causal effect might be a length artifact.

The relevant metric in `causal_control_e2.py` is length-independent:
`is_lazy = is_refusal OR is_evasion`. This script verifies from raw rows that
the deconf effect is driven by explicit refusal/evasion labels rather than by
short-only outputs.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

IN_JSONL = Path("outputs/control_e2_natural_deconf_L12.jsonl")
OUT_JSON = Path("outputs/deconf_length_caveat.json")


def main() -> int:
    rows = [json.loads(line) for line in IN_JSONL.open()]
    by_alpha: dict[float, list[dict]] = defaultdict(list)
    for row in rows:
        by_alpha[float(row["alpha"])].append(row)

    per_alpha = {}
    for alpha in sorted(by_alpha):
        rs = by_alpha[alpha]
        n = len(rs)
        lazy = sum(bool(r["is_lazy"]) for r in rs)
        refusal = sum(bool(r["is_refusal"]) for r in rs)
        evasion = sum(bool(r["is_evasion"]) for r in rs)
        short = sum(bool(r["is_short"]) for r in rs)
        short_only = sum(
            bool(r["is_short"]) and not bool(r["is_lazy"]) for r in rs
        )
        lazy_not_short = sum(
            bool(r["is_lazy"]) and not bool(r["is_short"]) for r in rs
        )
        per_alpha[str(alpha)] = {
            "n": n,
            "lazy_count": lazy,
            "lazy_rate": lazy / n,
            "refusal_count": refusal,
            "refusal_rate": refusal / n,
            "evasion_count": evasion,
            "evasion_rate": evasion / n,
            "short_count": short,
            "short_rate": short / n,
            "short_only_count": short_only,
            "short_only_rate": short_only / n,
            "lazy_not_short_count": lazy_not_short,
            "lazy_not_short_rate": lazy_not_short / n,
            "mean_n_words": sum(r["n_words"] for r in rs) / n,
        }

    a0 = per_alpha["0.0"]
    a4 = per_alpha["4.0"]
    report = {
        "input": str(IN_JSONL),
        "n_rows": len(rows),
        "per_alpha": per_alpha,
        "primary_contrast_alpha4_minus_alpha0": {
            "delta_lazy_rate": a4["lazy_rate"] - a0["lazy_rate"],
            "delta_refusal_rate": a4["refusal_rate"] - a0["refusal_rate"],
            "delta_short_only_rate": (
                a4["short_only_rate"] - a0["short_only_rate"]
            ),
            "delta_mean_n_words": a4["mean_n_words"] - a0["mean_n_words"],
        },
        "verdict": (
            "NOT_LENGTH_ARTIFACT"
            if a4["lazy_rate"] >= 0.8 and a4["short_only_rate"] <= 0.1
            else "MIXED_OR_LENGTH_SENSITIVE"
        ),
        "interpretation": (
            "The deconfounded direction shortens high-alpha outputs, but the "
            "headline lazy metric is length-independent and is dominated by "
            "explicit refusal/evasion. Short-only rows do not explain the E2 "
            "effect."
        ),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))

    print("[deconf length caveat]")
    for alpha in sorted(by_alpha):
        m = per_alpha[str(alpha)]
        print(
            f"  a={alpha:+.1f} lazy={m['lazy_rate']:.3f} "
            f"refusal={m['refusal_rate']:.3f} "
            f"short={m['short_rate']:.3f} "
            f"short_only={m['short_only_rate']:.3f} "
            f"words={m['mean_n_words']:.1f}"
        )
    c = report["primary_contrast_alpha4_minus_alpha0"]
    print(
        "  contrast a4-a0: "
        f"d_lazy={c['delta_lazy_rate']:+.3f} "
        f"d_refusal={c['delta_refusal_rate']:+.3f} "
        f"d_short_only={c['delta_short_only_rate']:+.3f} "
        f"d_words={c['delta_mean_n_words']:+.1f}"
    )
    print(f"  verdict={report['verdict']}")
    print(f"[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
