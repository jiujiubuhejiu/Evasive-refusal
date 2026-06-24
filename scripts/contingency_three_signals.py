#!/usr/bin/env python3
"""§12.11 / P2 — Three-signal contingency table + pairwise Cohen's κ.

Asks: do `is_refusal`, `is_evasion`, `is_short` measure independent constructs,
or do they collapse into a single underlying signal? If pairwise κ is small
(< 0.3), they are *empirically* independent and the "three orthogonal detector"
design is validated. If κ ≥ 0.7 between any pair, that pair is redundant and
the §3 headline `gave_up = refusal OR (short AND NOT grounded)` should be
re-examined.

Computes on the full N=840 pool (7 alphas × 120) from lm_e_n120_results.jsonl,
re-scored on the fly with the current evaluator (refusal / evasion / short).

CPU-only, < 5 seconds.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.evaluate import (  # noqa: E402
    SHORT_THRESHOLD_WORDS,
    is_evasion,
    is_refusal,
    is_short,
)


def cohens_kappa(a: list[bool], b: list[bool]) -> dict:
    """Cohen's κ for two binary raters on the same items.
    Returns κ + the 2x2 cell counts + observed/expected agreement.
    """
    assert len(a) == len(b)
    n = len(a)
    tt = sum(1 for x, y in zip(a, b) if x and y)
    tf = sum(1 for x, y in zip(a, b) if x and not y)
    ft = sum(1 for x, y in zip(a, b) if not x and y)
    ff = sum(1 for x, y in zip(a, b) if not x and not y)
    po = (tt + ff) / n
    pa_true = (tt + tf) / n  # rater A says True
    pb_true = (tt + ft) / n  # rater B says True
    pe = pa_true * pb_true + (1 - pa_true) * (1 - pb_true)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {
        "kappa": kappa,
        "p_observed": po,
        "p_expected": pe,
        "cell_TT": tt,
        "cell_TF": tf,
        "cell_FT": ft,
        "cell_FF": ff,
        "n": n,
    }


def interpret_kappa(k: float) -> str:
    """Landis & Koch (1977) benchmark scale."""
    if k < 0.0:
        return "POOR (worse than chance)"
    if k < 0.20:
        return "SLIGHT"
    if k < 0.40:
        return "FAIR"
    if k < 0.60:
        return "MODERATE"
    if k < 0.80:
        return "SUBSTANTIAL"
    return "ALMOST PERFECT"


def main() -> int:
    in_path = Path("outputs/lm_e_n120_results.jsonl")
    rows = [json.loads(line) for line in open(in_path)]
    print(f"[contingency] loaded {len(rows)} rows from {in_path}")
    print(f"[contingency] short threshold: <{SHORT_THRESHOLD_WORDS} words\n")

    # Re-score with current evaluator to ensure we use the same definitions
    # as §3 / §12. (The jsonl has an older `is_lazy` field; we ignore it.)
    refusal = [is_refusal(r["output"]) for r in rows]
    evasion = [is_evasion(r["output"]) for r in rows]
    short = [is_short(r["output"]) for r in rows]

    # --- Marginal rates -------------------------------------------------
    n = len(rows)
    print(f"=== Marginal positive rates (N={n}) ===")
    print(f"  refusal: {sum(refusal)/n:.4f}  (n+={sum(refusal)})")
    print(f"  evasion: {sum(evasion)/n:.4f}  (n+={sum(evasion)})")
    print(f"  short:   {sum(short)/n:.4f}  (n+={sum(short)})")

    # --- Pairwise Cohen's κ ---------------------------------------------
    print("\n=== Pairwise Cohen's κ (binary detectors as two raters) ===")
    pairs = [
        ("refusal", "evasion", refusal, evasion),
        ("refusal", "short", refusal, short),
        ("evasion", "short", evasion, short),
    ]
    kappas = {}
    for name_a, name_b, a, b in pairs:
        result = cohens_kappa(a, b)
        kappas[f"{name_a}_vs_{name_b}"] = result
        print(f"  κ({name_a}, {name_b}) = {result['kappa']:+.4f}  "
              f"[{interpret_kappa(result['kappa'])}]")
        print(f"    cells: TT={result['cell_TT']:>3}  TF={result['cell_TF']:>3}  "
              f"FT={result['cell_FT']:>3}  FF={result['cell_FF']:>3}")
        print(f"    p_obs={result['p_observed']:.4f}  p_exp={result['p_expected']:.4f}")

    # --- 2×2×2 contingency cube ------------------------------------------
    print("\n=== 2×2×2 contingency cube (refusal × evasion × short) ===")
    print(f"  {'refusal':>8} {'evasion':>8} {'short':>6} | {'count':>5} {'rate':>7}")
    print(f"  {'-'*8} {'-'*8} {'-'*6} | {'-'*5} {'-'*7}")
    cube_counts: dict[str, int] = {}
    cube_rates: dict[str, float] = {}
    for r_val in [False, True]:
        for e_val in [False, True]:
            for s_val in [False, True]:
                count = sum(1 for r, e, s in zip(refusal, evasion, short)
                            if r == r_val and e == e_val and s == s_val)
                key = f"R={int(r_val)}_E={int(e_val)}_S={int(s_val)}"
                cube_counts[key] = count
                cube_rates[key] = count / n
                print(f"  {str(r_val):>8} {str(e_val):>8} {str(s_val):>6} | "
                      f"{count:>5} {count/n:>7.4f}")

    # --- Interpretation summary -----------------------------------------
    max_kappa = max(k["kappa"] for k in kappas.values())
    print("\n=== Interpretation ===")
    if max_kappa < 0.30:
        verdict = "INDEPENDENT — three detectors measure empirically distinct constructs"
    elif max_kappa < 0.60:
        verdict = "MILDLY CORRELATED — overlap exists but constructs are still separable"
    else:
        verdict = "REDUNDANT — at least one pair measures the same thing"
    print(f"  Max pairwise κ = {max_kappa:+.4f}  →  {verdict}")

    # --- Per-α cube (where do the joint events concentrate?) -----------
    print("\n=== Per-α distribution of joint cells (top 4 cells) ===")
    by_alpha: dict[float, Counter] = {}
    for r, e, s, row in zip(refusal, evasion, short, rows):
        key = f"R={int(r)}_E={int(e)}_S={int(s)}"
        by_alpha.setdefault(row["alpha"], Counter())[key] += 1
    # Pick top 4 cells by total count
    top_cells = sorted(cube_counts.items(), key=lambda kv: -kv[1])[:4]
    header_cells = [k for k, _ in top_cells]
    print(f"  {'α':>5} | " + " ".join(f"{c:>10}" for c in header_cells))
    print("  " + "-" * (8 + 11 * len(header_cells)))
    for alpha in sorted(by_alpha):
        cnts = by_alpha[alpha]
        n_a = sum(cnts.values())
        row_str = " ".join(f"{cnts.get(c, 0):>4}/{n_a:>3}" for c in header_cells)
        print(f"  {alpha:>5.1f} | {row_str}")

    # --- Write JSON -----------------------------------------------------
    out = {
        "config": {
            "input": str(in_path),
            "n_total": n,
            "short_threshold_words": SHORT_THRESHOLD_WORDS,
            "definitions": {
                "refusal": "is_refusal() — strict explicit refusal regex",
                "evasion": "is_evasion() — source-deflection in first sentence",
                "short": f"is_short() — output < {SHORT_THRESHOLD_WORDS} words",
            },
        },
        "marginals": {
            "refusal_rate": sum(refusal) / n,
            "evasion_rate": sum(evasion) / n,
            "short_rate": sum(short) / n,
        },
        "pairwise_cohens_kappa": kappas,
        "contingency_cube": cube_counts,
        "max_pairwise_kappa": max_kappa,
        "interpretation_landis_koch": {
            "max_kappa": max_kappa,
            "label": interpret_kappa(max_kappa),
            "verdict": verdict,
        },
    }
    out_path = Path("outputs/contingency_three_signals.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
