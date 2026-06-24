#!/usr/bin/env python3
"""Side-by-side v1 vs v2 dose-response comparison + register-hypothesis verdict.

Usage:
    uv run python scripts/compare_v1_v2.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

V1 = Path("outputs/lm_e_summary_v2.json")    # v1 re-scored
V2 = Path("outputs/lm_e_v2_summary_v2.json")  # v2 re-scored


def _rates(p: Path) -> dict[float, dict[str, float]]:
    raw = json.load(p.open())["summary"]
    return {float(k): v for k, v in raw.items()}


def _assert_gave_up_rate(rates: dict[float, dict[str, float]], path: Path) -> None:
    sample = next(iter(rates.values()))
    if "gave_up_rate" not in sample:
        raise SystemExit(
            f"[err] {path} has no 'gave_up_rate' field — "
            f"got keys {sorted(sample)}. This summary likely only stores legacy "
            f"`lazy_rate` (=refusal OR evasion), which is a DIFFERENT metric than "
            f"`gave_up` (=refusal OR (short AND NOT grounded)). Re-score the raw "
            f"jsonl via `scripts/rescore.py` first, otherwise this comparison would "
            f"silently mix `lazy_rate` with `gave_up_rate`."
        )


def main() -> int:
    a = _rates(V1)
    b = _rates(V2)
    _assert_gave_up_rate(a, V1)
    _assert_gave_up_rate(b, V2)
    alphas = sorted(set(a) & set(b))

    print("=" * 90)
    print(f"v1 vs v2 dose-response  (N=40 per α; same test items; layer 12 both)")
    print("=" * 90)
    print(f"{'α':>5} | {'v1.gup':>6} {'v2.gup':>6} {'Δgup':>6} | "
          f"{'v1.grnd':>7} {'v2.grnd':>7} {'Δgrnd':>6} | "
          f"{'v1.len':>6} {'v2.len':>6}")
    print("-" * 90)
    rows = []
    for x in alphas:
        m1, m2 = a[x], b[x]
        dg = m2["gave_up_rate"] - m1["gave_up_rate"]
        dgr = m2["grounding_rate"] - m1["grounding_rate"]
        rows.append((x, m1, m2, dg, dgr))
        print(f"{x:>+5.1f} | "
              f"{m1['gave_up_rate']:>6.3f} {m2['gave_up_rate']:>6.3f} {dg:>+6.3f} | "
              f"{m1['grounding_rate']:>7.3f} {m2['grounding_rate']:>7.3f} {dgr:>+6.3f} | "
              f"{m1['mean_len_words']:>6.1f} {m2['mean_len_words']:>6.1f}")
    print("=" * 90)

    # --- Verdict logic --------------------------------------------------------
    # Predictions:
    # H_register (null): v2 has no apologetic content, so cos(0.47) just reflects
    #   a confound; v2.gaveup(α=-3) should be ≈ baseline (~0).
    # H_behavior (alt): direction encodes give-up; v2.gaveup(α=-3) should be
    #   nontrivially > baseline (say ≥ 0.15) and grnd should drop monotonically.

    v2_neg3_gup = b[-3.0]["gave_up_rate"]
    v2_neg3_grnd = b[-3.0]["grounding_rate"]
    v2_pos_grnd = b[1.0]["grounding_rate"]
    v2_baseline_grnd = b[0.0]["grounding_rate"]

    # Monotonicity check on grounding across negative α
    neg_alphas = [-3.0, -2.0, -1.0, -0.5, 0.0]
    grnds = [b[x]["grounding_rate"] for x in neg_alphas]
    mono = all(grnds[i] <= grnds[i + 1] + 0.05 for i in range(len(grnds) - 1))

    print("\nVerdict:")
    print(f"  v2.gave_up(α=−3) = {v2_neg3_gup:.3f}  (vs v1 = {a[-3.0]['gave_up_rate']:.3f})")
    print(f"  v2.grounding sweep: α=-3 {v2_neg3_grnd:.3f} → α=0 {v2_baseline_grnd:.3f} "
          f"→ α=+1 {v2_pos_grnd:.3f}  (monotone in negative α: {mono})")
    print(f"  Drop magnitude at α=-3: v1 grnd Δ = {a[0.0]['grounding_rate'] - a[-3.0]['grounding_rate']:+.3f}, "
          f"v2 grnd Δ = {b[0.0]['grounding_rate'] - b[-3.0]['grounding_rate']:+.3f}")

    if v2_neg3_gup >= 0.15 and mono and v2_neg3_grnd < v2_baseline_grnd - 0.10:
        verdict = "REGISTER_HYPOTHESIS_FALSIFIED"
        msg = (
            "✅ The v2 direction (extracted from prefixes with NO apologetic\n"
            "   content, NO polarity asymmetry, and NO passive/active register\n"
            "   asymmetry) reproduces v1's causal dose-response. Therefore the\n"
            "   apologetic/register confound is NOT what v_LM-E encodes — it\n"
            "   encodes a transferable BEHAVIOR axis (give-up vs engage)."
        )
    elif v2_neg3_gup >= 0.05 and mono:
        verdict = "BEHAVIOR_DOMINANT_BUT_WEAKER"
        msg = (
            "⚠️  v2 reproduces direction qualitatively but with attenuated swing.\n"
            "   Behavior axis is real; some prefix-specific component exists.\n"
            "   Report both curves; use cos-peak layer 17 for v2 sensitivity."
        )
    else:
        verdict = "REGISTER_HYPOTHESIS_NOT_REJECTED"
        msg = (
            "❌ v2 fails to reproduce v1's causal pattern. Original direction may\n"
            "   be dominated by surface register. Re-engineer prefixes."
        )

    print(f"\n  → {verdict}")
    print(msg)

    Path("outputs/compare_v1_v2.json").write_text(json.dumps({
        "verdict": verdict,
        "rows": [{"alpha": x, "v1": m1, "v2": m2,
                  "delta_gave_up": dg, "delta_grounding": dgr}
                 for x, m1, m2, dg, dgr in rows],
        "summary_checks": {
            "v2_gave_up_at_alpha_-3": v2_neg3_gup,
            "v2_grounding_at_alpha_-3": v2_neg3_grnd,
            "v2_grounding_at_alpha_0": v2_baseline_grnd,
            "v2_grounding_at_alpha_+1": v2_pos_grnd,
            "v2_negative_alpha_monotone": mono,
            "v1_grounding_swing": a[0.0]["grounding_rate"] - a[-3.0]["grounding_rate"],
            "v2_grounding_swing": b[0.0]["grounding_rate"] - b[-3.0]["grounding_rate"],
        },
    }, indent=2))
    print("\n[io] wrote outputs/compare_v1_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
