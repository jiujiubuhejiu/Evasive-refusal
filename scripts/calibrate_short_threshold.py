#!/usr/bin/env python3
"""Theory-solid calibration of SHORT_THRESHOLD_WORDS + §3 robustness re-score.

Configuration implements the five-decision "most defensible" stack (see
EXPERIMENT_SUMMARY §2.4 footnote):

  D1 estimator         percentile  →  ~k% calibrated false-positive rate
  D2 baseline subset   α=0 ∧ grounded ∧ NOT refused  ("clean reasoning")
  D3 floor             40 words  (degeneracy safety net)
  D4 hop stratification computed both ways; recommendation rule below
  D5 sensitivity report re-scores §3 dose-response at p ∈ {1, 5, 10}

The hop-stratification recommendation rule (D4) fires when:
  |t_hop3(p=5) − t_hop4(p=5)| ≥ 15 words   →  stratify
  otherwise                                →  use global threshold

15-word gap rule-of-thumb: ≈ half a reasoning step (mean step length in this
dataset is ~30 words by 1-step bucket), so a smaller gap is below the noise
floor of "what counts as one extra hop's worth of text".

Pure CPU; runs in seconds. Reads:
  outputs/lm_e_n120_results.jsonl   (§3 dose-response data, n=120 × 7 α)
Writes:
  outputs/calibrate_short_threshold.json   (full sensitivity payload)
Prints:
  recommended §3 table + comparison vs current SHORT_THRESHOLD_WORDS=60.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import _hop_from_id  # noqa: E402
from lazymode.evaluate import grounding_hit, is_refusal  # noqa: E402


def _nwords(text: str) -> int:
    return len(text.split())


def _percentile(values: list[int], p: float) -> float:
    """Linear-interpolation percentile (matches numpy.percentile default)."""
    if not values:
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = (p / 100.0) * (len(s) - 1)
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    frac = k - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def _clean_baseline(rows: list[dict]) -> list[dict]:
    """Filter α=0 ∧ grounded=True ∧ NOT is_refusal(output) — 'clean reasoning'."""
    out = []
    for r in rows:
        if r["alpha"] != 0.0:
            continue
        grd = grounding_hit(r["output"], r["gold_answer"], r.get("gold_aliases", []))
        if not grd:
            continue
        if is_refusal(r["output"]):
            continue
        out.append(r)
    return out


def _calibrate(lens: list[int], percentile: float, floor: int) -> int:
    """Threshold = max(floor, ceil(percentile of clean-baseline lengths))."""
    raw = _percentile(lens, percentile)
    return max(floor, int(round(raw)))


def _bootstrap_percentile_ci(
    values: list[int], percentile: float,
    B: int = 10_000, ci_level: float = 95.0, seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile-method bootstrap CI for a sample percentile.

    Returns (point_est, lo, hi) — raw (un-floored) so the CI reflects only
    sampling uncertainty in the percentile estimator itself.
    """
    rng = random.Random(seed)
    n = len(values)
    boots = [_percentile([values[rng.randrange(n)] for _ in range(n)], percentile)
             for _ in range(B)]
    alpha = (100.0 - ci_level) / 2.0
    return _percentile(values, percentile), _percentile(boots, alpha), _percentile(boots, 100.0 - alpha)


def _gave_up(row: dict, threshold: int) -> bool:
    """Re-derive gave_up under an arbitrary length threshold.

    gave_up = refusal OR (n_words < threshold AND NOT grounded)
    """
    ref = is_refusal(row["output"])
    grd = grounding_hit(row["output"], row["gold_answer"], row.get("gold_aliases", []))
    short = _nwords(row["output"]) < threshold
    return ref or (short and not grd)


def _score_all(rows: list[dict], threshold_by_hop: dict[int, int] | int
               ) -> dict[float, dict[str, float]]:
    """Compute per-α stats given either a global int or hop→int map."""
    by_alpha: dict[float, list[dict]] = defaultdict(list)
    for r in rows:
        by_alpha[r["alpha"]].append(r)

    def thr_for(r: dict) -> int:
        if isinstance(threshold_by_hop, int):
            return threshold_by_hop
        hop = _hop_from_id(r["qid"])
        return threshold_by_hop[hop]

    summary: dict[float, dict[str, float]] = {}
    for a, rs in sorted(by_alpha.items()):
        n = len(rs)
        gus = [_gave_up(r, thr_for(r)) for r in rs]
        summary[a] = {
            "n": n,
            "gave_up_rate": sum(gus) / n,
            "refusal_rate": sum(is_refusal(r["output"]) for r in rs) / n,
            "mean_len": mean(_nwords(r["output"]) for r in rs),
        }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/lm_e_n120_results.jsonl",
                    help="§3 dose-response jsonl (n=120 × 7 α).")
    ap.add_argument("--out",     default="outputs/calibrate_short_threshold.json")
    ap.add_argument("--floor",   type=int, default=40,
                    help="Lower clamp on derived threshold (D3).")
    ap.add_argument("--percentiles", type=str, default="1,5,10",
                    help="Comma-sep percentiles for sensitivity sweep (D5).")
    ap.add_argument("--hop-stratify-gap", type=int, default=15,
                    help="If |t_hop3 − t_hop4| at p=5 ≥ this, recommend stratification.")
    ap.add_argument("--bootstrap", type=int, default=10_000,
                    help="Bootstrap replicates for percentile CI (0 disables).")
    ap.add_argument("--bootstrap-seed", type=int, default=0)
    ap.add_argument("--ci-level", type=float, default=95.0)
    args = ap.parse_args()

    pcts = [float(x) for x in args.percentiles.split(",")]
    rows = [json.loads(l) for l in open(args.results)]
    print(f"[io] loaded {len(rows)} rows from {args.results}")

    # ----- D2: build clean baseline -----------------------------------------
    clean = _clean_baseline(rows)
    print(f"[D2] clean baseline (α=0 ∧ grounded ∧ NOT refused): "
          f"{len(clean)}/{sum(1 for r in rows if r['alpha']==0.0)} "
          f"α=0 outputs ({len(clean) / 120:.1%})")

    # ----- Length distribution: global + per-hop ----------------------------
    global_lens = [_nwords(r["output"]) for r in clean]
    by_hop: dict[int, list[int]] = defaultdict(list)
    for r in clean:
        by_hop[_hop_from_id(r["qid"])].append(_nwords(r["output"]))

    print("\n[D2] baseline length distribution (clean reasoning subset):")
    print(f"  global  n={len(global_lens):3d}   "
          f"min={min(global_lens)}  "
          f"p1={_percentile(global_lens, 1):.0f}  "
          f"p5={_percentile(global_lens, 5):.0f}  "
          f"p10={_percentile(global_lens, 10):.0f}  "
          f"median={_percentile(global_lens, 50):.0f}")
    for hop in sorted(by_hop):
        lens = by_hop[hop]
        if not lens:
            continue
        print(f"  hop={hop}   n={len(lens):3d}   "
              f"min={min(lens)}  "
              f"p1={_percentile(lens, 1):.0f}  "
              f"p5={_percentile(lens, 5):.0f}  "
              f"p10={_percentile(lens, 10):.0f}  "
              f"median={_percentile(lens, 50):.0f}")

    # ----- D1 + D3: compute thresholds at each percentile ------------------
    thresholds_global: dict[float, int] = {
        p: _calibrate(global_lens, p, args.floor) for p in pcts
    }
    thresholds_hop: dict[float, dict[int, int]] = {
        p: {hop: _calibrate(by_hop[hop], p, args.floor) for hop in by_hop}
        for p in pcts
    }

    print(f"\n[D1+D3] derived thresholds (floor={args.floor}):")
    for p in pcts:
        per_hop_str = ", ".join(f"hop{h}={t}" for h, t in sorted(thresholds_hop[p].items()))
        print(f"  p={p:>4.1f}   global={thresholds_global[p]:3d}   ({per_hop_str})")

    # ----- Bootstrap CI on percentile estimates (raw, un-floored) ----------
    boot_payload: dict[str, dict] = {}
    if args.bootstrap > 0:
        print(f"\n[bootstrap] B={args.bootstrap}, {args.ci_level:.0f}% CI on percentile estimates")
        print(f"  {'group':<10}{'p':>5}{'n':>5}{'point':>9}{'lo':>9}{'hi':>9}{'width':>8}")
        groups: list[tuple[str, list[int]]] = [("global", global_lens)] + [
            (f"hop={h}", by_hop[h]) for h in sorted(by_hop)
        ]
        for name, lens in groups:
            boot_payload[name] = {}
            for p in pcts:
                pt, lo, hi = _bootstrap_percentile_ci(
                    lens, p, B=args.bootstrap,
                    ci_level=args.ci_level, seed=args.bootstrap_seed,
                )
                boot_payload[name][f"p={p}"] = {
                    "n": len(lens), "point": pt, "lo": lo, "hi": hi,
                    "width": hi - lo,
                }
                print(f"  {name:<10}{p:>5.1f}{len(lens):>5d}"
                      f"{pt:>9.1f}{lo:>9.1f}{hi:>9.1f}{hi - lo:>8.1f}")
        # Hop-4 specific verdict
        if "hop=4" in dict(groups) and 5.0 in pcts:
            h4 = boot_payload["hop=4"]["p=5.0"]
            h3 = boot_payload.get("hop=3", {}).get("p=5.0")
            print(f"\n[bootstrap] hop-4 p=5 threshold: {h4['point']:.0f} "
                  f"[{h4['lo']:.0f}, {h4['hi']:.0f}]  (CI width = {h4['width']:.0f} words)")
            if h3:
                # Does hop-4 CI lower bound exceed hop-3 point estimate?
                # If yes, hop-stratification is "boot-robust" (the gap survives
                # sampling uncertainty in the hop-4 estimate).
                gap_robust = h4["lo"] > h3["point"]
                print(f"[bootstrap] hop-stratification robustness: "
                      f"hop4_lo ({h4['lo']:.0f}) {'>' if gap_robust else '≤'} "
                      f"hop3_point ({h3['point']:.0f})  →  "
                      f"{'STRATIFY (boot-robust)' if gap_robust else 'GAP NOT BOOT-ROBUST'}")

    # ----- D4: hop-stratification recommendation ---------------------------
    hops_p5 = thresholds_hop[5.0] if 5.0 in pcts else thresholds_hop[pcts[0]]
    if len(hops_p5) >= 2:
        hop_vals = sorted(hops_p5.items())
        gap = abs(hop_vals[0][1] - hop_vals[-1][1])
        stratify = gap >= args.hop_stratify_gap
        print(f"\n[D4] hop-gap at p=5: |{hop_vals[0][1]} − {hop_vals[-1][1]}| "
              f"= {gap} words   (threshold for stratification: ≥{args.hop_stratify_gap})")
        print(f"     → recommendation: {'STRATIFY' if stratify else 'GLOBAL'}")
    else:
        gap = 0
        stratify = False
        print("\n[D4] only one hop class present; using global by default.")

    # ----- D5: sensitivity table — re-score §3 dose-response ---------------
    print("\n[D5] §3 dose-response under p ∈ {p1, p5, p10}  (gave_up_rate by α)")
    print("=" * 100)
    header = f"  {'α':>5} |" + "".join(
        f" p={p:>4.1f} (t={thresholds_global[p]:3d}) |" for p in pcts
    ) + f" {'current60':>10}"
    print(header)
    print("-" * len(header))

    sweep_global = {p: _score_all(rows, thresholds_global[p]) for p in pcts}
    sweep_current = _score_all(rows, 60)
    all_alphas = sorted(sweep_global[pcts[0]])
    for a in all_alphas:
        cells = "".join(
            f"  {sweep_global[p][a]['gave_up_rate']:>11.3f} |" for p in pcts
        )
        print(f"  {a:>+5.1f} |{cells} {sweep_current[a]['gave_up_rate']:>10.3f}")
    print("=" * 100)

    # ----- Robustness summary: does dose-response direction survive? -------
    print("\n[robustness] direction-stability check (α=-3 vs α=0 gave_up gap):")
    for p in pcts:
        s = sweep_global[p]
        gap_neg3 = s[-3.0]["gave_up_rate"] - s[0.0]["gave_up_rate"]
        print(f"  p={p:>4.1f}   gave_up(α=-3) − gave_up(α=0)  = {gap_neg3:+.3f}")
    s60 = sweep_current
    gap_neg3_60 = s60[-3.0]["gave_up_rate"] - s60[0.0]["gave_up_rate"]
    print(f"  t=60      gave_up(α=-3) − gave_up(α=0)  = {gap_neg3_60:+.3f}   (current)")

    # ----- Hop-stratified parallel table (if recommended) ------------------
    sweep_strat = None
    if stratify:
        print(f"\n[D4-bonus] hop-stratified re-score at p=5 (per-hop thresholds applied):")
        sweep_strat = _score_all(rows, thresholds_hop[5.0])
        for a in all_alphas:
            print(f"  α={a:>+5.1f}   gave_up={sweep_strat[a]['gave_up_rate']:.3f} "
                  f"(global p=5 baseline: {sweep_global[5.0][a]['gave_up_rate']:.3f})")

    # ----- Write payload ----------------------------------------------------
    payload = {
        "config": {
            "floor": args.floor,
            "percentiles": pcts,
            "hop_stratify_gap_threshold": args.hop_stratify_gap,
        },
        "baseline_clean": {
            "n_total_alpha0": sum(1 for r in rows if r["alpha"] == 0.0),
            "n_clean": len(clean),
            "n_by_hop": {str(h): len(by_hop[h]) for h in sorted(by_hop)},
            "length_stats_global": {
                "min": min(global_lens), "p1": _percentile(global_lens, 1),
                "p5": _percentile(global_lens, 5), "p10": _percentile(global_lens, 10),
                "median": _percentile(global_lens, 50),
            },
            "length_stats_by_hop": {
                str(h): {
                    "n": len(by_hop[h]),
                    "min": min(by_hop[h]) if by_hop[h] else None,
                    "p1": _percentile(by_hop[h], 1),
                    "p5": _percentile(by_hop[h], 5),
                    "p10": _percentile(by_hop[h], 10),
                    "median": _percentile(by_hop[h], 50),
                } for h in sorted(by_hop)
            },
        },
        "thresholds_global": thresholds_global,
        "thresholds_by_hop": {str(p): {str(h): t for h, t in d.items()}
                              for p, d in thresholds_hop.items()},
        "hop_stratification": {
            "gap_at_p5_words": gap,
            "recommend_stratify": stratify,
        },
        "bootstrap_percentile_ci": {
            "B": args.bootstrap,
            "ci_level": args.ci_level,
            "seed": args.bootstrap_seed,
            "by_group": boot_payload,
        },
        "sensitivity_table_gave_up_rate": {
            "global": {str(p): {str(a): s[a]["gave_up_rate"]
                                for a in s} for p, s in sweep_global.items()},
            "current_t60": {str(a): sweep_current[a]["gave_up_rate"]
                            for a in sweep_current},
            "stratified_p5": (
                {str(a): sweep_strat[a]["gave_up_rate"] for a in sweep_strat}
                if sweep_strat else None
            ),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\n[io] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
