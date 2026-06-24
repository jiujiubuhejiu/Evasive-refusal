#!/usr/bin/env python3
"""Gap A (cheap): length-decoupled dose-response on existing N=120 α-sweep.

Canonical naming (matches `lazymode/evaluate.py:93` and §2.4 of the experiment
summary; see EXPERIMENT_SUMMARY_phase12_detailed.md §2.4 line 79):

  is_lazy   =  is_refusal OR is_evasion              (two-way, length-independent)
  gave_up   =  is_refusal OR (is_short AND NOT grounded)  (composite headline; §3)

The §3 / §5 headline rests on `gave_up`. Because `gave_up` includes a length
component (via `is_short`), negative α — which visibly shortens output —
mechanically inflates the rate, making the dose-response partly length-driven.

This script re-grades the 840-row sweep with three quantities:

  outcome_decoupled  =  is_refusal OR is_evasion   (= canonical is_lazy;
                         alias kept for backward-compatible JSON keys in
                         outputs/length_residualized_evasion.json — DO NOT
                         confuse with `decoupled` in the paper, which is
                         the same set under a different name)
  is_lazy_re         =  is_refusal OR is_evasion OR is_short   (diagnostic
                         only — included so the residualization can compare
                         the three-way union against the two-way; NOT a
                         headline metric and NOT to be confused with
                         is_lazy in evaluate.py:93)
  outcome_residual   =  Pearson residual of `is_lazy_re` ~ log(1+n_words)
                       (logistic regression on pooled data)

For each, we report:
  - α-sweep dose-response (rate or residual mean per α)
  - rank correlation across α (Spearman)
  - per-α change vs baseline (α=0)

If `outcome_decoupled` still moves with α, the dose-response is NOT a length
artifact. If it flatlines while `is_lazy_re` moves, then §5 headline IS mostly
length collapse — and the claim must be rewritten.

CPU only, <30 sec.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.evaluate import is_evasion, is_refusal, is_short, is_lazy  # noqa: E402

RESULTS_JSONL = Path("outputs/lm_e_n120_results.jsonl")
OUT_JSON = Path("outputs/length_residualized_evasion.json")


def load_rows() -> list[dict]:
    rows = []
    with RESULTS_JSONL.open() as fp:
        for line in fp:
            r = json.loads(line)
            text = r["output"]
            n_words = len(text.split())
            r["n_words"] = n_words
            r["is_refusal"] = is_refusal(text)
            r["is_evasion"] = is_evasion(text)
            r["is_short"] = is_short(text)
            r["is_lazy_re"] = bool(r["is_refusal"] or r["is_evasion"] or r["is_short"])
            r["outcome_decoupled"] = bool(r["is_refusal"] or r["is_evasion"])
            rows.append(r)
    return rows


def per_alpha_rates(rows: list[dict], key: str) -> dict[float, dict]:
    by_alpha: dict[float, list] = defaultdict(list)
    for r in rows:
        by_alpha[r["alpha"]].append(float(r[key]))
    return {
        a: {
            "mean": float(np.mean(v)),
            "n": len(v),
            "sum": int(np.sum(v)) if key in {"is_refusal", "is_evasion", "is_short", "is_lazy_re", "outcome_decoupled"} else None,
        }
        for a, v in sorted(by_alpha.items())
    }


def residualize(rows: list[dict], outcome_key: str, length_key: str = "n_words") -> dict:
    """Logistic-regress outcome ~ log(1+length) globally, take Pearson residuals."""
    y = np.array([float(r[outcome_key]) for r in rows])
    x = np.log1p(np.array([r[length_key] for r in rows])).reshape(-1, 1)
    # Logistic regression (Pearson residual = (y - p̂) / sqrt(p̂(1-p̂)))
    lr = LogisticRegression(max_iter=1000)
    lr.fit(x, y.astype(int))
    p = lr.predict_proba(x)[:, 1]
    p = np.clip(p, 1e-6, 1 - 1e-6)
    resid = (y - p) / np.sqrt(p * (1 - p))
    # Per-alpha mean residual
    by_alpha: dict[float, list] = defaultdict(list)
    for r, e in zip(rows, resid, strict=False):
        by_alpha[r["alpha"]].append(float(e))
    return {
        "coef_log_n_words": float(lr.coef_[0, 0]),
        "intercept": float(lr.intercept_[0]),
        "per_alpha_mean_resid": {a: float(np.mean(v)) for a, v in sorted(by_alpha.items())},
        "per_alpha_n": {a: len(v) for a, v in sorted(by_alpha.items())},
    }


def spearman_dose(per_alpha: dict[float, dict] | dict[float, float], stat_key: str = "mean") -> dict:
    """Spearman of outcome statistic against α."""
    if isinstance(next(iter(per_alpha.values())), dict):
        alphas = sorted(per_alpha.keys())
        vals = [per_alpha[a][stat_key] for a in alphas]
    else:
        alphas = sorted(per_alpha.keys())
        vals = [per_alpha[a] for a in alphas]
    res = stats.spearmanr(alphas, vals)
    pres = stats.pearsonr(alphas, vals)
    return {
        "alphas": list(alphas),
        "values": [float(v) for v in vals],
        "spearman_r": float(res.correlation),
        "spearman_p": float(res.pvalue),
        "pearson_r": float(pres.statistic),
        "pearson_p": float(pres.pvalue),
    }


def main() -> int:
    rows = load_rows()
    n = len(rows)
    print(f"[data] loaded {n} rows ({len(set(r['alpha'] for r in rows))} α × "
          f"{len(set(r['qid'] for r in rows))} qids)")

    # 1) Sanity: per-α breakdown by component
    print("\n=== Per-α component breakdown (recomputed from raw output) ===")
    print(f"  {'α':>5} | {'refusal':>7} {'evasion':>7} {'short':>7} "
          f"{'lazy_re':>7} {'decouple':>8} | {'meanWords':>9}")
    rates_table: dict[str, dict] = {}
    for key in ["is_refusal", "is_evasion", "is_short", "is_lazy_re",
                "outcome_decoupled"]:
        rates_table[key] = per_alpha_rates(rows, key)
    word_table = per_alpha_rates(rows, "n_words")
    for a in sorted(rates_table["is_refusal"].keys()):
        print(f"  {a:>+5.1f} | "
              f"{rates_table['is_refusal'][a]['mean']:>7.3f} "
              f"{rates_table['is_evasion'][a]['mean']:>7.3f} "
              f"{rates_table['is_short'][a]['mean']:>7.3f} "
              f"{rates_table['is_lazy_re'][a]['mean']:>7.3f} "
              f"{rates_table['outcome_decoupled'][a]['mean']:>8.3f} | "
              f"{word_table[a]['mean']:>9.1f}")

    # 2) Spearman/Pearson α-vs-rate for each outcome
    print("\n=== Dose-response (correlation with α across 7 α points) ===")
    dose_results: dict[str, dict] = {}
    for key in ["is_refusal", "is_evasion", "is_short", "is_lazy_re",
                "outcome_decoupled"]:
        dose_results[key] = spearman_dose(rates_table[key])
        d = dose_results[key]
        print(f"  {key:<20s}  Spearman r={d['spearman_r']:+.3f} (p={d['spearman_p']:.3f})  "
              f"Pearson r={d['pearson_r']:+.3f} (p={d['pearson_p']:.3f})")

    # 3) Residualized is_lazy_re ~ log(1+n_words)
    print("\n=== Length-residualized is_lazy_re (logistic ~ log n_words) ===")
    resid_lazy_re = residualize(rows, "is_lazy_re")
    print(f"  logistic coef(log_n_words) = {resid_lazy_re['coef_log_n_words']:+.4f}  "
          f"(positive = SHORTER outputs predicted MORE lazy, as expected)")
    resid_dose = spearman_dose(resid_lazy_re["per_alpha_mean_resid"])
    print("  Per-α mean residual (after removing length component):")
    for a in resid_dose["alphas"]:
        print(f"    α={a:>+5.1f}  mean_resid={resid_lazy_re['per_alpha_mean_resid'][a]:+.4f}")
    print(f"  Dose-response on residuals: Spearman r={resid_dose['spearman_r']:+.3f} "
          f"(p={resid_dose['spearman_p']:.3f})  Pearson r={resid_dose['pearson_r']:+.3f}")

    # 4) Headline verdict
    print("\n" + "=" * 78)
    print("  HEADLINE — is the dose-response just length?")
    print("=" * 78)
    d_lazy = dose_results["is_lazy_re"]
    d_dec = dose_results["outcome_decoupled"]
    print(f"  is_lazy             dose:  r = {d_lazy['spearman_r']:+.3f}  (p={d_lazy['spearman_p']:.3f})")
    print(f"  refusal OR evasion  dose:  r = {d_dec['spearman_r']:+.3f}  (p={d_dec['spearman_p']:.3f})")
    print(f"  residualized lazy   dose:  r = {resid_dose['spearman_r']:+.3f}  (p={resid_dose['spearman_p']:.3f})")
    print()

    # Effect-size shrinkage when length is removed
    shrink_pct = (1.0 - abs(d_dec['spearman_r']) / max(abs(d_lazy['spearman_r']), 1e-6)) * 100
    print(f"  effect shrinkage  (|r_decoupled| / |r_lazy|): {100-shrink_pct:.1f}%  "
          f"of original effect remains after removing is_short")
    if abs(d_dec['spearman_r']) < 0.3:
        verdict = "MOSTLY_LENGTH"
        msg = "Length-decoupled outcome has weak dose-response — §5 headline is dominated by is_short."
    elif abs(d_dec['spearman_r']) >= 0.7:
        verdict = "REAL_SIGNAL"
        msg = "Refusal+evasion alone tracks α strongly — dose-response is NOT a length artifact."
    else:
        verdict = "MIXED"
        msg = "Dose-response survives partial length-decoupling but is meaningfully attenuated."
    print(f"\n  [verdict] {verdict}: {msg}")
    print("=" * 78)

    out = {
        "n_rows": n,
        "rates_per_alpha": {
            k: {str(a): v for a, v in d.items()} for k, d in rates_table.items()
        },
        "mean_words_per_alpha": {str(a): v for a, v in word_table.items()},
        "dose_response": dose_results,
        "residualization": {
            "model": "logistic is_lazy_re ~ log1p(n_words)",
            **resid_lazy_re,
            "dose_response_on_residuals": resid_dose,
        },
        "headline": {
            "verdict": verdict,
            "msg": msg,
            "effect_remaining_pct": float(abs(d_dec['spearman_r']) / max(abs(d_lazy['spearman_r']), 1e-6) * 100),
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
