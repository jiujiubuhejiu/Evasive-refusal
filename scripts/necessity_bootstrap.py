#!/usr/bin/env python3
"""§16 Tier-1.1 — Bootstrap 95% CI on necessity_delta (B−C) for §16 outcomes.

Paired 100-item bootstrap on outputs/necessity_lazy_prefix.jsonl:
  For each contrast (B vs C, B vs A, C vs A, D vs A):
    - resample 100 qids with replacement
    - per-qid pair the two conditions → Δ on grounded/n_words/short/evasion/f1
    - mean across 100 resamples = one bootstrap statistic
    - repeat 1000 times → 95% CI as 2.5th/97.5th percentile

Also reports paired-sign tests (Wilcoxon on continuous, McNemar on binary).

CPU-only; <5 seconds.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

JSONL = Path("outputs/necessity_lazy_prefix.jsonl")
OUT_JSON = Path("outputs/necessity_bootstrap.json")
N_BOOT = 1000
SEED = 0


def load_paired() -> dict[str, dict[str, list]]:
    """Returns conds[cond][metric] = list aligned by qid_order (sorted)."""
    by_cond_qid: dict[str, dict[str, dict]] = defaultdict(dict)
    with JSONL.open() as fp:
        for line in fp:
            r = json.loads(line)
            by_cond_qid[r["condition"]][r["qid"]] = r

    conds = list(by_cond_qid.keys())
    qids_common = sorted(set.intersection(*[set(by_cond_qid[c].keys()) for c in conds]))
    print(f"[paired] conditions: {conds}")
    print(f"[paired] common qids across all 4 conditions: {len(qids_common)}")

    out: dict[str, dict[str, list]] = {}
    for c in conds:
        rows = [by_cond_qid[c][q] for q in qids_common]
        out[c] = {
            "qid": qids_common,
            "grounded": [float(r["grounded_cont"]) for r in rows],
            "n_words": [float(r["n_words_cont"]) for r in rows],
            "short": [float(r["is_short_cont"]) for r in rows],
            "evasion": [float(r["is_evasion_cont"]) for r in rows],
            "refusal": [float(r["is_refusal_cont"]) for r in rows],
            "f1": [float(r["f1_cont"]) for r in rows],
        }
    return out


def bootstrap_ci(a: list[float], b: list[float], n_boot: int = N_BOOT,
                 seed: int = SEED) -> dict:
    """Paired bootstrap on mean(a) − mean(b) where a[i] and b[i] are same qid."""
    assert len(a) == len(b)
    rng = np.random.default_rng(seed)
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    delta = a_arr - b_arr
    point = float(delta.mean())
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(delta)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = delta[idx].mean()
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p_lt0 = float((boots >= 0).mean())  # one-sided: how often Δ≥0 if data says Δ<0
    p_gt0 = float((boots <= 0).mean())
    p_two_sided = 2 * min(p_lt0, p_gt0)
    return {
        "point": point,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_excludes_0": bool((lo > 0) or (hi < 0)),
        "bootstrap_p_two_sided": p_two_sided,
        "n_pairs": n,
        "n_boot": n_boot,
    }


def mcnemar_binary(a: list[float], b: list[float]) -> dict:
    """McNemar exact test for paired binary outcomes (a, b ∈ {0, 1})."""
    a_arr = np.asarray(a, dtype=int)
    b_arr = np.asarray(b, dtype=int)
    # Discordant cells:
    n01 = int(((a_arr == 0) & (b_arr == 1)).sum())  # a says 0, b says 1
    n10 = int(((a_arr == 1) & (b_arr == 0)).sum())  # a says 1, b says 0
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "p_exact": 1.0, "n_discordant": 0}
    # Exact binomial p under H0: p = 0.5
    k = min(n01, n10)
    p_two_sided = 2.0 * stats.binom.cdf(k, n_disc, 0.5)
    p_two_sided = min(p_two_sided, 1.0)
    return {"n01": n01, "n10": n10, "p_exact": float(p_two_sided),
            "n_discordant": n_disc}


def wilcoxon_signed(a: list[float], b: list[float]) -> dict:
    """Wilcoxon signed-rank on paired continuous diff."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    diff = a_arr - b_arr
    if (diff == 0).all():
        return {"statistic": float("nan"), "p_value": 1.0,
                "n_nonzero": 0}
    try:
        res = stats.wilcoxon(a_arr, b_arr, zero_method="wilcox",
                             alternative="two-sided")
        return {"statistic": float(res.statistic),
                "p_value": float(res.pvalue),
                "n_nonzero": int((diff != 0).sum())}
    except ValueError as e:
        return {"statistic": float("nan"), "p_value": float("nan"),
                "error": str(e)}


def ks_two_sample(a: list[float], b: list[float]) -> dict:
    """Two-sample KS test (unpaired) on distribution difference."""
    res = stats.kstest(a, b, alternative="two-sided")
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "n_a": len(a), "n_b": len(b)}


def main() -> int:
    conds = load_paired()

    print(f"\n=== Mean per condition (n={len(conds['A_lazy_nohook']['grounded'])}) ===")
    for c in ["A_lazy_nohook", "B_lazy_ablate_lme", "C_lazy_ablate_rand",
              "D_diligent_nohook"]:
        d = conds[c]
        print(f"  {c:25s}  grounded={np.mean(d['grounded']):.4f}  "
              f"n_words={np.mean(d['n_words']):.2f}  "
              f"short={np.mean(d['short']):.4f}  "
              f"evasion={np.mean(d['evasion']):.4f}  "
              f"f1={np.mean(d['f1']):.4f}")

    contrasts = [
        ("B_minus_C", "B_lazy_ablate_lme", "C_lazy_ablate_rand"),
        ("B_minus_A", "B_lazy_ablate_lme", "A_lazy_nohook"),
        ("C_minus_A", "C_lazy_ablate_rand", "A_lazy_nohook"),
        ("D_minus_A", "D_diligent_nohook", "A_lazy_nohook"),
    ]

    metrics_continuous = ["grounded", "n_words", "f1"]
    metrics_binary = ["short", "evasion", "refusal", "grounded"]  # grounded both

    results: dict[str, dict] = {}

    for name, c1, c2 in contrasts:
        print(f"\n=== Contrast: {name}  ({c1}  −  {c2}) ===")
        results[name] = {}
        for m in metrics_continuous:
            a = conds[c1][m]
            b = conds[c2][m]
            ci = bootstrap_ci(a, b)
            wx = wilcoxon_signed(a, b)
            sig = "  *significant*" if ci["ci_excludes_0"] else ""
            print(f"  {m:9s}  Δ={ci['point']:+.4f}  "
                  f"95%CI=[{ci['ci_lo']:+.4f}, {ci['ci_hi']:+.4f}]  "
                  f"boot_p={ci['bootstrap_p_two_sided']:.3f}  "
                  f"wilcoxon_p={wx['p_value']:.3f}{sig}")
            results[name][m] = {"bootstrap": ci, "wilcoxon": wx}

        for m in metrics_binary:
            a = conds[c1][m]
            b = conds[c2][m]
            mc = mcnemar_binary(a, b)
            sig = "  *significant*" if mc["p_exact"] < 0.05 else ""
            print(f"  {m:9s}(McNemar)  n01={mc['n01']}  n10={mc['n10']}  "
                  f"exact_p={mc['p_exact']:.3f}{sig}")
            results[name].setdefault(m, {})["mcnemar"] = mc

        # KS on n_words distribution (does B leftshift entire dist?)
        ks = ks_two_sample(conds[c1]["n_words"], conds[c2]["n_words"])
        print(f"  n_words (KS two-sample)  D={ks['statistic']:.4f}  "
              f"p={ks['p_value']:.4f}")
        results[name]["n_words_ks"] = ks

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")

    # Headline interpretation
    bvc_grnd = results["B_minus_C"]["grounded"]["bootstrap"]
    bvc_short = results["B_minus_C"]["short"]["mcnemar"]
    bvc_nwords = results["B_minus_C"]["n_words"]["bootstrap"]
    print("\n" + "=" * 78)
    print("  HEADLINE — direction-specific ablation effect (B vs C)")
    print("=" * 78)
    print(f"  grounded   Δ = {bvc_grnd['point']:+.4f}  "
          f"95%CI = [{bvc_grnd['ci_lo']:+.4f}, {bvc_grnd['ci_hi']:+.4f}]  "
          f"{'SIGNIFICANT' if bvc_grnd['ci_excludes_0'] else 'inconclusive'}")
    print(f"  short      McNemar exact p = {bvc_short['p_exact']:.4f}  "
          f"(n10={bvc_short['n10']} short-in-B-not-C, "
          f"n01={bvc_short['n01']} short-in-C-not-B)")
    print(f"  n_words    Δ = {bvc_nwords['point']:+.2f}  "
          f"95%CI = [{bvc_nwords['ci_lo']:+.2f}, {bvc_nwords['ci_hi']:+.2f}]  "
          f"{'SIGNIFICANT' if bvc_nwords['ci_excludes_0'] else 'inconclusive'}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
