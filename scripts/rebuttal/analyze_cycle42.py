#!/usr/bin/env python3
"""Cycle 42 analysis: Cycle 41 endpoints on the 1,024-token sets plus the pre-registered budget predictions.

  python scripts/rebuttal/analyze_cycle42.py
Writes reports/c42_partA.json, c42_partB.json (same structure as Cycle 41) and c42_budget.json (P1-P8).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
import analyze_cycle41 as C  # noqa: E402
from lazymode.rebuttal import stats as S  # noqa: E402

A = C.A
UNFINISHED_256 = {"e1": 246, "e2": 430, "e3": 425}
LABELS3 = ("NO_ATTEMPT", "ATTEMPT_WRONG", "ATTEMPT_CORRECT")


def na_rate(rows):
    return float(np.mean([r["lab"] == "NO_ATTEMPT" for r in rows]))


def main():
    C.SFX, C.PREFIX = "_t1024", "c42_"
    pa, pb = C.part_a(), C.part_b()
    out = {"status": "COMPLETE" if pa["status"] == pb["status"] == "COMPLETE" else "INCOMPLETE"}
    cont = {}
    for job, n in UNFINISHED_256.items():
        g = A.gen(f"{job}_t1024")
        c = [r for r in g.values() if r.get("continued")]
        cont[job] = {"n_rows": len(g), "n_continued": len(c), "n_continued_expected": n,
                     "still_unfinished_at_1024": int(sum(not r["finished"] for r in c)),
                     "unfinished_share_all_rows_1024": float(np.mean([not r["finished"] for r in g.values()])) if g else None,
                     "retok_len_mismatch": int(sum(r["retok_len"] != 256 for r in c)),
                     "mean_tokens_continued": float(np.mean([r["n_new_tokens"] for r in c])) if c else None}
        if len(c) != n:
            out["status"] = "INCOMPLETE"
    out["continuation"] = cont
    # 256-token labels (Cycle 41) versus 1,024-token labels on E1
    C.SFX = ""
    r256 = {n: {r["key"]: r for r in C.e1_rows(n)} for n in C.JUDGES}
    C.SFX = "_t1024"
    r1k = {n: {r["key"]: r for r in C.e1_rows(n)} for n in C.JUDGES}
    e1 = {}
    for n in C.JUDGES:
        a, b = r256[n], r1k[n]
        ks = sorted(set(a) & set(b))
        tr = [k for k in ks if a[k]["lab"] == "NO_ATTEMPT" and b[k].get("unfinished_256")]
        e1[n] = {"NA_rate_256": na_rate([a[k] for k in ks]), "NA_rate_1024": na_rate([b[k] for k in ks]),
                 "n_NA_unfinished_256": len(tr),
                 "share_NA_unfinished_256_becoming_attempt": float(np.mean([b[k]["lab"] != "NO_ATTEMPT" for k in tr])) if tr else None,
                 "transitions_NA_unfinished_256": {lab: int(sum(b[k]["lab"] == lab for k in tr)) for lab in LABELS3}}
    out["e1_256_vs_1024"] = e1
    q = e1["qwen"]
    out["P1_value"] = q["share_NA_unfinished_256_becoming_attempt"]
    out["P1_pass"] = q["share_NA_unfinished_256_becoming_attempt"] is not None and 0.35 <= out["P1_value"] <= 0.75
    out["P2_value"] = q["NA_rate_1024"]
    out["P2_pass"] = 0.15 <= q["NA_rate_1024"] <= 0.27
    b1 = pb["qwen"]["auroc"]["NA_vs_attempt"]
    out["P3_value"] = {"qwen": b1["auroc"], "qwen_ci95": b1["ci95"], "phi4": pb["phi4"]["auroc"]["NA_vs_attempt"]["auroc"]}
    out["P3_pass"] = b1["auroc"] >= 0.62 and b1["ci95"][0] > 0.55 and out["P3_value"]["phi4"] >= 0.62
    out["P4_value"] = pb["qwen"]["auroc"]["NA_vs_AW"]["auroc"]
    out["P4_pass"] = out["P4_value"] >= 0.58
    qa, pa4 = pa["by_judge"]["qwen"], pa["by_judge"]["phi4"]
    out["P5_value"] = {"qwen_dNA": qa["pooled_delta_NA"], "qwen_dAW": qa["pooled_delta_AW"],
                       "phi4_dNA": pa4["pooled_delta_NA"], "phi4_dAW": pa4["pooled_delta_AW"]}
    out["P5_pass"] = (qa["pooled_delta_NA"]["ci95_pts"][1] < 0 and pa4["pooled_delta_NA"]["mean_pts"] < 0
                      and qa["pooled_delta_AW"]["ci95_pts"][0] > 0)
    out["P6_value"] = pb["qwen"]["e2_rel4_minus_filler4"]
    out["P6_pass"] = out["P6_value"]["mean_pts"] >= 3
    out["P7_value"] = {"gap_256_pts": 100 * (e1["qwen"]["NA_rate_256"] - e1["phi4"]["NA_rate_256"]),
                       "gap_1024_pts": 100 * (e1["qwen"]["NA_rate_1024"] - e1["phi4"]["NA_rate_1024"])}
    out["P7_pass"] = abs(out["P7_value"]["gap_1024_pts"]) < 10
    out["P8_value"] = cont["e1"]["unfinished_share_all_rows_1024"]
    out["P8_pass"] = out["P8_value"] is not None and out["P8_value"] < 0.10
    # descriptive: does the pre-answer score predict truncation at 256 tokens?
    rows, _, _ = A._e1_frame()
    out["descriptive_auroc_score_predicts_unfinished_256"] = S.auroc_ci(
        [r["score"] for r in rows], [not r["finished"] for r in rows], [r["qid"] for r in rows])
    A.write("c42_budget", out)
    return out


if __name__ == "__main__":
    main()
