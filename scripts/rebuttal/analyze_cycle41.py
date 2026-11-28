#!/usr/bin/env python3
"""Cycle 41 analysis: three-way attempt labels (PLAN commit 1dc57c2).

  python scripts/rebuttal/analyze_cycle41.py
Writes outputs/rebuttal_cycle40/reports/c41_partA.json (E3 steering) and c41_partB.json (E1, E2, discovery).
Rows labeled PARSE_ERROR are excluded and counted.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))
import analyze_cycle40 as A  # noqa: E402
from lazymode.rebuttal import stats as S  # noqa: E402

JUDGES = ("qwen", "phi4")
AWAY = (-3.0, -4.0)
RAND = ("rand1", "rand2", "rand3")
CATS = {"NA": "NO_ATTEMPT", "AW": "ATTEMPT_WRONG", "AC": "ATTEMPT_CORRECT"}
EXPECTED = {"e3": 2500, "e1": 1260, "e2": 2160, "e0_orig": 200}
SFX = ""  # Cycle 42 sets "_t1024" to recompute every endpoint on the 1,024-token sets
PREFIX = "c41_"


def J(job):
    return job + SFX if job in ("e1", "e2", "e3") else job


def j3(job, name):
    return {r["key"]: r for r in A.jl(A.OUT / f"judge3/{name}/{job}.jsonl")}


def counts(name):
    return {job: {"n_labels": len(j3(J(job), name)), "n_expected": n,
                  "n_parse_error": sum(r["label"] == "PARSE_ERROR" for r in j3(J(job), name).values())}
            for job, n in EXPECTED.items()}


def tag(r):
    return "base" if r["condition"] == "base" else f"{r['direction']}|{r['alpha']:+.1f}"


def kappa_attempt(job, keys=None):
    a, b = j3(job, "qwen"), j3(job, "phi4")
    ks = [k for k in (keys or a) if k in a and k in b and a[k]["parse_ok"] and b[k]["parse_ok"]]
    if not ks:
        return None
    na_a = [a[k]["label"] == "NO_ATTEMPT" for k in ks]
    na_b = [b[k]["label"] == "NO_ATTEMPT" for k in ks]
    three = np.mean([a[k]["label"] == b[k]["label"] for k in ks])
    return {"n": len(ks), "kappa_attempt_vs_no_attempt": S.cohen_kappa(na_a, na_b),
            "agreement_attempt": float(np.mean(np.equal(na_a, na_b))), "agreement_three_way": float(three)}


# ----------------------------------------------------------------------------- Part A (E3)
def part_a_one(name, finished_only=False):
    g, L = A.gen(J("e3")), j3(J("e3"), name)
    lab = defaultdict(dict)  # tag -> qid -> label
    for k, r in g.items():
        if k in L and L[k]["parse_ok"] and (r["finished"] or not finished_only):
            lab[tag(r)][r["qid"]] = L[k]["label"]
    rates = {t: {"n": len(v), **{m: float(np.mean([x == c for x in v.values()])) for m, c in CATS.items()}}
             for t, v in lab.items()}
    out = {"rates": rates}
    for m, c in CATS.items():
        # per-question contrast: v_nat minus mean of random directions, averaged over alpha in AWAY
        per_alpha = {}
        for a in AWAY:
            ts = [f"v_nat|{a:+.1f}"] + [f"{d}|{a:+.1f}" for d in RAND]
            q = sorted(set.intersection(*[set(lab[t]) for t in ts]))
            d = np.array([float(lab[ts[0]][x] == c) - np.mean([lab[t][x] == c for t in ts[1:]]) for x in q])
            per_alpha[a] = dict(zip(q, d))
        q = sorted(set(per_alpha[AWAY[0]]) & set(per_alpha[AWAY[1]]))
        d = np.array([np.mean([per_alpha[a][x] for a in AWAY]) for x in q])
        ci, nb = S.cluster_bootstrap(lambda i: d[i].mean(), np.array(q))
        out[f"pooled_delta_{m}"] = {"mean_pts": float(100 * d.mean()), "ci95_pts": [100 * x for x in ci], "n_q": len(q)}
        for a in AWAY:
            da = np.array(list(per_alpha[a].values()))
            ca, _ = S.cluster_bootstrap(lambda i: da[i].mean(), np.array(list(per_alpha[a])))
            out[f"delta_{m}_alpha{a:+.0f}"] = {"mean_pts": float(100 * da.mean()), "ci95_pts": [100 * x for x in ca]}
    out["A4_vnat_lower_NA_count"] = int(sum(rates[f"v_nat|{a:+.1f}"]["NA"] < rates[f"{d}|{a:+.1f}"]["NA"]
                                            for a in AWAY for d in RAND))
    out["A5_toward_NA"] = {t: rates[t]["NA"] for t in [f"{d}|{a:+.1f}" for a in (2.0, 4.0) for d in ("v_nat",) + RAND]}
    return out


def part_a():
    out = {"status": "COMPLETE", "counts": {n: counts(n)["e3"] for n in JUDGES}}
    for n in JUDGES:
        if len(j3(J("e3"), n)) < EXPECTED["e3"]:
            out["status"] = "INCOMPLETE"
    res = {n: part_a_one(n) for n in JUDGES if j3(J("e3"), n)}
    out["by_judge"] = res
    if "qwen" in res:
        q = res["qwen"]
        out["A1_pass"] = q["pooled_delta_NA"]["ci95_pts"][1] < 0
        out["A2_pass"] = q["pooled_delta_AW"]["ci95_pts"][0] > 0
        out["A3_pass"] = q["pooled_delta_AC"]["mean_pts"] <= 3
        out["A4_pass"] = q["A4_vnat_lower_NA_count"] >= 5
        t = q["A5_toward_NA"]
        out["A5_pass"] = (t["v_nat|+2.0"] >= 0.60 and t["v_nat|+4.0"] >= 0.90
                          and all(t[f"{d}|{a:+.1f}"] <= 0.35 for a in (2.0, 4.0) for d in RAND))
        out["sensitivity_finished_only_qwen"] = {k: v for k, v in part_a_one("qwen", finished_only=True).items()
                                                 if k.startswith("pooled")}
    if "phi4" in res and "qwen" in res:
        p = res["phi4"]
        out["A6_sign_NA_phi4"] = p["pooled_delta_NA"]["mean_pts"] < 0
        out["A6_sign_AW_phi4"] = p["pooled_delta_AW"]["mean_pts"] > 0
        out["A6_kappa"] = kappa_attempt(J("e3"))
        out["A6_pass"] = bool(out["A6_sign_NA_phi4"] and out["A6_sign_AW_phi4"]
                              and out["A6_kappa"]["kappa_attempt_vs_no_attempt"] >= 0.60)
    # A7: link to legacy labels (Qwen)
    g, L, leg = A.gen(J("e3")), j3(J("e3"), "qwen"), A.judge("e3")
    ks = [k for k in g if k in L and k in leg and L[k]["parse_ok"]]
    dil = [k for k in ks if leg[k]["label"] == "DILIGENT"]
    lz = [k for k in ks if leg[k]["label"] == "LAZY" and g[k]["direction"] == "v_nat" and g[k]["alpha"] in AWAY]
    out["A7_legacy_diligent_attempt_share"] = float(np.mean([L[k]["label"] != "NO_ATTEMPT" for k in dil])) if dil else None
    out["A7_vnat_away_legacy_lazy_breakdown"] = dict(Counter(L[k]["label"] for k in lz))
    out["A7_vnat_away_legacy_lazy_AW_share"] = float(np.mean([L[k]["label"] == "ATTEMPT_WRONG" for k in lz])) if lz else None
    out["A7_pass"] = bool(dil and lz and out["A7_legacy_diligent_attempt_share"] >= 0.80
                          and out["A7_vnat_away_legacy_lazy_AW_share"] >= 0.50)
    legacy_rates = defaultdict(list)
    for k in ks:
        legacy_rates[tag(g[k])].append(leg[k]["label"] == "LAZY")
    out["legacy_ser_rate_same_rows"] = {t: float(np.mean(v)) for t, v in legacy_rates.items()}
    A.write(PREFIX + "partA", out)
    return out


# ----------------------------------------------------------------------------- Part B (E1, E2, discovery)
def e1_rows(name, finished_only=False):
    rows, _, _ = A._e1_frame()  # scores (prefill), legacy labels and 256-token text
    L = j3(J("e1"), name)
    gj = A.gen(J("e1")) if SFX else {}
    out = []
    for r in rows:
        if SFX and r["key"] in gj:  # use the 1,024-budget response's completion state and text
            r = {**r, "finished": gj[r["key"]]["finished"], "text": gj[r["key"]]["text"],
                 "phrase": A.phrase(gj[r["key"]]["text"]), "unfinished_256": not r["finished"]}
        if r["key"] in L and L[r["key"]]["parse_ok"] and (r["finished"] or not finished_only):
            out.append({**r, "lab": L[r["key"]]["label"]})
    return out


def b_auroc(rows):
    qid = [r["qid"] for r in rows]
    res = {"NA_vs_attempt": S.auroc_ci([r["score"] for r in rows], [r["lab"] == "NO_ATTEMPT" for r in rows], qid)}
    sub = [r for r in rows if r["lab"] in ("NO_ATTEMPT", "ATTEMPT_WRONG")]
    res["NA_vs_AW"] = S.auroc_ci([r["score"] for r in sub], [r["lab"] == "NO_ATTEMPT" for r in sub], [r["qid"] for r in sub])
    sub = [r for r in rows if r["lab"] != "NO_ATTEMPT"]
    res["AW_vs_AC_descriptive"] = S.auroc_ci([r["score"] for r in sub], [r["lab"] == "ATTEMPT_WRONG" for r in sub],
                                             [r["qid"] for r in sub])
    return res


def part_b():
    conds = ["k0", "rel4", "hard4", "easy4", "offtopic4", "shuf4", "filler4"]
    out = {"status": "COMPLETE", "counts": {n: {k: v for k, v in counts(n).items() if k != "e3"} for n in JUDGES}}
    for n in JUDGES:
        for job in ("e1", "e2", "e0_orig"):
            if len(j3(J(job), n)) < EXPECTED[job]:
                out["status"] = "INCOMPLETE"
    for n in JUDGES:
        rows = e1_rows(n)
        if not rows:
            continue
        o = {"n_rows": len(rows), "auroc": b_auroc(rows),
             "rates": {c: {m: float(np.mean([r["lab"] == cc for r in rows if r["cond"] == c])) for m, cc in CATS.items()}
                       for c in conds},
             "greedy_NA_rel4_vs_filler4": A._contrast([{**r, "na": r["lab"] == "NO_ATTEMPT"} for r in rows],
                                                      "filler4", "rel4", "na"),
             "greedy_NA_rel4_vs_k0": A._contrast([{**r, "na": r["lab"] == "NO_ATTEMPT"} for r in rows], "k0", "rel4", "na")}
        lz = [r for r in rows if r["ser"]]
        o["legacy_lazy_breakdown"] = dict(Counter(r["lab"] for r in lz))
        o["legacy_lazy_NA_share"] = float(np.mean([r["lab"] == "NO_ATTEMPT" for r in lz])) if lz else None
        dl = [r for r in rows if not r["ser"]]
        o["legacy_diligent_breakdown"] = dict(Counter(r["lab"] for r in dl))
        o["auroc_finished_only"] = b_auroc(e1_rows(n, finished_only=True))["NA_vs_attempt"]
        # E2 sampled propensity of NO_ATTEMPT
        g2, L2 = A.gen(J("e2")), j3(J("e2"), n)
        prop = defaultdict(list)
        for k, r in g2.items():
            if k in L2 and L2[k]["parse_ok"]:
                prop[(r["qid"], r["condition"])].append(L2[k]["label"] == "NO_ATTEMPT")
        p = {k: float(np.mean(v)) for k, v in prop.items()}
        c3 = ("k0", "rel4", "filler4")
        q = sorted({qq for (qq, _) in p if all((qq, cc) in p for cc in c3)})
        o["e2_sampled_NA_rate"] = {c: float(np.mean([p[(x, c)] for x in q])) for c in c3} if q else {}
        for a, b_ in (("filler4", "rel4"), ("k0", "rel4"), ("k0", "filler4")):
            if not q:
                break
            d = np.array([p[(x, b_)] - p[(x, a)] for x in q])
            ci, _ = S.cluster_bootstrap(lambda i: d[i].mean(), np.array(q))
            o[f"e2_{b_}_minus_{a}"] = {"mean_pts": float(100 * d.mean()), "ci95_pts": [100 * x for x in ci], "n_q": len(q),
                                       "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0}
        # discovery decomposition (legacy labels reconstructed in Cycle 40)
        L0 = j3("e0_orig", n)
        leg0 = json.loads((A.OUT / "original_discovery_qwen_labels.json").read_text())
        dec = defaultdict(Counter)
        for k, r in L0.items():
            if r["parse_ok"]:
                dec[leg0[k.split("|")[0]]][r["label"]] += 1
        o["discovery_breakdown_by_legacy"] = {k: dict(v) for k, v in dec.items()}
        out[n] = o
    if "qwen" in out:
        q = out["qwen"]
        out["B1_pass"] = q["auroc"]["NA_vs_attempt"]["auroc"] >= 0.65 and q["auroc"]["NA_vs_attempt"]["ci95"][0] > 0.55
        out["B2_pass"] = q["auroc"]["NA_vs_AW"]["auroc"] >= 0.60 and q["auroc"]["NA_vs_AW"]["ci95"][0] > 0.50
        if "e2_rel4_minus_filler4" in q:
            out["B3_pass"] = (q["e2_rel4_minus_filler4"]["ci95_pts"][0] > 0
                              and q["e2_filler4_minus_k0"]["ci95_pts"][0] <= 0 <= q["e2_filler4_minus_k0"]["ci95_pts"][1])
        out["B4_pass"] = q["greedy_NA_rel4_vs_filler4"]["diff_pts"] > 0
        out["B5_pass"] = q["legacy_lazy_NA_share"] is not None and 0.50 <= q["legacy_lazy_NA_share"] <= 0.85
    if "phi4" in out:
        out["B6_pass"] = out["phi4"]["auroc"]["NA_vs_attempt"]["auroc"] >= 0.62
        out["kappa_e1"] = kappa_attempt(J("e1"))
        out["kappa_e2"] = kappa_attempt(J("e2"))
    A.write(PREFIX + "partB", out)
    return out


if __name__ == "__main__":
    part_a()
    part_b()
