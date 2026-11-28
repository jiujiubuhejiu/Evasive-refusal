#!/usr/bin/env python3
"""Cycle 42: score the human audit once annotator_1.csv and annotator_2.csv exist in outputs/rebuttal_cycle40/audit_c42/.

Pre-registered (RSD Cycle 42 PLAN): H-A1 human-human kappa (attempt vs no attempt) >= 0.60; H-A2 the stratum-
weighted human NO_ATTEMPT rate lies between the Phi-4 and Qwen population rates; H-A3 at least one judge reaches
kappa >= 0.60 against the human consensus. Writes reports/c42_audit.json.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lazymode.rebuttal import stats as S  # noqa: E402

OUT = ROOT / "outputs/rebuttal_cycle40"
AUD = OUT / "audit_c42"
LABELS = ("NO_ATTEMPT", "ATTEMPT_WRONG", "ATTEMPT_CORRECT")


def kappa_multi(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in LABELS) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def read_ann(p: Path):
    out = {}
    with p.open() as fp:
        for r in csv.DictReader(fp):
            lab = r["label"].strip().upper()
            if lab not in LABELS:
                raise SystemExit(f"{p.name}: {r['audit_id']} has invalid label {r['label']!r}")
            out[r["audit_id"]] = lab
    return out


def main():
    key = {r["audit_id"]: r for r in map(json.loads, (AUD / "key.jsonl").open())}
    man = json.loads((AUD / "manifest.json").read_text())
    a1, a2 = read_ann(AUD / "annotator_1.csv"), read_ann(AUD / "annotator_2.csv")
    ids = sorted(set(key) & set(a1) & set(a2))
    if len(ids) < len(key):
        raise SystemExit(f"only {len(ids)}/{len(key)} items labeled by both annotators")
    na1 = [a1[i] == "NO_ATTEMPT" for i in ids]
    na2 = [a2[i] == "NO_ATTEMPT" for i in ids]
    out = {"n": len(ids), "human_kappa_attempt": S.cohen_kappa(na1, na2),
           "human_kappa_three_way": kappa_multi([a1[i] for i in ids], [a2[i] for i in ids]),
           "human_agreement_attempt": sum(x == y for x, y in zip(na1, na2)) / len(ids)}
    cons = [i for i in ids if (a1[i] == "NO_ATTEMPT") == (a2[i] == "NO_ATTEMPT")]
    out["n_consensus_attempt"] = len(cons)
    for j in ("qwen", "phi4"):
        out[f"{j}_kappa_vs_consensus"] = S.cohen_kappa([key[i][j] == "NO_ATTEMPT" for i in cons],
                                                       [a1[i] == "NO_ATTEMPT" for i in cons])
        out[f"{j}_kappa_vs_annotator1"] = S.cohen_kappa([key[i][j] == "NO_ATTEMPT" for i in ids], na1)
        out[f"{j}_kappa_vs_annotator2"] = S.cohen_kappa([key[i][j] == "NO_ATTEMPT" for i in ids], na2)
    # stratum-weighted NO_ATTEMPT rate implied by human labels (mean of the two annotators per item)
    pop, npop = man["population"], man["n_population"]
    est = 0.0
    per = {}
    for s, n_s in pop.items():
        its = [i for i in ids if key[i]["stratum"] == s]
        p_s = sum((a1[i] == "NO_ATTEMPT") + (a2[i] == "NO_ATTEMPT") for i in its) / (2 * len(its)) if its else 0.0
        per[s] = {"n_audited": len(its), "human_NA_rate": p_s, "population": n_s}
        est += p_s * n_s / npop
    out["by_stratum"] = per
    out["human_weighted_NA_rate"] = est
    out["judge_NA_rate_population"] = man["judge_NA_rate_population"]
    lo, hi = sorted(man["judge_NA_rate_population"].values())
    out["H_A1_pass"] = out["human_kappa_attempt"] >= 0.60
    out["H_A2_pass"] = lo <= est <= hi
    out["H_A3_pass"] = max(out["qwen_kappa_vs_consensus"], out["phi4_kappa_vs_consensus"]) >= 0.60
    (OUT / "reports/c42_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
