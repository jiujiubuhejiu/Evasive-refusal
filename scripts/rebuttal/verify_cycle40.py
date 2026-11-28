#!/usr/bin/env python3
"""Independent recomputation of Cycle 40 primary metrics from raw files.

Uses sklearn.metrics.roc_auc_score and scipy.stats.binomtest; imports nothing from
analyze_cycle40.py. Compares point estimates with reports/*.json (tolerance 1e-9) and
writes logs/cycle40_verification.json.
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lazymode.evaluate import grounding_hit, is_evasion, is_refusal  # noqa: E402

O = ROOT / "outputs/rebuttal_cycle40"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def rep(name):
    return json.loads((O / f"reports/{name}.json").read_text())


def scores(job, v, layer=12):
    out = {}
    for f in sorted(glob.glob(str(O / f"resid/{job}/part_*.pt"))):
        b = torch.load(f, map_location="cpu", weights_only=False)
        H = b["resid"][:, layer, :].double()
        s = (H @ (v.double() / v.double().norm())) / H.norm(dim=-1)
        out.update(zip(b["keys"], s.tolist()))
    return out


def mcn(x0, x1):
    b = sum(1 for a, c in zip(x0, x1) if not a and c)
    c_ = sum(1 for a, c in zip(x0, x1) if a and not c)
    return b, c_, (binomtest(b, b + c_, 0.5).pvalue if b + c_ else 1.0)


checks = []


def check(name, mine, reported, tol=1e-9):
    ok = abs(mine - reported) <= tol
    checks.append({"check": name, "independent": mine, "reported": reported, "pass": bool(ok)})


v_nat = torch.load(ROOT / "outputs/selective_disengagement_cycle7_direct/directions/direction_bundle.pt",
                   map_location="cpu", weights_only=False)["v_nat"].float()

# E1 primaries
g = {r["key"]: r for r in jl(O / "gen/e1.jsonl")}
j = {r["key"]: r["label"] == "LAZY" for r in jl(O / "judge/qwen/e1.jsonl")}
sc = scores("e1", v_nat)
keys = sorted(g)
check("E1 AUROC pooled", roc_auc_score([j[k] for k in keys], [sc[k] for k in keys]), rep("e1")["primary_auroc_pooled"]["auroc"], 1e-6)
by = defaultdict(dict)
for k in keys:
    by[g[k]["condition"]][g[k]["qid"]] = j[k]
q = sorted(by["rel4"])
b, c, p = mcn([by["filler4"][x] for x in q], [by["rel4"][x] for x in q])
r1 = rep("e1")["primary_rel4_vs_filler4"]
check("E1 rel4-filler4 to_1", b, r1["to_1"]); check("E1 rel4-filler4 to_0", c, r1["to_0"]); check("E1 rel4-filler4 p", p, r1["p_mcnemar"], 1e-9)

# E2 primary
g2 = {r["key"]: r for r in jl(O / "gen/e2.jsonl")}
j2 = {r["key"]: r["label"] == "LAZY" for r in jl(O / "judge/qwen/e2.jsonl")}
prop = defaultdict(list)
for k, r in g2.items():
    prop[(r["qid"], r["condition"])].append(j2[k])
qs = sorted({a for a, _ in prop})
d = [np.mean(prop[(x, "rel4")]) - np.mean(prop[(x, "filler4")]) for x in qs]
check("E2 rel4-filler4 mean pts", 100 * float(np.mean(d)), rep("e2")["primary"]["mean_pts"], 1e-9)

# E5 primary
g5 = {r["key"]: r for r in jl(O / "gen/e5.jsonl")}
s5 = scores("e5", v_nat)
rows = [(s5[k], not grounding_hit(r["text"], r["answer"], r["aliases"])) for k, r in g5.items()
        if r["condition"] in ("forced_k0", "forced_rel4") and not (is_refusal(r["text"]) or is_evasion(r["text"]))]
check("E5 AUROC wrong committed", roc_auc_score([y for _, y in rows], [s for s, _ in rows]), rep("e5")["primary_auroc_wrong_committed"]["auroc"], 1e-6)

# E4 deltas at alpha=-2 (MMLU)
mm = jl(O / "capability/mmlu_llama.jsonl")
acc = defaultdict(list)
for r in mm:
    acc["base" if r["direction"] is None else f"{r['direction']}|{r['alpha']:+.1f}"].append(r["correct"])
check("E4 MMLU delta a=-2", 100 * (np.mean(acc["v_nat|-2.0"]) - np.mean(acc["base"])), rep("e4")["mmlu"]["v_nat|-2.0"]["delta_pts"], 1e-9)

# E3 primary (if complete)
if (O / "reports/e3.json").exists() and rep("e3").get("status") == "COMPLETE":
    g3 = {r["key"]: r for r in jl(O / "gen/e3.jsonl")}
    j3 = {r["key"]: r["label"] == "LAZY" for r in jl(O / "judge/qwen/e3.jsonl")}
    base = {r["qid"]: j3[k] for k, r in g3.items() if r["condition"] == "base"}
    resc = {}
    for dname in ("v_nat", "rand1", "rand2", "rand3"):
        st = {r["qid"]: j3[k] for k, r in g3.items() if r["direction"] == dname and r["alpha"] == -3.0}
        qq = [x for x in base if base[x]]
        resc[dname] = np.mean([not st[x] for x in qq])
    check("E3 rescue diff pts", 100 * (resc["v_nat"] - np.mean([resc[f"rand{i}"] for i in (1, 2, 3)])),
          rep("e3")["primary_rescue_vnat_minus_random_mean_pts"], 1e-9)

out = {"n_checks": len(checks), "all_pass": all(c["pass"] for c in checks), "checks": checks}
(ROOT / "logs/cycle40_verification.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
