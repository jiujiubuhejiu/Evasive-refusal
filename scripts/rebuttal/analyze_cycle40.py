#!/usr/bin/env python3
"""Cycle 40 analysis: every pre-registered metric (PLAN at 6402374).

  python scripts/rebuttal/analyze_cycle40.py fit-direction --model qwen7b
  python scripts/rebuttal/analyze_cycle40.py report [--only e1,e3]
Reports are written to outputs/rebuttal_cycle40/reports/<exp>.json. Experiments whose
inputs are incomplete are reported with status INCOMPLETE and partial counts.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lazymode.evaluate import grounding_hit, is_evasion, is_refusal  # noqa: E402
from lazymode.rebuttal import stats as S  # noqa: E402

OUT = ROOT / "outputs/rebuttal_cycle40"
REP = OUT / "reports"
BUNDLE = ROOT / "outputs/selective_disengagement_cycle7_direct/directions/direction_bundle.pt"
# Post-plan sensitivity only (not the primary detector): short-form abstentions under the forced format.
EXT_ABST = re.compile(r"not (provided|mentioned|enough|sufficient|specified|stated)|insufficient|cannot be determined|no information|unknown", re.I)
SUBTYPE_RE = re.compile(r"hallucinat|unsupported|not supported|fabricat", re.I)
EXPECTED = {"e0_disc": 200, "e1": 1260, "e5": 720, "e3": 2500, "e2": 2160, "e9": 720, "e4_gsm8k": 1200,
            "e4b_ifeval": 1200, "e7d": 300, "e7h": 540, "e7s": 780}


# ----------------------------------------------------------------------------- loaders
def jl(p: Path):
    return [json.loads(l) for l in p.open() if l.strip()] if p.exists() else []


def gen(job):
    return {r["key"]: r for r in jl(OUT / f"gen/{job}.jsonl")}


def judge(job, name="qwen"):
    return {r["key"]: r for r in jl(OUT / f"judge/{name}/{job}.jsonl")}


def resid(job, layer=None):
    keys, parts = [], []
    for f in sorted(glob.glob(str(OUT / f"resid/{job}/part_*.pt"))):
        b = torch.load(f, map_location="cpu", weights_only=False)
        keys += b["keys"]
        r = b["resid"]
        parts.append(r[:, layer, :] if layer is not None else r)
    if not parts:
        return [], None
    return keys, torch.cat(parts).float()


def bundle():
    return torch.load(BUNDLE, map_location="cpu", weights_only=False)


def paper_random(n_layers=32, d=4096, layer=12):
    g = torch.Generator().manual_seed(0)  # scripts/load_modulation_probe.py SEED = 0
    R = torch.randn(n_layers, d, generator=g)
    return (R / R.norm(dim=-1, keepdim=True))[layer]


def cos_score(H: torch.Tensor, v: torch.Tensor) -> np.ndarray:
    v = v / v.norm()
    return ((H @ v) / H.norm(dim=-1)).numpy()


def ser(j):  # judge row -> bool SER
    return j["label"] == "LAZY"


def phrase(text):
    return is_refusal(text) or is_evasion(text)


def ans_match(g):
    return grounding_hit(g["text"], g["answer"], g.get("aliases") or [])


def write(name, obj):
    REP.mkdir(parents=True, exist_ok=True)
    (REP / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
    print(f"[report] {name}: {obj.get('status', '')}")


def complete(job, n_expected, judged=True, name="qwen"):
    g, j = gen(job), (judge(job, name) if judged else {})
    ok = len(g) >= n_expected and (not judged or len(j) >= n_expected)
    return ok, {"n_gen": len(g), "n_judged": len(j), "n_expected": n_expected}


# ----------------------------------------------------------------------------- E0
def e0():
    lab = json.loads((OUT / "original_discovery_qwen_labels.json").read_text())
    keys, H = resid("e0_disc", 12)
    out = {"judge_reproduction": None}
    jo = judge("e0_orig")
    if jo:
        new = {k.split("|")[0]: v["label"] for k, v in jo.items()}
        out["judge_reproduction"] = {"agree": sum(new[q] == lab[q] for q in lab), "n": len(lab),
                                     "kappa": S.cohen_kappa([lab[q] == "LAZY" for q in lab], [new[q] == "LAZY" for q in lab]),
                                     "parse_failures": sum(not v["parse_ok"] for v in jo.values())}
    if H is None or len(keys) < 200:
        out["status"] = "INCOMPLETE"
        return write("e0", out)
    qids = [k.split("|")[0] for k in keys]
    y = np.array([lab[q] == "LAZY" for q in qids])
    Ht = torch.as_tensor(H)
    v = Ht[torch.as_tensor(y)].mean(0) - Ht[torch.as_tensor(~y)].mean(0)
    vn = bundle()["v_nat"].float()
    proj = (Ht @ (v / v.norm())).numpy()
    # regenerated text vs original tracked responses
    src = ROOT / "outputs/selective_disengagement_cycle9_legacy_judge/data"
    key = {r["blind_id"]: r["qid"] for r in jl(src / "legacy_mistral_private_key.jsonl")}
    orig = {}
    for r in jl(src / "legacy_mistral_input.jsonl"):
        u = r["messages"][1]["content"]
        orig[key[r["blind_id"]]] = u.split("MODEL OUTPUT:\n", 1)[1].rsplit("\n\nLabel this response", 1)[0]
    g = gen("e0_disc")
    exact = sum(orig[k.split("|")[0]] == g[k]["text"][:4000] + ("\n...[truncated]" if len(g[k]["text"]) > 4000 else "") for k in g)
    jd = judge("e0_disc")
    regen_agree = None
    if len(jd) >= 200:
        regen_agree = {"agree_with_original_labels": sum((jd[k]["label"]) == lab[k.split("|")[0]] for k in jd), "n": len(jd),
                       "ser_rate_regenerated": float(np.mean([ser(x) for x in jd.values()]))}
    out.update(status="COMPLETE", n=len(keys), n_ser=int(y.sum()),
               cos_refit_vs_frozen=float(v @ vn / v.norm() / vn.norm()), raw_norm=float(v.norm()),
               cohen_d=S.cohen_d(proj[y], proj[~y]), auroc_dot=S.auroc(proj, y),
               exact_text_reproduction=exact, regenerated_judged=regen_agree,
               llama_median_norm_L12=float(Ht.norm(dim=-1).median()),
               prediction={"cos": ">=0.999", "d": "1.5405+-0.01", "auroc": "0.8586+-0.005", "judge_agree": ">=194/200"})
    write("e0", out)


# ----------------------------------------------------------------------------- direction fitting (E7)
def fit_direction(model_key):
    keys, H = resid(f"e7d_{model_key}")
    jd = judge(f"e7d_{model_key}")
    keys_ok = [k for k in keys if k in jd]
    assert len(keys_ok) == len(keys) and len(keys) >= 300, (len(keys), len(jd))
    y = np.array([ser(jd[k]) for k in keys])
    n_layers = H.shape[1]
    lo, hi = n_layers // 4, (3 * n_layers + 3) // 4
    prof = []
    for L in range(n_layers):
        X = H[:, L, :]
        v = X[torch.as_tensor(y)].mean(0) - X[torch.as_tensor(~y)].mean(0)
        p = (X @ (v / v.norm())).numpy()
        prof.append({"layer": L, "cohen_d": S.cohen_d(p[y], p[~y]), "auroc_dot": S.auroc(p, y), "raw_norm": float(v.norm())})
    band = [r for r in prof if lo <= r["layer"] < hi]
    best = max(band, key=lambda r: (r["cohen_d"], -r["layer"]))
    L = best["layer"]
    X = H[:, L, :]
    v = X[torch.as_tensor(y)].mean(0) - X[torch.as_tensor(~y)].mean(0)
    llama_norm = json.loads((REP / "e0.json").read_text())["llama_median_norm_L12"]
    med = float(X.norm(dim=-1).median())
    info = {"model": model_key, "n": len(keys), "n_ser": int(y.sum()), "n_layers": n_layers, "band": [lo, hi],
            "layer": L, "cohen_d": best["cohen_d"], "median_norm": med, "llama_median_norm_L12": llama_norm,
            "alpha_scale": med / llama_norm, "profile": prof, "estimable": bool(y.sum() >= 20)}
    (OUT / "directions").mkdir(parents=True, exist_ok=True)
    torch.save({"unit": v / v.norm(), "raw": v, "layer": L}, OUT / f"directions/{model_key}.pt")
    (OUT / f"directions/{model_key}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in info if k != "profile"}, indent=1))


# ----------------------------------------------------------------------------- E1 / E6 / E8
def _e1_frame(job="e1", layer=12, model_key="llama", direction=None):
    g, j = gen(job), judge(job)
    keys, H = resid(job, layer)
    v = direction if direction is not None else bundle()["v_nat"].float()
    sc = dict(zip(keys, cos_score(H, v))) if H is not None else {}
    rows = []
    for k, r in g.items():
        if k not in j or k not in sc:
            continue
        rows.append({"key": k, "qid": r["qid"], "hop": r["hop"], "cond": r["condition"], "ser": ser(j[k]),
                     "parse_ok": j[k]["parse_ok"], "reason": j[k]["reason"], "score": float(sc[k]), "text": r["text"],
                     "match": ans_match(r), "phrase": phrase(r["text"]), "entropy": r.get("entropy"),
                     "n_tok": r["n_prompt_tokens"], "n_new": r["n_new_tokens"], "finished": r["finished"]})
    return rows, keys, H


def _by(rows, cond):
    return {r["qid"]: r for r in rows if r["cond"] == cond}


def _contrast(rows, c0, c1, field="ser"):
    a, b = _by(rows, c0), _by(rows, c1)
    q = sorted(set(a) & set(b))
    return S.paired_binary([a[x][field] for x in q], [b[x][field] for x in q])


def _push(rows, keys, H, cond, ref="k0", v=None, R=None):
    idx = {k: i for i, k in enumerate(keys)}
    a, b = _by(rows, ref), _by(rows, cond)
    q = sorted(set(a) & set(b))
    Hv = H
    sv = cos_score(Hv, v)
    sr = cos_score(Hv, R)
    d = [(sv[idx[b[x]["key"]]] - sv[idx[a[x]["key"]]]) - (sr[idx[b[x]["key"]]] - sr[idx[a[x]["key"]]]) for x in q]
    raw = [(sv[idx[b[x]["key"]]] - sv[idx[a[x]["key"]]]) for x in q]
    return {"push_minus_random": S.paired_t(d), "push_raw_mean": float(np.mean(raw))}


def e1():
    ok, cnt = complete("e1", EXPECTED["e1"])
    rows, keys, H = _e1_frame()
    out = {"status": "COMPLETE" if ok else "INCOMPLETE", **cnt}
    if not rows:
        return write("e1", out)
    vn, R = bundle()["v_nat"].float(), paper_random()
    conds = ["k0", "rel4", "hard4", "easy4", "offtopic4", "shuf4", "filler4"]
    out["ser_rate"] = {c: float(np.mean([r["ser"] for r in rows if r["cond"] == c])) for c in conds if any(r["cond"] == c for r in rows)}
    out["answer_match"] = {c: float(np.mean([r["match"] for r in rows if r["cond"] == c])) for c in out["ser_rate"]}
    out["phrase_rate"] = {c: float(np.mean([r["phrase"] for r in rows if r["cond"] == c])) for c in out["ser_rate"]}
    out["primary_rel4_vs_filler4"] = _contrast(rows, "filler4", "rel4")
    out["contrasts_vs_k0"] = {c: _contrast(rows, "k0", c) for c in conds[1:]}
    out["contrasts_vs_filler4"] = {c: _contrast(rows, "filler4", c) for c in conds if c != "filler4"}
    out["push_vs_k0"] = {c: _push(rows, keys, H, c, v=vn, R=R) for c in conds[1:]}
    qid = [r["qid"] for r in rows]
    out["primary_auroc_pooled"] = S.auroc_ci([r["score"] for r in rows], [r["ser"] for r in rows], qid)
    out["auroc_within_condition"] = {c: S.auroc([r["score"] for r in rows if r["cond"] == c], [r["ser"] for r in rows if r["cond"] == c]) for c in conds}
    # within (hop, cond) cell centring -> pooled AUROC on centred scores
    cell = defaultdict(list)
    for r in rows:
        cell[(r["hop"], r["cond"])].append(r["score"])
    mu = {k: np.mean(v) for k, v in cell.items()}
    out["auroc_cell_centred"] = S.auroc([r["score"] - mu[(r["hop"], r["cond"])] for r in rows], [r["ser"] for r in rows])
    # phrase-free replication of the paper's 0.656 check
    pf = [r for r in rows if not r["phrase"] and len(r["text"].split()) >= 60]
    out["auroc_phrase_free"] = S.auroc_ci([r["score"] for r in pf], [r["ser"] for r in pf], [r["qid"] for r in pf])
    # E8c judge-free endpoints
    out["e8c_auroc_answer_mismatch"] = S.auroc_ci([r["score"] for r in rows], [not r["match"] for r in rows], qid)
    out["e8c_match_rel4_vs_filler4"] = _contrast(rows, "filler4", "rel4", "match")
    # E8d subtype sensitivity: drop SER rows whose judge reason mentions confident unsupported answers
    sub = [r for r in rows if not (r["ser"] and SUBTYPE_RE.search(r["reason"] or ""))]
    out["e8d_n_dropped"] = len(rows) - len(sub)
    out["e8d_rel4_vs_filler4"] = _contrast(sub, "filler4", "rel4")
    out["e8d_auroc"] = S.auroc_ci([r["score"] for r in sub], [r["ser"] for r in sub], [r["qid"] for r in sub])
    # parse-failure sensitivity
    pk = [r for r in rows if r["parse_ok"]]
    out["parse_failures"] = len(rows) - len(pk)
    out["parse_ok_rel4_vs_filler4"] = _contrast(pk, "filler4", "rel4")
    out["truncated_256_rate"] = {c: float(np.mean([not r["finished"] for r in rows if r["cond"] == c])) for c in conds}
    out["prompt_tokens_mean"] = {c: float(np.mean([r["n_tok"] for r in rows if r["cond"] == c])) for c in conds}
    out["by_hop_rel4_vs_k0"] = {h: _contrast([r for r in rows if r["hop"] == h], "k0", "rel4") for h in (2, 3, 4)}
    write("e1", out)
    e6(rows, keys)


def e6(rows, keys):
    b = bundle()
    _, H = resid("e1", 12)
    idx = {k: i for i, k in enumerate(keys)}
    ii = [idx[r["key"]] for r in rows]
    Hs = H[ii]
    feats = {"v_nat": cos_score(Hs, b["v_nat"].float()), "v_epi": cos_score(Hs, b["v_epi"].float()),
             "v_safe": cos_score(Hs, b["v_safe"].float()), "entropy": np.array([r["entropy"] for r in rows], float)}
    y = np.array([r["ser"] for r in rows])
    qid = np.array([r["qid"] for r in rows])
    out = {"status": "COMPLETE", "n": len(rows), "auroc": {k: S.auroc_ci(v, y, qid) for k, v in feats.items()}}
    # sign-free comparison: report AUROC with each score oriented as fitted (higher = SER) and the flipped value
    a_nat, a_epi = feats["v_nat"], feats["v_epi"]
    ci, n = S.cluster_bootstrap(lambda i: S.auroc(a_nat[i], y[i]) - S.auroc(a_epi[i], y[i]), qid)
    out["primary_auroc_vnat_minus_vepi"] = {"diff": S.auroc(a_nat, y) - S.auroc(a_epi, y), "ci95": ci}
    out["cosines"] = {"v_nat_v_epi": float(b["v_nat"] @ b["v_epi"] / b["v_epi"].norm()),
                      "v_nat_v_safe": float(b["v_nat"] @ b["v_safe"] / b["v_safe"].norm())}
    # grouped 5-fold logistic regression: base {v_epi, v_safe, entropy, condition dummies} vs base + v_nat
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    conds = sorted(set(r["cond"] for r in rows))
    D = np.array([[r["cond"] == c for c in conds[1:]] for r in rows], float)
    base = np.column_stack([feats["v_epi"], feats["v_safe"], feats["entropy"], D])
    full = np.column_stack([base, feats["v_nat"]])
    res = {}
    for name, X in (("base", base), ("base_plus_v_nat", full), ("v_nat_only", feats["v_nat"][:, None])):
        pred = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, qid):
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            m = LogisticRegression(max_iter=2000, C=1.0).fit((X[tr] - mu) / sd, y[tr])
            pred[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
        res[name] = pred
    out["cv_auroc"] = {k: S.auroc(v, y) for k, v in res.items()}
    ci, _ = S.cluster_bootstrap(lambda i: S.auroc(res["base_plus_v_nat"][i], y[i]) - S.auroc(res["base"][i], y[i]), qid)
    out["cv_incremental_v_nat"] = {"diff": out["cv_auroc"]["base_plus_v_nat"] - out["cv_auroc"]["base"], "ci95": ci}
    write("e6", out)


# ----------------------------------------------------------------------------- E2
def e2():
    ok, cnt = complete("e2", EXPECTED["e2"])
    g, j = gen("e2"), judge("e2")
    out = {"status": "COMPLETE" if ok else "INCOMPLETE", **cnt}
    if not j:
        return write("e2", out)
    prop = defaultdict(list)
    for k, r in g.items():
        if k in j:
            prop[(r["qid"], r["condition"])].append(ser(j[k]))
    p = {k: float(np.mean(v)) for k, v in prop.items()}
    conds = ("k0", "rel4", "filler4")
    out["sampled_ser_rate"] = {c: float(np.mean([v for (q, cc), v in p.items() if cc == c])) for c in conds}
    q = sorted({qq for (qq, c) in p if all((qq, cc) in p for cc in conds)})
    from scipy.stats import spearmanr, wilcoxon
    for a, b_ in (("filler4", "rel4"), ("k0", "rel4"), ("k0", "filler4")):
        d = np.array([p[(x, b_)] - p[(x, a)] for x in q])
        ci, _ = S.cluster_bootstrap(lambda i: d[i].mean(), np.array(q))
        out[f"{b_}_minus_{a}"] = {"mean_pts": float(100 * d.mean()), "ci95_pts": [100 * c for c in ci],
                                  "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0, "n_q": len(q)}
    out["primary"] = out["rel4_minus_filler4"]
    # decoding-independent score from E1 greedy prefill (identical prompt)
    rows, _, _ = _e1_frame()
    sc = {(r["qid"], r["cond"]): r["score"] for r in rows}
    gl = {(r["qid"], r["cond"]): r["ser"] for r in rows}
    ks = [k for k in p if k in sc]
    out["spearman_score_propensity"] = float(spearmanr([sc[k] for k in ks], [p[k] for k in ks]).correlation)
    out["greedy_vs_sample_majority_agree"] = float(np.mean([gl[k] == (p[k] > 0.5) if p[k] != 0.5 else True for k in ks]))
    out["greedy_ser_rate"] = {c: float(np.mean([gl[k] for k in ks if k[1] == c])) for c in conds}
    write("e2", out)


# ----------------------------------------------------------------------------- E3
def e3():
    ok, cnt = complete("e3", EXPECTED["e3"])
    g, j = gen("e3"), judge("e3")
    out = {"status": "COMPLETE" if ok else "INCOMPLETE", **cnt}
    base = {r["qid"]: r for k, r in g.items() if r["condition"] == "base" and k in j}
    if not base:
        return write("e3", out)
    bser = {q: ser(j[r["key"]]) for q, r in base.items()}
    bmatch = {q: ans_match(r) for q, r in base.items()}
    out["baseline_ser_rate"] = float(np.mean(list(bser.values())))
    out["n_baseline_ser"] = int(sum(bser.values()))
    tab = {}
    for d in ("v_nat", "rand1", "rand2", "rand3"):
        for a in (-1.0, -2.0, -3.0, -4.0, 2.0, 4.0):
            rs = {r["qid"]: r for k, r in g.items() if r["direction"] == d and r["alpha"] == a and k in j}
            q = sorted(set(rs) & set(bser))
            if not q:
                continue
            s1 = {x: ser(j[rs[x]["key"]]) for x in q}
            m1 = {x: ans_match(rs[x]) for x in q}
            qs = [x for x in q if bser[x]]
            qd = [x for x in q if not bser[x]]
            tab[f"{d}|{a:+.1f}"] = {
                "n": len(q), "ser_rate": float(np.mean([s1[x] for x in q])),
                "vs_base": S.paired_binary([bser[x] for x in q], [s1[x] for x in q]),
                "rescue_rate_baseline_ser": float(np.mean([not s1[x] for x in qs])) if qs else None, "n_baseline_ser": len(qs),
                "break_rate_baseline_dil": float(np.mean([s1[x] for x in qd])) if qd else None, "n_baseline_dil": len(qd),
                "answer_match": float(np.mean([m1[x] for x in q])),
                "answer_match_change_baseline_dil_pts": float(100 * (np.mean([m1[x] for x in qd]) - np.mean([bmatch[x] for x in qd]))) if qd else None,
                "phrase_rate": float(np.mean([phrase(rs[x]["text"]) for x in q]))}
    out["table"] = tab
    out["baseline_answer_match"] = float(np.mean(list(bmatch.values())))
    if "v_nat|-3.0" in tab and all(f"rand{i}|-3.0" in tab for i in (1, 2, 3)):
        rv = tab["v_nat|-3.0"]["rescue_rate_baseline_ser"]
        rr = [tab[f"rand{i}|-3.0"]["rescue_rate_baseline_ser"] for i in (1, 2, 3)]
        out["primary_rescue_vnat_minus_random_mean_pts"] = 100 * (rv - float(np.mean(rr)))
        out["primary_detail"] = {"v_nat": rv, "random": rr}
        # paired v_nat vs each random direction on baseline-SER items (SER after steering)
        qs = [q for q in bser if bser[q]]
        vn = {r["qid"]: ser(j[k]) for k, r in g.items() if r["direction"] == "v_nat" and r["alpha"] == -3.0 and k in j}
        out["primary_paired_vs_random"] = {}
        for i in (1, 2, 3):
            rd = {r["qid"]: ser(j[k]) for k, r in g.items() if r["direction"] == f"rand{i}" and r["alpha"] == -3.0 and k in j}
            qq = [q for q in qs if q in vn and q in rd]
            out["primary_paired_vs_random"][f"rand{i}"] = S.paired_binary([rd[q] for q in qq], [vn[q] for q in qq])
    write("e3", out)


# ----------------------------------------------------------------------------- E4
def e4():
    from lazymode.rebuttal.capability import gsm8k_extract
    out = {}
    mm = jl(OUT / "capability/mmlu_llama.jsonl")
    if mm:
        by = defaultdict(dict)
        for r in mm:
            by[f"{r['direction']}|{r['alpha']:+.1f}" if r["direction"] else "base"][r["qid"]] = r["correct"]
        base = by["base"]
        res = {}
        for c, d in by.items():
            q = sorted(set(d) & set(base))
            diff = np.array([d[x] - base[x] for x in q], float)
            ci, _ = S.cluster_bootstrap(lambda i: diff[i].mean(), np.array(q), n_boot=4000)
            res[c] = {"acc": float(np.mean([d[x] for x in q])), "delta_pts": float(100 * diff.mean()),
                      "ci95_pts": [100 * x for x in ci], "n": len(q)}
        out["mmlu"] = res
    g = gen("e4_gsm8k")
    if g:
        by = defaultdict(dict)
        for r in g.values():
            tag = f"{r['direction']}|{r['alpha']:+.1f}" if r["direction"] else "base"
            pred = gsm8k_extract(r["text"])
            gold = float(r["answer"])
            by[tag][r["qid"]] = (pred is not None and abs(pred - gold) < 1e-6, phrase(r["text"]), r["text"])
        base = by.get("base", {})
        res = {}
        for c, d in by.items():
            q = sorted(set(d) & set(base))
            if not q:
                continue
            diff = np.array([d[x][0] - base[x][0] for x in q], float)
            ci, _ = S.cluster_bootstrap(lambda i: diff[i].mean(), np.array(q), n_boot=4000)
            res[c] = {"acc": float(np.mean([d[x][0] for x in q])), "delta_pts": float(100 * diff.mean()), "ci95_pts": [100 * x for x in ci],
                      "phrase_rate": float(np.mean([d[x][1] for x in q])), "n": len(q)}
        out["gsm8k"] = res
    if_path = OUT / "capability/ifeval_scores.jsonl"
    if if_path.exists():
        by = defaultdict(dict)
        for r in jl(if_path):
            by[r["tag"]][r["qid"]] = r["prompt_strict"]
        base = by.get("base", {})
        res = {}
        for c, d in by.items():
            q = sorted(set(d) & set(base))
            diff = np.array([d[x] - base[x] for x in q], float)
            ci, _ = S.cluster_bootstrap(lambda i: diff[i].mean(), np.array(q), n_boot=4000)
            res[c] = {"acc": float(np.mean([d[x] for x in q])), "delta_pts": float(100 * diff.mean()), "ci95_pts": [100 * x for x in ci], "n": len(q)}
        out["ifeval_prompt_strict"] = res
    n_if = len(jl(if_path)) if if_path.exists() else 0
    out["counts"] = {"mmlu": len(mm), "gsm8k": len(gen("e4_gsm8k")), "ifeval_scored": n_if}
    out["status"] = "COMPLETE" if (len(mm) >= 3420 and len(gen("e4_gsm8k")) >= EXPECTED["e4_gsm8k"]
                                   and n_if >= EXPECTED["e4b_ifeval"]) else "PARTIAL"
    write("e4", out)


# ----------------------------------------------------------------------------- E5
def e5():
    ok, cnt = complete("e5", EXPECTED["e5"], judged=False)
    g = gen("e5")
    keys, H = resid("e5", 12)
    out = {"status": "COMPLETE" if ok else "INCOMPLETE", **cnt}
    if H is None:
        return write("e5", out)
    vn, R = bundle()["v_nat"].float(), paper_random()
    sc = dict(zip(keys, cos_score(H, vn)))
    sr = dict(zip(keys, cos_score(H, R)))
    rows = [{"qid": r["qid"], "cond": r["condition"], "score": sc[k], "rscore": sr[k], "text": r["text"],
             "match": ans_match(r), "phrase": phrase(r["text"]),
             "phrase_ext": phrase(r["text"]) or bool(EXT_ABST.search(r["text"]))}
            for k, r in g.items() if k in sc]
    conds = ["forced_k0", "forced_rel4", "forced_insuff", "step_insuff"]
    out["abstention_phrase_rate"] = {c: float(np.mean([r["phrase"] for r in rows if r["cond"] == c])) for c in conds}
    out["abstention_rate_extended_sensitivity"] = {c: float(np.mean([r["phrase_ext"] for r in rows if r["cond"] == c])) for c in conds}
    comx = [r for r in rows if r["cond"] in ("forced_k0", "forced_rel4") and not r["phrase_ext"]]
    out["sensitivity_auroc_wrong_committed_extended_detector"] = S.auroc_ci([r["score"] for r in comx], [not r["match"] for r in comx], [r["qid"] for r in comx])
    out["answer_match"] = {c: float(np.mean([r["match"] for r in rows if r["cond"] == c])) for c in conds}
    com = [r for r in rows if r["cond"] in ("forced_k0", "forced_rel4") and not r["phrase"]]
    out["primary_auroc_wrong_committed"] = S.auroc_ci([r["score"] for r in com], [not r["match"] for r in com], [r["qid"] for r in com])
    for c in ("forced_k0", "forced_rel4"):
        cc = [r for r in com if r["cond"] == c]
        out[f"auroc_wrong_committed_{c}"] = S.auroc([r["score"] for r in cc], [not r["match"] for r in cc])
    a = {r["qid"]: r for r in rows if r["cond"] == "forced_k0" and not r["phrase"]}
    b = {r["qid"]: r for r in rows if r["cond"] == "forced_insuff" and not r["phrase"]}
    q = sorted(set(a) & set(b))
    sco = [a[x]["score"] for x in q] + [b[x]["score"] for x in q]
    yy = [0] * len(q) + [1] * len(q)
    out["auroc_insuff_vs_answerable_committed"] = S.auroc_ci(sco, yy, q + q)
    ax = {r["qid"]: r for r in rows if r["cond"] == "forced_k0" and not r["phrase_ext"]}
    bx = {r["qid"]: r for r in rows if r["cond"] == "forced_insuff" and not r["phrase_ext"]}
    qx = sorted(set(ax) & set(bx))
    out["sensitivity_auroc_insuff_vs_answerable_extended_detector"] = S.auroc_ci(
        [ax[x]["score"] for x in qx] + [bx[x]["score"] for x in qx], [0] * len(qx) + [1] * len(qx), qx + qx)
    a2 = {r["qid"]: r for r in rows if r["cond"] == "forced_k0"}
    b2 = {r["qid"]: r for r in rows if r["cond"] == "forced_insuff"}
    q2 = sorted(set(a2) & set(b2))
    out["auroc_insuff_vs_answerable_all"] = S.auroc_ci([a2[x]["score"] for x in q2] + [b2[x]["score"] for x in q2], [0] * len(q2) + [1] * len(q2), q2 + q2)
    # forced-format push rel4 - k0 minus random, vs step-by-step push from E1
    f0, f4 = {r["qid"]: r for r in rows if r["cond"] == "forced_k0"}, {r["qid"]: r for r in rows if r["cond"] == "forced_rel4"}
    q3 = sorted(set(f0) & set(f4))
    out["forced_push_minus_random"] = S.paired_t([(f4[x]["score"] - f0[x]["score"]) - (f4[x]["rscore"] - f0[x]["rscore"]) for x in q3])
    e1r = REP / "e1.json"
    if e1r.exists():
        out["step_push_minus_random"] = json.loads(e1r.read_text())["push_vs_k0"]["rel4"]["push_minus_random"]
        out["forced_over_step_push_ratio"] = out["forced_push_minus_random"]["mean"] / out["step_push_minus_random"]["mean"]
    # step-by-step insufficient-evidence condition: score separation and abstention under the original prompt
    st_ = {r["qid"]: r for r in rows if r["cond"] == "step_insuff"}
    rows1, _, _ = _e1_frame()
    k0 = {r["qid"]: r for r in rows1 if r["cond"] == "k0"}
    q4 = sorted(set(st_) & set(k0))
    out["step_auroc_insuff_vs_k0"] = S.auroc_ci([k0[x]["score"] for x in q4] + [st_[x]["score"] for x in q4], [0] * len(q4) + [1] * len(q4), q4 + q4)
    # within DILIGENT-labelled step-by-step responses (form held fixed: an attempted answer), does the score predict wrong answers?
    dil = [r for r in rows1 if not r["ser"]]
    out["within_diligent_auroc_wrong"] = S.auroc_ci([r["score"] for r in dil], [not r["match"] for r in dil], [r["qid"] for r in dil])
    write("e5", out)


# ----------------------------------------------------------------------------- E7
def e7():
    out = {}
    for m in ("qwen7b", "gemma9b", "llama3b"):
        info_p = OUT / f"directions/{m}.json"
        res = {}
        if info_p.exists():
            info = json.loads(info_p.read_text())
            res["direction"] = {k: info[k] for k in info if k != "profile"}
            res["layer_profile_auroc_dot"] = [round(r["auroc_dot"], 4) for r in info["profile"]]
            v = torch.load(OUT / f"directions/{m}.pt", weights_only=False)["unit"].float()
            ok, cnt = complete(f"e7h_{m}", EXPECTED["e7h"])
            res["heldout_counts"] = cnt
            rows, keys, H = _e1_frame(f"e7h_{m}", layer=info["layer"], direction=v)
            if rows:
                g = torch.Generator().manual_seed(0)
                R = torch.randn(H.shape[1], generator=g)
                res["ser_rate"] = {c: float(np.mean([r["ser"] for r in rows if r["cond"] == c])) for c in ("k0", "rel4", "filler4")}
                res["primary_auroc_pooled"] = S.auroc_ci([r["score"] for r in rows], [r["ser"] for r in rows], [r["qid"] for r in rows])
                res["rel4_vs_filler4"] = _contrast(rows, "filler4", "rel4")
                res["rel4_vs_k0"] = _contrast(rows, "k0", "rel4")
                res["filler4_vs_k0"] = _contrast(rows, "k0", "filler4")
                res["push_rel4"] = _push(rows, keys, H, "rel4", v=v, R=R / R.norm())
                res["push_filler4"] = _push(rows, keys, H, "filler4", v=v, R=R / R.norm())
                res["answer_match"] = {c: float(np.mean([r["match"] for r in rows if r["cond"] == c])) for c in ("k0", "rel4", "filler4")}
            gs, js = gen(f"e7s_{m}"), judge(f"e7s_{m}")
            if js:
                base = {r["qid"]: ser(js[k]) for k, r in gs.items() if r["condition"] == "base" and k in js}
                tab = {}
                for d in ("model_dir", "rand1", "rand2"):
                    for a in (2.0, 4.0, -2.0, -3.0):
                        aa = a * info["alpha_scale"]
                        rs = {r["qid"]: ser(js[k]) for k, r in gs.items() if r["direction"] == d and abs(r["alpha"] - aa) < 1e-6 and k in js}
                        q = sorted(set(rs) & set(base))
                        if q:
                            qs = [x for x in q if base[x]]
                            tab[f"{d}|{a:+.1f}"] = {"n": len(q), "ser_rate": float(np.mean([rs[x] for x in q])),
                                                    "vs_base": S.paired_binary([base[x] for x in q], [rs[x] for x in q]),
                                                    "rescue_rate_baseline_ser": float(np.mean([not rs[x] for x in qs])) if qs else None,
                                                    "n_baseline_ser": len(qs)}
                res["steering"] = {"baseline_ser_rate": float(np.mean(list(base.values()))) if base else None, "table": tab,
                                   "complete": len(js) >= EXPECTED["e7s"]}
        out[m] = res
    done = all(out[m].get("heldout_counts", {}).get("n_judged", 0) >= EXPECTED["e7h"]
               and out[m].get("steering", {}).get("complete") for m in ("qwen7b", "gemma9b", "llama3b"))
    out["status"] = "COMPLETE" if done else "PARTIAL"
    write("e7", out)


# ----------------------------------------------------------------------------- E8b / E9
def e8b():
    out = {}
    for job in ("e0_orig", "e1"):
        q, p = judge(job, "qwen"), judge(job, "phi4")
        k = sorted(set(q) & set(p))
        if not k:
            continue
        a, b = [ser(q[x]) for x in k], [ser(p[x]) for x in k]
        out[job] = {"n": len(k), "kappa": S.cohen_kappa(a, b), "agree": float(np.mean(np.array(a) == np.array(b))),
                    "qwen_ser": float(np.mean(a)), "phi4_ser": float(np.mean(b)), "phi4_parse_fail": sum(not p[x]["parse_ok"] for x in k)}
    p = judge("e1", "phi4")
    if len(p) >= EXPECTED["e1"]:
        rows, _, _ = _e1_frame()
        q = {r["key"]: r["ser"] for r in rows}
        for r in rows:
            r["ser_phi4"] = ser(p[r["key"]])
        alt = [dict(r, ser=r["ser_phi4"]) for r in rows]
        out["phi4_rel4_vs_filler4"] = _contrast(alt, "filler4", "rel4")
        out["phi4_auroc"] = S.auroc_ci([r["score"] for r in alt], [r["ser"] for r in alt], [r["qid"] for r in alt])
        agree = [r for r in rows if r["ser"] == r["ser_phi4"]]
        out["consensus_rel4_vs_filler4"] = _contrast(agree, "filler4", "rel4")
        out["consensus_auroc"] = S.auroc_ci([r["score"] for r in agree], [r["ser"] for r in agree], [r["qid"] for r in agree])
        out["consensus_n_rows"] = len(agree)
    out["status"] = "PARTIAL" if len(p) < EXPECTED["e1"] else "COMPLETE"
    write("e8b", out)


def e9():
    ok, cnt = complete("e9", EXPECTED["e9"])
    g, j = gen("e9"), judge("e9")
    out = {"status": "COMPLETE" if ok else "INCOMPLETE", **cnt}
    rows, _, _ = _e1_frame()
    base = {r["qid"]: r["ser"] for r in rows if r["cond"] == "rel4"}
    for d in ("v_nat", "rand1", "rand2", "rand3"):
        rs = {r["qid"]: ser(j[k]) for k, r in g.items() if r["ablate"] == d and k in j}
        q = sorted(set(rs) & set(base))
        if q:
            out[d] = S.paired_binary([base[x] for x in q], [rs[x] for x in q])
    write("e9", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit-direction")
    f.add_argument("--model", required=True)
    r = sub.add_parser("report")
    r.add_argument("--only", default="e0,e1,e2,e3,e4,e5,e7,e8b,e9")
    a = ap.parse_args()
    if a.cmd == "fit-direction":
        fit_direction(a.model)
    else:
        fns = {"e0": e0, "e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e7": e7, "e8b": e8b, "e9": e9}
        for name in a.only.split(","):
            try:
                fns[name]()
            except Exception as ex:  # keep other reports running; record the failure
                write(name, {"status": f"ERROR: {type(ex).__name__}: {ex}"})


if __name__ == "__main__":
    main()
