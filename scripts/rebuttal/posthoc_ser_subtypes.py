#!/usr/bin/env python3
"""POST-HOC, descriptive (not pre-registered): split legacy SER labels by the judge's stated reason into
non-attempt vs committed-but-wrong, per steering condition in E3. Writes reports/posthoc_e3_subtypes.json."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lazymode.evaluate import is_evasion, is_refusal  # noqa: E402
O = ROOT / "outputs/rebuttal_cycle40"
WRONG = re.compile(r"incorrect|wrong|hallucinat|misinterpret|unsupported|not supported|fabricat|misidentif|inaccura|error", re.I)
NONATT = re.compile(r"commit|enough information|not contain|insufficient|more information|missing|vague|non-?answer|generic|"
                    r"fail(ed)? to (complete|identify|extract|follow|provide|find|use)|did not (complete|finish|provide|identify)|"
                    r"stop|incomplete|one hop|repeat|without progress|clarif|it depends", re.I)


def subtype(reason, text):
    if is_refusal(text) or is_evasion(text):
        return "non_attempt"
    if WRONG.search(reason or ""):
        return "committed_wrong"
    if NONATT.search(reason or ""):
        return "non_attempt"
    return "other"


g = [json.loads(l) for l in open(O / "gen/e3.jsonl")]
j = {json.loads(l)["key"]: json.loads(l) for l in open(O / "judge/qwen/e3.jsonl")}
cnt = defaultdict(lambda: defaultdict(int))
for r in g:
    tag = "base" if r["condition"] == "base" else f"{r['direction']}|{r['alpha']:+.1f}"
    cnt[tag]["n"] += 1
    if j[r["key"]]["label"] == "LAZY":
        cnt[tag][subtype(j[r["key"]]["reason"], r["text"])] += 1
out = {k: {"n": v["n"], **{s: v[s] / v["n"] for s in ("non_attempt", "committed_wrong", "other")}} for k, v in cnt.items()}
(O / "reports/posthoc_e3_subtypes.json").write_text(json.dumps({"status": "POST-HOC DESCRIPTIVE", "rates": out}, indent=1))
for k in ["base"] + [f"{d}|{a:+.1f}" for a in (-1, -2, -3, -4, 2, 4) for d in ("v_nat", "rand1", "rand2", "rand3")]:
    v = out[k]
    print(f"{k:12s} non-attempt {100*v['non_attempt']:5.1f}%  committed-wrong {100*v['committed_wrong']:5.1f}%  other {100*v['other']:5.1f}%")
