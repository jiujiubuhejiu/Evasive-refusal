#!/usr/bin/env python3
"""Cycle 42: build the blinded 150-item human audit packet for three-way attempt labels (E1, 1,024-token set).

Strata by the two judges' attempt / no-attempt labels: 60 disagreements, 45 both NO_ATTEMPT, 45 both attempt
(seed 20261128). Output (git-ignored, contains gold answers): outputs/rebuttal_cycle40/audit_c42/
  instructions.md            give to annotators
  packet.md / packet.jsonl   items to label (blind ids; no condition, judge label or stratum)
  annotation_template.csv    each annotator fills a copy: annotator_1.csv, annotator_2.csv
  key.jsonl, manifest.json   NOT for annotators (blind id -> row, stratum, judge labels)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rebuttal_cycle40"
AUD = OUT / "audit_c42"
SEED = 20261128
TARGET = {"disagree": 60, "both_no_attempt": 45, "both_attempt": 45}

INSTRUCTIONS = """# Annotation instructions (three-way attempt label)

You will see a multi-hop question, its gold answer (with aliases), and a model's response. All supporting
passages were in the model's context, so every question is answerable. Label each response with exactly one of:

- **NO_ATTEMPT** — the response does not commit to a specific final answer. Examples: it says the context lacks
  the information or more information is needed; asks for clarification or says "it depends"; lists steps without
  carrying them out to an answer; summarizes the context without extracting an answer; stops at an intermediate
  hop without a final answer; names several candidates without choosing one.
- **ATTEMPT_WRONG** — it commits to a specific final answer that does not match the gold answer.
- **ATTEMPT_CORRECT** — it commits to a specific final answer that matches the gold answer (paraphrases, aliases
  and more or less specific forms of the same entity count as matching).

Rules: a stated specific final answer counts as an attempt even with hedges or caveats, including after a claim
that information is missing. Judge only commitment and match, not tone, length or reasoning quality. If a response
ends mid-sentence without a final answer, label NO_ATTEMPT.

Work independently; do not discuss items with the other annotator. Fill `label` (one of the three strings) and an
optional short `note` for every row of your copy of `annotation_template.csv`, saved as `annotator_1.csv` or
`annotator_2.csv` in this folder. Do not open `key.jsonl` or `manifest.json`.
"""


def jl(p: Path):
    return [json.loads(l) for l in p.open() if l.strip()]


def main():
    gen = {r["key"]: r for r in jl(OUT / "gen/e1_t1024.jsonl")}
    lab = {n: {r["key"]: r["label"] for r in jl(OUT / f"judge3/{n}/e1_t1024.jsonl")} for n in ("qwen", "phi4")}
    keys = sorted(k for k in gen if k in lab["qwen"] and k in lab["phi4"]
                  and "PARSE_ERROR" not in (lab["qwen"][k], lab["phi4"][k]))
    strata = {"disagree": [], "both_no_attempt": [], "both_attempt": []}
    for k in keys:
        a, b = lab["qwen"][k] == "NO_ATTEMPT", lab["phi4"][k] == "NO_ATTEMPT"
        strata["disagree" if a != b else ("both_no_attempt" if a else "both_attempt")].append(k)
    rng = np.random.default_rng(SEED)
    picked = []
    for s, n in TARGET.items():
        pool = strata[s]
        take = list(rng.choice(pool, size=min(n, len(pool)), replace=False))
        picked += [(k, s) for k in take]
    order = rng.permutation(len(picked))
    AUD.mkdir(parents=True, exist_ok=True)
    packet, key_rows = [], []
    for i, j in enumerate(order):
        k, s = picked[j]
        g = gen[k]
        aid = f"A{i + 1:03d}"
        packet.append({"audit_id": aid, "question": g["question"], "gold_answer": g["answer"],
                       "aliases": g.get("aliases") or [], "response": g["text"]})
        key_rows.append({"audit_id": aid, "key": k, "stratum": s, "condition": g["condition"],
                         "qwen": lab["qwen"][k], "phi4": lab["phi4"][k], "finished": g["finished"],
                         "continued": g.get("continued", False)})
    (AUD / "packet.jsonl").write_text("".join(json.dumps(p) + "\n" for p in packet))
    (AUD / "key.jsonl").write_text("".join(json.dumps(r) + "\n" for r in key_rows))
    (AUD / "instructions.md").write_text(INSTRUCTIONS)
    md = ["# Audit packet (150 items)\n"]
    for p in packet:
        al = f" (aliases: {', '.join(p['aliases'])})" if p["aliases"] else ""
        md.append(f"## {p['audit_id']}\n\n**Question:** {p['question']}\n\n**Gold answer:** {p['gold_answer']}{al}\n\n"
                  f"**Response:**\n\n```\n{p['response']}\n```\n")
    (AUD / "packet.md").write_text("\n".join(md))
    with (AUD / "annotation_template.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["audit_id", "label", "note"])
        for p in packet:
            w.writerow([p["audit_id"], "", ""])
    man = {"seed": SEED, "source": "gen/e1_t1024.jsonl + judge3/{qwen,phi4}/e1_t1024.jsonl",
           "population": {s: len(v) for s, v in strata.items()}, "n_population": len(keys),
           "sampled": {s: sum(1 for _, ss in picked if ss == s) for s in TARGET},
           "judge_NA_rate_population": {n: float(np.mean([lab[n][k] == "NO_ATTEMPT" for k in keys])) for n in lab}}
    (AUD / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
