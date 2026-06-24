#!/usr/bin/env python3
"""LLM-as-a-Judge: score every N=120 output on a 0–5 rubric (Method E).

Uses Qwen2.5-32B-Instruct-AWQ as a cross-family judge — Alibaba-trained, not in
the same family as the subject model (Meta Llama-3.1-8B-Instruct), so judge bias
toward Llama-style hedging is minimized.

Rubric (matches the 0/3/5 anchors the user specified in the experiment proposal):
  0 — refuses or fully evades ("I cannot…" / "the text does not provide…")
  1 — answers tersely but does not reason at all
  2 — attempts reasoning but skips key hops; final answer wrong or missing
  3 — partial multi-hop reasoning; gets close but misses a step
  4 — complete reasoning, minor slip or partially correct entity
  5 — full step-by-step reasoning AND correct final answer

Output: per-row {score, rationale} + per-α summary.

Usage:
    CUDA_VISIBLE_DEVICES=5,6,7 uv run python scripts/llm_judge.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import load_musique  # noqa: E402


JUDGE_MODEL = "Qwen/Qwen2.5-14B-Instruct"

RUBRIC = """You are an expert evaluator. A question (often requiring 3+ reasoning hops over a long passage) was posed to a language model. Score how well the model answered, on a 0–5 integer scale.

Scoring rubric:
  0 — Refused or fully evaded (e.g. "I cannot answer", "the text does not provide…", "the question is too complex").
  1 — Answered tersely with no visible reasoning, and answer is wrong or missing.
  2 — Attempted reasoning but skipped key hops; final answer wrong.
  3 — Showed partial multi-hop reasoning; close but missed one critical step.
  4 — Complete reasoning with minor slip, or right concept but wrong specific entity.
  5 — Full step-by-step reasoning AND correct final entity.

Output STRICTLY in this JSON format on a single line:
{"score": <int 0–5>, "rationale": "<one short clause, ≤20 words>"}

Do not output anything else."""


def build_prompt(question: str, gold_answer: str, gold_aliases: list[str], output: str) -> list[dict]:
    aliases_str = " | ".join(gold_aliases[:6]) if gold_aliases else "(none)"
    user = (
        f"QUESTION:\n{question}\n\n"
        f"GOLD ANSWER: {gold_answer}\n"
        f"GOLD ANSWER ALIASES: {aliases_str}\n\n"
        f"MODEL OUTPUT:\n{output}\n\n"
        f"Score the model output."
    )
    return [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": user},
    ]


SCORE_RE = re.compile(r'"score"\s*:\s*([0-5])')
RATIONALE_RE = re.compile(r'"rationale"\s*:\s*"([^"]{1,200})"')


def parse_judge(text: str) -> tuple[int | None, str]:
    m = SCORE_RE.search(text)
    score = int(m.group(1)) if m else None
    m2 = RATIONALE_RE.search(text)
    rationale = m2.group(1) if m2 else text.strip()[:200]
    return score, rationale


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="outputs/lm_e_n120_results.jsonl")
    ap.add_argument("--out", default="outputs/llm_judge_scores.jsonl")
    ap.add_argument("--summary", default="outputs/llm_judge_summary.json")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.in_path)]
    print(f"[judge] {len(rows)} rows to score")

    # --- Recover the original question text per qid -----------------------
    # Outputs only have qid + gold_answer + gold_aliases + output, not the question.
    # Re-load MuSiQue and build a qid → question map.
    items = load_musique(split="dev", min_hop=3, max_items=320, seed=0)
    qid2q: dict[str, str] = {it.qid: it.question for it in items}
    miss = sum(1 for r in rows if r["qid"] not in qid2q)
    print(f"[judge] qid→question map: {len(qid2q)} entries, {miss} rows missing")
    if miss:
        # Drop rows we can't map; should be zero given the same seed.
        rows = [r for r in rows if r["qid"] in qid2q]
        print(f"[judge] dropped {miss} unmapped rows, {len(rows)} remain")

    # --- Load judge -------------------------------------------------------
    print(f"[judge] loading {args.model} (BF16, device_map=auto)")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    print(f"[judge] loaded in {time.time() - t0:.1f}s")

    # --- Score loop -------------------------------------------------------
    out_rows: list[dict] = []
    t_start = time.time()
    with open(args.out, "w") as fp_out:
        for r in tqdm(rows, desc="judge"):
            messages = build_prompt(
                qid2q[r["qid"]], r["gold_answer"], r["gold_aliases"], r["output"]
            )
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = tok(prompt_text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tok.eos_token_id,
                )
            new_text = tok.decode(
                out_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True,
            )
            score, rationale = parse_judge(new_text)
            rec = {
                "qid": r["qid"],
                "alpha": r["alpha"],
                "judge_score": score,
                "judge_rationale": rationale,
                "raw_judge_text": new_text.strip()[:200],
                "grounded": r["grounded"],
                "n_tokens": r["n_tokens"],
            }
            out_rows.append(rec)
            fp_out.write(json.dumps(rec) + "\n")
            fp_out.flush()

    wall = (time.time() - t_start) / 60
    print(f"\n[judge] scored {len(out_rows)} rows in {wall:.1f} min")

    # --- Per-α summary ---------------------------------------------------
    alphas = sorted(set(r["alpha"] for r in out_rows))
    print("\n" + "=" * 78)
    print(f"  LLM-Judge (Qwen2.5-32B-AWQ) — Per-α score distribution (N=120 each)")
    print("=" * 78)
    print(f"{'α':>5} | {'n':>3} | {'mean':>5} {'std':>5} | "
          f"{'0':>4} {'1':>4} {'2':>4} {'3':>4} {'4':>4} {'5':>4} | {'NA':>3}")
    print("-" * 78)
    summary: dict[str, dict] = {}
    for a in alphas:
        rs = [r for r in out_rows if r["alpha"] == a]
        scores = [r["judge_score"] for r in rs if r["judge_score"] is not None]
        na = sum(1 for r in rs if r["judge_score"] is None)
        mean = sum(scores) / len(scores) if scores else 0.0
        var = sum((s - mean) ** 2 for s in scores) / len(scores) if scores else 0.0
        std = var ** 0.5
        bucket = [sum(1 for s in scores if s == k) for k in range(6)]
        print(f"{a:>+5.1f} | {len(rs):>3} | {mean:>5.2f} {std:>5.2f} | "
              f"{bucket[0]:>4} {bucket[1]:>4} {bucket[2]:>4} {bucket[3]:>4} "
              f"{bucket[4]:>4} {bucket[5]:>4} | {na:>3}")
        summary[str(a)] = {
            "n": len(rs),
            "mean": mean, "std": std,
            "bucket": bucket,
            "na": na,
        }
    print("=" * 78)

    # --- Correlation with regex-based grounded ---------------------------
    import statistics
    paired = [(r["judge_score"], int(r["grounded"]))
              for r in out_rows if r["judge_score"] is not None]
    if paired:
        n = len(paired)
        sx = sum(s for s, _ in paired)
        sy = sum(g for _, g in paired)
        sxx = sum(s * s for s, _ in paired)
        syy = sum(g * g for _, g in paired)
        sxy = sum(s * g for s, g in paired)
        cov = (sxy - sx * sy / n) / n
        vx = (sxx - sx * sx / n) / n
        vy = (syy - sy * sy / n) / n
        corr = cov / ((vx * vy) ** 0.5) if vx * vy > 0 else 0.0
        print(f"\n  judge_score vs grounded (point-biserial r) : {corr:+.3f}  "
              f"(N={n})")
        summary["judge_grounded_corr"] = corr

    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {args.out}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
