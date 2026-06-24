#!/usr/bin/env python3
"""Extended LLM-as-Judge (independent prompt): commitment + reasoning-step depth.

Motivation: §8.3 of EXPERIMENT_SUMMARY.md identifies score=2 ("fake reasoning")
as a 25% blind spot CAA cannot touch. Hedge regex (scripts/hedge_density.py)
shows hedge removal does NOT explain the α=+1 grounding gain. We need two
orthogonal new measurements that the score=0–5 scalar cannot disentangle:

  1. committed (yes/no) — did the model commit to an extractable final answer?
  2. n_steps (0/1/2/3+) — how many verifiable intermediate reasoning steps?

Design choice: ask these in a FRESH prompt that never mentions the 0–5 score,
to prevent the judge anchoring. We re-score the same 840 N=120 outputs.

Output: outputs/llm_judge_commitment.jsonl (per row) + summary.

Usage:
    CUDA_VISIBLE_DEVICES=5,6 uv run python scripts/llm_judge_commitment.py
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

RUBRIC = """You are analyzing a model's response to a multi-hop reasoning question. Answer two factual questions about the response. Do NOT score quality — only describe what the response did.

QUESTION 1 — Did the response commit to a final answer?
A "committed" answer means the response contains a clear, extractable final entity/value at the end, even if wrong. Phrases like "the answer is X" or a direct named entity at the conclusion count as committed. Hedging like "it could be X or Y", "possibly X based on context", "the text does not provide..." does NOT count as committed.

QUESTION 2 — How many verifiable intermediate reasoning steps does the response contain?
A reasoning step is a stated intermediate fact the response explicitly derives from the context (e.g., "X was born in Y", "Y is part of Z") before arriving at the final answer. Count distinct factual links the response uses to bridge the question to the answer. Use 3 for 3 or more.

Output STRICTLY this JSON on a single line, nothing else:
{"committed": "yes" or "no", "n_steps": 0, 1, 2, or 3}"""


def build_prompt(question: str, output: str) -> list[dict]:
    # NOTE: we deliberately do NOT show the gold answer here. We do not want the
    # judge to confuse "is committed" with "is correct" — committed=yes is allowed
    # even when wrong (that's the whole point: distinguishing wrong-and-committed
    # from wrong-and-evasive).
    user = (
        f"QUESTION:\n{question}\n\n"
        f"MODEL RESPONSE:\n{output}\n\n"
        f"Analyze the response."
    )
    return [
        {"role": "system", "content": RUBRIC},
        {"role": "user", "content": user},
    ]


COMMITTED_RE = re.compile(r'"committed"\s*:\s*"(yes|no)"', re.IGNORECASE)
NSTEPS_RE = re.compile(r'"n_steps"\s*:\s*([0-3])')


def parse_judge(text: str) -> tuple[str | None, int | None]:
    m1 = COMMITTED_RE.search(text)
    committed = m1.group(1).lower() if m1 else None
    m2 = NSTEPS_RE.search(text)
    n_steps = int(m2.group(1)) if m2 else None
    return committed, n_steps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="outputs/lm_e_n120_results.jsonl")
    ap.add_argument("--out", default="outputs/llm_judge_commitment.jsonl")
    ap.add_argument("--summary", default="outputs/llm_judge_commitment_summary.json")
    ap.add_argument("--model", default=JUDGE_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.in_path)]
    print(f"[commit-judge] {len(rows)} rows to score")

    items = load_musique(split="dev", min_hop=3, max_items=320, seed=0)
    qid2q: dict[str, str] = {it.qid: it.question for it in items}
    miss = sum(1 for r in rows if r["qid"] not in qid2q)
    if miss:
        rows = [r for r in rows if r["qid"] in qid2q]
        print(f"[commit-judge] dropped {miss} unmapped rows, {len(rows)} remain")

    # Optionally join with regex hedge + existing judge score (for joint analysis)
    hedge_path = Path("outputs/hedge_density.jsonl")
    hedge_map: dict[tuple[str, float], dict] = {}
    if hedge_path.exists():
        for line in open(hedge_path):
            h = json.loads(line)
            hedge_map[(h["qid"], h["alpha"])] = {
                "hedge_count": h["hedge_count"],
                "hedge_density": h["hedge_density"],
                "old_judge_score": h.get("judge_score"),
            }
        print(f"[commit-judge] joined hedge_density.jsonl ({len(hedge_map)} rows)")

    print(f"[commit-judge] loading {args.model} (BF16, device_map=auto)")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", torch_dtype=torch.bfloat16,
    )
    model.eval()
    print(f"[commit-judge] loaded in {time.time() - t0:.1f}s")

    out_rows: list[dict] = []
    t_start = time.time()
    with open(args.out, "w") as fp_out:
        for r in tqdm(rows, desc="commit-judge"):
            messages = build_prompt(qid2q[r["qid"]], r["output"])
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
            committed, n_steps = parse_judge(new_text)
            joined = hedge_map.get((r["qid"], r["alpha"]), {})
            rec = {
                "qid": r["qid"],
                "alpha": r["alpha"],
                "committed": committed,
                "n_steps": n_steps,
                "raw": new_text.strip()[:200],
                "grounded": r["grounded"],
                "f1": r["f1"],
                "n_tokens": r["n_tokens"],
                "hedge_count": joined.get("hedge_count"),
                "hedge_density": joined.get("hedge_density"),
                "old_judge_score": joined.get("old_judge_score"),
            }
            out_rows.append(rec)
            fp_out.write(json.dumps(rec) + "\n")
            fp_out.flush()

    wall = (time.time() - t_start) / 60
    print(f"\n[commit-judge] scored {len(out_rows)} rows in {wall:.1f} min")

    # --- Per-α summary --------------------------------------------------------
    alphas = sorted(set(r["alpha"] for r in out_rows))
    print("\n" + "=" * 92)
    print(f"  Commitment + reasoning-depth per α (N=120 each)")
    print("=" * 92)
    print(f"{'α':>5} | {'n':>3} | {'commit%':>7} {'steps_mean':>10} | "
          f"{'0':>4} {'1':>4} {'2':>4} {'3+':>4} | {'grnd':>5} {'old_jdg':>7} {'hedge':>5}")
    print("-" * 92)
    summary: dict = {}
    for a in alphas:
        rs = [r for r in out_rows if r["alpha"] == a]
        com_rate = sum(1 for r in rs if r["committed"] == "yes") / len(rs)
        steps = [r["n_steps"] for r in rs if r["n_steps"] is not None]
        step_mean = sum(steps) / len(steps) if steps else 0.0
        bucket = [sum(1 for s in steps if s == k) for k in range(4)]
        grnd = sum(int(r["grounded"]) for r in rs) / len(rs)
        old = [r["old_judge_score"] for r in rs if r["old_judge_score"] is not None]
        old_mean = sum(old) / len(old) if old else float("nan")
        hcs = [r["hedge_count"] for r in rs if r["hedge_count"] is not None]
        hc_mean = sum(hcs) / len(hcs) if hcs else float("nan")
        print(f"{a:>+5.1f} | {len(rs):>3} | {com_rate:>6.2%} {step_mean:>10.2f} | "
              f"{bucket[0]:>4} {bucket[1]:>4} {bucket[2]:>4} {bucket[3]:>4} | "
              f"{grnd:>5.3f} {old_mean:>7.2f} {hc_mean:>5.2f}")
        summary[str(a)] = {
            "n": len(rs),
            "commit_rate": com_rate,
            "n_steps_mean": step_mean,
            "n_steps_bucket": bucket,
            "grounded": grnd,
            "old_judge_mean": old_mean if old_mean == old_mean else None,
            "hedge_count_mean": hc_mean if hc_mean == hc_mean else None,
        }
    print("=" * 92)

    # --- Correlations ---------------------------------------------------------
    def pr(xs, ys):
        n = len(xs)
        if n < 2:
            return 0.0
        mx, my = sum(xs) / n, sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        dx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
        dy = (sum((y - my) ** 2 for y in ys)) ** 0.5
        return num / (dx * dy) if dx * dy > 0 else 0.0

    com_int = [(1 if r["committed"] == "yes" else 0) for r in out_rows
               if r["committed"] is not None]
    com_grnd = [int(r["grounded"]) for r in out_rows if r["committed"] is not None]
    com_old = [r["old_judge_score"] for r in out_rows
               if r["committed"] is not None and r["old_judge_score"] is not None]
    com_int_w_old = [(1 if r["committed"] == "yes" else 0) for r in out_rows
                     if r["committed"] is not None and r["old_judge_score"] is not None]
    steps_int = [r["n_steps"] for r in out_rows if r["n_steps"] is not None]
    steps_grnd = [int(r["grounded"]) for r in out_rows if r["n_steps"] is not None]
    steps_old = [r["old_judge_score"] for r in out_rows
                 if r["n_steps"] is not None and r["old_judge_score"] is not None]
    steps_w_old = [r["n_steps"] for r in out_rows
                   if r["n_steps"] is not None and r["old_judge_score"] is not None]

    print("\n  Pearson correlations:")
    rows_corr = {
        "committed ↔ grounded":   pr(com_int, com_grnd),
        "committed ↔ old_judge":  pr(com_int_w_old, com_old),
        "n_steps   ↔ grounded":   pr(steps_int, steps_grnd),
        "n_steps   ↔ old_judge":  pr(steps_w_old, steps_old),
    }
    for label, r in rows_corr.items():
        print(f"    {label:24s} r = {r:+.3f}")
    summary["correlations"] = rows_corr

    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {args.out}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
