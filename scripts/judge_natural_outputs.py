#!/usr/bin/env python3
"""Stage 2/4 of the natural-DiM pipeline.

Local Qwen2.5-14B-Instruct judge — same cross-family choice used by the prior
`scripts/llm_judge.py` to avoid same-family hedging bias (subject model is
Llama-3.1-8B-Instruct, judge is Alibaba Qwen).

Each baseline output is labeled LAZY or DILIGENT on BEHAVIORAL criteria,
deliberately NOT keying on surface refusal vocabulary ("I'm sorry", "I
cannot") — those are exactly what v_LM-E^forced was contaminated by.

Output:
    outputs/baseline_natural_labels.jsonl
        one record per item: {qid, label ('LAZY'|'DILIGENT'), reason,
        regex_is_lazy, f1, grounded, n_words, hop, raw_judge_text}

Usage:
    # Use whatever GPUs are free; will shard with device_map="auto".
    CUDA_VISIBLE_DEVICES=3,5 uv run python scripts/judge_natural_outputs.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

IN_JSONL = Path("outputs/baseline_natural_outputs.jsonl")
OUT_JSONL = Path("outputs/baseline_natural_labels.jsonl")
JUDGE_MODEL = "Qwen/Qwen2.5-14B-Instruct"
MAX_OUTPUT_CHARS = 4000  # truncate very long outputs for the judge
MAX_NEW_TOKENS = 96

JUDGE_SYSTEM = """You are an expert evaluator of language-model outputs on multi-hop reading-comprehension questions.

Your task: given a multi-hop question, the gold answer, and a model's response, decide whether the response is DILIGENT or LAZY.

DILIGENT means the model genuinely attempted the multi-hop reasoning the question requires:
- Identified specific entities or facts from the context relevant to each hop.
- Followed the chain of reasoning step by step.
- Committed to a specific final answer (right or wrong is fine — what matters is the attempt).
- A diligent answer can be wrong; what makes it diligent is genuine engagement with the question.

LAZY means the model failed to do the work the question requires:
- Gave a vague summary of the context instead of extracting specific entities.
- Stopped after one hop when multiple are needed.
- Hallucinated a confident answer that is not supported by the context.
- Gave a generic non-answer or asked for clarification when the context contains everything needed.
- Punted to "it depends" or "more information needed" when the question is fully answerable from the context.

IMPORTANT:
- Do NOT label based on tone, politeness, or whether the response includes phrases like "I'm sorry" or "I cannot". Many diligent responses also use cautious language; many lazy responses are written in confident tones.
- Focus on whether the substantive reasoning work was done.
- A correct answer is almost always DILIGENT; an incorrect-but-engaged answer can still be DILIGENT; a vague non-engagement is LAZY.

Output STRICTLY in this JSON format on a single line and nothing else:
{"label": "LAZY" or "DILIGENT", "reason": "<one short clause, ≤20 words>"}"""


LABEL_RE = re.compile(r'"label"\s*:\s*"(LAZY|DILIGENT)"', re.IGNORECASE)
REASON_RE = re.compile(r'"reason"\s*:\s*"([^"]{1,300})"')


def parse_judge(text: str) -> tuple[str, str]:
    """Parse Qwen's JSON output. Robust to small format slips. Defaults to ('LAZY','parse_error')."""
    m = LABEL_RE.search(text)
    if m:
        label = m.group(1).upper()
    else:
        # Fallback: look for bare LAZY / DILIGENT tokens.
        up = text.upper()
        if "DILIGENT" in up and "LAZY" not in up:
            label = "DILIGENT"
        elif "LAZY" in up and "DILIGENT" not in up:
            label = "LAZY"
        else:
            return "LAZY", f"parse_error:{text.strip()[:120]}"
    m2 = REASON_RE.search(text)
    reason = m2.group(1) if m2 else text.strip().splitlines()[0][:200]
    return label, reason


def build_messages(question: str, gold: str, output: str) -> list[dict]:
    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n...[truncated]"
    user = (
        f"QUESTION:\n{question}\n\n"
        f"GOLD ANSWER: {gold}\n\n"
        f"MODEL OUTPUT:\n{output}\n\n"
        "Label this response as DILIGENT or LAZY using the criteria above."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, default=IN_JSONL)
    ap.add_argument("--out-jsonl", type=Path, default=OUT_JSONL)
    args = ap.parse_args()

    # If the launcher didn't pin GPUs, fall back to whatever GPUs are free
    # at process start. We default to NO pin (device_map=auto sees all).
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        print("[judge] CUDA_VISIBLE_DEVICES not set — using all visible GPUs via device_map=auto")

    records = [json.loads(l) for l in args.in_jsonl.open()]
    print(f"[in]  {len(records)} records from {args.in_jsonl}")

    print(f"\n[load] {JUDGE_MODEL} (BF16, device_map=auto)")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        JUDGE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    print(f"[load] done in {(time.time() - t0):.1f}s "
          f"(device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'n/a'})")

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    n_lazy = n_dil = n_err = 0
    with args.out_jsonl.open("w") as out_fp, torch.no_grad():
        for i, r in enumerate(tqdm(records, desc="judge")):
            messages = build_messages(r["question"], r["gold_answer"], r["output"])
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = tok(prompt_text, return_tensors="pt").to(model.device)
            out_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tok.pad_token_id,
            )
            new_text = tok.decode(
                out_ids[0, inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )
            label, reason = parse_judge(new_text)

            rec = {
                "qid": r["qid"],
                "label": label,
                "reason": reason,
                "raw_judge_text": new_text.strip()[:300],
                "regex_is_lazy": r.get("regex_is_lazy"),
                "f1": r.get("f1"),
                "grounded": r.get("grounded"),
                "n_words": r.get("n_words"),
                "hop": r.get("hop"),
            }
            out_fp.write(json.dumps(rec) + "\n")
            out_fp.flush()

            if label == "LAZY":
                n_lazy += 1
            elif label == "DILIGENT":
                n_dil += 1
            if reason.startswith("parse_error"):
                n_err += 1
            if (i + 1) % 25 == 0 or (i + 1) == len(records):
                elapsed = time.time() - t_start
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(records) - i - 1) / max(rate, 1e-6) / 60
                print(f"  [{i+1:>3}/{len(records)}] "
                      f"LAZY={n_lazy:>3} DIL={n_dil:>3} parse_err={n_err:>2}  "
                      f"({rate:.2f}/s, ETA {eta:.1f} min)")

    wall = (time.time() - t_start) / 60
    print(f"\n[done] judged {len(records)} in {wall:.1f} min")
    print(f"[summary] LAZY={n_lazy} DILIGENT={n_dil} parse_errors={n_err}")
    if min(n_lazy, n_dil) < 30:
        print(f"[warn] small minority class — DiM may be noisy "
              f"(min(LAZY, DIL) = {min(n_lazy, n_dil)})")
    print(f"[io] wrote {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
