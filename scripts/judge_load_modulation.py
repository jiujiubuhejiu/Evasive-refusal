#!/usr/bin/env python3
"""②b stage 2: Qwen behavioral judging of the load-modulation generations.

Identical judge to scripts/judge_natural_outputs.py (same model, same
JUDGE_SYSTEM behavioral criteria, same parser) — only the I/O paths and the
carried-through metadata (hop, k, truncated_budget) differ. Keeping the
judge byte-identical means the LAZY/DILIGENT decision boundary is the same
one that defined the natural protocol's labels.

Usage:
    CUDA_VISIBLE_DEVICES=7,2 uv run python scripts/judge_load_modulation.py
    (14B bf16 needs ~30 GB -> device_map="auto" shards across both cards)

Output: outputs/load_modulation_labels.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from judge_natural_outputs import (  # noqa: E402  (same judge, verbatim)
    JUDGE_MODEL,
    MAX_NEW_TOKENS,
    build_messages,
    parse_judge,
)

DEFAULT_IN_JSONL = Path("outputs/load_modulation_outputs.jsonl")
DEFAULT_OUT_JSONL = Path("outputs/load_modulation_labels.jsonl")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    args = ap.parse_args()
    in_jsonl = args.in_jsonl
    out_jsonl = args.out_jsonl

    records = [json.loads(l) for l in in_jsonl.open()]
    print(f"[in]  {len(records)} records from {in_jsonl}")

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
    print(f"[load] done in {(time.time() - t0):.1f}s")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    n_lazy = n_dil = n_err = 0
    with out_jsonl.open("w") as out_fp, torch.no_grad():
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

            out_fp.write(json.dumps({
                "qid": r["qid"],
                "hop": r["hop"],
                "k": r["k"],
                "label": label,
                "reason": reason,
                "raw_judge_text": new_text.strip()[:300],
                "truncated_budget": r.get("truncated_budget"),
                "regex_is_lazy": r.get("regex_is_lazy"),
                "f1": r.get("f1"),
                "grounded": r.get("grounded"),
                "n_words": r.get("n_words"),
            }) + "\n")
            out_fp.flush()

            if label == "LAZY":
                n_lazy += 1
            elif label == "DILIGENT":
                n_dil += 1
            if reason.startswith("parse_error"):
                n_err += 1
            if (i + 1) % 50 == 0 or (i + 1) == len(records):
                elapsed = time.time() - t_start
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(records) - i - 1) / max(rate, 1e-6) / 60
                print(f"  [{i+1:>3}/{len(records)}] "
                      f"LAZY={n_lazy:>3} DIL={n_dil:>3} parse_err={n_err:>2}  "
                      f"({rate:.2f}/s, ETA {eta:.1f} min)")

    wall = (time.time() - t_start) / 60
    print(f"\n[done] judged {len(records)} in {wall:.1f} min")
    print(f"[summary] LAZY={n_lazy} DILIGENT={n_dil} parse_errors={n_err}")
    print(f"[io] wrote {out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
