#!/usr/bin/env python3
"""Run the Qwen SER/DILIGENT judge on blinded causal-induction outputs."""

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

from judge_natural_outputs import JUDGE_MODEL, MAX_NEW_TOKENS, build_messages, parse_judge  # noqa: E402

DEFAULT_IN_JSONL = Path("outputs/qwen_blind_causal_natural_judge_input.jsonl")
DEFAULT_OUT_JSONL = Path("outputs/qwen_blind_causal_natural_labels.jsonl")


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    with path.open() as fp:
        for line in fp:
            if line.strip():
                done.add(json.loads(line)["blind_id"])
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=Path, default=DEFAULT_IN_JSONL)
    ap.add_argument("--out-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    records = [json.loads(l) for l in args.in_jsonl.open()]
    done = load_done(args.out_jsonl) if args.resume else set()
    todo = [r for r in records if r["blind_id"] not in done]
    print(f"[in] {len(records)} blinded records from {args.in_jsonl}")
    print(f"[resume] done={len(done)} todo={len(todo)}")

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

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    n_lazy = n_dil = n_err = 0
    t_start = time.time()
    with args.out_jsonl.open(mode) as out_fp, torch.no_grad():
        for i, r in enumerate(tqdm(todo, desc="qwen blind judge")):
            messages = build_messages(r["question"], r["gold_answer"], r["output"])
            prompt_text = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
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
                "blind_id": r["blind_id"],
                "label": label,
                "reason": reason,
                "raw_judge_text": new_text.strip()[:300],
            }) + "\n")
            out_fp.flush()

            if label == "LAZY":
                n_lazy += 1
            elif label == "DILIGENT":
                n_dil += 1
            if reason.startswith("parse_error"):
                n_err += 1
            if (i + 1) % 50 == 0 or (i + 1) == len(todo):
                elapsed = time.time() - t_start
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(todo) - i - 1) / max(rate, 1e-6) / 60
                print(f"  [{i+1:>4}/{len(todo)}] "
                      f"LAZY={n_lazy:>4} DIL={n_dil:>4} parse_err={n_err:>2} "
                      f"({rate:.2f}/s, ETA {eta:.1f} min)")

    print(f"\n[done] judged {len(todo)} new records in {(time.time() - t_start)/60:.1f} min")
    print(f"[io] wrote {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
