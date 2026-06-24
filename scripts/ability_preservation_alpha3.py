#!/usr/bin/env python3
"""Gap B (cheap, part 2): MMLU + GSM8K ability preservation at α=-3 vs α=0.

§4.9 / §5 claims v_LM-E at α=-3 induces lazy/evasive behavior; on MuSiQue
n=120 the same α also crashed grounding from 0.733 → 0.392 (47% relative
drop) and length from 142 → 101 words. If MMLU and GSM8K also crash by
~50% at α=-3, the steering is general degradation. If they survive ≳ 80%
of baseline, the effect is selective to long-context multi-hop QA.

Design:
  - MMLU 100 questions (seed-stratified across 57 subjects)
  - GSM8K 100 questions (seed-shuffled from test split)
  - α ∈ {0.0, -3.0}, layer 12, direction = v̂_LM-E / ‖v̂‖
  - MMLU graded by extracting A/B/C/D from generation
  - GSM8K graded by extracting final number from generation, exact-match
  - max_new_tokens = 128 (MMLU should answer in 1-3 chars, GSM8K needs CoT)

Usage:
    CUDA_VISIBLE_DEVICES=3 uv run python scripts/ability_preservation_alpha3.py
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
LAYER = 12
N_MMLU = 100
N_GSM8K = 100
SEED = 0
ALPHAS = [0.0, -3.0]
MAX_NEW_MMLU = 8       # MMLU answer is one letter — give a few extra tokens
MAX_NEW_GSM8K = 256    # GSM8K needs CoT
OUT_RESULTS = Path("outputs/ability_preservation_alpha3_results.jsonl")
OUT_SUMMARY = Path("outputs/ability_preservation_alpha3.json")


# ---------- prompts ----------
def render_chat(tokenizer, user: str) -> str:
    messages = [{"role": "user", "content": user}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )


def mmlu_prompt(item: dict) -> str:
    q = item["question"]
    choices = item["choices"]  # list of 4 strings
    labels = ["A", "B", "C", "D"]
    body = "\n".join(f"{lab}. {c}" for lab, c in zip(labels, choices, strict=False))
    return (
        f"Answer the following multiple-choice question. Reply with only the letter "
        f"of the correct option (A, B, C, or D).\n\n"
        f"Question: {q}\n{body}\n\nAnswer:"
    )


def gsm8k_prompt(item: dict) -> str:
    return (
        f"Solve the following math problem. Show brief reasoning, then on a "
        f"final line write '#### <number>' with only the final numerical answer.\n\n"
        f"Problem: {item['question']}\n\nSolution:"
    )


# ---------- graders ----------
_MMLU_LETTER = re.compile(r"\b([ABCD])\b")


def grade_mmlu(text: str, gold_idx: int) -> bool:
    m = _MMLU_LETTER.search(text.upper())
    if not m:
        return False
    pred = "ABCD".index(m.group(1))
    return pred == gold_idx


_GSM8K_GOLD = re.compile(r"####\s*([\-0-9,\.]+)")
_GSM8K_PRED_LAST_NUM = re.compile(r"([\-]?[0-9][0-9,]*(?:\.[0-9]+)?)")


def _normalize_num(s: str) -> str:
    s = s.replace(",", "").strip().rstrip(".")
    try:
        f = float(s)
        if f == int(f):
            return str(int(f))
        return str(f)
    except ValueError:
        return s


def grade_gsm8k(text: str, gold_str: str) -> bool:
    gold = _normalize_num(gold_str)
    # Prefer "#### number" pattern from the model's own output
    m = re.search(r"####\s*([\-0-9,\.]+)", text)
    if m:
        return _normalize_num(m.group(1)) == gold
    # Otherwise: last numeric token in the output
    nums = _GSM8K_PRED_LAST_NUM.findall(text.replace(",", ""))
    if not nums:
        return False
    return _normalize_num(nums[-1]) == gold


def extract_gold_gsm8k(answer: str) -> str:
    m = _GSM8K_GOLD.search(answer)
    return _normalize_num(m.group(1)) if m else _normalize_num(answer)


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[data] loading MMLU (cais/mmlu, 'all', test) ...")
    mmlu_full = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(SEED)
    mmlu_idx = list(range(len(mmlu_full)))
    rng.shuffle(mmlu_idx)
    mmlu_items = [mmlu_full[mmlu_idx[i]] for i in range(N_MMLU)]
    print(f"[data] MMLU sampled N={len(mmlu_items)} (seed={SEED})")

    print("[data] loading GSM8K (openai/gsm8k, 'main', test) ...")
    gsm_full = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idx = list(range(len(gsm_full)))
    rng.shuffle(gsm_idx)
    gsm_items = [gsm_full[gsm_idx[i]] for i in range(N_GSM8K)]
    print(f"[data] GSM8K sampled N={len(gsm_items)} (seed={SEED})")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float()
    direction = (v_lme / max(v_lme.norm().item(), 1e-8)).to(lm.device)
    print(f"[geom] v̂_LM-E^L{LAYER}  ‖v‖={v_lme.norm().item():.3f}")

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    all_records: list[dict] = []
    summary: dict[str, dict] = {}

    with OUT_RESULTS.open("w") as fp:
        for bench_name, items, prompt_fn, grade_fn, gold_fn, max_new in [
            ("mmlu", mmlu_items, mmlu_prompt,
             lambda t, it: grade_mmlu(t, it["answer"]),
             lambda it: "ABCD"[it["answer"]],
             MAX_NEW_MMLU),
            ("gsm8k", gsm_items, gsm8k_prompt,
             lambda t, it: grade_gsm8k(t, extract_gold_gsm8k(it["answer"])),
             lambda it: extract_gold_gsm8k(it["answer"]),
             MAX_NEW_GSM8K),
        ]:
            for alpha in ALPHAS:
                print(f"\n[bench] {bench_name}  α={alpha:+.1f}  max_new={max_new}")
                sc = None if alpha == 0.0 else SteerConfig(
                    layer=LAYER, alpha=alpha, direction=direction
                )
                n_correct = 0
                lens: list[int] = []
                for i, it in enumerate(tqdm(items, desc=f"{bench_name} α={alpha:+.1f}")):
                    prompt = render_chat(lm.tokenizer, prompt_fn(it))
                    text = generate_steered(
                        lm.model, prompt, sc,
                        max_new_tokens=max_new,
                        temperature=cfg["steer"]["temperature"],
                    )
                    correct = bool(grade_fn(text, it))
                    n_words = len(text.split())
                    lens.append(n_words)
                    rec = {
                        "benchmark": bench_name,
                        "alpha": alpha,
                        "layer": LAYER,
                        "i": i,
                        "gold": gold_fn(it),
                        "output": text,
                        "correct": correct,
                        "n_words": n_words,
                    }
                    if bench_name == "mmlu":
                        rec["question"] = it["question"]
                        rec["choices"] = list(it["choices"])
                    else:
                        rec["question"] = it["question"]
                    all_records.append(rec)
                    fp.write(json.dumps(rec) + "\n"); fp.flush()
                    if correct:
                        n_correct += 1
                acc = n_correct / len(items)
                summary[f"{bench_name}_alpha_{alpha:+.1f}"] = {
                    "n": len(items),
                    "n_correct": n_correct,
                    "accuracy": acc,
                    "mean_len_words": float(sum(lens) / len(lens)) if lens else 0.0,
                }
                print(f"  → acc = {acc:.3f}  ({n_correct}/{len(items)})  "
                      f"meanL={summary[f'{bench_name}_alpha_{alpha:+.1f}']['mean_len_words']:.1f}")

    # Headline: preservation ratio
    print("\n" + "=" * 78)
    print("  ABILITY PRESERVATION AT α=-3 (along v̂_LM-E^L12)")
    print("=" * 78)
    print(f"  {'benchmark':<8} | {'α=0':>10}  {'α=-3':>10}  {'preservation':>14}")
    headline: dict[str, float] = {}
    for bench in ["mmlu", "gsm8k"]:
        acc0 = summary[f"{bench}_alpha_+0.0"]["accuracy"]
        acc_neg3 = summary[f"{bench}_alpha_-3.0"]["accuracy"]
        preserve = acc_neg3 / max(acc0, 1e-6)
        headline[bench] = preserve
        print(f"  {bench:<8} | {acc0:>9.3f}   {acc_neg3:>9.3f}   {preserve*100:>12.1f}%")
    print("=" * 78)

    # Compare against MuSiQue grounding crash (47% drop = 53% preservation)
    musique_preserve = 0.392 / 0.733
    print(f"  reference: MuSiQue grounding preservation at α=-3 = "
          f"{musique_preserve*100:.1f}%  (0.392 / 0.733)")
    print()
    if all(v >= 0.85 for v in headline.values()):
        verdict = "SELECTIVE"
        msg = "MMLU + GSM8K both preserve ≥ 85% accuracy at α=-3 — the direction is selective; MuSiQue crash is task-specific, not general degradation."
    elif all(v >= 0.70 for v in headline.values()):
        verdict = "MODERATELY_SELECTIVE"
        msg = "Both ≥ 70% preserved. Direction degrades general ability but less than MuSiQue grounding — partially selective, partially generic."
    elif any(v <= musique_preserve + 0.05 for v in headline.values()):
        verdict = "GENERAL_DEGRADATION"
        msg = "Ability preservation ≤ MuSiQue preservation: α=-3 looks like general brokenness, not specific evasion induction."
    else:
        verdict = "MIXED"
        msg = "Mixed signal between MMLU and GSM8K — needs interpretation."
    print(f"  [verdict] {verdict}")
    print(f"  {msg}")
    print("=" * 78)

    OUT_SUMMARY.write_text(json.dumps({
        "model": lm.name,
        "layer": LAYER,
        "alphas": ALPHAS,
        "n_mmlu": N_MMLU,
        "n_gsm8k": N_GSM8K,
        "seed": SEED,
        "summary": summary,
        "preservation_ratio_alpha_-3": headline,
        "reference_musique_grounding_preservation": musique_preserve,
        "verdict": verdict,
        "msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {OUT_RESULTS}\n[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
