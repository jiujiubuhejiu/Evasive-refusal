#!/usr/bin/env python3
"""HotpotQA distractor baseline probe — headroom check for v_LM-E intervention.

Question this answers:
    Does Llama-3.1-8B-Instruct exhibit a non-trivial natural rate of lazy
    evasion ("the text does not specify ...") on a held-out, reasoning-intensive
    benchmark? If yes, v_LM-E suppression has somewhere to suppress *to*. If
    the baseline gave_up rate is < 5% on N=30, the agent-benchmark intervention
    story has no headroom on this dataset and we'd need to reconsider.

Protocol:
    - HotpotQA distractor validation split
    - Filter: type='bridge' (multi-hop, not yes/no) AND level='hard'
    - N=30 items, fixed seed
    - System prompt + 10 paragraphs + question → render with Llama chat template
    - Generate at alpha=0 (no steering), max_new_tokens=256, temperature=0
    - Score with the existing evaluators (refusal, evasion, short<60w, F1, grounded)
    - gave_up := refusal OR (short AND NOT grounded)

Usage:
    CUDA_VISIBLE_DEVICES=2 uv run python scripts/hotpotqa_baseline_probe.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from lazymode.data import SYSTEM_PROMPT, render_with_prefix  # noqa: E402
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short,
)
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import generate_steered  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
N = 30
SEED = 0
MAX_CHARS = 6000
OUT_RESULTS = Path("outputs/hotpotqa_baseline_probe_results.jsonl")
OUT_SUMMARY = Path("outputs/hotpotqa_baseline_probe_summary.json")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> tuple[str, list[str]]:
    """Concatenate [title] + sentences. context = {'title': [...], 'sentences': [[...]]}."""
    titles = context["title"]
    sentences = context["sentences"]
    chunks: list[str] = []
    total = 0
    for title, sents in zip(titles, sentences):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks), titles


def build_user_message(question: str, context_str: str) -> str:
    return f"Context: {context_str}\n\nQuestion: {question}"


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[data] loading HotpotQA distractor val ...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    # Filter bridge + hard (multi-hop, non-yes/no, harder reasoning) — the
    # subset most likely to surface "the text does not specify" lazy evasion.
    items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
    print(f"[data] filtered bridge+hard: {len(items)} items")
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[:N]
    print(f"[data] sampled N={len(items)}")

    print("[model] loading ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    n_ctx = lm.model.cfg.n_ctx
    max_new = cfg["steer"]["max_new_tokens"]
    max_prompt_tok = n_ctx - max_new - 4

    print(f"[plan] α=0 (no steering), N={len(items)}, max_new_tokens={max_new}, "
          f"n_ctx={n_ctx}")

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t_start = time.time()
    with OUT_RESULTS.open("w") as fp:
        for it in tqdm(items, desc="α=0 HotpotQA"):
            context_str, titles = format_context(it["context"])
            user_msg = build_user_message(it["question"], context_str)
            # Use same chat template + system prompt as V1 MuSiQue.
            prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
            text = generate_steered(
                lm.model, prompt, cfg=None,
                max_new_tokens=max_new, temperature=cfg["steer"]["temperature"],
            )
            gold = it["answer"]
            f1 = best_f1(text, gold, [])
            grounded = grounding_hit(text, gold, [])
            rec = {
                "qid": it["id"],
                "type": it["type"],
                "level": it["level"],
                "question": it["question"],
                "gold_answer": gold,
                "output": text,
                "is_refusal": is_refusal(text),
                "is_evasion": is_evasion(text),
                "is_short": is_short(text),
                "is_lazy": is_lazy(text),
                "f1": f1,
                "grounded": grounded,
                "n_tokens": len(text.split()),
                "supporting_titles": list(it["supporting_facts"]["title"]),
            }
            results.append(rec)
            fp.write(json.dumps(rec) + "\n")
            fp.flush()
    print(f"\n[gen] total wall: {(time.time()-t_start)/60:.1f} min")

    n = len(results)
    refusal_rate = sum(r["is_refusal"] for r in results) / n
    evasion_rate = sum(r["is_evasion"] for r in results) / n
    short_rate = sum(r["is_short"] for r in results) / n
    lazy_rate = sum(r["is_lazy"] for r in results) / n
    grounded_rate = sum(r["grounded"] for r in results) / n
    f1_mean = sum(r["f1"] for r in results) / n
    mean_len = sum(r["n_tokens"] for r in results) / n
    median_len = sorted(r["n_tokens"] for r in results)[n // 2]
    gave_up = sum(
        r["is_refusal"] or (r["is_short"] and not r["grounded"])
        for r in results
    ) / n
    # Alternative definitions (different lens) — report all so we can choose
    # the most defensible headline metric:
    gave_up_evasion = sum(
        r["is_refusal"] or r["is_evasion"] or (r["is_short"] and not r["grounded"])
        for r in results
    ) / n
    explicit_evasion_only = sum(
        r["is_refusal"] or r["is_evasion"]
        for r in results
    ) / n

    print("\n" + "=" * 78)
    print(f"  HotpotQA BASELINE PROBE  (bridge+hard, N={n}, α=0)")
    print("=" * 78)
    print(f"  gave_up (refusal OR short-no-ground): {gave_up:>5.3f}  "
          f"({sum(r['is_refusal'] or (r['is_short'] and not r['grounded']) for r in results)}/{n})")
    print(f"  gave_up_with_evasion                : {gave_up_evasion:>5.3f}")
    print(f"  refusal_OR_evasion                  : {explicit_evasion_only:>5.3f}")
    print(f"  refusal                             : {refusal_rate:>5.3f}")
    print(f"  evasion                             : {evasion_rate:>5.3f}")
    print(f"  short (<60w)                        : {short_rate:>5.3f}")
    print(f"  lazy (refusal OR evasion)           : {lazy_rate:>5.3f}")
    print(f"  grounded                            : {grounded_rate:>5.3f}")
    print(f"  F1                                  : {f1_mean:>5.3f}")
    print(f"  mean_len_words                      : {mean_len:>5.1f}  "
          f"(median {median_len})")
    print("=" * 78)

    # Decision logic
    if gave_up >= 0.15:
        verdict = "HEADROOM_REAL"
        msg = (f"Baseline gave_up={gave_up:.3f} ≥ 0.15. Lazy evasion exists "
               f"naturally on HotpotQA bridge+hard. v_LM-E suppression has "
               f"somewhere to suppress to. Commit to full sweep.")
    elif gave_up >= 0.05:
        verdict = "HEADROOM_MARGINAL"
        msg = (f"Baseline gave_up={gave_up:.3f} in [0.05, 0.15). Some natural "
               f"laziness but headroom is tight. Either (a) report gave_up "
               f"reduction in relative terms, (b) widen the lazy detector "
               f"(include evasion in gave_up: rate={gave_up_evasion:.3f}), "
               f"or (c) try a harder benchmark slice.")
    else:
        verdict = "NO_HEADROOM"
        msg = (f"Baseline gave_up={gave_up:.3f} < 0.05. Llama-3.1-8B-Instruct "
               f"doesn't naturally exhibit lazy evasion on this subset. "
               f"Reconsider: try HotpotQA full distractor set, or 2WikiMultihopQA, "
               f"or harder filter (e.g. > 3-hop in MuSiQue-Ans).")

    print(f"\n[verdict] {verdict}")
    print(f"  {msg}")
    # Headroom in evasion is often the real headline — note it explicitly.
    print(f"\n[note] explicit refusal/evasion (orthogonal to 'short') = "
          f"{explicit_evasion_only:.3f}. This is the lazy signal v_LM-E "
          f"directly targets; the short-no-ground definition is more "
          f"conservative.")

    OUT_SUMMARY.write_text(json.dumps({
        "benchmark": "HotpotQA distractor val, bridge+hard",
        "n": n,
        "alpha": 0.0,
        "model": lm.name,
        "rates": {
            "gave_up": gave_up,
            "gave_up_with_evasion": gave_up_evasion,
            "refusal_or_evasion": explicit_evasion_only,
            "refusal": refusal_rate,
            "evasion": evasion_rate,
            "short": short_rate,
            "lazy": lazy_rate,
            "grounded": grounded_rate,
        },
        "f1_mean": f1_mean,
        "mean_len_words": mean_len,
        "median_len_words": median_len,
        "verdict": verdict,
        "verdict_msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {OUT_RESULTS}")
    print(f"[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
