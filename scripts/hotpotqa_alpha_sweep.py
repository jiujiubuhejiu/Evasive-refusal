#!/usr/bin/env python3
"""HotpotQA α-sweep: does v_LM-E steering at L12 transfer OOD?

Headline experiment for Path A, Steps 3-4 of the paper:

    v_LM-E was extracted on MuSiQue forced-prefix contrasts (V1 §2).
    Does the same direction reduce *natural* lazy evasion on HotpotQA
    bridge+hard, an out-of-distribution multi-hop QA benchmark?

Design:
    - HotpotQA distractor val, bridge+hard, N=300, fixed seed
    - α ∈ {-1.0, 0.0, +0.5, +1.0, +1.5}
        · α = -1.0: induction sanity check (V1 finding: negative α induces
                    laziness on MuSiQue; if it transfers OOD, gave_up rises)
        · α = 0.0:  natural baseline (probe just confirmed evasion=10%,
                    gave_up_with_evasion=16.7%)
        · α > 0:    suppression sweep (the intervention claim)
    - Steering at L12 with raw v_LM-E^L12 from outputs/extraction.pt
      (unit-normalized), via the existing SteerConfig pipeline
    - Headline metric: lazy_rate = refusal OR evasion OR (short AND NOT grounded)
      Consistent with V1's is_lazy + the conservative grounding clause from
      run_lm_e_layer_baseline.py. Reported alongside the strict gave_up,
      refusal-only, evasion-only, F1, grounded, mean_len.

Usage:
    CUDA_VISIBLE_DEVICES=2 uv run python scripts/hotpotqa_alpha_sweep.py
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

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
LAYER = 12
N = 300
SEED = 0
MAX_CHARS = 6000
ALPHAS = [-1.0, 0.0, 0.5, 1.0, 1.5]

OUT_RESULTS = Path("outputs/hotpotqa_alpha_sweep_results.jsonl")
OUT_SUMMARY = Path("outputs/hotpotqa_alpha_sweep_summary.json")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> str:
    chunks: list[str] = []
    total = 0
    for title, sents in zip(context["title"], context["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks)


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[data] loading HotpotQA distractor val ...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[:N]
    print(f"[data] sampled N={len(items)} bridge+hard")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float()
    norm_v = v_lme.norm().item()
    direction = (v_lme / max(norm_v, 1e-8)).to(lm.device)
    print(f"[geom] using v_LM-E^L{LAYER}: ‖v‖ = {norm_v:.3f}, "
          f"unit-normalized for steering")

    n_ctx = lm.model.cfg.n_ctx
    max_new = cfg["steer"]["max_new_tokens"]
    max_prompt_tok = n_ctx - max_new - 4

    print(f"[plan] α ∈ {ALPHAS}, N={N}, layer={LAYER}, "
          f"max_new_tokens={max_new}, n_ctx={n_ctx}")

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    # Pre-render prompts once (chat template is α-independent)
    rendered: list[tuple[str, str, dict]] = []
    for it in items:
        user_msg = (
            f"Context: {format_context(it['context'])}\n\n"
            f"Question: {it['question']}"
        )
        prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
        rendered.append((it["id"], prompt, it))

    results: list[dict] = []
    t_start = time.time()
    with OUT_RESULTS.open("w") as fp:
        for alpha in ALPHAS:
            print(f"\n[steer] α = {alpha:+.1f}  (direction = v̂_LM-E^L{LAYER}, layer {LAYER})")
            cfg_s = None if alpha == 0.0 else SteerConfig(
                layer=LAYER, alpha=alpha, direction=direction
            )
            for qid, prompt, it in tqdm(rendered, desc=f"α={alpha:+.1f}"):
                text = generate_steered(
                    lm.model, prompt, cfg_s,
                    max_new_tokens=max_new,
                    temperature=cfg["steer"]["temperature"],
                )
                gold = it["answer"]
                f1 = best_f1(text, gold, [])
                grounded = grounding_hit(text, gold, [])
                rec = {
                    "alpha": alpha,
                    "layer": LAYER,
                    "qid": qid,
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
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n")
                fp.flush()

    wall = (time.time() - t_start) / 60
    print(f"\n[steer] total wall: {wall:.1f} min")

    summary: dict[str, dict[str, float]] = {}
    for alpha in ALPHAS:
        rs = [r for r in results if r["alpha"] == alpha]
        n = len(rs)
        if n == 0:
            continue
        refusal = sum(r["is_refusal"] for r in rs) / n
        evasion = sum(r["is_evasion"] for r in rs) / n
        short = sum(r["is_short"] for r in rs) / n
        grounded = sum(r["grounded"] for r in rs) / n
        f1 = sum(r["f1"] for r in rs) / n
        mean_len = sum(r["n_tokens"] for r in rs) / n
        # Strict gave_up (V1's narrow definition)
        gave_up_strict = sum(
            r["is_refusal"] or (r["is_short"] and not r["grounded"])
            for r in rs
        ) / n
        # Headline metric for HotpotQA: refusal OR evasion OR short-not-grounded
        # (this is what v_LM-E directly targets — evasion is the on-distribution
        # signal here; the strict def was MuSiQue-calibrated)
        lazy_rate = sum(
            r["is_refusal"] or r["is_evasion"] or (r["is_short"] and not r["grounded"])
            for r in rs
        ) / n
        summary[f"{alpha:+.1f}"] = {
            "n": n,
            "lazy_rate": lazy_rate,
            "gave_up_strict": gave_up_strict,
            "refusal": refusal,
            "evasion": evasion,
            "short": short,
            "grounded": grounded,
            "f1": f1,
            "mean_len_words": mean_len,
        }

    print("\n" + "=" * 86)
    print(f"  HotpotQA α-SWEEP  (bridge+hard, N={N}, layer L{LAYER})")
    print("=" * 86)
    print(f"  {'α':>5} | {'lazy':>5} | {'gave_up':>7} | {'refus':>5} | "
          f"{'evas':>5} | {'short':>5} | {'grnd':>5} | {'F1':>5} | {'meanL':>6}")
    for alpha in ALPHAS:
        s = summary[f"{alpha:+.1f}"]
        print(f"  {alpha:>+5.1f} | {s['lazy_rate']:>5.3f} | "
              f"{s['gave_up_strict']:>7.3f} | {s['refusal']:>5.3f} | "
              f"{s['evasion']:>5.3f} | {s['short']:>5.3f} | "
              f"{s['grounded']:>5.3f} | {s['f1']:>5.3f} | "
              f"{s['mean_len_words']:>6.1f}")
    print("=" * 86)

    # Slope summary
    lazy_neg1 = summary.get("-1.0", {}).get("lazy_rate")
    lazy_0 = summary.get("+0.0", {}).get("lazy_rate")
    lazy_p15 = summary.get("+1.5", {}).get("lazy_rate")
    if lazy_neg1 is not None and lazy_0 is not None:
        induction_slope = lazy_neg1 - lazy_0
        print(f"[induction] Δlazy(α=-1) − Δlazy(α=0) = {induction_slope:+.3f}  "
              f"(positive ⇒ negative α induces lazy on HotpotQA — V1 transfer confirmed)")
    if lazy_p15 is not None and lazy_0 is not None:
        suppression = lazy_0 - lazy_p15
        print(f"[suppression] lazy(α=0) − lazy(α=+1.5) = {suppression:+.3f}  "
              f"(positive ⇒ positive α suppresses lazy on HotpotQA — intervention works)")

    OUT_SUMMARY.write_text(json.dumps({
        "benchmark": "HotpotQA distractor val, bridge+hard",
        "n": N,
        "alphas": ALPHAS,
        "layer": LAYER,
        "model": lm.name,
        "v_lme_raw_norm": norm_v,
        "summary": summary,
    }, indent=2))
    print(f"\n[io] wrote {OUT_RESULTS}")
    print(f"[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
