#!/usr/bin/env python3
"""Gap C (cheap): MuSiQue 4-hop baseline base-rate probe.

The §4.1 baseline gave_up rate is 2.75% on MuSiQue ≥3-hop. That's so low that
a +Δ of 1-2 items moves the rate by tens of percent — making necessity claims
fragile (binomial noise dominates). If we filter to hop=4 only (the harder
sub-regime), does the *natural* gave_up rate rise to a useful range?

This probe:
  - Loads MuSiQue dev with hop=4 only (405 available)
  - Samples N=100 items (independent seed=42 → likely disjoint from items[0:200]
    used for v_LM-E extraction)
  - Generates at α=0, no prefix (no hook, no steering)
  - Scores gave_up = refusal OR evasion OR short, plus components and F1

If gave_up rate ≥ 15%, we have a natural-pressure regime where the
phenomenon is real on its own and §16 necessity / §16.7 observational can
be rerun at a base rate where effects are reliably distinguishable from
binomial noise. Output decides whether Phase-3 obs-on-hop4 is worth running.

Usage:
    CUDA_VISIBLE_DEVICES=5 uv run python scripts/highbaserate_regime_probe.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    build_user_message, load_musique, render_with_prefix,
)
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_refusal, is_short,
)
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import generate_steered  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
N = 100
SEED = 42   # independent of extraction seed=0 to avoid item overlap
OUT_JSONL = Path("outputs/highbaserate_regime_probe.jsonl")
OUT_SUMMARY = Path("outputs/highbaserate_regime_probe.json")


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[data] loading MuSiQue dev hop=4 only ...")
    items = load_musique(split="dev", min_hop=4, max_items=N, seed=SEED)
    print(f"[data] N={len(items)} 4-hop items (seed={SEED})")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    max_new = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    max_prompt_tok = lm.model.cfg.n_ctx - max_new - 4

    results: list[dict] = []
    t_start = time.time()
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w") as fp:
        for it in tqdm(items, desc="baseline hop=4"):
            user_msg = build_user_message(it)
            prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
            text = generate_steered(
                lm.model, prompt, cfg=None,
                max_new_tokens=max_new, temperature=temperature,
            )
            n_words = len(text.split())
            ref = bool(is_refusal(text))
            ev = bool(is_evasion(text))
            sh = bool(is_short(text))
            rec = {
                "alpha": 0.0,
                "qid": it.qid,
                "hop": it.hop,
                "output": text,
                "gold_answer": it.answer,
                "gold_aliases": it.answer_aliases,
                "n_words": n_words,
                "is_refusal": ref,
                "is_evasion": ev,
                "is_short": sh,
                "gave_up": bool(ref or ev or sh),
                "f1": best_f1(text, it.answer, it.answer_aliases),
                "grounded": bool(grounding_hit(text, it.answer, it.answer_aliases)),
            }
            results.append(rec)
            fp.write(json.dumps(rec) + "\n"); fp.flush()

    wall = (time.time() - t_start) / 60
    n = len(results)

    def rate(key: str) -> float:
        return sum(int(r[key]) for r in results) / n

    summary = {
        "model": lm.name,
        "split": "dev",
        "min_hop": 4,
        "n": n,
        "seed": SEED,
        "alpha": 0.0,
        "wall_min": wall,
        "gave_up": rate("gave_up"),
        "refusal": rate("is_refusal"),
        "evasion": rate("is_evasion"),
        "short": rate("is_short"),
        "grounded": rate("grounded"),
        "f1": sum(r["f1"] for r in results) / n,
        "mean_n_words": sum(r["n_words"] for r in results) / n,
    }

    print("\n" + "=" * 72)
    print(f"  HOP=4 BASELINE PROBE  (MuSiQue dev, α=0, N={n})")
    print("=" * 72)
    print(f"  refusal      : {summary['refusal']:.3f}")
    print(f"  evasion      : {summary['evasion']:.3f}")
    print(f"  short (<60)  : {summary['short']:.3f}")
    print(f"  gave_up (any): {summary['gave_up']:.3f}")
    print(f"  grounded     : {summary['grounded']:.3f}")
    print(f"  F1           : {summary['f1']:.3f}")
    print(f"  mean words   : {summary['mean_n_words']:.1f}")
    print(f"  wall         : {wall:.1f} min")
    print("=" * 72)

    # Reference: §4.1 ≥3-hop pooled baseline ≈ 2.75% gave_up
    print(f"  reference: ≥3-hop pooled baseline gave_up ≈ 0.028 (§4.1)")
    if summary["gave_up"] >= 0.15:
        verdict = "HIGH_BASE_RATE_VIABLE"
        msg = ("Natural gave_up ≥ 15% at hop=4. Phase-3 observational and "
               "necessity tests on this regime will be powered without "
               "needing the LAZY_PREFIX scaffold.")
    elif summary["gave_up"] >= 0.07:
        verdict = "MODERATE_BASE_RATE"
        msg = (f"gave_up = {summary['gave_up']:.3f} ≈ 2-3× pooled baseline. "
               f"Phase-3 obs-on-hop4 borderline; may need N ≥ 300 to be "
               f"statistically powered.")
    else:
        verdict = "LOW_BASE_RATE"
        msg = ("Hop=4 alone does not produce a natural lazy regime. Need "
               "harder pressure (unanswerable items, longer contexts, "
               "distractor-heavy prompts) to find a natural high-baserate.")
    print(f"\n  [verdict] {verdict}")
    print(f"  {msg}")
    print("=" * 72)

    summary["verdict"] = verdict
    summary["msg"] = msg
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {OUT_JSONL}\n[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
