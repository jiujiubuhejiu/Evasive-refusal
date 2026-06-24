#!/usr/bin/env python3
"""Step 0 — N=400 baseline pool generation (α=0 only, no steering).

Phase-2 launches three lines of evidence (necessity ablation, observational
de-confounding at human scale, v_SHALLOWNESS dose-response) that all need a
*shared, sufficiently large* α=0 baseline pool. Reusing the existing N=120 is
underpowered for the 2.6%-band fake-engagement detection at α=+3, so we expand
to N=400 in a single clean run.

Design choices:
  - Range: items[200:600] (skip the N=200 train pairs used for v_LM-E extraction
    so the baseline pool is held-out — matches the convention of the pilot's
    items[200:240] and the N=120 expansion's items[200:320]).
  - α=0, no steering hook (matches `cfg_s = None` branch in run_lm_e.py).
  - max_new_tokens / temperature from configs/lm_e.yaml (256 / 0.0, identical to
    pilot so positions are directly comparable to existing α=0 rows).
  - Score now: F1, grounded, n_tokens, is_lazy (cheap CPU regex/F1 — adds <1s
    per item; downstream LLM-judge can rescore from `output` later).

Wall-time estimate: ~50 min on one Quadro RTX 6000 (24 GB) for Llama-3.1-8B
BF16 generating 256 new tokens × 400 prompts.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/run_baseline_n400.py
"""

from __future__ import annotations

import argparse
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
    load_musique, make_pairs, render_with_prefix,
)
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import generate_steered  # noqa: E402


N_BASELINE = 400


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--out", default="outputs/lm_e_baseline_n400.jsonl")
    ap.add_argument("--summary", default="outputs/lm_e_baseline_n400_summary.json")
    ap.add_argument("--n", type=int, default=N_BASELINE)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    n_extract = cfg["data"]["n_extract"]   # 200, train pairs to skip

    # --- Load model --------------------------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    # --- Load items[200:200+N] --------------------------------------------
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + args.n,
        seed=cfg["seed"],
    )
    print(f"[base] loaded {len(items)} total items")
    if len(items) < n_extract + args.n:
        print(f"[warn] only {len(items)} items available — using "
              f"items[{n_extract}:{len(items)}] = {len(items) - n_extract} items")
    test_items = items[n_extract : n_extract + args.n]
    pairs = make_pairs(test_items)
    print(f"[base] generating α=0 baselines for {len(pairs)} items "
          f"(hops: {sorted({it.hop for it in test_items})})")

    # --- Generate ----------------------------------------------------------
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    results: list[dict] = []
    t_start = time.time()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Stream-write so we can recover partial progress if interrupted.
    with out_path.open("w") as fp:
        for pair in tqdm(pairs, desc="baseline α=0"):
            prompt = render_with_prefix(lm.tokenizer, pair.user_msg,
                                        assistant_prefix="")
            max_prompt_tok = lm.model.cfg.n_ctx - max_new_tokens - 4
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
            # α=0 → no steering hook.
            text = generate_steered(
                lm.model, prompt, cfg=None,
                max_new_tokens=max_new_tokens, temperature=temperature,
            )
            rec = {
                "alpha": 0.0,
                "qid": pair.qid,
                "output": text,
                "gold_answer": pair.gold_answer,
                "gold_aliases": pair.gold_aliases,
                "is_lazy": is_lazy(text),
                "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                "grounded": grounding_hit(text, pair.gold_answer, pair.gold_aliases),
                "n_tokens": len(text.split()),
            }
            results.append(rec)
            fp.write(json.dumps(rec) + "\n")
            fp.flush()

    wall_min = (time.time() - t_start) / 60
    print(f"\n[base] generated {len(results)} rows in {wall_min:.1f} min")

    # --- Summary -----------------------------------------------------------
    n = len(results)
    lazy_rate = sum(r["is_lazy"] for r in results) / n
    f1 = sum(r["f1"] for r in results) / n
    grnd = sum(r["grounded"] for r in results) / n
    mean_len = sum(r["n_tokens"] for r in results) / n
    summary = {
        "n": n,
        "alpha": 0.0,
        "lazy_rate": lazy_rate,
        "f1": f1,
        "grounding_rate": grnd,
        "mean_len_words": mean_len,
        "wall_min": wall_min,
        "model": lm.name,
        "item_range": f"items[{n_extract}:{n_extract + n}]",
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 60)
    print(f"  BASELINE N={n} SUMMARY (α=0)")
    print("=" * 60)
    print(f"  lazy_rate     : {lazy_rate:.3f}")
    print(f"  F1            : {f1:.3f}")
    print(f"  grounding_rate: {grnd:.3f}")
    print(f"  mean_len_words: {mean_len:.1f}")
    print(f"  wall time     : {wall_min:.1f} min")
    print("=" * 60)
    print(f"\n[ref] pilot α=0 (N=120) grnd≈0.725 — this run should be in that ballpark.")
    print(f"\n[io] wrote {out_path}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
