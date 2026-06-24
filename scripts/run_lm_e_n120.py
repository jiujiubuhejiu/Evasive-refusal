#!/usr/bin/env python3
"""Expand N_test from 40 to 120 (Problem #2: statistical power).

Strategy: the deterministic seeded shuffle gives items[200:240] (existing pilot
test set) and items[240:320] (new). Generate outputs for the NEW 80 items at
the 7-point α grid {-3,-2,-1,0,1,2,3}, then merge with existing rows to get
effective N=120 per α.

The pilot's α=±0.5 are dropped here (their effect is within noise at N=40 —
not worth re-running). For final reporting, use the 7-point grid.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/run_lm_e_n120.py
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
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


# 7-point grid (drops ±0.5 vs pilot to save wall time).
ALPHAS = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
N_TEST_EXPANDED = 120
GOLDEN_LAYER = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--extraction", default="outputs/extraction.pt")
    ap.add_argument("--out", default="outputs/lm_e_n120_new.jsonl",
                    help="JSONL of NEW items[240:320] generations (to be merged later)")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- Load v1 extraction ------------------------------------------------
    extr = load_extraction(args.extraction)
    raw_dir = extr.vectors[args.layer]
    print(f"[n120] using layer {args.layer}, raw norm = {raw_dir.norm().item():.2f}")

    # --- Load model --------------------------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    direction = (raw_dir / max(raw_dir.norm().item(), 1e-8)).to(lm.device)

    # --- Load 320 items, take items[240:320] as the NEW 80 ----------------
    n_extract = cfg["data"]["n_extract"]  # 200
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + N_TEST_EXPANDED,  # 320
        seed=cfg["seed"],
    )
    print(f"[n120] loaded {len(items)} items total")
    if len(items) < n_extract + N_TEST_EXPANDED:
        print(f"[warn] only {len(items)} items available "
              f"(< {n_extract + N_TEST_EXPANDED} requested)")
    new_test_items = items[n_extract + 40 : n_extract + N_TEST_EXPANDED]
    print(f"[n120] generating for items[{n_extract + 40}:{n_extract + N_TEST_EXPANDED}] "
          f"= {len(new_test_items)} NEW items")
    new_pairs = make_pairs(new_test_items)

    # --- Sweep -------------------------------------------------------------
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    results: list[dict] = []
    t_start = time.time()

    for alpha in ALPHAS:
        print(f"\n[n120] alpha = {alpha}")
        for pair in tqdm(new_pairs, desc=f"gen α={alpha}"):
            prompt = render_with_prefix(lm.tokenizer, pair.user_msg, assistant_prefix="")
            max_prompt_tok = lm.model.cfg.n_ctx - max_new_tokens - 4
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
            cfg_s = None if alpha == 0.0 else SteerConfig(
                layer=args.layer, alpha=alpha, direction=direction
            )
            text = generate_steered(
                lm.model, prompt, cfg_s,
                max_new_tokens=max_new_tokens, temperature=temperature,
            )
            results.append({
                "alpha": alpha,
                "qid": pair.qid,
                "output": text,
                "gold_answer": pair.gold_answer,
                "gold_aliases": pair.gold_aliases,
                "is_lazy": is_lazy(text),
                "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                "grounded": grounding_hit(text, pair.gold_answer, pair.gold_aliases),
                "n_tokens": len(text.split()),
            })

    print(f"\n[n120] total wall: {(time.time() - t_start) / 60:.1f} min")

    # --- Save NEW rows; merge step done by separate scoring pass ------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")
    print(f"[io] wrote {out_path}")
    print(f"\n[next] Merge + rescore:")
    print(f"  uv run python scripts/merge_n120.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
