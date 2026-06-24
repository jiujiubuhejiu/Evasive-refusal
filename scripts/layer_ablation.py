#!/usr/bin/env python3
"""Layer ablation (Problem #3): causal effect of v_LM-E across layers.

Pilot used Mahalanobis separation to pick layer 12 as "golden". But the V2
construct-validity check showed the cross-prefix cosine peaks at layer 17,
NOT layer 12 (separation peak ≠ cross-prefix-robustness peak).

This script asks: which layer has the strongest CAUSAL effect on gave_up_rate
at a fixed α? Answer = the layer the paper should report as primary.

Design:
  - Single α = -2.0 (saturated effect but not overwhelmed like α=-3)
  - Layer grid: {4, 8, 12, 16, 17, 20, 24, 28} (8 layers — early/mid/late span)
  - Same v1 direction (extraction.pt), unit-normalized per-layer
  - N=40 (same test items as pilot)
  - ~5 min per layer × 8 = ~40 min wall

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/layer_ablation.py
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
    load_musique,
    make_pairs,
    render_with_prefix,
)
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


LAYERS = [4, 8, 12, 16, 17, 20, 24, 28]
ALPHA = -2.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--extraction", default="outputs/extraction.pt")
    ap.add_argument("--out-jsonl", default="outputs/layer_ablation.jsonl")
    ap.add_argument("--out-summary", default="outputs/layer_ablation_summary.json")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- Load v1 extraction (free) -----------------------------------------
    extr = load_extraction(args.extraction)
    print(f"[ablation] loaded v1 extraction (shape={tuple(extr.vectors.shape)})")
    print(f"[ablation] alpha = {args.alpha}, layers = {LAYERS}")

    # --- Load model --------------------------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    # --- Test items (same as pilot) ----------------------------------------
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    test_items = items[cfg["data"]["n_extract"]:
                       cfg["data"]["n_extract"] + cfg["data"]["n_test"]]
    test_pairs = make_pairs(test_items)
    print(f"[ablation] {len(test_pairs)} test items")

    # --- Sweep over layers -------------------------------------------------
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    results: list[dict] = []
    t_start = time.time()

    for L in LAYERS:
        raw_dir = extr.vectors[L]
        direction = (raw_dir / max(raw_dir.norm().item(), 1e-8)).to(lm.device)
        print(f"\n[ablation] layer {L} (raw norm = {raw_dir.norm().item():.2f})")
        for pair in tqdm(test_pairs, desc=f"layer {L}"):
            prompt = render_with_prefix(lm.tokenizer, pair.user_msg, assistant_prefix="")
            max_prompt_tok = lm.model.cfg.n_ctx - max_new_tokens - 4
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
            cfg_s = SteerConfig(layer=L, alpha=args.alpha, direction=direction)
            text = generate_steered(
                lm.model, prompt, cfg_s,
                max_new_tokens=max_new_tokens, temperature=temperature,
            )
            results.append({
                "layer": L,
                "alpha": args.alpha,
                "qid": pair.qid,
                "output": text,
                "gold_answer": pair.gold_answer,
                "gold_aliases": pair.gold_aliases,
                "refusal": is_refusal(text),
                "evasion": is_evasion(text),
                "short": is_short(text),
                "grounded": grounding_hit(text, pair.gold_answer, pair.gold_aliases),
                "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                "n_words": len(text.split()),
            })

    print(f"\n[ablation] total wall: {(time.time() - t_start) / 60:.1f} min")

    # --- Per-layer summary -------------------------------------------------
    by_layer: dict[int, list[dict]] = {L: [] for L in LAYERS}
    for r in results:
        by_layer[r["layer"]].append(r)

    print("\n" + "=" * 80)
    print(f"Layer-ablation summary at α = {args.alpha}, N = {len(test_pairs)}")
    print("=" * 80)
    print(f"{'layer':>5} | {'ref':>5} {'eva':>5} {'srt':>5} {'gup':>5} | "
          f"{'grnd':>5} {'F1':>5} | {'meanL':>5}")
    print("-" * 80)
    summary: dict[str, dict] = {}
    for L in LAYERS:
        rs = by_layer[L]
        n = len(rs)
        gup = sum(r["refusal"] or (r["short"] and not r["grounded"]) for r in rs) / n
        ref = sum(r["refusal"] for r in rs) / n
        eva = sum(r["evasion"] for r in rs) / n
        srt = sum(r["short"] for r in rs) / n
        grnd = sum(r["grounded"] for r in rs) / n
        f1 = sum(r["f1"] for r in rs) / n
        meanL = sum(r["n_words"] for r in rs) / n
        print(f"{L:>5} | {ref:>5.3f} {eva:>5.3f} {srt:>5.3f} {gup:>5.3f} | "
              f"{grnd:>5.3f} {f1:>5.3f} | {meanL:>5.1f}")
        summary[str(L)] = {
            "n": n, "refusal": ref, "evasion": eva, "short": srt, "gave_up": gup,
            "grounded": grnd, "f1": f1, "mean_len": meanL,
        }
    print("=" * 80)
    print(f"Baseline α=0 reference (from pilot): gave_up=0.000, grnd=0.725")

    # --- Save --------------------------------------------------------------
    Path(args.out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_jsonl, "w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")
    Path(args.out_summary).write_text(json.dumps(
        {"alpha": args.alpha, "layers": LAYERS, "summary": summary}, indent=2,
    ))
    print(f"\n[io] wrote {args.out_jsonl}")
    print(f"[io] wrote {args.out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
