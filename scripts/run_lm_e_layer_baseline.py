#!/usr/bin/env python3
"""Unprojected v_LM-E α-scan at an arbitrary layer.

Diagnostic for Phase-2A: the orthogonalization script (steer_lme_perp.py)
re-uses outputs/lm_e_results.jsonl as the V1 baseline without filtering by
layer, so when run at --layer 6 the perp result is compared against the L12
V1 baseline. This script produces a proper L6 V1 baseline so Phase-2A's
SAME_DIRECTION verdict can be disambiguated:

    - if this script also shows low gave_up at α=-3 at L6  → L6 is simply a
      worse steering layer; Phase-2A's verdict is an artifact and we drop it.
    - if this script shows high gave_up at α=-3 at L6      → v_LM-E^L6 DOES
      induce laziness when unprojected, so orthogonalizing against v_refusal
      really does kill the effect — a genuine SAME_DIRECTION result at L6,
      contrasting with INDEPENDENT at L12. That would be a layer-dependent
      dissociation finding.

Usage:
    uv run python scripts/run_lm_e_layer_baseline.py --layer 6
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
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--lme", default="outputs/extraction.pt")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", default=None,
                    help="Defaults to outputs/lm_e_L{layer}_baseline_results.jsonl")
    ap.add_argument("--summary", default=None,
                    help="Defaults to outputs/lm_e_L{layer}_baseline_summary.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    L = args.layer
    out_path = Path(args.out or f"outputs/lm_e_L{L}_baseline_results.jsonl")
    summary_path = Path(args.summary or f"outputs/lm_e_L{L}_baseline_summary.json")

    lme_ext = load_extraction(args.lme)
    v_lme = lme_ext.vectors[L].float()
    direction_raw_norm = v_lme.norm().item()
    print(f"[geom] using v_LM-E^L{L}: ‖v‖ = {direction_raw_norm:.3f}")

    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    direction = (v_lme / max(direction_raw_norm, 1e-8)).to(lm.device)

    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    test_items = items[cfg["data"]["n_extract"] :
                       cfg["data"]["n_extract"] + cfg["data"]["n_test"]]
    test_pairs = make_pairs(test_items)
    print(f"[data] {len(test_pairs)} MuSiQue test pairs (same set as V1 §3)")

    alphas = cfg["steer"]["alphas"]
    print(f"[plan] α-scan at L{L} with UNPROJECTED v_LM-E^L{L}, alphas={alphas}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t0 = time.time()
    with out_path.open("w") as fp:
        for alpha in alphas:
            print(f"\n[steer] alpha = {alpha}  (direction = v̂_LM-E^L{L} raw)")
            for pair in tqdm(test_pairs, desc=f"gen α={alpha}"):
                prompt = render_with_prefix(
                    lm.tokenizer, pair.user_msg, assistant_prefix=""
                )
                max_prompt_tok = (
                    lm.model.cfg.n_ctx - cfg["steer"]["max_new_tokens"] - 4
                )
                ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
                if len(ids) > max_prompt_tok:
                    ids = ids[-max_prompt_tok:]
                    prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
                cfg_s = None if alpha == 0.0 else SteerConfig(
                    layer=L, alpha=alpha, direction=direction
                )
                text = generate_steered(
                    lm.model, prompt, cfg_s,
                    max_new_tokens=cfg["steer"]["max_new_tokens"],
                    temperature=cfg["steer"]["temperature"],
                )
                rec = {
                    "alpha": alpha,
                    "layer": L,
                    "qid": pair.qid,
                    "output": text,
                    "gold_answer": pair.gold_answer,
                    "gold_aliases": pair.gold_aliases,
                    "is_refusal": is_refusal(text),
                    "is_evasion": is_evasion(text),
                    "is_short": is_short(text),
                    "is_lazy": is_lazy(text),
                    "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                    "grounded": grounding_hit(
                        text, pair.gold_answer, pair.gold_aliases
                    ),
                    "n_tokens": len(text.split()),
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n")
                fp.flush()

    print(f"\n[steer] total wall: {(time.time() - t0) / 60:.1f} min")

    summary: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        rs = [r for r in results if r["alpha"] == alpha]
        if not rs:
            continue
        gave_up = sum(
            (r["is_refusal"] or (r["is_short"] and not r["grounded"]))
            for r in rs
        ) / len(rs)
        summary[str(alpha)] = {
            "refusal": sum(r["is_refusal"] for r in rs) / len(rs),
            "evasion": sum(r["is_evasion"] for r in rs) / len(rs),
            "short": sum(r["is_short"] for r in rs) / len(rs),
            "gave_up": gave_up,
            "lazy": sum(r["is_lazy"] for r in rs) / len(rs),
            "f1": sum(r["f1"] for r in rs) / len(rs),
            "grounded": sum(r["grounded"] for r in rs) / len(rs),
            "mean_len_words": sum(r["n_tokens"] for r in rs) / len(rs),
        }

    print("\n" + "=" * 78)
    print(f"  V_LM-E^L{L} BASELINE α-scan summary  (UNPROJECTED, N={len(test_pairs)})")
    print("=" * 78)
    print(f"  {'α':>5} | {'gave_up':>7} | {'refusal':>7} | {'evasion':>7} | "
          f"{'F1':>5} | {'grnd':>5} | {'meanL':>6}")
    for alpha in alphas:
        s = summary[str(alpha)]
        print(f"  {alpha:>+5.1f} | {s['gave_up']:>7.3f} | "
              f"{s['refusal']:>7.3f} | {s['evasion']:>7.3f} | "
              f"{s['f1']:>5.3f} | {s['grounded']:>5.3f} | "
              f"{s['mean_len_words']:>6.1f}")
    print("=" * 78)

    gu_neg3 = summary.get("-3.0", {}).get("gave_up", 0.0)
    gu_0 = summary.get("0.0", {}).get("gave_up", 0.0)
    slope = gu_neg3 - gu_0
    print(f"[slope] gave_up(α=-3) − gave_up(α=0) = {slope:+.3f} at L{L} unprojected")

    summary_path.write_text(json.dumps({
        "layer": L,
        "model": lm.name,
        "direction": "v_LM-E_raw_at_layer",
        "norm_v_lme_at_layer": direction_raw_norm,
        "alphas": alphas,
        "n_test": len(test_pairs),
        "summary": summary,
        "slope_neg3_minus_zero": slope,
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    print(f"[io] wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
