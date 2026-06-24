#!/usr/bin/env python3
"""V2-direction causal sweep (Problem #1 follow-up).

Falsification test for the apologetic-register hypothesis: re-run the SAME α
sweep as the v1 pilot, but steer with v_LM-E^V2 (extracted from neutral-register
prefixes). If gave_up_rate dose-response replicates v1's curve, the direction
is behavior-axis-dominant, not register-dominant.

Identical to scripts/run_lm_e.py's sweep section, except:
  - Loads extraction from outputs/extraction_v2.pt (no re-extract)
  - Same test items (seed=0, items[n_extract:n_extract+n_test])
  - Same golden layer 12, same α grid, same generation settings
  - Writes outputs/lm_e_v2_results.jsonl (doesn't clobber v1)

Usage:
    uv run python scripts/steer_v2.py --config configs/lm_e.yaml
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
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


GOLDEN_LAYER = 12  # matches v1 pilot for direct head-to-head comparison


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--v2-extraction", default="outputs/extraction_v2.pt")
    ap.add_argument("--out-jsonl", default="outputs/lm_e_v2_results.jsonl")
    ap.add_argument("--out-summary", default="outputs/lm_e_v2_summary.json")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER,
                    help="Steering layer (default: 12, matches v1 pilot)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Load v2 extraction ---------------------------------------------
    v2 = load_extraction(args.v2_extraction)
    print(f"[v2] loaded extraction (N={v2.n}, shape={tuple(v2.vectors.shape)})")
    raw_dir = v2.vectors[args.layer]
    raw_norm = raw_dir.norm().item()
    print(f"[v2] layer {args.layer}: raw norm = {raw_norm:.2f} → unit-normalized")

    # --- 2. Load model ------------------------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    direction = (raw_dir / max(raw_norm, 1e-8)).to(lm.device)

    # --- 3. Same test items as v1 (seed + ordering match run_lm_e.py) ------
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    test_items = items[cfg["data"]["n_extract"]:
                       cfg["data"]["n_extract"] + cfg["data"]["n_test"]]
    test_pairs = make_pairs(test_items)
    print(f"[data] {len(test_pairs)} test items "
          f"(hops: {sorted({it.hop for it in test_items})})")

    # --- 4. Sweep ----------------------------------------------------------
    alphas = cfg["steer"]["alphas"]
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    results: list[dict] = []
    t_start = time.time()

    for alpha in alphas:
        print(f"\n[steer-v2] alpha = {alpha}")
        for pair in tqdm(test_pairs, desc=f"gen α={alpha}"):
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
                max_new_tokens=max_new_tokens,
                temperature=temperature,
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

    print(f"\n[steer-v2] total wall time: {(time.time() - t_start) / 60:.1f} min")

    # --- 5. Quick summary (re-score later with rescore.py for full metrics) -
    summary: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        rs = [r for r in results if r["alpha"] == alpha]
        summary[str(alpha)] = {
            "n": len(rs),
            "lazy_rate": sum(r["is_lazy"] for r in rs) / len(rs),
            "mean_len_words": sum(r["n_tokens"] for r in rs) / len(rs),
            "f1": sum(r["f1"] for r in rs) / len(rs),
            "grounding_rate": sum(r["grounded"] for r in rs) / len(rs),
        }

    print("\n========== v2 Steering Sweep (quick) ==========")
    print(f"{'alpha':>6} | {'lazy':>5} | {'len':>5} | {'F1':>5} | {'grnd':>5}")
    for alpha in alphas:
        m = summary[str(alpha)]
        print(f"{alpha:>6} | {m['lazy_rate']:>5.3f} | "
              f"{m['mean_len_words']:>5.1f} | {m['f1']:>5.3f} | "
              f"{m['grounding_rate']:>5.3f}")

    # --- 6. Save -----------------------------------------------------------
    out_jsonl = Path(args.out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")
    print(f"\n[io] wrote {out_jsonl}")

    Path(args.out_summary).write_text(json.dumps(
        {"layer": args.layer, "direction_source": "v2", "model": lm.name,
         "summary": summary}, indent=2,
    ))
    print(f"[io] wrote {args.out_summary}")
    print(f"\n[next] Re-score with full evaluator:")
    print(f"  uv run python scripts/rescore.py --in {out_jsonl} --out outputs/lm_e_v2_summary_v2.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
