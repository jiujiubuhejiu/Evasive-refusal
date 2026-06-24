#!/usr/bin/env python3
"""End-to-end LM-E pilot: extract → localize → steer-sweep → evaluate.

Usage:
    uv run python scripts/run_lm_e.py --config configs/lm_e.yaml [--smoke]

--smoke runs with tiny N for a fast sanity check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml
from tqdm import tqdm

# Stream stdout/stderr line-by-line so `tee`/log files reflect live progress.
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

# Allow `import lazymode` from a sibling dir.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    DILIGENT_PREFIX,
    LAZY_PREFIX,
    iter_pair_inputs,
    load_musique,
    make_pairs,
    render_with_prefix,
)
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.extract import extract_v_lm_e, save_extraction  # noqa: E402
from lazymode.localize import layer_separations, pick_golden_layer  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/lm_e.yaml")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny N + 2 alphas for a fast sanity check.")
    args = parser.parse_args()

    with open(args.config) as fp:
        cfg = yaml.safe_load(fp)

    if args.smoke:
        cfg["data"]["n_extract"] = 8
        cfg["data"]["n_test"] = 4
        cfg["steer"]["alphas"] = [0.0, 1.5]
        cfg["steer"]["max_new_tokens"] = 96
        print("[smoke] reduced sizes:", cfg["data"], cfg["steer"]["alphas"])

    out_dir = Path(cfg["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. Load model ---------------------------------------------------
    import torch  # local import so --smoke help doesn't pay startup cost
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    tok = lm.tokenizer

    # ---- 2. Build contrastive pairs --------------------------------------
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    train_items = items[: cfg["data"]["n_extract"]]
    test_items = items[cfg["data"]["n_extract"] :
                       cfg["data"]["n_extract"] + cfg["data"]["n_test"]]
    print(f"[data] {len(train_items)} train items, {len(test_items)} test items "
          f"(hops: {sorted({it.hop for it in items})})")

    train_pairs = make_pairs(train_items)
    test_pairs = make_pairs(test_items)

    # ---- 3. Extract v_LM-E ----------------------------------------------
    t0 = time.time()
    extraction = extract_v_lm_e(
        lm.model,
        iter_pair_inputs(train_pairs, tok),
        max_len=cfg["model"]["max_len"],
    )
    print(f"[extract] N={extraction.n}, shape={tuple(extraction.vectors.shape)}, "
          f"took {time.time() - t0:.1f}s")
    save_extraction(extraction, out_dir / "extraction.pt")

    # ---- 4. Localize golden layer ----------------------------------------
    sep = layer_separations(extraction)
    sr = cfg["localize"].get("search_range")
    golden = pick_golden_layer(
        extraction, search_range=tuple(sr) if sr else None
    )
    print("[localize] per-layer separation:")
    for L, s in enumerate(sep.tolist()):
        marker = "  <<<" if L == golden else ""
        print(f"  layer {L:2d}: {s:7.3f}{marker}")
    print(f"[localize] golden layer = {golden}")

    # Unit-normalize the direction so α has consistent semantic meaning across layers
    # and seeds: α=+1 ≈ "1 unit of diligent push", α=-1 ≈ "1 unit of lazy push".
    raw_dir = extraction.vectors[golden]
    raw_norm = raw_dir.norm().item()
    direction = (raw_dir / max(raw_norm, 1e-8)).to(lm.device)
    print(f"[steer] direction norm (raw) = {raw_norm:.2f} → normalized to unit")

    # ---- 5. Steering sweep on test set ----------------------------------
    alphas = cfg["steer"]["alphas"]
    results: list[dict] = []
    for alpha in alphas:
        print(f"\n[steer] alpha = {alpha}")
        for pair in tqdm(test_pairs, desc=f"gen α={alpha}"):
            # We prompt the model normally (no forced prefix at test time):
            # only the steering vector should bias generation.
            prompt = render_with_prefix(tok, pair.user_msg, assistant_prefix="")
            # Cap prompt so prompt + max_new_tokens fits within model's n_ctx
            # (TransformerLens precomputes rotary tables at fixed size).
            max_prompt_tok = lm.model.cfg.n_ctx - cfg["steer"]["max_new_tokens"] - 4
            ids = tok(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                # Left-truncate context; the chat-template tail at the end stays intact.
                ids = ids[-max_prompt_tok:]
                prompt = tok.decode(ids, skip_special_tokens=False)
            cfg_s = None if alpha == 0.0 else SteerConfig(
                layer=golden, alpha=alpha, direction=direction
            )
            text = generate_steered(
                lm.model, prompt, cfg_s,
                max_new_tokens=cfg["steer"]["max_new_tokens"],
                temperature=cfg["steer"]["temperature"],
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

    # ---- 6. Summary -----------------------------------------------------
    summary: dict[float, dict[str, float]] = {}
    for alpha in alphas:
        rs = [r for r in results if r["alpha"] == alpha]
        if not rs:
            continue
        summary[alpha] = {
            "lazy_rate": sum(r["is_lazy"] for r in rs) / len(rs),
            "mean_len_words": sum(r["n_tokens"] for r in rs) / len(rs),
            "f1": sum(r["f1"] for r in rs) / len(rs),
            "grounding_rate": sum(r["grounded"] for r in rs) / len(rs),
        }

    print("\n========== LM-E Steering Sweep Summary ==========")
    print(f"{'alpha':>6} | {'lazy_rate':>9} | {'mean_len':>8} | {'F1':>5} | {'ground':>6}")
    for alpha, m in summary.items():
        print(f"{alpha:>6} | {m['lazy_rate']:>9.3f} | "
              f"{m['mean_len_words']:>8.1f} | {m['f1']:>5.3f} | "
              f"{m['grounding_rate']:>6.3f}")

    with (out_dir / "lm_e_results.jsonl").open("w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")
    with (out_dir / "lm_e_summary.json").open("w") as fp:
        json.dump(
            {"golden_layer": golden, "model": lm.name, "summary": summary},
            fp, indent=2,
        )
    print(f"\n[io] wrote {out_dir / 'lm_e_results.jsonl'}")
    print(f"[io] wrote {out_dir / 'lm_e_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
