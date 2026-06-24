#!/usr/bin/env python3
"""Construct-validity check (Problem #1): re-extract v_LM-E with a second prefix
pair that holds behavior fixed but neutralizes the apologetic/polarity/register
confounds of V1, then measure layerwise cosine similarity against V1.

Usage:
    uv run python scripts/extract_v2.py --config configs/lm_e.yaml

Expects outputs/extraction.pt (V1) to exist — reuses it without re-running.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    DILIGENT_PREFIX,
    DILIGENT_PREFIX_V2,
    LAZY_PREFIX,
    LAZY_PREFIX_V2,
    iter_pair_inputs,
    load_musique,
    make_pairs,
)
from lazymode.extract import (  # noqa: E402
    extract_v_lm_e,
    load_extraction,
    save_extraction,
)
from lazymode.model import load_model  # noqa: E402


GOLDEN_LAYER_FROM_PILOT = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--v1-extraction", default="outputs/extraction.pt")
    ap.add_argument("--v2-extraction", default="outputs/extraction_v2.pt")
    ap.add_argument("--out", default="outputs/cosine_v1v2.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Load V1 extraction from disk (free) ----------------------------
    v1_path = Path(args.v1_extraction)
    if not v1_path.exists():
        print(f"[err] {v1_path} not found — run scripts/run_lm_e.py first.")
        return 1
    v1 = load_extraction(v1_path)
    print(f"[v1] loaded {v1_path}  (N={v1.n}, shape={tuple(v1.vectors.shape)})")
    print(f"[v1] prefixes:")
    print(f"     lazy     = {LAZY_PREFIX[:80]}…")
    print(f"     diligent = {DILIGENT_PREFIX[:80]}…")

    # --- 2. Decide whether we need to (re)run V2 extraction ----------------
    v2_path = Path(args.v2_extraction)
    if v2_path.exists():
        print(f"[v2] reusing existing {v2_path}")
        v2 = load_extraction(v2_path)
    else:
        print(f"[v2] no cache at {v2_path}; extracting from scratch")
        print(f"[v2] prefixes:")
        print(f"     lazy     = {LAZY_PREFIX_V2}")
        print(f"     diligent = {DILIGENT_PREFIX_V2}")

        dtype = getattr(torch, cfg["model"]["dtype"])
        lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

        # Same 200 training items as V1 (seed and ordering match run_lm_e.py).
        items = load_musique(
            split=cfg["data"]["split"],
            min_hop=cfg["data"]["min_hop"],
            max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
            seed=cfg["seed"],
        )
        train_items = items[: cfg["data"]["n_extract"]]
        print(f"[v2] using {len(train_items)} train items "
              f"(hops: {sorted({it.hop for it in train_items})})")

        pairs_v2 = make_pairs(
            train_items,
            lazy_prefix=LAZY_PREFIX_V2,
            diligent_prefix=DILIGENT_PREFIX_V2,
        )

        t0 = time.time()
        v2 = extract_v_lm_e(
            lm.model,
            iter_pair_inputs(pairs_v2, lm.tokenizer),
            max_len=cfg["model"]["max_len"],
        )
        print(f"[v2] extraction took {time.time() - t0:.1f}s")
        save_extraction(v2, v2_path)
        print(f"[v2] saved → {v2_path}")

    assert v1.vectors.shape == v2.vectors.shape, (v1.vectors.shape, v2.vectors.shape)
    n_layers = v1.vectors.shape[0]

    # --- 3. Layerwise cosine + per-class hidden-state cosine ---------------
    cos_v = F.cosine_similarity(v1.vectors, v2.vectors, dim=-1)
    cos_lazy = F.cosine_similarity(v1.h_lazy_mean, v2.h_lazy_mean, dim=-1)
    cos_dil = F.cosine_similarity(v1.h_dil_mean, v2.h_dil_mean, dim=-1)

    print()
    print("=" * 78)
    print(f"{'layer':>5} | {'cos(v1, v2)':>11} | {'cos(h_lazy)':>11} | {'cos(h_dil)':>10}")
    print("-" * 78)
    for L in range(n_layers):
        marker = "  <<<" if L == GOLDEN_LAYER_FROM_PILOT else ""
        print(f"{L:>5} | {cos_v[L].item():>+11.4f} | "
              f"{cos_lazy[L].item():>+11.4f} | {cos_dil[L].item():>+10.4f}{marker}")
    print("=" * 78)

    # --- 4. Verdict ---------------------------------------------------------
    golden_cos = cos_v[GOLDEN_LAYER_FROM_PILOT].item()
    print(f"\n[verdict] cos(v1, v2) at layer {GOLDEN_LAYER_FROM_PILOT}: {golden_cos:+.4f}")
    if golden_cos >= 0.6:
        verdict = "STRONG"
        msg = ("✅ Strong cross-prefix convergence — v_LM-E primarily encodes\n"
               "    the behavior axis, NOT the apologetic/polarity/register confounds.")
    elif golden_cos >= 0.3:
        verdict = "PARTIAL"
        msg = ("⚠️  Partial convergence — consider a third prefix pair to disambiguate,\n"
               "    or report this cosine as a caveat in the writeup.")
    else:
        verdict = "WEAK"
        msg = ("❌ Weak convergence — direction may be register-dominated.\n"
               "    Consider re-engineering prefix pairs before publishing.")
    print(msg)

    # Random-direction baseline for context (calibration of "what 0.6 means")
    torch.manual_seed(0)
    d_model = v1.vectors.shape[-1]
    rand = torch.randn(d_model)
    rand_cos = F.cosine_similarity(v1.vectors[GOLDEN_LAYER_FROM_PILOT], rand, dim=-1).item()
    print(f"\n[baseline] random-direction cosine at layer {GOLDEN_LAYER_FROM_PILOT}: "
          f"{rand_cos:+.4f} (≈ 0 in 4096-d; sets the scale)")

    # --- 5. Save -----------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "verdict": verdict,
        "golden_layer": GOLDEN_LAYER_FROM_PILOT,
        "golden_layer_cosine_v": golden_cos,
        "golden_layer_cosine_h_lazy": cos_lazy[GOLDEN_LAYER_FROM_PILOT].item(),
        "golden_layer_cosine_h_dil": cos_dil[GOLDEN_LAYER_FROM_PILOT].item(),
        "random_baseline_cosine": rand_cos,
        "prefix_v1": {"lazy": LAZY_PREFIX, "diligent": DILIGENT_PREFIX},
        "prefix_v2": {"lazy": LAZY_PREFIX_V2, "diligent": DILIGENT_PREFIX_V2},
        "layerwise": {
            "cos_v": cos_v.tolist(),
            "cos_h_lazy": cos_lazy.tolist(),
            "cos_h_dil": cos_dil.tolist(),
        },
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
