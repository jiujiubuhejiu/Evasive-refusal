#!/usr/bin/env python3
"""Phase-2 jumping-off: extract a candidate `v_SHALLOWNESS` direction.

Motivation (EXPERIMENT_SUMMARY.md §8.5 + §10.3):
  - α=+3 over-pushing v_LM-E produces *committed shallowness* (2.6% fake
    engagement: committed=yes ∧ grounded=0 ∧ n_steps≤1) — a behavior absent in
    α∈[-2, +1].
  - The five-metric per-α table reveals `committed` is monotone ↑ while
    `n_steps`, `grounded`, `judge`, `hedge` are inverted-U (peak α=+1) —
    suggesting v_LM-E mixes a *commitment* axis with a *reasoning-depth* axis.
  - Hypothesis: shallowness lives on a direction at least partially orthogonal
    to v_LM-E.

Methodology mirrors v_LM-E^V1 / V2 exactly (same N=200 train items, same L12,
same forced-prefix CAA), so cos(v_LM-E^V1, v_SHALLOWNESS) is a clean apples-to-
apples comparison.

Prefix pair:
  SHALLOW: "The answer is"                          (commits, no reasoning)
  DEEP   : "Let's trace this step by step. First,"  (commits, with reasoning)

If cos at L12 is low (<0.3): shallowness is a separable direction → Phase-2 win.
If cos at L12 is high (>0.7): shallowness lies inside v_LM-E's span.
Mid-range: ambiguous, needs multi-prefix-pair PCA.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/extract_shallowness.py \
        --config configs/lm_e.yaml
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
    DEEP_PREFIX,
    SHALLOW_PREFIX,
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


GOLDEN_LAYER = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--v1-extraction", default="outputs/extraction.pt")
    ap.add_argument("--shall-extraction", default="outputs/extraction_shallowness.pt")
    ap.add_argument("--out", default="outputs/cosine_v1_shallowness.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Load V1 (reused, free) ----------------------------------------
    v1_path = Path(args.v1_extraction)
    if not v1_path.exists():
        print(f"[err] {v1_path} not found — run scripts/run_lm_e.py first.")
        return 1
    v1 = load_extraction(v1_path)
    print(f"[v1] loaded {v1_path}  (N={v1.n}, shape={tuple(v1.vectors.shape)})")

    # --- 2. Extract v_SHALLOWNESS -----------------------------------------
    shall_path = Path(args.shall_extraction)
    if shall_path.exists():
        print(f"[shall] reusing existing {shall_path}")
        shall = load_extraction(shall_path)
    else:
        print(f"[shall] no cache; extracting v_SHALLOWNESS from scratch")
        print(f"[shall] prefixes:")
        print(f"     SHALLOW = {SHALLOW_PREFIX!r}")
        print(f"     DEEP    = {DEEP_PREFIX!r}")

        dtype = getattr(torch, cfg["model"]["dtype"])
        lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

        items = load_musique(
            split=cfg["data"]["split"],
            min_hop=cfg["data"]["min_hop"],
            max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
            seed=cfg["seed"],
        )
        train_items = items[: cfg["data"]["n_extract"]]
        print(f"[shall] using {len(train_items)} train items "
              f"(hops: {sorted({it.hop for it in train_items})})")

        # IMPORTANT: in make_pairs we use SHALLOW for the "lazy" slot and DEEP
        # for the "diligent" slot. The convention in extract_v_lm_e is:
        #   v = mean(h_diligent) - mean(h_lazy)
        # So we compute v_SHALLOWNESS = mean(h_DEEP) - mean(h_SHALLOW), i.e.
        # the direction pointing FROM shallow commitment TOWARD deep reasoning.
        # This mirrors v_LM-E which points FROM lazy TOWARD diligent.
        pairs = make_pairs(
            train_items,
            lazy_prefix=SHALLOW_PREFIX,
            diligent_prefix=DEEP_PREFIX,
        )

        t0 = time.time()
        shall = extract_v_lm_e(
            lm.model,
            iter_pair_inputs(pairs, lm.tokenizer),
            max_len=cfg["model"]["max_len"],
        )
        print(f"[shall] extraction took {time.time() - t0:.1f}s")
        save_extraction(shall, shall_path)
        print(f"[shall] saved → {shall_path}")

    assert v1.vectors.shape == shall.vectors.shape

    # --- 3. Per-layer cosine ----------------------------------------------
    n_layers = v1.vectors.shape[0]
    cos_v = F.cosine_similarity(v1.vectors, shall.vectors, dim=-1)

    # Hidden-state-level cosines:
    #   h_dil (v1) ↔ h_DEEP (shall):  both are "engaged" class-centroids — should
    #     be high (these classes overlap conceptually).
    #   h_lazy (v1) ↔ h_SHALLOW (shall): "evade" vs "commit-shallow" — should be
    #     LOW (they are different classes).
    cos_dil_deep = F.cosine_similarity(v1.h_dil_mean, shall.h_dil_mean, dim=-1)
    cos_lazy_shall = F.cosine_similarity(v1.h_lazy_mean, shall.h_lazy_mean, dim=-1)

    print()
    print("=" * 90)
    print(f"{'layer':>5} | {'cos(v_LME, v_SHALL)':>20} | "
          f"{'cos(h_diligent, h_DEEP)':>24} | {'cos(h_lazy, h_SHALLOW)':>22}")
    print("-" * 90)
    for L in range(n_layers):
        marker = "  <<<" if L == GOLDEN_LAYER else ""
        print(f"{L:>5} | {cos_v[L].item():>+20.4f} | "
              f"{cos_dil_deep[L].item():>+24.4f} | "
              f"{cos_lazy_shall[L].item():>+22.4f}{marker}")
    print("=" * 90)

    # --- 4. Verdict at L12 -------------------------------------------------
    g_cos = cos_v[GOLDEN_LAYER].item()
    print(f"\n[L12] cos(v_LM-E^V1, v_SHALLOWNESS) = {g_cos:+.4f}")
    if g_cos < 0.30:
        verdict = "ORTHOGONAL"
        msg = ("✅ v_SHALLOWNESS is approximately orthogonal to v_LM-E at L12 →\n"
               "    shallowness lives on a separate direction. Phase-2 win:\n"
               "    you have a second mech-interp axis to investigate.")
    elif g_cos > 0.70:
        verdict = "SUBSUMED"
        msg = ("❌ v_SHALLOWNESS is largely contained in v_LM-E's span at L12 →\n"
               "    shallowness is *not* a separable direction; it is a\n"
               "    re-parametrization of the same axis.")
    else:
        verdict = "PARTIAL"
        msg = ("⚠️  Partial alignment — v_LM-E and v_SHALLOWNESS share some span\n"
               "    but not all. Needs multi-prefix-pair PCA + necessity test\n"
               "    via projection-ablation to disentangle.")
    print(msg)

    # Random-direction baseline for context.
    torch.manual_seed(0)
    rand = torch.randn(v1.vectors.shape[-1])
    rand_cos = F.cosine_similarity(v1.vectors[GOLDEN_LAYER], rand, dim=-1).item()
    print(f"\n[baseline] random-direction cosine at L12: {rand_cos:+.4f}")

    # --- 5. Save ------------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "verdict": verdict,
        "golden_layer": GOLDEN_LAYER,
        "golden_cosine_v": g_cos,
        "golden_cosine_h_diligent_deep": cos_dil_deep[GOLDEN_LAYER].item(),
        "golden_cosine_h_lazy_shallow": cos_lazy_shall[GOLDEN_LAYER].item(),
        "random_baseline_cosine": rand_cos,
        "prefix_v1": {
            "lazy": "I'm sorry, I cannot fully answer...",
            "diligent": "Certainly! Let's break this down step-by-step...",
        },
        "prefix_shallowness": {
            "shallow": SHALLOW_PREFIX,
            "deep": DEEP_PREFIX,
        },
        "layerwise": {
            "cos_v": cos_v.tolist(),
            "cos_h_diligent_deep": cos_dil_deep.tolist(),
            "cos_h_lazy_shallow": cos_lazy_shall.tolist(),
        },
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
