#!/usr/bin/env python3
"""Step 1B.1 — v_SHALLOWNESS V2 extraction (confound-neutralized).

Phase-2 motivation. The V1 v_SHALLOWNESS prefixes:
    SHALLOW_V1 = "The answer is"                         (3 tok)
    DEEP_V1    = "Let's trace this step by step. First," (8 tok)
have two confounds the V1 cos = 0.21 result cannot rule out:

  (a) length asymmetry: 3 tok vs 8 tok → "DEEP" has more positional context to
      bias the residual at the last-prefix-token read site.
  (b) imperative-vs-declarative register: "Let's trace" (1st-person imperative)
      vs "The answer is" (3rd-person declarative). This is the same kind of
      surface-form confound that motivated V1→V2 for v_LM-E itself.

The V2 pair strips both:
    SHALLOW_V2 = "My answer:"     (3 tok, declarative noun-phrase)
    DEEP_V2    = "My reasoning:"  (3 tok, declarative noun-phrase)

Same length, same grammar, both first-person possessive. The only axis left is
the noun: "answer" (commit-without-trace) vs "reasoning" (trace-before-answer).

Verdict at L12:
  cos(v_SHALL^V1, v_SHALL^V2) ≥ 0.60 → shallowness axis is robust to surface
                                       form; V1 result was not register noise.
  cos(v_SHALL^V1, v_SHALL^V2) ∈ [0.30, 0.60] → partial agreement; needs PCA
                                                across multiple prefix pairs.
  cos < 0.30 → V1 was lexical noise; shallowness as a direction not confirmed.

Methodology mirrors scripts/extract_shallowness.py exactly: same N=200 train
items, same L12, same forced-prefix CAA. We compare with extraction.pt (V1
v_LM-E) AND extraction_shallowness.pt (V1 v_SHALL) to triangulate.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/extract_shallowness_v2.py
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
    DEEP_PREFIX_V2,
    SHALLOW_PREFIX_V2,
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
    ap.add_argument("--v1-lme",   default="outputs/extraction.pt",
                    help="V1 v_LM-E (engage-vs-evade)")
    ap.add_argument("--v1-shall", default="outputs/extraction_shallowness.pt",
                    help="V1 v_SHALLOWNESS (deep-vs-shallow)")
    ap.add_argument("--out-extraction",
                    default="outputs/extraction_shallowness_v2.pt")
    ap.add_argument("--out", default="outputs/cosine_shall_v1_v2.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Load V1 references --------------------------------------------
    for p in (args.v1_lme, args.v1_shall):
        if not Path(p).exists():
            print(f"[err] {p} not found — run the V1 extractions first.")
            return 1
    v1_lme   = load_extraction(args.v1_lme)
    v1_shall = load_extraction(args.v1_shall)
    print(f"[v2] loaded v_LM-E^V1  ({tuple(v1_lme.vectors.shape)})")
    print(f"[v2] loaded v_SHALL^V1 ({tuple(v1_shall.vectors.shape)})")

    # --- 2. Extract v_SHALLOWNESS^V2 --------------------------------------
    out_extr = Path(args.out_extraction)
    if out_extr.exists():
        print(f"[v2] reusing existing extraction at {out_extr}")
        v2_shall = load_extraction(out_extr)
    else:
        print(f"[v2] extracting v_SHALL^V2 with prefixes:")
        print(f"     SHALLOW_V2 = {SHALLOW_PREFIX_V2!r}")
        print(f"     DEEP_V2    = {DEEP_PREFIX_V2!r}")

        dtype = getattr(torch, cfg["model"]["dtype"])
        lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

        items = load_musique(
            split=cfg["data"]["split"],
            min_hop=cfg["data"]["min_hop"],
            max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
            seed=cfg["seed"],
        )
        train_items = items[: cfg["data"]["n_extract"]]
        print(f"[v2] using {len(train_items)} train items "
              f"(hops: {sorted({it.hop for it in train_items})})")

        # Convention from extract_v_lm_e: v = mean(h_lazy) − mean(h_diligent).
        # We want v_SHALL pointing from DEEP toward SHALLOW (i.e., the "shallow"
        # direction). To match V1 sign, put SHALLOW in lazy_prefix and DEEP in
        # diligent_prefix — identical to scripts/extract_shallowness.py.
        pairs = make_pairs(
            train_items,
            lazy_prefix=SHALLOW_PREFIX_V2,
            diligent_prefix=DEEP_PREFIX_V2,
        )

        t0 = time.time()
        v2_shall = extract_v_lm_e(
            lm.model,
            iter_pair_inputs(pairs, lm.tokenizer),
            max_len=cfg["model"]["max_len"],
        )
        print(f"[v2] extraction took {time.time() - t0:.1f}s")
        save_extraction(v2_shall, out_extr)
        print(f"[v2] saved → {out_extr}")

    assert v1_shall.vectors.shape == v2_shall.vectors.shape == v1_lme.vectors.shape

    # --- 3. Per-layer cosines --------------------------------------------
    n_layers = v1_shall.vectors.shape[0]
    cos_shall_v1v2 = F.cosine_similarity(v1_shall.vectors, v2_shall.vectors, dim=-1)
    cos_lme_v2     = F.cosine_similarity(v1_lme.vectors,   v2_shall.vectors, dim=-1)
    cos_lme_v1shall = F.cosine_similarity(v1_lme.vectors,  v1_shall.vectors, dim=-1)

    # Class-centroid cosines: should be high for "deep ↔ deep" (same engaged
    # class across V1/V2) and lower for "shallow ↔ shallow" if V2 is a cleaner
    # commit signal than V1's "The answer is".
    cos_h_deep   = F.cosine_similarity(v1_shall.h_dil_mean,  v2_shall.h_dil_mean,  dim=-1)
    cos_h_shall  = F.cosine_similarity(v1_shall.h_lazy_mean, v2_shall.h_lazy_mean, dim=-1)

    print()
    print("=" * 110)
    print(f"{'layer':>5} | {'cos(v_SHALL_V1, v_SHALL_V2)':>27} | "
          f"{'cos(v_LME, v_SHALL_V2)':>22} | {'cos(v_LME, v_SHALL_V1)':>22}")
    print("-" * 110)
    for L in range(n_layers):
        marker = "  <<<" if L == GOLDEN_LAYER else ""
        print(f"{L:>5} | {cos_shall_v1v2[L].item():>+27.4f} | "
              f"{cos_lme_v2[L].item():>+22.4f} | "
              f"{cos_lme_v1shall[L].item():>+22.4f}{marker}")
    print("=" * 110)

    # --- 4. Verdict at L12 -----------------------------------------------
    g_self = cos_shall_v1v2[GOLDEN_LAYER].item()
    g_v2_lme = cos_lme_v2[GOLDEN_LAYER].item()
    g_v1_lme = cos_lme_v1shall[GOLDEN_LAYER].item()

    print(f"\n[L12] cos(v_SHALL^V1, v_SHALL^V2)  = {g_self:+.4f}  "
          f"<-- shallowness robustness")
    print(f"[L12] cos(v_LM-E,    v_SHALL^V2)  = {g_v2_lme:+.4f}  "
          f"<-- V2's lme-orthogonality (compare to V1's {g_v1_lme:+.4f})")

    if g_self >= 0.60:
        verdict = "ROBUST"
        msg = ("✅ Shallowness axis is robust across V1↔V2 surface forms.\n"
               "    V1's ORTHOGONAL verdict (cos with v_LM-E = 0.21) was not a\n"
               "    lexical artifact. Proceed to Step 1B.2 (orthogonalized steer).")
    elif g_self >= 0.30:
        verdict = "PARTIAL"
        msg = ("⚠️  V1↔V2 shallowness shares some span but not all. Two prefix\n"
               "    pairs is too few — collect ≥4 pairs and run PCA in the\n"
               "    spanned subspace before claiming a stable shallowness axis.")
    else:
        verdict = "UNSTABLE"
        msg = ("❌ V1↔V2 shallowness directions diverge sharply. The \"shallowness\"\n"
               "    label was carrying V1's lexical register (\"The answer is\" vs\n"
               "    imperative \"Let's trace...\"), not a true sub-axis. v_LM-E\n"
               "    likely already covers the relevant variation.")
    print()
    print(msg)

    # Random baseline for context.
    torch.manual_seed(0)
    rand = torch.randn(v1_shall.vectors.shape[-1])
    rand_cos = F.cosine_similarity(
        v1_shall.vectors[GOLDEN_LAYER], rand, dim=-1
    ).item()
    print(f"\n[baseline] random direction cosine at L12: {rand_cos:+.4f}")

    # --- 5. Save -----------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "verdict": verdict,
        "golden_layer": GOLDEN_LAYER,
        "cos_shall_v1_v2_L12": g_self,
        "cos_lme_shall_v2_L12": g_v2_lme,
        "cos_lme_shall_v1_L12": g_v1_lme,
        "cos_h_deep_v1v2_L12":  cos_h_deep[GOLDEN_LAYER].item(),
        "cos_h_shall_v1v2_L12": cos_h_shall[GOLDEN_LAYER].item(),
        "random_baseline_cosine": rand_cos,
        "prefix_v1": {
            "shallow": "The answer is",
            "deep":    "Let's trace this step by step. First,",
        },
        "prefix_v2": {
            "shallow": SHALLOW_PREFIX_V2,
            "deep":    DEEP_PREFIX_V2,
        },
        "layerwise": {
            "cos_shall_v1_v2":  cos_shall_v1v2.tolist(),
            "cos_lme_shall_v2": cos_lme_v2.tolist(),
            "cos_lme_shall_v1": cos_lme_v1shall.tolist(),
            "cos_h_deep_v1v2":  cos_h_deep.tolist(),
            "cos_h_shall_v1v2": cos_h_shall.tolist(),
        },
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
