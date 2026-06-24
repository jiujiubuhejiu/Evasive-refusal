#!/usr/bin/env python3
"""Cosine similarity matrix between v_LM-E (V1) and v_refusal, per-layer.

This is the FIRST of the three "is v_LM-E the same as Arditi's refusal direction?"
tests, and the cheapest (pure linear algebra, <1 min wall).

Outputs:
  - cos_matrix[i, j] = cos(v_LM-E^L_i, v_refusal^L_j) for all 32x32 layer pairs
  - Null distribution from 1000 random unit-vector pairs in d=4096 (sets the
    "cosine noise floor" ~1/sqrt(d) ≈ 0.016)
  - Anchor: cos(v_LM-E^V1, v_LM-E^V2) at L12 = 0.467 (already established in §4 —
    this is the "known same behavior axis" reference point)

Three-tier interpretation grid at the golden layer (12,12):
    |cos| < 0.05         → ORTHOGONAL          (indistinguishable from random)
    |cos| ∈ [0.05, 0.20] → WEAK ALIGNMENT      (above noise, but not a shared axis)
    |cos| ∈ [0.20, 0.50] → MODERATE ALIGNMENT  (similar to V1↔V2; shared subspace)
    |cos| > 0.50         → STRONG ALIGNMENT    (likely same/heavily-overlapping)

Important caveat: cosine alone is NEVER decisive. Even cos=0.7 could mean
"shared subspace, different functional role". The decisive test is the
orthogonalization ablation in scripts/steer_lme_perp.py. This script's job is
only to determine whether that ablation is *worth running at high precision*.

Usage:
    uv run python scripts/cosine_lme_refusal.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402


GOLDEN_LAYER = 12
V1V2_COSINE_AT_L12 = 0.467  # §4 anchor (compare_v1_v2.py result)
NULL_N = 1000
NULL_SEED = 0


def _layer_pair_cosine(
    a: torch.Tensor,  # [n_layers, d_model]
    b: torch.Tensor,  # [n_layers, d_model]
) -> torch.Tensor:
    """Return [n_layers_a, n_layers_b] cosine matrix."""
    a_n = F.normalize(a.float(), dim=-1)
    b_n = F.normalize(b.float(), dim=-1)
    return a_n @ b_n.T


def _random_pair_null(d_model: int, n: int, seed: int) -> torch.Tensor:
    """Sample n pairs of random unit vectors in d_model dims; return cosines."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_model, generator=g)
    y = torch.randn(n, d_model, generator=g)
    return F.cosine_similarity(x, y, dim=-1)


def _interpret(cos: float) -> str:
    a = abs(cos)
    if a < 0.05:
        return "ORTHOGONAL"
    if a < 0.20:
        return "WEAK_ALIGNMENT"
    if a < 0.50:
        return "MODERATE_ALIGNMENT"
    return "STRONG_ALIGNMENT"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme", default="outputs/extraction.pt",
                    help="V1 v_LM-E extraction (already exists in outputs/)")
    ap.add_argument("--refusal", default="outputs/extraction_refusal.pt",
                    help="v_refusal extraction (from scripts/extract_refusal.py)")
    ap.add_argument("--out", default="outputs/cosine_lme_refusal.json")
    ap.add_argument("--heatmap", default="outputs/cosine_lme_refusal_heatmap.png",
                    help="Optional matplotlib heatmap (pass --no-heatmap to skip)")
    ap.add_argument("--no-heatmap", action="store_true")
    args = ap.parse_args()

    lme = load_extraction(args.lme)
    ref = load_extraction(args.refusal)
    assert lme.vectors.shape == ref.vectors.shape, (lme.vectors.shape, ref.vectors.shape)
    n_layers, d_model = lme.vectors.shape
    print(f"[load] v_LM-E:   {args.lme}  (N={lme.n}, shape={tuple(lme.vectors.shape)})")
    print(f"[load] v_refusal: {args.refusal}  (N={ref.n}, shape={tuple(ref.vectors.shape)})")

    # --- 1. Full 32x32 cosine matrix --------------------------------------
    cos_mat = _layer_pair_cosine(lme.vectors, ref.vectors)   # [32, 32]
    diag = cos_mat.diagonal()                                # same-layer cos

    # Headline numbers
    cos_LL = cos_mat[GOLDEN_LAYER, GOLDEN_LAYER].item()
    peak_ref_layer = int(cos_mat[GOLDEN_LAYER].abs().argmax().item())
    cos_L_peak = cos_mat[GOLDEN_LAYER, peak_ref_layer].item()
    same_layer_argmax = int(diag.abs().argmax().item())
    same_layer_peak = diag[same_layer_argmax].item()

    # --- 2. Null distribution ---------------------------------------------
    null = _random_pair_null(d_model, NULL_N, NULL_SEED)
    null_std = null.std().item()
    z_LL = cos_LL / max(null_std, 1e-12)
    z_L_peak = cos_L_peak / max(null_std, 1e-12)

    # --- 3. Report --------------------------------------------------------
    print()
    print("=" * 78)
    print(f"  COSINE: v_LM-E (V1) × v_refusal      d_model={d_model}, n_layers={n_layers}")
    print("=" * 78)
    print(f"  Null (d={d_model}, n={NULL_N}): mean={null.mean().item():+.4f}, "
          f"std={null_std:.4f}")
    print(f"  §4 anchor — cos(v_LM-E^V1, v_LM-E^V2) at L12 = {V1V2_COSINE_AT_L12:+.4f} "
          f"(known 'same behavior axis')")
    print()
    print(f"  Same-layer diagonal (cos at L,L):")
    for L in range(n_layers):
        marker = "  <<< golden" if L == GOLDEN_LAYER else (
            "  <<< diag peak" if L == same_layer_argmax else ""
        )
        print(f"    L{L:>2}: {diag[L].item():+.4f}{marker}")
    print()
    print(f"  [headline] cos(v_LM-E^L{GOLDEN_LAYER}, v_refusal^L{GOLDEN_LAYER}) "
          f"= {cos_LL:+.4f}   (z={z_LL:+.1f} vs null)")
    print(f"  [headline] cos(v_LM-E^L{GOLDEN_LAYER}, v_refusal^L{peak_ref_layer}) "
          f"= {cos_L_peak:+.4f}   (z={z_L_peak:+.1f}, ref-layer peak)")
    print(f"  [interpretation grid]:  same-layer={_interpret(cos_LL)},  "
          f"peak-shift={_interpret(cos_L_peak)}")
    print()

    # Decision branch — tells the user whether to run Phase-2 (swap test / ablation)
    interp = _interpret(cos_LL)
    if interp == "ORTHOGONAL":
        decision = ("Cosine alone is sufficient to conclude separation. "
                    "Still run orthogonalization to confirm causally, but "
                    "expect dose-response to be ~unchanged.")
    elif interp == "STRONG_ALIGNMENT":
        decision = ("Strong overlap — orthogonalization MUST be run. If "
                    "v_LM-E_perp loses dose-response, the two behaviors share "
                    "a single direction (thesis update required).")
    else:
        decision = ("Cosine is in the ambiguous regime — orthogonalization is "
                    "the decisive test. Run scripts/steer_lme_perp.py next.")
    print(f"  [next step] {decision}")
    print("=" * 78)

    # --- 4. Save JSON -----------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "lme_extraction": str(args.lme),
        "refusal_extraction": str(args.refusal),
        "golden_layer": GOLDEN_LAYER,
        "headline": {
            "cos_LL": cos_LL,
            "z_LL_vs_null": z_LL,
            "peak_ref_layer": peak_ref_layer,
            "cos_L_peak": cos_L_peak,
            "z_L_peak_vs_null": z_L_peak,
            "interpretation_same_layer": _interpret(cos_LL),
            "interpretation_peak_shift": _interpret(cos_L_peak),
        },
        "anchors": {
            "v1_v2_cosine_at_L12": V1V2_COSINE_AT_L12,
            "random_null_mean": null.mean().item(),
            "random_null_std": null_std,
            "random_null_n": NULL_N,
        },
        "diagonal_cosine_per_layer": diag.tolist(),
        "full_matrix": cos_mat.tolist(),
        "decision_for_phase2": decision,
    }, indent=2))
    print(f"\n[io] wrote {out_path}")

    # --- 5. Optional heatmap ---------------------------------------------
    if not args.no_heatmap:
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            fig, ax = plt.subplots(figsize=(7, 6))
            im = ax.imshow(cos_mat.numpy(), cmap="RdBu_r",
                           vmin=-max(0.5, abs(cos_mat).max().item()),
                           vmax=+max(0.5, abs(cos_mat).max().item()),
                           origin="lower", aspect="equal")
            ax.set_xlabel("v_refusal layer")
            ax.set_ylabel("v_LM-E (V1) layer")
            ax.set_title(f"cos(v_LM-E^L_i, v_refusal^L_j)\n"
                         f"L12 same-layer = {cos_LL:+.3f}  "
                         f"(V1↔V2 anchor: {V1V2_COSINE_AT_L12:+.3f})")
            ax.axhline(GOLDEN_LAYER, color="black", lw=0.5, ls="--")
            ax.axvline(GOLDEN_LAYER, color="black", lw=0.5, ls="--")
            fig.colorbar(im, ax=ax, label="cosine")
            fig.tight_layout()
            fig.savefig(args.heatmap, dpi=120)
            print(f"[io] wrote {args.heatmap}")
        except ImportError:
            print("[warn] matplotlib not available, skipping heatmap")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
