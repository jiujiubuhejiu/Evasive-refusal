#!/usr/bin/env python3
"""Derive a PC1-based extraction file for observational analysis (Phase-3 §A).

Phase-2 §11.4 showed the {v_LM-E, v_SHALL^V1, v_SHALL^V2} subspace at L12 is
≈ 2.69-D, with PC1 mostly loaded by the two SHALL vectors (−0.85, −0.72) and
v_LM-E loading PC2 (+0.87). The hypothesis from §11.7 is that PC1 — not v_LM-E
— is the model's *natural* lazy-mode axis.

This script:
  1. Re-does the SVD on the 3 unit-normalized L12 directions (matches §11.4).
  2. Extracts PC1 (first row of Vh).
  3. Fixes the sign so PC1 points toward "lazy/shallow" (matches the v_SHALL
     convention: positive cosine with v_SHALL^V1 → toward shallowness).
  4. Saves a `ExtractionResult`-compatible .pt file with PC1 placed at the L12
     slot of a [32, 4096] tensor (other layers zeroed — observational.py and
     projection_ablation.py both only read vectors[args.layer]).

Sign convention rationale:
    v_SHALL^V1 / v_SHALL^V2 were built as `mean(h_SHALLOW) − mean(h_DEEP)`,
    so they point toward "shallow / commit-without-trace". For the natural-
    axis hypothesis we want +PC1 to align with that direction so that high
    ⟨h, PC1⟩ predicts evasion/short, matching the obs-alignment expectations
    inherited from §9 (r should be POSITIVE with gave_up).

After this runs, point observational.py at outputs/extraction_pc1.pt:
    uv run python scripts/observational.py \\
        --extraction outputs/extraction_pc1.pt \\
        --results outputs/lm_e_baseline_n400.jsonl \\
        --out outputs/observational_pc1_n400.json

Pure CPU; runs in seconds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import ExtractionResult, load_extraction, save_extraction  # noqa: E402


GOLDEN_LAYER = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme",      default="outputs/extraction.pt")
    ap.add_argument("--shall-v1", default="outputs/extraction_shallowness.pt")
    ap.add_argument("--shall-v2", default="outputs/extraction_shallowness_v2.pt")
    ap.add_argument("--layer",    type=int, default=GOLDEN_LAYER)
    ap.add_argument("--out",      default="outputs/extraction_pc1.pt")
    ap.add_argument("--meta",     default="outputs/extraction_pc1_meta.json")
    args = ap.parse_args()

    for p in (args.lme, args.shall_v1, args.shall_v2):
        if not Path(p).exists():
            print(f"[err] {p} not found.")
            return 1

    lme    = load_extraction(args.lme).vectors
    shall1 = load_extraction(args.shall_v1).vectors
    shall2 = load_extraction(args.shall_v2).vectors

    n_layers, d_model = lme.shape
    assert shall1.shape == shall2.shape == lme.shape, "extraction shapes diverge"

    # --- 1. Re-do SVD at L12 in float64 ----------------------------------
    L = args.layer
    units = [v[L].to(torch.float64) / v[L].to(torch.float64).norm()
             for v in (lme, shall1, shall2)]
    M = torch.stack(units, dim=0)                # [3, d_model]
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    pc1_raw = Vh[0]                              # [d_model], unit-length

    # --- 2. Sign fix: align PC1 with v_SHALL^V1 (positive cos → "shallow") ----
    cos_shall1_pc1_raw = float((units[1] @ pc1_raw))
    if cos_shall1_pc1_raw < 0:
        pc1 = -pc1_raw
        flipped = True
    else:
        pc1 = pc1_raw
        flipped = False

    # --- 3. Sanity cosines after sign fix --------------------------------
    cos_lme   = float(units[0] @ pc1)
    cos_shall1 = float(units[1] @ pc1)
    cos_shall2 = float(units[2] @ pc1)

    # --- 4. Embed into [n_layers, d_model] with PC1 only at L12 ----------
    out_vectors = torch.zeros(n_layers, d_model, dtype=torch.float32)
    out_vectors[L] = pc1.to(torch.float32)

    zeros = torch.zeros(n_layers, d_model, dtype=torch.float32)
    pc1_extraction = ExtractionResult(
        vectors=out_vectors,
        h_lazy_mean=zeros.clone(),
        h_dil_mean=zeros.clone(),
        h_lazy_var=zeros.clone(),
        h_dil_var=zeros.clone(),
        n=0,
    )
    save_extraction(pc1_extraction, args.out)

    # --- 5. Save metadata sidecar ----------------------------------------
    sigma_total = float((S ** 2).sum())
    meta = {
        "layer": L,
        "sign_flipped_to_align_with_shall_v1": flipped,
        "sign_convention": (
            "+PC1 points toward 'shallow / commit-without-trace' "
            "(matches v_SHALL^V1 lazy-prefix convention). "
            "Expect r(proj, gave_up) ≥ 0 on baseline."
        ),
        "singular_values": S.tolist(),
        "pc1_variance_share": float(S[0]**2 / sigma_total),
        "post_sign_cos_with_inputs_at_L12": {
            "v_LM-E":     cos_lme,
            "v_SHALL^V1": cos_shall1,
            "v_SHALL^V2": cos_shall2,
        },
        "sources": {
            "lme":      args.lme,
            "shall_v1": args.shall_v1,
            "shall_v2": args.shall_v2,
        },
        "out_extraction": args.out,
    }
    Path(args.meta).write_text(json.dumps(meta, indent=2))

    # --- 6. Print summary ------------------------------------------------
    print("=" * 70)
    print(f"  PC1 extraction at L{L}")
    print("=" * 70)
    print(f"  PC1 variance share         = {meta['pc1_variance_share']:.3f}")
    print(f"  sign flipped to align SHALL_V1 = {flipped}")
    print(f"\n  Post-sign cosines at L{L}:")
    print(f"    cos(v_LM-E,    +PC1)  = {cos_lme:+.4f}")
    print(f"    cos(v_SHALL^V1, +PC1) = {cos_shall1:+.4f}   <-- forced positive")
    print(f"    cos(v_SHALL^V2, +PC1) = {cos_shall2:+.4f}")
    print(f"\n  +PC1 points toward: 'shallow / commit-without-trace'")
    print(f"  Expect r(proj_baseline, gave_up) ≥ 0 (matches v_SHALL sign convention)")
    print(f"\n[io] wrote {args.out}")
    print(f"[io] wrote {args.meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
