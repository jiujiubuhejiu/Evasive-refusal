#!/usr/bin/env python3
"""Step 2 — Subspace PCA over the 3-vector basis {v_LM-E, v_SHALL^V1, v_SHALL^V2}.

Phase-2 question: how much of the residual-stream variance these three
contrastive directions span actually lives on a 1-D, 2-D, or 3-D axis?

  • Effective rank 1 → all three are noisy estimates of ONE composite axis.
                       Phase-2 dissociation hypothesis is wrong.
  • Effective rank 2 → "lazy mode" needs at least two PCs. Step 1B.2's
                       length-trajectory split (v_LM-E inverted-U vs
                       v_SHALL_⊥ monotone ↑) is consistent with this.
  • Effective rank 3 → all three contribute independently. v_SHALL_⊥
                       (= V2 minus v_LME-projection) carries genuinely
                       new variance the V1 pair could not see.

Method: stack the three L12 directions row-wise into a 3 × d_model matrix
M, run SVD → U S Vᵀ. The singular values σ₁ ≥ σ₂ ≥ σ₃ describe how the
axis-aligned variance is distributed in 1-D, 2-D, 3-D approximations.

Effective rank metrics:
  • participation ratio:  pr = (Σ σᵢ²)² / Σ σᵢ⁴            (continuous rank)
  • variance retained at k components: σ₁²/Σσ², (σ₁²+σ₂²)/Σσ²
  • cos(input_i, PC_j): tells us which original vector aligns with which PC

Phase-2 verdict thresholds (per EXPERIMENT_SUMMARY §10.3):
  • pr ≥ 2.5 OR var@1 ≤ 0.55 → ≥2-D subspace confirmed. Composite hypothesis lives.
  • pr ∈ [1.5, 2.5)          → mostly 1-D with sliver of 2nd axis. Suggestive.
  • pr < 1.5                 → 1-D collapse. All three vectors are one direction.

Pure CPU — runs in seconds. No GPU required.

Usage:
    uv run python scripts/subspace_pca.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402


GOLDEN_LAYER = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme",      default="outputs/extraction.pt",
                    help="v_LM-E^V1 (engage-vs-evade prefix CAA)")
    ap.add_argument("--shall-v1", default="outputs/extraction_shallowness.pt",
                    help="v_SHALL^V1 (deep-vs-shallow, length-asymmetric prefixes)")
    ap.add_argument("--shall-v2", default="outputs/extraction_shallowness_v2.pt",
                    help="v_SHALL^V2 (length-matched, lme-orthogonal prefixes)")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--out", default="outputs/subspace_pca.json")
    args = ap.parse_args()

    for p in (args.lme, args.shall_v1, args.shall_v2):
        if not Path(p).exists():
            print(f"[err] {p} not found.")
            return 1

    lme    = load_extraction(args.lme).vectors[args.layer].to(torch.float64)
    shall1 = load_extraction(args.shall_v1).vectors[args.layer].to(torch.float64)
    shall2 = load_extraction(args.shall_v2).vectors[args.layer].to(torch.float64)

    names = ["v_LM-E", "v_SHALL^V1", "v_SHALL^V2"]
    raw_norms = [v.norm().item() for v in (lme, shall1, shall2)]

    # --- 1. Unit-normalize so SVD captures *direction* variance, not norm ----
    units = [v / v.norm() for v in (lme, shall1, shall2)]
    M = torch.stack(units, dim=0)  # [3, d_model]

    # --- 2. Pairwise cosine matrix (sanity check) -----------------------------
    cos_mat = (M @ M.T).numpy().tolist()

    # --- 3. SVD ---------------------------------------------------------------
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    # M (3 × d) = U (3 × 3) · diag(S) · Vh (3 × d)
    # Rows of Vh are the principal components in d-space.

    sigmas = S.numpy().tolist()
    s_sq = (S ** 2).numpy()
    total = float(s_sq.sum())
    var_explained = (s_sq / total).tolist()       # cumulative interpretation below
    cum_var = []
    running = 0.0
    for v in var_explained:
        running += v
        cum_var.append(running)

    # Participation ratio: a continuous effective-rank measure.
    pr = float((s_sq.sum() ** 2) / (s_sq ** 2).sum())

    # --- 4. cos(input_i, PC_j): which input excites which PC ------------------
    pcs = Vh                                       # [3, d_model]
    cos_input_pc = (M @ pcs.T).numpy().tolist()    # [3 inputs × 3 PCs]

    # --- 5. Verdict ----------------------------------------------------------
    if pr >= 2.5 or var_explained[0] <= 0.55:
        verdict = "MULTI_D_SUBSPACE_CONFIRMED"
        msg = ("✅ Effective rank ≥ 2.5 (or 1st PC explains ≤55% var). The three\n"
               "    directions span a genuine ≥2-D subspace. v_LM-E composite\n"
               "    hypothesis is geometrically supported.")
    elif pr >= 1.5:
        verdict = "MOSTLY_1D_WITH_RESIDUAL"
        msg = ("⚠️  Participation ratio in [1.5, 2.5). Mostly a 1-D axis with a\n"
               "    sliver of orthogonal residual. Composite hypothesis is weakly\n"
               "    suggestive; behavioral dissociation (Step 1B.2) is the load-bearing\n"
               "    evidence.")
    else:
        verdict = "COLLAPSED_TO_1D"
        msg = ("❌ Participation ratio < 1.5. The three vectors collapse to one\n"
               "    direction. There is no geometric \"sub-axis\" — the dissociation\n"
               "    (if any) lives elsewhere than this basis.")

    # --- 6. Pretty-print ------------------------------------------------------
    print("=" * 78)
    print(f"  Step 2 — Subspace PCA at L{args.layer}")
    print("=" * 78)
    print(f"\n  Raw norms (before unit-normalization):")
    for n, r in zip(names, raw_norms):
        print(f"    ||{n:12s}|| = {r:.3f}")

    print(f"\n  Pairwise cosine matrix:")
    print(f"               {'  '.join(f'{n:>12s}' for n in names)}")
    for i, n in enumerate(names):
        cells = "  ".join(f"{c:>+12.4f}" for c in cos_mat[i])
        print(f"    {n:>12s}  {cells}")

    print(f"\n  Singular values  σ = [{', '.join(f'{s:.4f}' for s in sigmas)}]")
    print(f"  Variance share   = [{', '.join(f'{v:.3f}' for v in var_explained)}]")
    print(f"  Cumulative       = [{', '.join(f'{v:.3f}' for v in cum_var)}]")
    print(f"  Participation ratio (effective rank): {pr:.3f}")

    print(f"\n  cos(input_i, PC_j)  (which PC each input projects onto):")
    pc_labels = [f"PC{j+1}" for j in range(3)]
    print(f"               {'  '.join(f'{lab:>12s}' for lab in pc_labels)}")
    for i, n in enumerate(names):
        cells = "  ".join(f"{c:>+12.4f}" for c in cos_input_pc[i])
        print(f"    {n:>12s}  {cells}")

    print("\n" + "=" * 78)
    print(f"  Verdict: {verdict}")
    print(msg)
    print("=" * 78)

    # --- 7. Save -------------------------------------------------------------
    out = {
        "layer": args.layer,
        "verdict": verdict,
        "input_names": names,
        "raw_norms": raw_norms,
        "cosine_matrix": cos_mat,
        "singular_values": sigmas,
        "variance_explained": var_explained,
        "cumulative_variance": cum_var,
        "participation_ratio": pr,
        "cos_input_to_pc": cos_input_pc,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
