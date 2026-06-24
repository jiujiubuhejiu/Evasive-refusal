#!/usr/bin/env python3
"""Circularity diagnostic for the L12 trigger PR=1 / v_LM-E=PC1 finding.

Concern: the 400 trigger samples that built the PC basis are 200 lazy-prefix
forwards + 200 diligent-prefix forwards. The two prefixes end with completely
different sentences, so the pooled distribution is bimodal by construction.
PC1 of the pool then trivially aligns with v_LM-E = mean(lazy)-mean(dil).

Three tests (none require new forward passes):

  T1. Within-LAZY PR / v_LM-E projection.
      If the lazy cluster alone has PR>>1 and v_LM-E does NOT concentrate in
      its leading PCs, the pooled rank-1 finding is a construction artifact.
      If lazy alone has PR≈1 and v_LM-E STILL aligns with its PC1, that's
      stronger evidence trigger is genuinely low-dim — even within a single
      prefix condition.

  T2. Within-DILIGENT PR / v_LM-E projection (mirror of T1).

  T3. External basis: build PC basis from the SAE held-out test.pt last-token
      slice (200 UC + 200 HQ prompts, assistant_prefix="" — completely different
      data, no lazy/dil construction). Project v_LM-E onto this neutral basis.
      If v_LM-E STILL concentrates on PC1, the rank-1 finding is real and
      the lazy/dil split merely re-discovered it.

Outputs:
    outputs/intrinsic_dim/circularity_diagnostic.json

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/diagnose_circularity.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

ACTIVATIONS_PT = "outputs/intrinsic_dim/activations.pt"
EXTRACTION_PT = "outputs/extraction.pt"
EXTRACTION_REFUSAL_PT = "outputs/extraction_refusal.pt"
SAE_TEST_PT = "data/sae_train_trailing32/test.pt"
SAE_TEST_META = "data/sae_train_trailing32/test_meta.json"
OUT_JSON = Path("outputs/intrinsic_dim/circularity_diagnostic.json")

LAYER = 12
TRAIL_K = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def centered_eigvals_and_basis(X: torch.Tensor):
    Xc = X - X.mean(dim=0, keepdim=True)
    U, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
    eigvals = (s.float() ** 2) / max(X.shape[0] - 1, 1)
    return eigvals, Vt.T  # [r], [d, r]


def pr(eigvals: torch.Tensor) -> float:
    e = eigvals[eigvals > 0]
    if e.numel() == 0:
        return 0.0
    s1 = float(e.sum())
    s2 = float((e * e).sum())
    return s1 * s1 / s2


def eff_rank(eigvals: torch.Tensor) -> float:
    e = eigvals[eigvals > 0]
    if e.numel() == 0:
        return 0.0
    p = e / e.sum()
    return math.exp(float(-(p * (p + 1e-30).log()).sum()))


def project_summary(v: torch.Tensor, V: torch.Tensor) -> dict:
    """Project v (any norm) onto PC basis V [d, r]. Reports concentration."""
    v_hat = v / v.norm().clamp_min(1e-12)
    c = (V.T @ v_hat).cpu().numpy().astype(np.float64)
    c2 = c ** 2
    s = c2.sum()  # ~1 if v is in span(V)
    c2n = c2 / max(s, 1e-30)
    idx = np.arange(len(c2n))
    cum = c2n.cumsum()
    return {
        "energy_in_span_V": float(s),
        "pc1_energy": float(c2n[0]),
        "pc1_5_energy": float(c2n[:5].sum()),
        "pc1_20_energy": float(c2n[:20].sum()),
        "effective_pc_index": float((idx * c2n).sum()),
        "cum50_pc_index": int(np.searchsorted(cum, 0.5)),
        "cum90_pc_index": int(np.searchsorted(cum, 0.9)),
    }


def analyze_block(name: str, X: torch.Tensor, v_lm_e: torch.Tensor,
                  v_refusal: torch.Tensor) -> dict:
    print(f"\n=== {name}  (N={X.shape[0]}, d={X.shape[1]}) ===")
    X = X.to(DEVICE).float()
    eig, V = centered_eigvals_and_basis(X)
    eig_cpu = eig.cpu()
    pr_x = pr(eig_cpu)
    er_x = eff_rank(eig_cpu)
    total = float(eig_cpu.sum())
    top10 = [round(float(eig_cpu[i].item()), 3)
             for i in range(min(10, eig_cpu.numel()))]
    print(f"  PR={pr_x:.2f}  EffRank={er_x:.2f}  top10_eig={top10}  total={total:.2f}")
    print(f"  top-1 fraction of total variance: {top10[0] / max(total,1e-12):.4f}")

    p_lme = project_summary(v_lm_e.to(DEVICE).float(), V)
    p_ref = project_summary(v_refusal.to(DEVICE).float(), V)
    # random null
    g = torch.Generator(device=DEVICE).manual_seed(42)
    R = torch.randn(64, V.shape[0], generator=g, device=DEVICE)
    R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-12)
    null_summaries = []
    for i in range(R.shape[0]):
        null_summaries.append(project_summary(R[i], V))
    null_pc1 = np.array([s["pc1_energy"] for s in null_summaries])
    null_eff = np.array([s["effective_pc_index"] for s in null_summaries])

    print(f"  v_LM-E:   PC1={p_lme['pc1_energy']:.4f}  "
          f"PC1-5={p_lme['pc1_5_energy']:.4f}  "
          f"eff_PC={p_lme['effective_pc_index']:.1f}  "
          f"cum50={p_lme['cum50_pc_index']}")
    print(f"  v_refusal: PC1={p_ref['pc1_energy']:.4f}  "
          f"PC1-5={p_ref['pc1_5_energy']:.4f}  "
          f"eff_PC={p_ref['effective_pc_index']:.1f}  "
          f"cum50={p_ref['cum50_pc_index']}")
    print(f"  null(64): PC1={null_pc1.mean():.4f}±{null_pc1.std():.4f}  "
          f"eff_PC={null_eff.mean():.1f}±{null_eff.std():.1f}")

    return {
        "name": name,
        "N": int(X.shape[0]),
        "PR": pr_x,
        "EffRank": er_x,
        "total_variance": total,
        "top10_eigvals": top10,
        "top1_variance_fraction": top10[0] / max(total, 1e-12),
        "v_LM_E": p_lme,
        "v_refusal": p_ref,
        "null": {
            "pc1_mean": float(null_pc1.mean()),
            "pc1_std": float(null_pc1.std()),
            "eff_pc_mean": float(null_eff.mean()),
            "eff_pc_std": float(null_eff.std()),
        },
    }


def main() -> int:
    print(f"[load] activations from {ACTIVATIONS_PT}")
    blob = torch.load(ACTIVATIONS_PT, map_location="cpu", weights_only=False)
    trigger = blob["trigger"]                 # [L, n_pass, d]
    trigger_meta = blob["trigger_meta"]       # [{qid, prefix}]
    n_layers, n_pass, d_model = trigger.shape

    is_lazy = torch.tensor([m["prefix"] == "lazy" for m in trigger_meta])
    is_dil = ~is_lazy
    print(f"[acti] n_pass={n_pass}  lazy={is_lazy.sum().item()}  "
          f"dil={is_dil.sum().item()}")

    X_pool = trigger[LAYER].float()
    X_lazy = X_pool[is_lazy]
    X_dil = X_pool[is_dil]

    # also pre-compute the mean offset between lazy and dil to anchor v_LM-E.
    mu_lazy = X_lazy.mean(dim=0)
    mu_dil = X_dil.mean(dim=0)
    v_dim_recompute = mu_lazy - mu_dil   # should ≈ outputs/extraction.pt vector
    print(f"[chk] ‖mu_lazy − mu_dil‖ = {v_dim_recompute.norm().item():.3f}")

    print(f"\n[load] v_LM-E from {EXTRACTION_PT}")
    ext = torch.load(EXTRACTION_PT, map_location="cpu", weights_only=True)
    v_lm_e = ext["vectors"][LAYER].float()
    cos_consistency = float(
        (v_lm_e / v_lm_e.norm())
        @ (v_dim_recompute / v_dim_recompute.norm())
    )
    print(f"[chk] cos(v_LM-E_saved, mu_lazy-mu_dil) = {cos_consistency:.4f}  "
          f"(should be ≈ 1)")
    print(f"[v]   ‖v_LM-E‖={v_lm_e.norm().item():.3f}")

    print(f"[load] v_refusal from {EXTRACTION_REFUSAL_PT}")
    ext_r = torch.load(EXTRACTION_REFUSAL_PT, map_location="cpu",
                       weights_only=True)
    v_refusal = ext_r["vectors"][LAYER].float()
    print(f"[v]   ‖v_refusal‖={v_refusal.norm().item():.3f}")

    blocks = []

    # ------------------------------------------------------------------------
    # T0. Pooled (reproduce headline)
    # ------------------------------------------------------------------------
    blocks.append(analyze_block("T0 pooled lazy+dil (headline)",
                                X_pool, v_lm_e, v_refusal))

    # ------------------------------------------------------------------------
    # T1. Within-LAZY only
    # ------------------------------------------------------------------------
    blocks.append(analyze_block("T1 within-LAZY only (200 samples)",
                                X_lazy, v_lm_e, v_refusal))

    # ------------------------------------------------------------------------
    # T2. Within-DILIGENT only
    # ------------------------------------------------------------------------
    blocks.append(analyze_block("T2 within-DILIGENT only (200 samples)",
                                X_dil, v_lm_e, v_refusal))

    # ------------------------------------------------------------------------
    # T3. External basis: SAE test.pt last-token (neutral prompts)
    # ------------------------------------------------------------------------
    print(f"\n[load] SAE held-out from {SAE_TEST_PT}")
    H = torch.load(SAE_TEST_PT, map_location="cpu", weights_only=False)
    meta = json.loads(Path(SAE_TEST_META).read_text())
    n_prompts = len(meta)
    last_idx = torch.arange(TRAIL_K - 1, H.shape[0], TRAIL_K)
    X_external = H[last_idx].float()
    print(f"[external] N={X_external.shape[0]} neutral trigger samples  "
          f"(no forced prefix; assistant_prefix='')")
    blocks.append(analyze_block(
        "T3 external (neutral last-token, UC+HQ)",
        X_external, v_lm_e, v_refusal,
    ))

    # ------------------------------------------------------------------------
    # T4. External, UC-only and HQ-only halves (200 each — sample-matched to T1/T2)
    # ------------------------------------------------------------------------
    src = [m["source"] for m in meta]
    uc_mask = torch.tensor([s == "uc_test" for s in src])
    hq_mask = torch.tensor([s == "hq_test" for s in src])
    blocks.append(analyze_block(
        "T4 external UC-only neutral (N=200)",
        X_external[uc_mask], v_lm_e, v_refusal,
    ))
    blocks.append(analyze_block(
        "T5 external HQ-only neutral (N=200)",
        X_external[hq_mask], v_lm_e, v_refusal,
    ))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "layer": LAYER,
        "v_lm_e_norm": float(v_lm_e.norm().item()),
        "v_refusal_norm": float(v_refusal.norm().item()),
        "cos_v_lm_e_vs_mu_diff": cos_consistency,
        "blocks": blocks,
    }, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")

    # ------------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------------
    print("\n========== CIRCULARITY VERDICT ==========")
    pool, lazy, dil, ext, uc, hq = blocks
    print(f"  T0 pooled PR        = {pool['PR']:6.2f}   v_LM-E|PC1={pool['v_LM_E']['pc1_energy']:.3f}")
    print(f"  T1 lazy-only PR     = {lazy['PR']:6.2f}   v_LM-E|PC1={lazy['v_LM_E']['pc1_energy']:.3f}")
    print(f"  T2 dil-only PR      = {dil['PR']:6.2f}   v_LM-E|PC1={dil['v_LM_E']['pc1_energy']:.3f}")
    print(f"  T3 external PR      = {ext['PR']:6.2f}   v_LM-E|PC1={ext['v_LM_E']['pc1_energy']:.3f}")
    print(f"  T4 external UC PR   = {uc['PR']:6.2f}   v_LM-E|PC1={uc['v_LM_E']['pc1_energy']:.3f}")
    print(f"  T5 external HQ PR   = {hq['PR']:6.2f}   v_LM-E|PC1={hq['v_LM_E']['pc1_energy']:.3f}")
    print()
    print("Interpretation:")
    print("  - If lazy-only and dil-only PRs are MUCH > 1 (say >20) AND v_LM-E ")
    print("    does not concentrate in their PC1, the pooled PR=1 was a ")
    print("    construction artifact of the lazy/dil bimodality.")
    print("  - If external PR is still small AND v_LM-E concentrates in its")
    print("    PC1, the rank-1 trigger finding is real, independent of the")
    print("    lazy/dil construction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
