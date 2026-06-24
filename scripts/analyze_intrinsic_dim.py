#!/usr/bin/env python3
"""Compute centered participation-ratio, effective rank, and v_LM-E/v_refusal
PC projections on the L12 trigger manifold (and full per-layer PR trajectory).

Loads outputs/intrinsic_dim/activations.pt produced by
scripts/extract_intrinsic_dim_activations.py.

Three measurements, each with the SAME centering convention (subtract per-set
mean before covariance) so that "dimension" is variance-around-the-mean, never
mean offset:

  A. PR(N) and EffRank(N) convergence curve at L12 for trigger vs normal,
     subsampled at matched N ∈ {50, 100, 200, 400} (B=8 bootstrap subsets each).
     Trigger samples are capped at 400 (n_pass); normal is capped at
     n_pass * K_NORMAL. Also reports extended-N curve for normal to show that
     it keeps growing while trigger saturates.

  B. Cross-layer PR / EffRank trajectory at fixed matched N (=400) across all
     32 layers. Goal: identify where the low-dimensional trigger phenomenon
     emerges and how it evolves.

  C. SVD trigger-L12 (centered). Project:
       - v_LM-E^L12   (outputs/extraction.pt)
       - v_refusal^L12 (outputs/extraction_refusal.pt)
       - 64 random unit vectors (orthogonal-isotropic null)
     onto the PC basis. Report:
       - per-PC squared coefficient |c_i|^2 (sums to 1 for unit input)
       - cumulative energy CDF
       - "effective PC index" = Σ i * |c_i|^2 (weighted mean PC index)
       - "tail energy" = energy in PCs with index >= floor(PR_trigger)

Outputs:
    outputs/intrinsic_dim/dim_metrics.json   (scalars + per-PC summaries)
    outputs/intrinsic_dim/dim_metrics.npz    (full coefficient + eigval arrays)

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/analyze_intrinsic_dim.py
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

ACTIVATIONS_PT = "outputs/intrinsic_dim/activations.pt"
EXTRACTION_PT = "outputs/extraction.pt"
EXTRACTION_REFUSAL_PT = "outputs/extraction_refusal.pt"

OUT_JSON = Path("outputs/intrinsic_dim/dim_metrics.json")
OUT_NPZ = Path("outputs/intrinsic_dim/dim_metrics.npz")

L_HEADLINE = 12              # layer the directions were extracted at
N_GRID = [50, 100, 200, 400] # matched convergence points
N_EXTENDED = [800, 1600, 3200, 6400, 12000]  # normal-only extended curve
N_BOOTSTRAP = 8              # subsets per N (sampled without replacement)
N_RANDOM_NULL = 64           # random unit directions for the projection null
SEED_BOOT = 7331
SEED_NULL = 4242

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Centered covariance utilities
# ----------------------------------------------------------------------------
def centered_eigvals(X: torch.Tensor) -> torch.Tensor:
    """Eigenvalues (descending) of the (N-1)-normalized centered covariance.

    X: [N, D] float32. Returns eigvals length min(N - 1, D).
    Uses SVD on the centered matrix => avoids forming D x D when N << D.
    """
    Xc = X - X.mean(dim=0, keepdim=True)
    # singular values s of Xc satisfy eigvals(Xc^T Xc / (N-1)) = s^2 / (N-1)
    s = torch.linalg.svdvals(Xc)
    N = X.shape[0]
    eigvals = (s.float() ** 2) / max(N - 1, 1)
    return eigvals.sort(descending=True).values


def participation_ratio(eigvals: torch.Tensor) -> float:
    e = eigvals[eigvals > 0]
    if e.numel() == 0:
        return 0.0
    s1 = float(e.sum())
    s2 = float((e * e).sum())
    return (s1 * s1) / s2


def effective_rank(eigvals: torch.Tensor) -> float:
    e = eigvals[eigvals > 0]
    if e.numel() == 0:
        return 0.0
    p = e / e.sum()
    H = float(-(p * (p + 1e-30).log()).sum())
    return math.exp(H)


def pr_curve(X_pool: torch.Tensor, n_grid: list[int],
             n_boot: int, seed: int) -> dict:
    """Bootstrap PR/EffRank at each N (random subsets without replacement).

    Returns {"N": [...], "pr_mean": [...], "pr_std": [...],
             "er_mean": [...], "er_std": [...]}.
    """
    g = torch.Generator().manual_seed(seed)
    N_total = X_pool.shape[0]
    out = {"N": [], "pr_mean": [], "pr_std": [],
           "er_mean": [], "er_std": []}
    for N in n_grid:
        if N > N_total:
            continue
        prs, ers = [], []
        for _ in range(n_boot):
            idx = torch.randperm(N_total, generator=g)[:N]
            sub = X_pool[idx].to(DEVICE).float()
            eig = centered_eigvals(sub).cpu()
            prs.append(participation_ratio(eig))
            ers.append(effective_rank(eig))
        out["N"].append(N)
        out["pr_mean"].append(float(np.mean(prs)))
        out["pr_std"].append(float(np.std(prs)))
        out["er_mean"].append(float(np.mean(ers)))
        out["er_std"].append(float(np.std(ers)))
    return out


# ----------------------------------------------------------------------------
# Projection on PC basis
# ----------------------------------------------------------------------------
def project_on_trigger_pcs(X_trigger_L12: torch.Tensor,
                           v_named: dict[str, torch.Tensor],
                           n_null: int,
                           seed: int) -> dict:
    """SVD of centered trigger L12 -> project each direction.

    Returns dict with:
        eigvals_trigger:  [r]
        coeffs:           {name: [r]} for each named direction
        coeffs_null:      [n_null, r]  random unit vectors
    """
    X = X_trigger_L12.to(DEVICE).float()
    Xc = X - X.mean(dim=0, keepdim=True)
    # full SVD (V columns are PC directions of size d_model)
    U, s, Vt = torch.linalg.svd(Xc, full_matrices=False)
    V = Vt.T                                   # [d_model, r]
    eigvals = (s.float() ** 2) / max(X.shape[0] - 1, 1)
    r = V.shape[1]
    d = V.shape[0]

    coeffs: dict[str, np.ndarray] = {}
    for name, v in v_named.items():
        v = v.to(DEVICE).float()
        v_hat = v / v.norm().clamp_min(1e-12)
        c = (V.T @ v_hat).cpu().numpy()         # [r]
        coeffs[name] = c

    g = torch.Generator(device=DEVICE).manual_seed(seed)
    R = torch.randn(n_null, d, generator=g, device=DEVICE)
    R = R / R.norm(dim=1, keepdim=True).clamp_min(1e-12)
    coeffs_null = (R @ V).cpu().numpy()         # [n_null, r]

    return {
        "eigvals": eigvals.cpu().numpy(),
        "coeffs": coeffs,
        "coeffs_null": coeffs_null,
    }


def spectral_concentration(coeffs: np.ndarray, eigvals: np.ndarray,
                           pr_int: int) -> dict:
    """Summary metrics for how a direction sits on the PC spectrum.

    - effective_pc_index = Σ i * c_i^2   (weighted-mean PC index)
    - tail_energy        = Σ_{i >= pr_int} c_i^2
                           (fraction of v that lives in PCs beyond the
                            participation-ratio-many "active" directions)
    - cum50_pc_index     = smallest k where Σ_{i<k} c_i^2 >= 0.5
    """
    c2 = coeffs.astype(np.float64) ** 2
    c2 = c2 / max(c2.sum(), 1e-30)            # safety renormalize
    idx = np.arange(len(c2))
    eff_pc = float((idx * c2).sum())
    tail = float(c2[pr_int:].sum()) if pr_int < len(c2) else 0.0
    cum = c2.cumsum()
    cum50 = int(np.searchsorted(cum, 0.5))
    return {
        "effective_pc_index": eff_pc,
        "tail_energy_beyond_PR": tail,
        "cum50_pc_index": cum50,
        "total_energy": float(c2.sum()),  # sanity ≈ 1.0
    }


# ----------------------------------------------------------------------------
def main() -> int:
    print(f"[load] activations from {ACTIVATIONS_PT}")
    blob = torch.load(ACTIVATIONS_PT, map_location="cpu", weights_only=False)
    trigger = blob["trigger"]      # [L, n_pass, d_model] fp16
    normal = blob["normal"]        # [L, n_pass*K, d_model] fp16
    cfg = blob["config"]
    n_layers, n_pass, d_model = trigger.shape
    print(f"[acti] trigger={tuple(trigger.shape)}  "
          f"normal={tuple(normal.shape)}  cfg={cfg}")

    print(f"[load] v_LM-E from {EXTRACTION_PT}")
    ext = torch.load(EXTRACTION_PT, map_location="cpu", weights_only=True)
    v_lm_e = ext["vectors"][L_HEADLINE].float()
    print(f"[v_LM-E] L{L_HEADLINE} ‖v‖={v_lm_e.norm().item():.3f}")

    print(f"[load] v_refusal from {EXTRACTION_REFUSAL_PT}")
    ext_r = torch.load(EXTRACTION_REFUSAL_PT, map_location="cpu",
                       weights_only=True)
    v_refusal = ext_r["vectors"][L_HEADLINE].float()
    print(f"[v_refusal] L{L_HEADLINE} ‖v‖={v_refusal.norm().item():.3f}")

    # ------------------------------------------------------------------------
    # A. PR(N) convergence at L12, trigger vs normal
    # ------------------------------------------------------------------------
    print(f"\n=== A. PR(N) convergence at L{L_HEADLINE} ===")
    t0 = time.time()
    pr_trigger_L = pr_curve(trigger[L_HEADLINE], N_GRID, N_BOOTSTRAP,
                            SEED_BOOT)
    pr_normal_L = pr_curve(normal[L_HEADLINE], N_GRID + N_EXTENDED,
                           N_BOOTSTRAP, SEED_BOOT + 1)
    print(f"[A] trigger PR: " +
          " ".join(f"N={N}:{pr:.1f}±{sd:.1f}"
                   for N, pr, sd in zip(pr_trigger_L["N"],
                                        pr_trigger_L["pr_mean"],
                                        pr_trigger_L["pr_std"])))
    print(f"[A] normal  PR: " +
          " ".join(f"N={N}:{pr:.1f}"
                   for N, pr in zip(pr_normal_L["N"],
                                    pr_normal_L["pr_mean"])))
    print(f"[A] trigger ER: " +
          " ".join(f"N={N}:{er:.1f}"
                   for N, er in zip(pr_trigger_L["N"],
                                    pr_trigger_L["er_mean"])))
    print(f"[A] elapsed {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------------
    # B. Cross-layer trajectory at matched N
    # ------------------------------------------------------------------------
    N_MATCHED = min(n_pass, normal.shape[1])
    N_MATCHED = min(N_MATCHED, 400)  # cap by trigger pool
    print(f"\n=== B. Cross-layer PR / EffRank @ N={N_MATCHED} ===")
    t0 = time.time()
    g = torch.Generator().manual_seed(SEED_BOOT + 2)
    idx_t = torch.randperm(n_pass, generator=g)[:N_MATCHED]
    g2 = torch.Generator().manual_seed(SEED_BOOT + 3)
    idx_n = torch.randperm(normal.shape[1], generator=g2)[:N_MATCHED]
    layer_metrics = []
    for L in range(n_layers):
        e_t = centered_eigvals(trigger[L, idx_t].to(DEVICE).float()).cpu()
        e_n = centered_eigvals(normal[L, idx_n].to(DEVICE).float()).cpu()
        pr_t = participation_ratio(e_t)
        pr_n = participation_ratio(e_n)
        er_t = effective_rank(e_t)
        er_n = effective_rank(e_n)
        layer_metrics.append({"layer": L,
                              "pr_trigger": pr_t, "pr_normal": pr_n,
                              "er_trigger": er_t, "er_normal": er_n})
        marker = " <<<" if L == L_HEADLINE else ""
        print(f"  L{L:2d}  trig PR={pr_t:6.1f} ER={er_t:6.1f}  "
              f"norm PR={pr_n:6.1f} ER={er_n:6.1f}  ratio={pr_n/max(pr_t,1):5.2f}x"
              + marker)
    print(f"[B] elapsed {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------------
    # C. PC projection at L12
    # ------------------------------------------------------------------------
    print(f"\n=== C. PC projection on L{L_HEADLINE} trigger basis ===")
    t0 = time.time()
    proj = project_on_trigger_pcs(
        trigger[L_HEADLINE],
        {"v_LM_E": v_lm_e, "v_refusal": v_refusal},
        N_RANDOM_NULL, SEED_NULL,
    )
    eig_trig = proj["eigvals"]
    # use trigger PR @ N=400 as the "active dim count" threshold
    pr_trigger_full = float([row["pr_trigger"] for row in layer_metrics
                             if row["layer"] == L_HEADLINE][0])
    pr_int = int(round(pr_trigger_full))
    print(f"[C] using PR_trigger(L{L_HEADLINE})={pr_trigger_full:.1f}  "
          f"=> tail boundary PC index = {pr_int}")
    concentration = {}
    for name, c in proj["coeffs"].items():
        m = spectral_concentration(c, eig_trig, pr_int)
        concentration[name] = m
        print(f"  {name:11s}  eff_PC_idx={m['effective_pc_index']:7.1f}  "
              f"cum50_PC={m['cum50_pc_index']:4d}  "
              f"tail≥PR={m['tail_energy_beyond_PR']:.3f}")

    null_metrics = [
        spectral_concentration(proj["coeffs_null"][i], eig_trig, pr_int)
        for i in range(proj["coeffs_null"].shape[0])
    ]
    null_eff = np.array([m["effective_pc_index"] for m in null_metrics])
    null_cum50 = np.array([m["cum50_pc_index"] for m in null_metrics])
    null_tail = np.array([m["tail_energy_beyond_PR"] for m in null_metrics])
    print(f"  null({N_RANDOM_NULL}) eff_PC_idx={null_eff.mean():7.1f}"
          f"±{null_eff.std():.1f}  cum50_PC={null_cum50.mean():.1f}"
          f"±{null_cum50.std():.1f}  "
          f"tail≥PR={null_tail.mean():.3f}±{null_tail.std():.3f}")
    print(f"[C] elapsed {time.time()-t0:.1f}s")

    # ------------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------------
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "config": cfg,
        "layer_headline": L_HEADLINE,
        "A_pr_curve_L12": {
            "trigger": pr_trigger_L,
            "normal": pr_normal_L,
        },
        "B_cross_layer": {
            "N_matched": N_MATCHED,
            "per_layer": layer_metrics,
        },
        "C_projection_L12": {
            "pr_trigger_used_for_tail_boundary": pr_trigger_full,
            "tail_boundary_PC_index": pr_int,
            "directions": concentration,
            "null_summary": {
                "n_null": int(N_RANDOM_NULL),
                "effective_pc_index_mean": float(null_eff.mean()),
                "effective_pc_index_std": float(null_eff.std()),
                "cum50_pc_index_mean": float(null_cum50.mean()),
                "cum50_pc_index_std": float(null_cum50.std()),
                "tail_energy_mean": float(null_tail.mean()),
                "tail_energy_std": float(null_tail.std()),
            },
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")

    np.savez(
        OUT_NPZ,
        eigvals_trigger_L12=eig_trig,
        coeffs_v_lm_e=proj["coeffs"]["v_LM_E"],
        coeffs_v_refusal=proj["coeffs"]["v_refusal"],
        coeffs_null=proj["coeffs_null"],
    )
    print(f"[io] wrote {OUT_NPZ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
