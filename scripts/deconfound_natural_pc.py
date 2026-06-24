#!/usr/bin/env python3
"""Confound-removal control for v_nat (emotion-paper style, Stage A / CPU).

Borrowed from "Emotion Concepts and their Function in a Large Language Model"
(arXiv:2604.07729, §1.1): they project out of each emotion vector the top
principal components of *neutral-transcript* residual variance, to remove
dataset-generic confounds. Our analog of "neutral" is the DILIGENT class: 135
last-prompt-token residuals from items where the model did NOT evade. Their
top PCs capture generic MuSiQue topic / difficulty / style variance.

Why this matters: the natural protocol is UNPAIRED (65 lazy items vs 135
diligent items are different questions), so the DiM could in principle encode
"which kinds of questions" rather than "about to evade". If v_nat lies mostly
OUTSIDE the diligent-variance subspace, and the deconfounded vector still
passes E2, that objection is dead.

Stage A (this script, CPU only):
  per layer L:
    - PCA on centered DILIGENT residuals;
    - confound subspace = top PCs reaching {25, 50, 75}% cumulative variance;
    - diagnostics: fraction of ||v_nat||^2 inside the subspace (vs the k/d_model
      chance yardstick for a random direction), norm retention, cos(v_deconf,
      v_nat), and observational separation (Cohen's d, AUC) of lazy-vs-diligent
      projections BEFORE and AFTER deconfounding.
  Saves the 50%-variance v_deconf for all layers in extraction.pt format so the
  existing E2 harness consumes it unchanged.

Stage B (GPU, reviewer-rebuttal harness, no code changes):
  CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/causal_control_e2.py \
      --direction outputs/extraction_natural_deconf.pt --layer 12 \
      --tag natural_deconf_L12

Outputs:
    outputs/extraction_natural_deconf.pt
    outputs/natural_deconf_diagnostics.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

IN_RESID = Path("outputs/baseline_natural_resid.pt")
IN_LABELS = Path("outputs/baseline_natural_labels.jsonl")
IN_NATURAL = Path("outputs/extraction_natural.pt")
OUT_PT = Path("outputs/extraction_natural_deconf.pt")
OUT_DIAG = Path("outputs/natural_deconf_diagnostics.json")
GOLDEN_LAYER = 12
VARIANCE_THRESHOLDS = (0.25, 0.50, 0.75)
PRIMARY_THRESHOLD = 0.50  # emotion-paper default


def cohens_d(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pooled-SD Cohen's d between two 1-D projection sets."""
    na, nb = len(a), len(b)
    pooled = (((na - 1) * a.var(unbiased=True) + (nb - 1) * b.var(unbiased=True))
              / (na + nb - 2)).sqrt()
    return float((a.mean() - b.mean()) / pooled.clamp_min(1e-12))


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Exact Mann-Whitney AUC: P(pos > neg) + 0.5 P(pos = neg)."""
    gt = (pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean()
    eq = (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean()
    return float(gt + 0.5 * eq)


def separation(R_L: torch.Tensor, v: torch.Tensor,
               lazy_idx: torch.Tensor, dil_idx: torch.Tensor) -> dict:
    """Observational lazy-vs-diligent separation of <h, v_hat> at one layer."""
    u = v / v.norm().clamp_min(1e-12)
    proj = R_L @ u
    p_lazy, p_dil = proj[lazy_idx], proj[dil_idx]
    return {"cohens_d": cohens_d(p_lazy, p_dil), "auc": auc(p_lazy, p_dil)}


def main() -> int:
    print(f"[load] resid from {IN_RESID}")
    bundle = torch.load(IN_RESID, map_location="cpu", weights_only=True)
    R = bundle["resid"].float()               # [n_layers, n_items, d_model]
    qids: list[str] = bundle["qids"]
    n_layers, n_items, d_model = R.shape
    print(f"[resid] {tuple(R.shape)}")

    print(f"[load] labels from {IN_LABELS}")
    labels = {json.loads(l)["qid"]: json.loads(l)["label"]
              for l in IN_LABELS.open()}
    lazy_idx = torch.tensor([i for i, q in enumerate(qids)
                             if labels.get(q) == "LAZY"], dtype=torch.long)
    dil_idx = torch.tensor([i for i, q in enumerate(qids)
                            if labels.get(q) == "DILIGENT"], dtype=torch.long)
    print(f"[partition] LAZY={len(lazy_idx)}  DILIGENT={len(dil_idx)}")

    print(f"[load] v_nat from {IN_NATURAL}")
    nat = torch.load(IN_NATURAL, map_location="cpu", weights_only=True)
    V = nat["vectors"].float()                # [n_layers, d_model]
    assert V.shape == (n_layers, d_model)

    vectors_by_thr = {t: torch.zeros_like(V) for t in VARIANCE_THRESHOLDS}
    per_layer_diag: list[dict] = []

    for L in range(n_layers):
        X = R[L, dil_idx]                     # [n_dil, d_model]
        Xc = X - X.mean(dim=0, keepdim=True)
        # Economy SVD: rows of Vt are PCs; explained variance = S^2 / (n-1).
        _, S, Vt = torch.linalg.svd(Xc, full_matrices=False)
        evr = (S ** 2) / (S ** 2).sum()
        cum = torch.cumsum(evr, dim=0)

        v = V[L]
        rec: dict = {"layer": L, "v_nat_norm": float(v.norm())}
        for thr in VARIANCE_THRESHOLDS:
            k = int((cum < thr).sum().item()) + 1     # smallest k reaching thr
            P = Vt[:k]                                 # [k, d_model]
            coef = P @ v                               # components inside subspace
            in_frac = float((coef ** 2).sum() / (v ** 2).sum().clamp_min(1e-12))
            v_dec = v - P.T @ coef
            vectors_by_thr[thr][L] = v_dec
            key = f"p{int(thr * 100)}"
            rec[key] = {
                "k": k,
                "chance_in_frac": k / d_model,         # random-direction yardstick
                "in_subspace_frac": in_frac,
                "norm_retention": float(v_dec.norm() / v.norm().clamp_min(1e-12)),
                "cos_with_v_nat": float(
                    (v_dec @ v) / (v_dec.norm() * v.norm()).clamp_min(1e-12)),
            }
        # Observational separation before/after (primary threshold only).
        rec["sep_before"] = separation(R[L], v, lazy_idx, dil_idx)
        rec["sep_after_p50"] = separation(
            R[L], vectors_by_thr[PRIMARY_THRESHOLD][L], lazy_idx, dil_idx)
        per_layer_diag.append(rec)

    # ---- report at the causal layer ----
    g = per_layer_diag[GOLDEN_LAYER]
    print(f"\n[L{GOLDEN_LAYER}] ‖v_nat‖={g['v_nat_norm']:.4f}")
    print(f"  {'thr':>4} | {'k':>3} {'chance':>7} {'in-frac':>7} "
          f"{'retain':>6} {'cos':>5}")
    for thr in VARIANCE_THRESHOLDS:
        m = g[f"p{int(thr * 100)}"]
        print(f"  {int(thr*100):>3}% | {m['k']:>3} {m['chance_in_frac']:>7.4f} "
              f"{m['in_subspace_frac']:>7.4f} {m['norm_retention']:>6.3f} "
              f"{m['cos_with_v_nat']:>5.3f}")
    print(f"  separation d:   before={g['sep_before']['cohens_d']:+.3f}  "
          f"after(p50)={g['sep_after_p50']['cohens_d']:+.3f}")
    print(f"  separation AUC: before={g['sep_before']['auc']:.3f}  "
          f"after(p50)={g['sep_after_p50']['auc']:.3f}")

    # ---- persist (primary = 50% variance, extras stashed) ----
    OUT_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vectors": vectors_by_thr[PRIMARY_THRESHOLD],
            "vectors_p25": vectors_by_thr[0.25],
            "vectors_p75": vectors_by_thr[0.75],
            "n_lazy": int(len(lazy_idx)),
            "n_dil": int(len(dil_idx)),
            "config": {
                "extraction_protocol": "natural_DiM_minus_diligent_PCs",
                "confound_basis": "DILIGENT-only residuals, within-class centered",
                "primary_variance_threshold": PRIMARY_THRESHOLD,
                "source_direction": str(IN_NATURAL),
                "reference": "arXiv:2604.07729 confound-removal recipe",
            },
        },
        OUT_PT,
    )
    print(f"\n[io] wrote {OUT_PT}")

    OUT_DIAG.write_text(json.dumps({
        "status": "ok",
        "golden_layer": GOLDEN_LAYER,
        "thresholds": list(VARIANCE_THRESHOLDS),
        "primary_threshold": PRIMARY_THRESHOLD,
        "per_layer": per_layer_diag,
    }, indent=2))
    print(f"[io] wrote {OUT_DIAG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
