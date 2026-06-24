#!/usr/bin/env python3
"""Direction-encoding follow-up to scripts/sae_preflight.py.

The first preflight pass found:
 - Reconstruction EV is catastrophically negative on Instruct activations
   (distribution shift from Base+SlimPajama training data).
 - L0(sae.encode(v_unit)) was 0 for every direction including random ones,
   because the JumpReLU threshold (2.14 uniform) blocks unit-magnitude inputs
   from clearing the gate. So the L0-contrast test was degenerate.

The right measure of "what features does v_LM-E load onto?" with a JumpReLU
SAE is the PRE-THRESHOLD encoder projection (W_enc^T v + b_enc), which is
independent of the gating decision. We also report L0 at the typical
activation magnitude (~RMS of real activations) so the comparison can be
made apples-to-apples with the L0_real distribution.

This script reuses the cached SAE; no model load needed (~5s total).

Usage:
    uv run python scripts/sae_preflight_directions.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402

LME_PATH = "outputs/extraction.pt"
REFUSAL_PATH = "outputs/extraction_refusal.pt"
PREFLIGHT_PATH = Path("outputs/sae_preflight.json")
OUT_PATH = Path("outputs/sae_preflight_directions.json")
SAE_RELEASE = "llama_scope_lxr_8x"
SAE_ID = "l12r_8x"
LAYER = 12
TOP_K = 20
N_RANDOM = 256


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[load] SAE  release={SAE_RELEASE}  id={SAE_ID} on {device} ...")
    from sae_lens import SAE
    t0 = time.time()
    sae = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=device)
    sae = sae.to(torch.float32).eval()
    threshold = sae.threshold  # (d_sae,)
    W_enc = sae.W_enc          # (d_in, d_sae)
    b_enc = sae.b_enc          # (d_sae,)
    print(f"[load] took {time.time()-t0:.1f}s  W_enc={tuple(W_enc.shape)}  "
          f"thresh_mean={threshold.mean():.3f}  thresh_min={threshold.min():.3f}  "
          f"thresh_max={threshold.max():.3f}")
    print(f"[load] ||W_enc[:,j]|| mean={W_enc.norm(dim=0).mean():.4f}  "
          f"min={W_enc.norm(dim=0).min():.4f}  max={W_enc.norm(dim=0).max():.4f}")

    # Pull typical activation norm from the previous preflight (mean ||x||).
    # Recon-null MSE_mean ≈ 4741 with R_norm matched to activations; from
    # MSE = (4741) and 4096-D, per-coord variance ~4741/4096 ~ 1.16 of the
    # NULL recon residual. But the simpler route: x_var was ~4.1 per coord,
    # so |x|^2 ~ 4096*4.1 ≈ 16800 → |x| ≈ 130. Use 130 as scale_real.
    # Also try alpha-scale of |v_lme_at_layer| = 8.21 (its natural raw norm).
    scale_real = 130.0
    scale_raw_lme = 8.206  # from extracted vectors

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float().to(device)
    norm_v_lme = v_lme.norm().item()
    v_lme_u = v_lme / max(norm_v_lme, 1e-8)
    print(f"\n[v_LM-E] raw_norm = {norm_v_lme:.3f}")

    v_refu_u = None
    try:
        refu = load_extraction(REFUSAL_PATH)
        v_refu = refu.vectors[LAYER].float().to(device)
        norm_v_refu = v_refu.norm().item()
        v_refu_u = v_refu / max(norm_v_refu, 1e-8)
        print(f"[v_refusal] raw_norm = {norm_v_refu:.3f}")
    except Exception as e:
        print(f"[WARN] could not load refusal extraction: {e}")

    def encode_full(v_batch: torch.Tensor) -> dict:
        """v_batch: (B, d_in). Returns dict with pre/post threshold stats."""
        v = v_batch.to(dtype=W_enc.dtype, device=W_enc.device)
        # Pre-threshold encoder projection (linear; what features the direction
        # loads onto, independent of JumpReLU gating).
        z = v @ W_enc + b_enc           # (B, d_sae)
        # Margins above threshold per feature
        margin = z - threshold           # (B, d_sae)
        # Post-threshold L0 (JumpReLU style: feature fires iff z > threshold,
        # and we read out z; though Llama-Scope outputs z * gate).
        gate = (margin > 0).float()
        post = z * gate
        l0_post = (gate > 0.5).sum(dim=-1).float()
        # Pre-threshold "intent" signal: how strongly does v_batch project on
        # each W_enc row (centered by b_enc)?
        return {
            "pre_z": z.cpu(),
            "post": post.cpu(),
            "l0_post": l0_post.cpu(),
            "margin_max": margin.max(dim=-1).values.cpu(),
            "n_above_thresh": gate.sum(dim=-1).cpu(),
        }

    # ---- v_LM-E at multiple scales ----
    rows_lme: list[dict] = []
    for label, scale in [("unit", 1.0), ("raw_norm", scale_raw_lme),
                          ("activation_RMS", scale_real)]:
        v = (v_lme_u * scale).unsqueeze(0)
        out = encode_full(v)
        pre_z = out["pre_z"][0]
        post = out["post"][0]
        abs_pre = pre_z.abs()
        topv, topi = abs_pre.topk(TOP_K)
        rows_lme.append({
            "scale_label": label,
            "scale": float(scale),
            "n_features_above_threshold": int(out["n_above_thresh"][0].item()),
            "L0_post": int(out["l0_post"][0].item()),
            "max_pre_z": float(pre_z.max().item()),
            "max_margin": float(out["margin_max"][0].item()),
            "L1_pre": float(abs_pre.sum().item()),
            "L2_pre": float(pre_z.norm().item()),
            "top_features_by_abs_pre": [
                {"feat_id": int(topi[i].item()),
                 "pre_z": float(pre_z[topi[i]].item()),
                 "post": float(post[topi[i]].item())}
                for i in range(TOP_K)
            ],
        })
        print(f"\n[v_LM-E@{label}] scale={scale:.3f}  "
              f"max_pre_z={pre_z.max():.3f}  max_margin={out['margin_max'][0]:.3f}  "
              f"L0_post={int(out['l0_post'][0])}  "
              f"top-{TOP_K} feat ids (by |pre_z|): "
              f"{[int(topi[i].item()) for i in range(min(10,TOP_K))]}")

    # ---- v_refusal at activation_RMS only ----
    rows_refu: dict | None = None
    feat_cos_lme_refu = None
    topK_overlap = None
    if v_refu_u is not None:
        v = (v_refu_u * scale_real).unsqueeze(0)
        out = encode_full(v)
        pre_z = out["pre_z"][0]
        post = out["post"][0]
        abs_pre = pre_z.abs()
        topv, topi = abs_pre.topk(TOP_K)
        rows_refu = {
            "scale_label": "activation_RMS",
            "scale": scale_real,
            "n_features_above_threshold": int(out["n_above_thresh"][0].item()),
            "L0_post": int(out["l0_post"][0].item()),
            "max_pre_z": float(pre_z.max().item()),
            "max_margin": float(out["margin_max"][0].item()),
            "L1_pre": float(abs_pre.sum().item()),
            "L2_pre": float(pre_z.norm().item()),
            "top_features_by_abs_pre": [
                {"feat_id": int(topi[i].item()),
                 "pre_z": float(pre_z[topi[i]].item()),
                 "post": float(post[topi[i]].item())}
                for i in range(TOP_K)
            ],
        }
        print(f"\n[v_refusal@activation_RMS] L0_post={int(out['l0_post'][0])}  "
              f"max_pre_z={pre_z.max():.3f}  "
              f"top-{TOP_K} feat ids: "
              f"{[int(topi[i].item()) for i in range(min(10,TOP_K))]}")

        # Compare top-K sets
        lme_top_acti = rows_lme[2]  # activation_RMS scale
        lme_topset = {t["feat_id"] for t in lme_top_acti["top_features_by_abs_pre"]}
        refu_topset = {t["feat_id"] for t in rows_refu["top_features_by_abs_pre"]}
        topK_overlap = len(lme_topset & refu_topset)
        # Cosine in pre-threshold feature space (full)
        v1 = (v_lme_u * scale_real).unsqueeze(0)
        v2 = (v_refu_u * scale_real).unsqueeze(0)
        z1 = (v1 @ W_enc + b_enc).squeeze(0).cpu()
        z2 = (v2 @ W_enc + b_enc).squeeze(0).cpu()
        feat_cos_lme_refu = float(
            (z1 / (z1.norm() + 1e-8) * z2 / (z2.norm() + 1e-8)).sum().item()
        )
        print(f"[overlap] top-{TOP_K} overlap = {topK_overlap}/{TOP_K}  "
              f"feature-space cos(pre_z) = {feat_cos_lme_refu:+.4f}")

    # ---- Random direction null at activation_RMS ----
    g = torch.Generator(device=device).manual_seed(0)
    R = torch.randn(N_RANDOM, sae.cfg.d_in, generator=g, device=device,
                    dtype=torch.float32)
    R = R / R.norm(dim=-1, keepdim=True) * scale_real
    out_R = encode_full(R)
    null_l0 = out_R["l0_post"]
    null_max_pre = out_R["pre_z"].abs().max(dim=-1).values
    null_max_margin = out_R["margin_max"]
    print(f"\n[null] {N_RANDOM} random unit dirs scaled to {scale_real:.0f}:")
    print(f"[null]  L0_post:    mean={null_l0.mean():.1f}  "
          f"p50={null_l0.median():.1f}  "
          f"p10={null_l0.quantile(0.1):.1f}  "
          f"p90={null_l0.quantile(0.9):.1f}")
    print(f"[null]  max_pre_z:  mean={null_max_pre.mean():.3f}  "
          f"p50={null_max_pre.median():.3f}  "
          f"p90={null_max_pre.quantile(0.9):.3f}")
    print(f"[null]  max_margin: mean={null_max_margin.mean():.3f}  "
          f"p50={null_max_margin.median():.3f}  "
          f"p90={null_max_margin.quantile(0.9):.3f}")

    # Build comparable stats for v_LM-E at activation_RMS for the z-score
    lme_acti = rows_lme[2]
    l0_lme = lme_acti["L0_post"]
    if null_l0.std().item() > 0:
        l0_zscore = (l0_lme - null_l0.mean().item()) / null_l0.std().item()
    else:
        l0_zscore = float("nan")
    l0_ratio = l0_lme / max(null_l0.mean().item(), 1.0)
    print(f"\n[contrast] v_LM-E L0_post={l0_lme}  random L0_post mean={null_l0.mean():.1f}  "
          f"  ratio={l0_ratio:.3f}  z-score={l0_zscore:+.2f}")

    # ---- Revised verdict ----
    cos_recon = 0.7346       # from previous preflight, for narrative
    if l0_lme < 50 and l0_ratio < 0.5:
        verdict = "PARTIAL_PROCEED"
        msg = ("v_LM-E is sparsely encoded at typical activation magnitude "
               "(L0 below 50) and meaningfully sparser than random directions "
               "(ratio < 0.5). Reconstruction on Instruct is poor (cos~0.73, "
               "EV<0), so the framing is 'decoder-direction intervention guided "
               "by Llama-Scope features', not 'circuit-level ablation'. "
               "Behavioral test still required.")
    elif l0_ratio < 0.5 and l0_lme < 200:
        verdict = "PARTIAL"
        msg = ("v_LM-E is sparser than random in this dictionary but at a mixture "
               "scale. Workable as a feature-mixture story; reconstruction is "
               "poor on Instruct.")
    elif l0_lme >= 200 or l0_ratio >= 0.5:
        verdict = "PIVOT"
        msg = ("Neither sparse encoding nor meaningful contrast against random "
               "directions. Switch primitive (Instruct-trained SAE if available, "
               "or direct-direction intervention).")
    else:
        verdict = "PARTIAL"
        msg = "Borderline; manual inspection needed."

    out = {
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "layer": LAYER,
        "threshold_value": float(threshold.mean().item()),
        "W_enc_col_norm_mean": float(W_enc.norm(dim=0).mean().item()),
        "scale_real_activation_RMS": scale_real,
        "v_LM_E_at_scales": rows_lme,
        "v_refusal_at_activation_RMS": rows_refu,
        "feature_space_cos_pre_z_lme_refusal": feat_cos_lme_refu,
        "topK_overlap_lme_refusal": topK_overlap,
        "null_direction": {
            "n": N_RANDOM,
            "scale": scale_real,
            "L0_mean": float(null_l0.mean().item()),
            "L0_p50": float(null_l0.median().item()),
            "L0_p10": float(null_l0.quantile(0.1).item()),
            "L0_p90": float(null_l0.quantile(0.9).item()),
            "L0_max": int(null_l0.max().item()),
            "max_pre_z_mean": float(null_max_pre.mean().item()),
            "max_margin_mean": float(null_max_margin.mean().item()),
        },
        "L0_zscore_v_lme_at_activation_RMS": float(l0_zscore),
        "L0_ratio_v_lme_over_null": float(l0_ratio),
        "verdict": verdict,
        "verdict_msg": msg,
        "note": ("Revised after first preflight found L0=0 at unit-magnitude "
                 "directions due to JumpReLU threshold (2.14). All encoding "
                 "stats reported here at activation-RMS scale (~130)."),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 78)
    print(f"  REVISED VERDICT (directions): {verdict}")
    print("=" * 78)
    print(f"  {msg}")
    print(f"[io] wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
