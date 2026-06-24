#!/usr/bin/env python3
"""Decompose v_LM-E^L12 through the trailing-32 BatchTopK→JumpReLU SAE.

Steps (a) and (b) of the user's 2026-05-22 decomposition plan:

  (a) Top-k SAE features by mean encoder activation on held-out
      trailing-32 LAST-TOKEN rows (the slice where v_LM-E lives —
      confirmed in lazymode/extract.py: resid[-1] only).
  (b) Decoder cosine alignment between each candidate feature's
      decoder column W_dec[:, j] and v_LM-E^L12.

Plus a direct probe: feed v_LM-E itself through the SAE encoder and
report L0 + top features (sae_preflight_directions.py pattern).

Acceptance is framed on (c) — the behavioral ablation dose-response —
which is a separate LM-forward experiment (not run here).

Outputs:
    outputs/sae_decompose_v_lm_e.json  (structured)

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_decompose_v_lm_e.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_lens import TrainingSAE  # noqa: E402

LAYER = 12
TRAIL_K = 32
TOP_N = 32  # report top-N by encoder activation
CKPT = "outputs/sae_trailing32/run_20260522_135426/final_50003968"
V_LM_E_PT = "outputs/extraction.pt"
TEST_PT = "data/sae_train_trailing32/test.pt"
TEST_META = "data/sae_train_trailing32/test_meta.json"
OUT_JSON = "outputs/sae_decompose_v_lm_e.json"


def main() -> int:
    print(f"[load] SAE from {CKPT}")
    sae = TrainingSAE.load_from_disk(CKPT).to("cuda")
    sae.eval()
    print(f"[sae] d_in={sae.cfg.d_in}  d_sae={sae.cfg.d_sae}  arch={sae.cfg.architecture()}")
    W_dec = sae.W_dec.detach().float()  # [d_sae, d_in]
    print(f"[sae] W_dec={tuple(W_dec.shape)}  ‖rows‖ med={W_dec.norm(dim=-1).median().item():.3f}")

    print(f"\n[load] v_LM-E from {V_LM_E_PT}")
    ext = torch.load(V_LM_E_PT, map_location="cpu", weights_only=True)
    v = ext["vectors"][LAYER].to("cuda").float()  # [d_in]
    v_norm = v.norm().item()
    v_hat = v / v_norm
    print(f"[v]   v_LM-E^L{LAYER}: ‖v‖={v_norm:.4f}  dim={v.shape[0]}")

    print(f"\n[load] held-out test activations from {TEST_PT}")
    H = torch.load(TEST_PT, weights_only=False).to("cuda")  # [n_prompts*32, 4096]
    meta = json.loads(Path(TEST_META).read_text())
    n_prompts = len(meta)
    assert H.shape[0] == n_prompts * TRAIL_K, f"{H.shape[0]} vs {n_prompts*TRAIL_K}"
    print(f"[H]   {tuple(H.shape)}  {n_prompts} prompts")

    src = [m["source"] for m in meta]
    uc_mask_prompt = torch.tensor([s == "uc_test" for s in src], device="cuda")
    hq_mask_prompt = torch.tensor([s == "hq_test" for s in src], device="cuda")

    # Last-token slice (position 31 of every prompt). v_LM-E lives here.
    last_pos = torch.arange(TRAIL_K - 1, H.shape[0], TRAIL_K, device="cuda")
    H_last_all = H[last_pos]  # [n_prompts, d_in]
    H_last_uc = H_last_all[uc_mask_prompt]
    H_last_hq = H_last_all[hq_mask_prompt]
    print(f"[slice] H_last_all={tuple(H_last_all.shape)}  "
          f"UC={H_last_uc.shape[0]}  HQ={H_last_hq.shape[0]}")

    # ----------------------------------------------------------------------
    # (a) Top-k by mean encoder activation on held-out last-token rows
    # ----------------------------------------------------------------------
    with torch.no_grad():
        z_all = sae.encode(H_last_all)                # [N, d_sae]
        z_uc = sae.encode(H_last_uc)
        z_hq = sae.encode(H_last_hq)

    def topk_by_mean_activation(z: torch.Tensor, top_n: int) -> tuple[torch.Tensor, torch.Tensor]:
        # mean over all rows of (non-negative) activations
        mean_act = z.float().mean(dim=0)              # [d_sae]
        vals, idx = mean_act.topk(top_n)
        return idx, vals

    idx_all, val_all = topk_by_mean_activation(z_all, TOP_N)
    idx_uc, val_uc = topk_by_mean_activation(z_uc, TOP_N)
    idx_hq, val_hq = topk_by_mean_activation(z_hq, TOP_N)
    print(f"\n[a] top-{TOP_N} by mean encoder activation (held-out last-token)")
    print(f"    all  | top-1 feat={idx_all[0].item():5d}  mean_act={val_all[0].item():.3f}")
    print(f"    UC   | top-1 feat={idx_uc[0].item():5d}  mean_act={val_uc[0].item():.3f}")
    print(f"    HQ   | top-1 feat={idx_hq[0].item():5d}  mean_act={val_hq[0].item():.3f}")

    # ----------------------------------------------------------------------
    # (b) Decoder cosine alignment with v_LM-E
    #     For each candidate feature j, cos(W_dec[j], v_LM-E).
    # ----------------------------------------------------------------------
    W_dec_norm = W_dec / (W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    cos_all = (W_dec_norm @ v_hat).detach().float()   # [d_sae]
    # Top alignment by |cos|
    top_pos = cos_all.topk(TOP_N)
    top_neg = (-cos_all).topk(TOP_N)
    print(f"\n[b] decoder ⟨W_dec[j], v̂_LM-E⟩ — top by signed cosine")
    print(f"    +cos top-1: feat={top_pos.indices[0].item():5d}  "
          f"cos={top_pos.values[0].item():+.4f}")
    print(f"    -cos top-1: feat={top_neg.indices[0].item():5d}  "
          f"cos={-top_neg.values[0].item():+.4f}")

    # Combined: top-k features by encoder activation, REPORT their decoder cosines.
    cos_at_top_act = cos_all[idx_all]                  # [TOP_N]
    print(f"\n[a∩b] top-{TOP_N} feats by mean-act, decoder cosine with v_LM-E:")
    for r in range(min(TOP_N, 16)):
        j = idx_all[r].item()
        mean_act_j = val_all[r].item()
        cos_j = cos_at_top_act[r].item()
        print(f"    rank {r:2d}  feat={j:5d}  mean_act={mean_act_j:7.3f}  "
              f"cos(W_dec[j], v̂)={cos_j:+.4f}")

    # ----------------------------------------------------------------------
    # Direct probe: encode v_LM-E itself
    # ----------------------------------------------------------------------
    with torch.no_grad():
        v_in_raw = v.unsqueeze(0)                       # [1, d_in], raw norm
        v_in_unit = v_hat.unsqueeze(0)                  # [1, d_in], unit norm
        # Match an activation-like scale: median activation L2 across all-positions.
        rms_act = H.norm(dim=-1).median().item()
        v_in_rms = (v_hat * rms_act).unsqueeze(0)       # [1, d_in], median-norm
        for label, vin in [("raw", v_in_raw), ("unit", v_in_unit), ("rms", v_in_rms)]:
            z_v = sae.encode(vin)
            l0 = (z_v != 0).sum().item()
            if l0 == 0:
                print(f"\n[v→sae @{label}]  L0=0  (zero activations)")
                continue
            nz = z_v[0].nonzero(as_tuple=True)[0]
            v_acts = z_v[0][nz]
            order = v_acts.argsort(descending=True)
            v_top_feat = nz[order[:TOP_N]]
            v_top_val = v_acts[order[:TOP_N]]
            print(f"\n[v→sae @{label}]  ‖input‖={vin.norm().item():.3f}  L0={l0}")
            for r in range(min(TOP_N, 16, l0)):
                j = v_top_feat[r].item()
                a = v_top_val[r].item()
                cos_j = cos_all[j].item()
                print(f"    rank {r:2d}  feat={j:5d}  act={a:7.3f}  "
                      f"cos(W_dec[j], v̂)={cos_j:+.4f}")

    # ----------------------------------------------------------------------
    # Persist
    # ----------------------------------------------------------------------
    def pack(idx: torch.Tensor, vals: torch.Tensor, top_n: int) -> list[dict]:
        rows = []
        for r in range(top_n):
            j = idx[r].item()
            rows.append({
                "rank": r,
                "feat": j,
                "mean_act": float(vals[r].item()),
                "cos_W_dec_v": float(cos_all[j].item()),
            })
        return rows

    # also encode v_LM-E one more time to persist its top features
    with torch.no_grad():
        z_v_rms = sae.encode(v_in_rms)
        nz = z_v_rms[0].nonzero(as_tuple=True)[0]
        v_acts = z_v_rms[0][nz].float()
        order = v_acts.argsort(descending=True)
        v_top_feat_list = []
        for r in range(min(TOP_N, len(nz))):
            j = nz[order[r]].item()
            v_top_feat_list.append({
                "rank": r,
                "feat": j,
                "act": float(v_acts[order[r]].item()),
                "cos_W_dec_v": float(cos_all[j].item()),
            })
        l0_v = int((z_v_rms != 0).sum().item())

    report = {
        "ckpt": CKPT,
        "v_lm_e": {
            "layer": LAYER,
            "norm": v_norm,
            "extraction_pt": V_LM_E_PT,
        },
        "data": {
            "test_pt": TEST_PT,
            "n_prompts": n_prompts,
            "last_token_rows_uc": H_last_uc.shape[0],
            "last_token_rows_hq": H_last_hq.shape[0],
        },
        "top_features_by_mean_activation": {
            "all": pack(idx_all, val_all, TOP_N),
            "uc": pack(idx_uc, val_uc, TOP_N),
            "hq": pack(idx_hq, val_hq, TOP_N),
        },
        "top_features_by_decoder_cosine_with_v": {
            "positive": [
                {"rank": r, "feat": top_pos.indices[r].item(),
                 "cos_W_dec_v": float(top_pos.values[r].item())}
                for r in range(TOP_N)
            ],
            "negative": [
                {"rank": r, "feat": top_neg.indices[r].item(),
                 "cos_W_dec_v": float(-top_neg.values[r].item())}
                for r in range(TOP_N)
            ],
        },
        "v_lm_e_through_encoder": {
            "input_scale": "median activation L2",
            "input_norm": float(v_in_rms.norm().item()),
            "L0": l0_v,
            "top_features": v_top_feat_list,
        },
    }

    out = Path(OUT_JSON)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\n[io] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
