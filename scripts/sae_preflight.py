#!/usr/bin/env python3
"""SAE pre-flight: can a Base-trained SAE reconstruct Instruct activations?

The Llama-Scope SAE 'llama_scope_lxr_8x / l12r_8x' was trained on
Llama-3.1-8B-BASE activations. We use Llama-3.1-8B-INSTRUCT. Before we
commit to SAE-feature-level intervention as Step 4/5 of the paper, this
script answers three questions:

(1) RECONSTRUCTION. On Instruct L12 resid_post activations, what is the
    per-row cosine between x and SAE.decode(SAE.encode(x))?  And the
    MSE / explained-variance?  We need cos > 0.9 to call the SAE dictionary
    "covers" Instruct activations.
(2) SPARSITY. What is the typical L0 (# active features per token) on
    Instruct activations?  L0 ~ 32-128 is healthy for Llama-Scope-8x.
    If L0 is huge (e.g. > 1000) the SAE has degraded to a dense projector
    on Instruct and feature-level claims won't carry weight.
(3) DIRECTIONS. Encode v_LM-E^L12 and v_refusal^L12 themselves. If each
    is mediated by < 50 features, the SAE gives us tractable handles for
    intervention. If each consumes >> 200 features, the directions are
    smeared across the dictionary and pivoting to a different intervention
    primitive becomes more attractive.

Decision rule encoded in summary:
    PROCEED  : recon_cos_mean > 0.9 AND L0_v_lme < 50
    PARTIAL  : recon_cos_mean in [0.7, 0.9] OR L0_v_lme in [50, 200]
    PIVOT    : recon_cos_mean < 0.7 OR L0_v_lme > 200

Usage:
    CUDA_VISIBLE_DEVICES=2 uv run python scripts/sae_preflight.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import load_musique, make_pairs, render_with_prefix  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
REFUSAL_PATH = "outputs/extraction_refusal.pt"
OUT_PATH = Path("outputs/sae_preflight.json")
SAE_RELEASE = "llama_scope_lxr_8x"
SAE_ID = "l12r_8x"
LAYER = 12
N_PROMPTS = 8
POSITIONS_PER_PROMPT = 16
TOP_K = 20


def per_row_cosine(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    xn = x / (x.norm(dim=-1, keepdim=True) + eps)
    yn = y / (y.norm(dim=-1, keepdim=True) + eps)
    return (xn * yn).sum(dim=-1)


def encode_direction(sae, v: torch.Tensor) -> torch.Tensor:
    v = v.to(dtype=next(sae.parameters()).dtype, device=sae.W_enc.device)
    return sae.encode(v.unsqueeze(0))[0]


def summarize_feature_vector(f: torch.Tensor, top_k: int = TOP_K) -> dict:
    abs_f = f.abs()
    l0 = int((abs_f > 1e-6).sum().item())
    topv, topi = abs_f.topk(min(top_k, f.numel()))
    return {
        "L0": l0,
        "L1": float(abs_f.sum().item()),
        "L2": float(f.norm().item()),
        "max": float(abs_f.max().item()),
        "top_features": [
            {"feat_id": int(i.item()), "value": float(f[i.item()].item())}
            for i in topi
        ],
    }


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    t0 = time.time()
    print("[load] Llama-3.1-8B-Instruct ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    device = lm.device
    print(f"[load] model on {device}; took {time.time()-t0:.1f}s")

    print(f"[load] SAE  release={SAE_RELEASE}  id={SAE_ID} ...")
    from sae_lens import SAE
    t1 = time.time()
    sae_obj = SAE.from_pretrained(release=SAE_RELEASE, sae_id=SAE_ID, device=str(device))
    sae = sae_obj[0] if isinstance(sae_obj, tuple) else sae_obj
    sae = sae.to(torch.float32).eval()
    sae_cfg = sae.cfg
    md = sae_cfg.metadata
    hook_name_sae = md.hook_name
    # hook_layer is encoded in the hook_name like "blocks.12.hook_resid_post"
    try:
        hook_layer_sae = int(hook_name_sae.split(".")[1])
    except Exception:
        hook_layer_sae = -1
    print(f"[load] SAE on {device}; took {time.time()-t1:.1f}s")
    print(f"[sae] hook_name={hook_name_sae}  hook_layer={hook_layer_sae}  "
          f"d_in={sae_cfg.d_in}  d_sae={sae_cfg.d_sae}  "
          f"model_name={md.model_name}")
    assert hook_layer_sae == LAYER, (
        f"SAE hook_layer {hook_layer_sae} != expected {LAYER}"
    )

    print("[data] collecting 8 MuSiQue prompts ...")
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    pairs = make_pairs(items[: N_PROMPTS])

    hook_name = f"blocks.{LAYER}.hook_resid_post"

    def run_and_grab(prompt: str) -> torch.Tensor:
        max_prompt_tok = lm.model.cfg.n_ctx - 4
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
        with torch.no_grad():
            _, cache = lm.model.run_with_cache(prompt, names_filter=[hook_name])
        return cache[hook_name][0].to(torch.float32).cpu()  # (T, d_model)

    print("[run] forward 8 prompts to collect activations ...")
    rows: list[torch.Tensor] = []
    for i, pair in enumerate(pairs):
        prompt = render_with_prefix(lm.tokenizer, pair.user_msg, assistant_prefix="")
        acts = run_and_grab(prompt)
        T = acts.shape[0]
        if T <= POSITIONS_PER_PROMPT:
            picked = acts
        else:
            idx = torch.linspace(0, T - 1, POSITIONS_PER_PROMPT).long()
            picked = acts[idx]
        rows.append(picked)
        print(f"  prompt {i}: T={T}  picked={picked.shape[0]}")
    X = torch.cat(rows, dim=0)  # (N, d_model)
    print(f"[run] collected activations: {tuple(X.shape)}")

    print("[recon] encode/decode on real activations ...")
    X_dev = X.to(device=device, dtype=torch.float32)
    with torch.no_grad():
        feats = sae.encode(X_dev)              # (N, d_sae)
        Xhat = sae.decode(feats)               # (N, d_in)
    cos = per_row_cosine(X_dev, Xhat).cpu()
    mse = ((X_dev - Xhat) ** 2).mean(dim=-1).cpu()
    x_var = ((X_dev - X_dev.mean(dim=0)) ** 2).mean().item()
    resid_var = ((X_dev - Xhat) ** 2).mean().item()
    explained_var = 1.0 - resid_var / max(x_var, 1e-12)
    l0_per_row = (feats.abs() > 1e-6).sum(dim=-1).cpu().float()
    print(f"[recon] cos: mean={cos.mean():.4f}  p10={cos.quantile(0.1):.4f}  "
          f"p50={cos.median():.4f}  p90={cos.quantile(0.9):.4f}")
    print(f"[recon] MSE: mean={mse.mean():.4f}  EV={explained_var:.4f}")
    print(f"[recon] L0  : mean={l0_per_row.mean():.1f}  p50={l0_per_row.median():.1f}  "
          f"p90={l0_per_row.quantile(0.9):.1f}  max={int(l0_per_row.max())}")

    print("[null] random-activation-norm vectors (reconstruction null) ...")
    norms = X_dev.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        R = torch.randn_like(X_dev)
        R = R / R.norm(dim=-1, keepdim=True) * norms
        R_feats = sae.encode(R)
        Rhat = sae.decode(R_feats)
    cos_null = per_row_cosine(R, Rhat).cpu()
    null_mse = ((R - Rhat) ** 2).mean(dim=-1).cpu()
    null_l0 = (R_feats.abs() > 1e-6).sum(dim=-1).cpu().float()
    print(f"[null]  cos: mean={cos_null.mean():.4f}  p50={cos_null.median():.4f}")
    print(f"[null]  MSE: mean={null_mse.mean():.4f}")
    print(f"[null]  L0 : mean={null_l0.mean():.1f}  p50={null_l0.median():.1f}  "
          f"p90={null_l0.quantile(0.9):.1f}")

    print("[dir] encoding v_LM-E^L12 and v_refusal^L12 ...")
    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float()
    v_lme_u = v_lme / max(v_lme.norm().item(), 1e-8)
    v_refu_u = None
    refu_summary: dict | None = None
    try:
        refu = load_extraction(REFUSAL_PATH)
        v_refu = refu.vectors[LAYER].float()
        v_refu_u = v_refu / max(v_refu.norm().item(), 1e-8)
    except Exception as e:
        print(f"[dir] WARN: could not load refusal extraction: {e}")

    with torch.no_grad():
        f_lme = encode_direction(sae, v_lme_u).cpu()
    lme_summary = summarize_feature_vector(f_lme)
    print(f"[dir] v_LM-E: L0={lme_summary['L0']}  top-{TOP_K} feat ids: "
          f"{[t['feat_id'] for t in lme_summary['top_features'][:10]]}")

    # Direction-norm null: random Gaussian unit vectors matched to v_LM-E's
    # processing pipeline (sample from N(0,I), unit-normalize, encode).
    # This is the right null for the L0-contrast claim: "L0(v_LM-E) ≪
    # L0(v_random) means the SAE captures non-random structure in v_LM-E".
    print("[dir-null] 64 random direction-norm vectors (encoding null for v_LM-E) ...")
    g = torch.Generator(device=device).manual_seed(0)
    with torch.no_grad():
        R_dir = torch.randn(64, sae_cfg.d_in, generator=g, device=device,
                            dtype=torch.float32)
        R_dir = R_dir / R_dir.norm(dim=-1, keepdim=True)
        F_dir = sae.encode(R_dir)
    dir_null_l0 = (F_dir.abs() > 1e-6).sum(dim=-1).cpu().float()
    dir_null_l1 = F_dir.abs().sum(dim=-1).cpu().float()
    dir_null_l2 = F_dir.norm(dim=-1).cpu().float()
    print(f"[dir-null] L0 over 64 random unit dirs: "
          f"mean={dir_null_l0.mean():.1f}  p50={dir_null_l0.median():.1f}  "
          f"p10={dir_null_l0.quantile(0.1):.1f}  p90={dir_null_l0.quantile(0.9):.1f}")
    print(f"[dir-null] L1 mean={dir_null_l1.mean():.3f}  L2 mean={dir_null_l2.mean():.3f}")
    # z-score of v_LM-E's L0 against the random-direction null
    if dir_null_l0.std().item() > 0:
        l0_zscore_lme = (lme_summary["L0"] - dir_null_l0.mean().item()) / dir_null_l0.std().item()
    else:
        l0_zscore_lme = float("nan")
    print(f"[dir-null] z-score(L0_v_lme vs random) = {l0_zscore_lme:+.2f}  "
          f"(negative = sparser than random = good)")

    if v_refu_u is not None:
        with torch.no_grad():
            f_refu = encode_direction(sae, v_refu_u).cpu()
        refu_summary = summarize_feature_vector(f_refu)
        feat_cos = float((f_lme / (f_lme.norm() + 1e-8) *
                          f_refu / (f_refu.norm() + 1e-8)).sum().item())
        topset_lme = {t["feat_id"] for t in lme_summary["top_features"]}
        topset_refu = {t["feat_id"] for t in refu_summary["top_features"]}
        overlap = len(topset_lme & topset_refu)
        print(f"[dir] v_refusal: L0={refu_summary['L0']}  top-{TOP_K} feat ids: "
              f"{[t['feat_id'] for t in refu_summary['top_features'][:10]]}")
        print(f"[dir] cosine(f_lme, f_refusal) in SAE space = {feat_cos:+.4f}  "
              f"top-{TOP_K} overlap = {overlap}")
    else:
        feat_cos = None
        overlap = None

    cos_mean = float(cos.mean().item())
    l0_lme = lme_summary["L0"]
    l0_null_mean = float(dir_null_l0.mean().item())
    l0_ratio = l0_lme / max(l0_null_mean, 1.0)

    # Two complementary signals: reconstruction fidelity (does SAE basis
    # cover Instruct activations?) AND direction sparsity contrast (does
    # v_LM-E sit on the dictionary's natural structure?).
    if cos_mean > 0.9 and l0_lme < 50:
        verdict = "PROCEED"
        msg = ("Base-trained SAE reconstructs Instruct activations well and the "
               "lazy direction is sparse in this dictionary — SAE-feature "
               "intervention is viable.")
    elif cos_mean < 0.7 and l0_ratio > 0.5:
        verdict = "PIVOT"
        msg = ("Reconstruction degrades AND v_LM-E is not meaningfully sparser "
               "than random directions. SAE doesn't apply on Instruct; switch "
               "primitive (retrain on Instruct or use direct-direction "
               "intervention).")
    elif l0_ratio < 0.5 and l0_lme < 200:
        verdict = "PARTIAL"
        msg = ("Reconstruction is imperfect but v_LM-E is meaningfully sparser "
               "than the random-direction null (L0 ratio < 0.5). SAE features "
               "capture non-random structure of v_LM-E; intervention is still "
               "viable as a feature-mixture story rather than a single-circuit "
               "claim.")
    else:
        verdict = "PIVOT"
        msg = ("Mixed signal that doesn't clear either bar: v_LM-E neither has "
               "low L0 nor is much sparser than random. Switch primitive.")

    out = {
        "model": lm.name,
        "sae_release": SAE_RELEASE,
        "sae_id": SAE_ID,
        "sae_trained_on": md.model_name,
        "sae_hook_name": str(hook_name_sae),
        "sae_hook_layer": int(hook_layer_sae),
        "sae_d_in": int(sae_cfg.d_in),
        "sae_d_sae": int(sae_cfg.d_sae),
        "n_prompts": N_PROMPTS,
        "positions_per_prompt": POSITIONS_PER_PROMPT,
        "n_rows": int(X.shape[0]),
        "recon_real": {
            "cos_mean": cos_mean,
            "cos_p10": float(cos.quantile(0.1).item()),
            "cos_p50": float(cos.median().item()),
            "cos_p90": float(cos.quantile(0.9).item()),
            "mse_mean": float(mse.mean().item()),
            "explained_var": float(explained_var),
            "L0_mean": float(l0_per_row.mean().item()),
            "L0_p50": float(l0_per_row.median().item()),
            "L0_p90": float(l0_per_row.quantile(0.9).item()),
            "L0_max": int(l0_per_row.max().item()),
        },
        "recon_null": {
            "cos_mean": float(cos_null.mean().item()),
            "cos_p50": float(cos_null.median().item()),
            "mse_mean": float(null_mse.mean().item()),
            "L0_mean": float(null_l0.mean().item()),
            "L0_p50": float(null_l0.median().item()),
            "L0_p90": float(null_l0.quantile(0.9).item()),
        },
        "direction_null": {
            "n": 64,
            "L0_mean": l0_null_mean,
            "L0_p50": float(dir_null_l0.median().item()),
            "L0_p10": float(dir_null_l0.quantile(0.1).item()),
            "L0_p90": float(dir_null_l0.quantile(0.9).item()),
            "L1_mean": float(dir_null_l1.mean().item()),
            "L2_mean": float(dir_null_l2.mean().item()),
            "L0_zscore_v_lme": float(l0_zscore_lme),
            "L0_ratio_v_lme_over_null": l0_ratio,
        },
        "v_LM_E": lme_summary,
        "v_refusal": refu_summary,
        "feature_space_cos_v_lme_v_refusal": feat_cos,
        "topK_overlap_lme_refusal": overlap,
        "verdict": verdict,
        "verdict_msg": msg,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print("\n" + "=" * 78)
    print(f"  SAE PRE-FLIGHT VERDICT: {verdict}")
    print("=" * 78)
    print(f"  {msg}")
    print(f"[io] wrote {OUT_PATH}")
    print(f"[time] total {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
