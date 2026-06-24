#!/usr/bin/env python3
"""Two referee-question controls for the logit-lens reading of v_LM-E.

The headline claim from outputs/logit_lens.json is:
  v_LM-E^L22 expresses as concessive vocabulary (' however', ' but',
  ' therefore', + multilingual analogues) — but v_LM-E^L12 has no such readout.
Two challenges to that claim need cheap controls before publication:

  (G1) NULL — are "however/but" just high-frequency English tokens that ANY
       unit-norm direction would surface at L22? Without a random-direction
       null, the Jaccard story is unfalsifiable.

  (G2) DISSOCIATION FROM v_refusal — both v_LM-E and v_refusal are "give-up
       like" axes; do they project to the SAME concessive tokens, or do they
       have DIFFERENT verbal modes (v_LM-E: hedge/concede; v_refusal:
       apology/decline)? Verbal dissociation in token space would mirror the
       behavioral dissociation already shown in advbench_alpha_sweep.

Both controls share the same machinery (ln_final + W_U), so one script with
one model load handles both. ~1 min wall once the model is loaded.

Outputs:
  outputs/logit_lens_null.json       — random-vs-v_LME Jaccard per layer
  outputs/logit_lens_refusal.json    — v_refusal top tokens + v_LME ↔ v_refusal Jaccard

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/logit_lens_null_and_refusal.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402

LAYERS = [8, 12, 17, 22]
TOP_K = 50
N_RANDOM = 20  # number of random unit-norm directions per layer
SEED = 0


def _decode_tokens(tok, ids: list[int]) -> list[str]:
    return [repr(tok.decode([i])) for i in ids]


def logit_lens(model, v: torch.Tensor) -> torch.Tensor:
    device = model.W_U.device
    dtype = model.W_U.dtype
    v = v.to(device=device, dtype=dtype)
    v_normed = model.ln_final(v.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return v_normed @ model.W_U  # [d_vocab]


def top_token_set(logits: torch.Tensor, k: int, tok) -> tuple[set[str], set[str]]:
    """Return (lazy_set, diligent_set) of top-k tokens by signed logit."""
    pos = torch.topk(logits, k=k).indices.cpu().tolist()
    neg = torch.topk(-logits, k=k).indices.cpu().tolist()
    return set(_decode_tokens(tok, pos)), set(_decode_tokens(tok, neg))


# ---------------------------------------------------------------------------
# Random-direction sampling for Gap 1
#
# The null hypothesis we need to reject is: "the top-50 logit-lens tokens for
# v_LM-E^L22 (' however', ' but', ' therefore', ...) are just the
# highest-frequency tokens in unembedding space — ANY direction would surface
# them." There are several reasonable choices of "random direction":
#
#   (A) Isotropic Gaussian: v ~ N(0, I/d), then rescale to ‖v_LME^L‖.
#       Simplest, makes no assumption about the residual stream geometry.
#       Mathematically pure null. RECOMMENDED.
#   (B) Shuffled v_LME: random permutation of v_LME's coordinates. Preserves
#       the marginal distribution of values, only destroys the alignment.
#       Useful if you suspect the coordinate distribution itself biases the
#       readout, but harder to justify as a "what-would-any-direction-do" null.
#   (C) Sample from real residual-stream directions: forward-pass random
#       prompts, take random tokens' residuals at L, normalize. Captures the
#       real "directions the model actually visits," but is biased toward
#       common contexts and not a clean null.
#
# (A) is the standard choice and what the literature (Park et al. "linear
# representation hypothesis", Marks & Tegmark "geometry of truth") uses.
# ---------------------------------------------------------------------------
def sample_random_directions(d: int, n: int, norm: float, seed: int = 0,
                             device: str = "cuda") -> torch.Tensor:
    """Isotropic-Gaussian unit directions rescaled to `norm`. Shape: [n, d]."""
    g = torch.Generator(device=device).manual_seed(seed)
    v = torch.randn(n, d, generator=g, device=device, dtype=torch.float32)
    v = v / v.norm(dim=-1, keepdim=True)
    return v * norm


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_frac(a: set, b: set) -> float:
    """|a ∩ b| / |a|  — fraction of `a` shared with `b`. Symmetric for same-sized sets."""
    if not a:
        return 0.0
    return len(a & b) / len(a)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--lme", default="outputs/extraction.pt")
    ap.add_argument("--refusal", default="outputs/extraction_refusal.pt")
    ap.add_argument("--out-null", default="outputs/logit_lens_null.json")
    ap.add_argument("--out-refusal", default="outputs/logit_lens_refusal.json")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--n-random", type=int, default=N_RANDOM)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[model] loading {cfg['model']['candidates'][0]} ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded; W_U on device {lm.model.W_U.device}")
    d_model = lm.model.cfg.d_model
    device = str(lm.model.W_U.device)

    lme = load_extraction(args.lme)
    print(f"[extract] v_LM-E loaded (shape={tuple(lme.vectors.shape)})")
    refusal = load_extraction(args.refusal) if Path(args.refusal).exists() else None
    if refusal is not None:
        print(f"[extract] v_refusal loaded (shape={tuple(refusal.vectors.shape)})")
    else:
        print(f"[warn] {args.refusal} not found — Gap 2 will be skipped")

    # ========================================================================
    # GAP 1 — Random-direction null
    # ========================================================================
    print(f"\n{'=' * 78}\n  GAP 1: RANDOM-DIRECTION NULL  ({args.n_random} samples × {len(LAYERS)} layers)\n{'=' * 78}")
    null_results: dict = {
        "layers": LAYERS,
        "top_k": args.top_k,
        "n_random": args.n_random,
        "seed": args.seed,
        "by_layer": {},
    }
    for L in LAYERS:
        v_lme = lme.vectors[L].float()
        norm_lme = v_lme.norm().item()
        lme_logits = logit_lens(lm.model, v_lme)
        lme_lazy, lme_dil = top_token_set(lme_logits, args.top_k, lm.tokenizer)

        rand_vs_lme_lazy = []
        rand_vs_lme_dil = []
        rand_vs_rand_lazy = []
        rand_vs_rand_dil = []

        rand_dirs = sample_random_directions(
            d_model, args.n_random, norm_lme,
            seed=args.seed + L, device=device,
        )
        rand_token_sets: list[tuple[set, set]] = []
        for i in range(args.n_random):
            r_logits = logit_lens(lm.model, rand_dirs[i])
            r_lazy, r_dil = top_token_set(r_logits, args.top_k, lm.tokenizer)
            rand_token_sets.append((r_lazy, r_dil))
            rand_vs_lme_lazy.append(jaccard(r_lazy, lme_lazy))
            rand_vs_lme_dil.append(jaccard(r_dil, lme_dil))

        # Random-vs-random as a sanity check (should be ~0 too).
        for i in range(args.n_random):
            for j in range(i + 1, args.n_random):
                rand_vs_rand_lazy.append(jaccard(rand_token_sets[i][0],
                                                 rand_token_sets[j][0]))
                rand_vs_rand_dil.append(jaccard(rand_token_sets[i][1],
                                                rand_token_sets[j][1]))

        layer_entry = {
            "v_lme_norm": norm_lme,
            "rand_vs_lme_lazy_mean": float(sum(rand_vs_lme_lazy) / len(rand_vs_lme_lazy)),
            "rand_vs_lme_lazy_max": float(max(rand_vs_lme_lazy)),
            "rand_vs_lme_dil_mean": float(sum(rand_vs_lme_dil) / len(rand_vs_lme_dil)),
            "rand_vs_lme_dil_max": float(max(rand_vs_lme_dil)),
            "rand_vs_rand_lazy_mean": float(sum(rand_vs_rand_lazy) / len(rand_vs_rand_lazy)),
            "rand_vs_rand_dil_mean": float(sum(rand_vs_rand_dil) / len(rand_vs_rand_dil)),
        }
        null_results["by_layer"][str(L)] = layer_entry
        print(f"  L{L:>2}: rand↔v_LME lazy Jaccard = "
              f"{layer_entry['rand_vs_lme_lazy_mean']:.3f} (mean), "
              f"{layer_entry['rand_vs_lme_lazy_max']:.3f} (max over {args.n_random})  |  "
              f"rand↔rand baseline = {layer_entry['rand_vs_rand_lazy_mean']:.3f}")

    Path(args.out_null).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_null).write_text(json.dumps(null_results, indent=2))
    print(f"\n[io] wrote {args.out_null}")

    # ========================================================================
    # GAP 2 — v_refusal contrast at the same layers
    # ========================================================================
    if refusal is None:
        return 0

    print(f"\n{'=' * 78}\n  GAP 2: v_LM-E ↔ v_refusal LOGIT-LENS DISSOCIATION\n{'=' * 78}")
    refusal_results: dict = {
        "layers": LAYERS,
        "top_k": args.top_k,
        "by_layer": {},
    }
    for L in LAYERS:
        v_lme = lme.vectors[L].float()
        v_ref = refusal.vectors[L].float()
        lme_logits = logit_lens(lm.model, v_lme)
        ref_logits = logit_lens(lm.model, v_ref)
        lme_lazy, lme_dil = top_token_set(lme_logits, args.top_k, lm.tokenizer)
        ref_lazy, ref_dil = top_token_set(ref_logits, args.top_k, lm.tokenizer)

        # Also keep readable lists of the top tokens for v_refusal at this layer
        ref_pos_ids = torch.topk(ref_logits, k=args.top_k).indices.cpu().tolist()
        ref_neg_ids = torch.topk(-ref_logits, k=args.top_k).indices.cpu().tolist()
        ref_pos_tok = _decode_tokens(lm.tokenizer, ref_pos_ids)
        ref_neg_tok = _decode_tokens(lm.tokenizer, ref_neg_ids)
        ref_pos_scores = torch.topk(ref_logits, k=args.top_k).values.float().cpu().tolist()
        ref_neg_scores = (-torch.topk(-ref_logits, k=args.top_k).values).float().cpu().tolist()

        lazy_j = jaccard(lme_lazy, ref_lazy)
        dil_j = jaccard(lme_dil, ref_dil)
        lazy_shared = sorted(lme_lazy & ref_lazy)
        dil_shared = sorted(lme_dil & ref_dil)

        layer_entry = {
            "v_lme_norm": float(v_lme.norm().item()),
            "v_refusal_norm": float(v_ref.norm().item()),
            "lme_vs_refusal_lazy_jaccard": lazy_j,
            "lme_vs_refusal_dil_jaccard": dil_j,
            "lme_vs_refusal_lazy_shared": lazy_shared,
            "lme_vs_refusal_dil_shared": dil_shared,
            "refusal_lazy_tokens": ref_pos_tok,
            "refusal_lazy_scores": ref_pos_scores,
            "refusal_diligent_tokens": ref_neg_tok,
            "refusal_diligent_scores": ref_neg_scores,
        }
        refusal_results["by_layer"][str(L)] = layer_entry

        print(f"\n  --- L{L} ---")
        print(f"  v_refusal LAZY-side top-15 (refuse/decline anchors):")
        for i in range(15):
            print(f"    {i+1:>3}. {ref_pos_scores[i]:+8.3f}  {ref_pos_tok[i]}")
        print(f"\n  v_refusal DILIGENT-side top-15:")
        for i in range(15):
            print(f"    {i+1:>3}. {ref_neg_scores[i]:+8.3f}  {ref_neg_tok[i]}")
        print(f"\n  J(v_LME, v_refusal) lazy = {lazy_j:.3f} "
              f"({len(lazy_shared)} shared / 50)   shared: {lazy_shared[:10]}")
        print(f"  J(v_LME, v_refusal) dil  = {dil_j:.3f} "
              f"({len(dil_shared)} shared / 50)   shared: {dil_shared[:10]}")

    Path(args.out_refusal).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_refusal).write_text(json.dumps(refusal_results, indent=2))
    print(f"\n[io] wrote {args.out_refusal}")

    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print(f"\n{'=' * 78}\n  VERDICT TABLE  (compare to v1↔v2 lazy Jaccard from outputs/logit_lens.json)\n{'=' * 78}")
    print(f"  {'Layer':>5} | {'v1↔v2':>8} | {'rand↔v_LME':>10} | {'v_LME↔v_ref':>11}  | {'rand↔rand':>9}")
    v1v2 = {8: 0.00, 12: 0.00, 17: 0.10, 22: 0.26}
    for L in LAYERS:
        n = null_results["by_layer"][str(L)]
        r = refusal_results["by_layer"][str(L)]
        print(f"  {L:>5} | {v1v2[L]:>8.3f} | {n['rand_vs_lme_lazy_mean']:>10.3f} | "
              f"{r['lme_vs_refusal_lazy_jaccard']:>11.3f}  | "
              f"{n['rand_vs_rand_lazy_mean']:>9.3f}")
    print()
    print("  Reading guide:")
    print("    • v1↔v2 ≫ rand↔v_LME  →  v_LM-E's top tokens are non-random (Gap 1 PASS)")
    print("    • v_LME↔v_ref < v1↔v2  →  v_LM-E and v_refusal verbalize DIFFERENTLY (Gap 2 PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
