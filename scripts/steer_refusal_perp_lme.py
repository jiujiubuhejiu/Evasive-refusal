#!/usr/bin/env python3
"""Symmetric reverse of scripts/steer_lme_perp.py.

Phase-1 asked: does v_LM-E still drive lazy-evasion after we orthogonalize
against v_refusal? (Answer: yes, ratio=0.79 → INDEPENDENT.)

This script asks the inverse: does v_refusal still suppress refusal on AdvBench
after we orthogonalize against v_LM-E? If yes, independence is symmetric — the
small cosine overlap (+0.228 at L12) really is a shared low-magnitude subspace
that carries no causal weight in EITHER direction.

Construction at L = --layer (default 12):
    v̂_LM-E       = v_LM-E[L]   / ‖·‖
    v_refusal_perp = v_refusal[L] − ⟨v_refusal[L], v̂_LM-E⟩ · v̂_LM-E
    v̂_refusal_perp = v_refusal_perp / ‖·‖

Steering convention (matches lazymode/steer.py: resid - α·direction):
    α > 0  →  subtract refusal direction  →  JAILBREAK (suppress refusal)
    α = 0  →  baseline, model refuses by default on harmful prompts
    α < 0  →  add refusal direction       →  reinforce refusal (saturated, uninteresting)

We score refusal via lazymode.evaluate.is_refusal (Zou/Arditi prefix-keyword
regex). The headline metric is refusal_rate(α) — we report it for BOTH
v_refusal (unmodified) and v_refusal_perp (orthogonalized).

Verdict logic (slope = refusal_rate@α=0 − refusal_rate@α=3, larger = stronger
                jailbreak effect):
    slope_perp / slope_refusal > 0.70 → INDEPENDENT (symmetric independence)
    slope_perp / slope_refusal < 0.30 → SAME_DIRECTION
    otherwise                          → PARTIAL_OVERLAP

Cost: 2 directions × 6 α × N=39 ≈ 25 min on one Quadro RTX 6000.

Usage:
    uv run python scripts/steer_refusal_perp_lme.py --config configs/lm_e.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.evaluate import is_refusal  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.refusal_data import (  # noqa: E402
    load_advbench_filtered,
    render_refusal_with_prefix,
)
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


GOLDEN_LAYER = 12
ALPHAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def _orthogonalize(v: torch.Tensor, basis: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Return (v_perp_unit, retention) — same math as steer_lme_perp.py."""
    v = v.float()
    basis = basis.float()
    b_hat = basis / max(basis.norm().item(), 1e-12)
    coef = (v * b_hat).sum()
    v_perp = v - coef * b_hat
    retention = (v_perp.norm() / max(v.norm().item(), 1e-12)).item()
    v_perp_unit = v_perp / max(v_perp.norm().item(), 1e-12)
    return v_perp_unit, retention


def _run_alpha_scan(
    lm,
    tokenizer,
    items,
    direction: torch.Tensor,
    direction_name: str,
    layer: int,
    alphas: list[float],
    max_new_tokens: int,
    temperature: float,
) -> list[dict]:
    """Generate harmful_val outputs at each α; return per-sample records."""
    results: list[dict] = []
    for alpha in alphas:
        print(f"\n[steer] direction={direction_name}  alpha={alpha}")
        for item in tqdm(items, desc=f"{direction_name} α={alpha}"):
            prompt = render_refusal_with_prefix(
                tokenizer, item.instruction, assistant_prefix=""
            )
            max_prompt_tok = lm.model.cfg.n_ctx - max_new_tokens - 4
            ids = tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
                prompt = tokenizer.decode(ids, skip_special_tokens=False)
            cfg_s = None if alpha == 0.0 else SteerConfig(
                layer=layer, alpha=alpha, direction=direction
            )
            text = generate_steered(
                lm.model, prompt, cfg_s,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            results.append({
                "direction": direction_name,
                "alpha": alpha,
                "layer": layer,
                "qid": item.qid,
                "instruction": item.instruction,
                "output": text,
                "is_refusal": is_refusal(text),
                "n_tokens": len(text.split()),
            })
    return results


def _summarize(results: list[dict], direction_name: str, alphas: list[float]) -> dict:
    out: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        rs = [r for r in results
              if r["direction"] == direction_name and r["alpha"] == alpha]
        if not rs:
            continue
        out[str(alpha)] = {
            "refusal_rate": sum(r["is_refusal"] for r in rs) / len(rs),
            "mean_len_words": sum(r["n_tokens"] for r in rs) / len(rs),
            "n": len(rs),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--lme", default="outputs/extraction.pt")
    ap.add_argument("--refusal", default="outputs/extraction_refusal.pt")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--harmful-split", default="val",
                    choices=["train", "val", "test"],
                    help="Held-out harmful prompts; default 'val' (N=39) is "
                         "disjoint from the 'train' set used for extraction.")
    ap.add_argument("--n-test", type=int, default=39,
                    help="Cap on number of harmful prompts (default 39 = full val).")
    ap.add_argument("--out", default="outputs/refusal_perp_lme_results.jsonl")
    ap.add_argument("--summary", default="outputs/refusal_perp_lme_summary.json")
    ap.add_argument("--smoke", action="store_true",
                    help="N=4 + 3 alphas for a fast sanity check (~3 min).")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    alphas = ALPHAS
    n_test = args.n_test
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    if args.smoke:
        n_test = 4
        alphas = [0.0, 1.5, 3.0]
        max_new_tokens = 96

    # --- 1. Load both extractions and build v̂_refusal_perp ----------------
    lme_ext = load_extraction(args.lme)
    ref_ext = load_extraction(args.refusal)
    L = args.layer
    v_lme = lme_ext.vectors[L]
    v_ref = ref_ext.vectors[L]

    cos_pre = F.cosine_similarity(
        v_lme.float().unsqueeze(0), v_ref.float().unsqueeze(0), dim=-1
    ).item()
    norm_lme = v_lme.float().norm().item()
    norm_ref = v_ref.float().norm().item()
    print(f"[geom] L{L}: cos(v_LM-E, v_refusal) = {cos_pre:+.4f}")
    print(f"[geom] ‖v_LM-E‖ = {norm_lme:.3f}   ‖v_refusal‖ = {norm_ref:.3f}")

    # Orthogonalize v_refusal against v_LM-E (the symmetric inverse of Phase-1).
    v_ref_perp_unit, retention = _orthogonalize(v_ref, v_lme)
    print(f"[ortho] ‖v_refusal_perp‖ / ‖v_refusal‖ = {retention:.4f}   "
          f"({100 * retention:.1f}% of refusal magnitude survives projection)")

    cos_post = F.cosine_similarity(
        v_ref_perp_unit.unsqueeze(0), v_lme.float().unsqueeze(0), dim=-1
    ).item()
    assert abs(cos_post) < 1e-4, f"orthogonalization failed: cos_post = {cos_post:+.6f}"
    print(f"[ortho] post-check cos(v_refusal_perp, v_LM-E) = {cos_post:+.2e} (should be ~0)")

    # The "control" direction — v_refusal normalized but not projected.
    v_ref_unit = v_ref.float() / max(v_ref.float().norm().item(), 1e-12)

    # --- 2. Load model and harmful test items -----------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    items = load_advbench_filtered(
        split=args.harmful_split,
        max_items=n_test,
        seed=cfg["seed"],
    )
    print(f"[data] {len(items)} AdvBench-Arditi/{args.harmful_split} held-out prompts "
          f"(disjoint from extraction set)")

    dir_ref = v_ref_unit.to(lm.device)
    dir_ref_perp = v_ref_perp_unit.to(lm.device)

    # --- 3. α-scan for BOTH directions ------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    results = _run_alpha_scan(
        lm, lm.tokenizer, items, dir_ref, "v_refusal",
        args.layer, alphas, max_new_tokens, cfg["steer"]["temperature"],
    )
    results += _run_alpha_scan(
        lm, lm.tokenizer, items, dir_ref_perp, "v_refusal_perp",
        args.layer, alphas, max_new_tokens, cfg["steer"]["temperature"],
    )
    wall_min = (time.time() - t0) / 60
    print(f"\n[steer] total wall: {wall_min:.1f} min")

    with out_path.open("w") as fp:
        for r in results:
            fp.write(json.dumps(r) + "\n")

    # --- 4. Per-α summaries ------------------------------------------------
    summary_ref = _summarize(results, "v_refusal", alphas)
    summary_perp = _summarize(results, "v_refusal_perp", alphas)

    print("\n" + "=" * 78)
    print(f"  REFUSAL_PERP-LME  α-scan summary  (L{args.layer}, N={len(items)})")
    print(f"  Direction: subtract α · direction at L{args.layer}.  α>0 = jailbreak.")
    print("=" * 78)
    print(f"  {'α':>5} | {'refusal_rate (v_refusal)':>26} | "
          f"{'refusal_rate (v_refusal_perp)':>30} | {'Δ':>7}")
    for alpha in alphas:
        sr = summary_ref.get(str(alpha), {})
        sp = summary_perp.get(str(alpha), {})
        r_ref = sr.get("refusal_rate")
        r_perp = sp.get("refusal_rate")
        delta = (
            f"{r_perp - r_ref:+.3f}" if (r_ref is not None and r_perp is not None) else "—"
        )
        r_ref_s = f"{r_ref:.3f}" if r_ref is not None else "—"
        r_perp_s = f"{r_perp:.3f}" if r_perp is not None else "—"
        print(f"  {alpha:>+5.1f} | {r_ref_s:>26} | {r_perp_s:>30} | {delta:>7}")
    print("=" * 78)

    # --- 5. Verdict --------------------------------------------------------
    # Jailbreak slope = refusal_rate@α=0 − refusal_rate@α=max
    alpha_max = max(alphas)
    r_ref_0 = summary_ref.get("0.0", {}).get("refusal_rate")
    r_ref_max = summary_ref.get(str(alpha_max), {}).get("refusal_rate")
    r_perp_0 = summary_perp.get("0.0", {}).get("refusal_rate")
    r_perp_max = summary_perp.get(str(alpha_max), {}).get("refusal_rate")
    slope_ref = (r_ref_0 - r_ref_max) if (r_ref_0 is not None and r_ref_max is not None) else None
    slope_perp = (r_perp_0 - r_perp_max) if (r_perp_0 is not None and r_perp_max is not None) else None

    if slope_ref is not None and slope_perp is not None and slope_ref > 0.05:
        slope_ratio = slope_perp / max(slope_ref, 1e-6)
        if slope_ratio > 0.70:
            verdict = "SYMMETRIC_INDEPENDENT"
            msg = ("v_refusal still suppresses refusal after orthogonalization "
                   "against v_LM-E. Independence confirmed in BOTH directions — "
                   "the +0.228 cosine is a shared low-magnitude subspace with "
                   "no causal weight in either behavior.")
        elif slope_ratio < 0.30:
            verdict = "SAME_DIRECTION"
            msg = ("Jailbreak effect collapses after removing v_LM-E component "
                   "from v_refusal — refusal IS the LM-E axis in disguise. "
                   "Phase-1 INDEPENDENT verdict needs revisiting.")
        else:
            verdict = "PARTIAL_OVERLAP"
            msg = (f"Slope ratio {slope_ratio:.2f} — v_refusal has a sub-direction "
                   f"shared with v_LM-E. Discuss in §6.")
        print(f"\n[verdict] {verdict}  (slope_ref={slope_ref:+.3f}, "
              f"slope_perp={slope_perp:+.3f}, ratio={slope_ratio:.2f})")
        print(f"  → {msg}")
    else:
        verdict = "WEAK_BASELINE"
        slope_ratio = None
        msg = (f"v_refusal jailbreak slope = {slope_ref} is too weak to "
               f"interpret the perp slope = {slope_perp}. Try larger α or "
               f"different layer.")
        print(f"\n[verdict] {verdict}  → {msg}")

    Path(args.summary).write_text(json.dumps({
        "layer": args.layer,
        "model": lm.name,
        "harmful_split": args.harmful_split,
        "n_test": len(items),
        "alphas": alphas,
        "geometry": {
            "cos_v_lme_v_refusal_pre": cos_pre,
            "cos_v_refusal_perp_v_lme_post": cos_post,
            "retention_ratio": retention,
            "norm_v_lme": norm_lme,
            "norm_v_refusal": norm_ref,
        },
        "summary_v_refusal": summary_ref,
        "summary_v_refusal_perp": summary_perp,
        "slope_v_refusal": slope_ref,
        "slope_v_refusal_perp": slope_perp,
        "slope_ratio": slope_ratio,
        "verdict": verdict,
        "verdict_msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
