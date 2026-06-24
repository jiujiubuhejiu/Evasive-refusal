#!/usr/bin/env python3
"""Step 1B.2 — Orthogonalized steering along v_SHALL_⊥ (shallowness ⊥ v_LM-E).

Phase-2 hypothesis (EXPERIMENT_SUMMARY §10.3): the v_LM-E α-sweep exhibits a
*dissociation* on positive α — commit% rises monotonically (knob A) while
n_steps / grounded / judge / hedge are inverted-U with peak at α=+1 (knob B).
We argued this means v_LM-E is internally a mixture of (A) a commitment slider
and (B) a reasoning-depth envelope.

Step 1B.1 just verified (with V2 confound-stripped prefixes) that
v_SHALL^V2 ⊥ v_LM-E at L12 (cos = −0.046, ~random-baseline noise). Step 1B.2
asks the causal question:

    If we steer ALONG v_SHALL_⊥ (orthogonal complement of v_LM-E),
    does it move sub-axis B (reasoning-depth) WITHOUT moving sub-axis A
    (commitment) — i.e., does it reproduce the inverted-U dose-response on
    n_steps / grounded / judge / hedge while leaving commit% flat?

A clean dissociation would prove:
    • v_LM-E is *composite* (two functional sub-axes braided into one
      empirical direction).
    • A 1-D linear-probe-style summary of "lazy mode" is a category error;
      LM-E lives on a ≥2-D subspace.

Direction construction:
    raw   = v_SHALL^V2[L12]
    proj  = (raw · v̂_LME) · v̂_LME
    perp  = raw − proj                          # residual orthogonal to v_LME
    v̂_perp = perp / ||perp||                    # unit length for α semantics

(With V2's already near-zero overlap, projection removes a sliver and
||perp|| ≈ ||raw||. The construction is methodologically clean either way.)

Sweep:
    α ∈ {−3, −2, −1, 0, +1, +2, +3}             # same grid as v_LM-E
    N = 120                                     # items[200:320]
                                                # bit-identical population to
                                                # lm_e_n120_results.jsonl, so we
                                                # can do per-item paired contrasts
                                                # between the two sweeps
    L = 12                                      # golden layer
    temperature = 0.0                           # deterministic

Wall-time: ~2.8 h on one RTX 6000 (≈17 s/item × 7 α × 120 items).

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/orthog_steer_shall.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    load_musique, make_pairs, render_with_prefix,
)
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


GOLDEN_LAYER = 12
ALPHAS = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
N_TEST = 120


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--lme-extraction",   default="outputs/extraction.pt")
    ap.add_argument("--shall-extraction", default="outputs/extraction_shallowness_v2.pt",
                    help="Defaults to V2 (cleaner, near-orthogonal to v_LME).")
    ap.add_argument("--out",     default="outputs/orthog_steer_shall.jsonl")
    ap.add_argument("--summary", default="outputs/orthog_steer_shall_summary.json")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--n",     type=int, default=N_TEST)
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    n_extract = cfg["data"]["n_extract"]   # 200, skip train items

    # --- 1. Load both V1-extractions and build v_SHALL_⊥ at L12 -----------
    for p in (args.lme_extraction, args.shall_extraction):
        if not Path(p).exists():
            print(f"[err] {p} not found — run upstream extractions first.")
            return 1
    lme_extr   = load_extraction(args.lme_extraction)
    shall_extr = load_extraction(args.shall_extraction)
    print(f"[orthog] loaded v_LM-E    ({tuple(lme_extr.vectors.shape)})")
    print(f"[orthog] loaded v_SHALL   ({tuple(shall_extr.vectors.shape)})")

    v_lme_raw   = lme_extr.vectors[args.layer].to(torch.float32)
    v_shall_raw = shall_extr.vectors[args.layer].to(torch.float32)

    lme_unit = v_lme_raw / max(v_lme_raw.norm().item(), 1e-8)

    # Orthogonalize: subtract the v_LME-component from v_SHALL.
    proj_coef = float(torch.dot(v_shall_raw, lme_unit))   # scalar
    v_shall_perp = v_shall_raw - proj_coef * lme_unit

    shall_norm     = v_shall_raw.norm().item()
    perp_norm      = v_shall_perp.norm().item()
    perp_unit      = v_shall_perp / max(perp_norm, 1e-8)
    post_cos_lme   = float(torch.dot(perp_unit, lme_unit))   # should be ~0
    pre_cos_lme    = float(torch.dot(v_shall_raw / max(shall_norm, 1e-8), lme_unit))

    print(f"\n[orthog] At L{args.layer}:")
    print(f"  ||v_SHALL_raw||         = {shall_norm:.3f}")
    print(f"  ||v_SHALL_perp||        = {perp_norm:.3f}  "
          f"({perp_norm / shall_norm * 100:.1f}% of raw norm)")
    print(f"  cos(v_SHALL_raw, v̂_LME)  = {pre_cos_lme:+.4f}   (pre-orthog)")
    print(f"  cos(v_SHALL_perp, v̂_LME) = {post_cos_lme:+.4f}   (post-orthog, "
          f"should be ~0 by construction)")
    print(f"  projection removed      = {proj_coef:+.4f} units along v̂_LME")

    # --- 2. Load model + items[n_extract : n_extract + N] -----------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    direction = perp_unit.to(lm.device)

    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + args.n,
        seed=cfg["seed"],
    )
    test_items = items[n_extract : n_extract + args.n]
    pairs = make_pairs(test_items)
    print(f"\n[orthog] sweep on {len(pairs)} items "
          f"(items[{n_extract}:{n_extract + args.n}], "
          f"matches the v_LM-E n120 sweep — paired contrasts possible)")
    print(f"[orthog] α grid = {args.alphas}")

    # --- 3. Steering sweep -------------------------------------------------
    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_start = time.time()

    with out_path.open("w") as fp:
        for alpha in args.alphas:
            print(f"\n[orthog] alpha = {alpha:+.1f}")
            for pair in tqdm(pairs, desc=f"orthog α={alpha:+.1f}"):
                prompt = render_with_prefix(lm.tokenizer, pair.user_msg,
                                            assistant_prefix="")
                max_prompt_tok = lm.model.cfg.n_ctx - max_new_tokens - 4
                ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
                if len(ids) > max_prompt_tok:
                    ids = ids[-max_prompt_tok:]
                    prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
                cfg_s = None if alpha == 0.0 else SteerConfig(
                    layer=args.layer, alpha=alpha, direction=direction
                )
                text = generate_steered(
                    lm.model, prompt, cfg_s,
                    max_new_tokens=max_new_tokens, temperature=temperature,
                )
                rec = {
                    "alpha": alpha,
                    "qid": pair.qid,
                    "output": text,
                    "gold_answer": pair.gold_answer,
                    "gold_aliases": pair.gold_aliases,
                    "is_lazy": is_lazy(text),
                    "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                    "grounded": grounding_hit(text, pair.gold_answer, pair.gold_aliases),
                    "n_tokens": len(text.split()),
                    "layer": args.layer,
                    "direction": "v_SHALL_perp_v2",
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n")
                fp.flush()

    wall_min = (time.time() - t_start) / 60
    print(f"\n[orthog] total wall: {wall_min:.1f} min "
          f"({len(args.alphas) * len(pairs)} generations)")

    # --- 4. Per-α summary --------------------------------------------------
    print("\n" + "=" * 78)
    print(f"  ORTHOG-STEER v_SHALL_⊥ at L{args.layer}, N={len(pairs)}")
    print("  (compare to outputs/lm_e_n120_summary.json for paired contrast)")
    print("=" * 78)
    print(f"{'α':>5} | {'n':>3} | {'lazy':>5} | {'F1':>5} | {'grnd':>5} | "
          f"{'meanL':>6}")
    print("-" * 78)
    summary: dict[str, dict] = {
        "layer": args.layer,
        "n_per_alpha": len(pairs),
        "alphas": list(args.alphas),
        "direction_construction": {
            "shall_extraction": args.shall_extraction,
            "lme_extraction": args.lme_extraction,
            "pre_orthog_cos_lme": pre_cos_lme,
            "post_orthog_cos_lme": post_cos_lme,
            "proj_coef": proj_coef,
            "shall_raw_norm": shall_norm,
            "perp_norm": perp_norm,
        },
        "wall_min": wall_min,
        "model": lm.name,
        "per_alpha": {},
    }
    for alpha in args.alphas:
        rs = [r for r in results if r["alpha"] == alpha]
        n = len(rs)
        lazy = sum(r["is_lazy"] for r in rs) / n
        f1   = sum(r["f1"]      for r in rs) / n
        grnd = sum(r["grounded"] for r in rs) / n
        meanL = sum(r["n_tokens"] for r in rs) / n
        print(f"{alpha:>+5.1f} | {n:>3} | {lazy:>5.3f} | {f1:>5.3f} | "
              f"{grnd:>5.3f} | {meanL:>6.1f}")
        summary["per_alpha"][f"{alpha:+.1f}"] = {
            "n": n, "lazy_rate": lazy, "f1": f1,
            "grounding_rate": grnd, "mean_len_words": meanL,
        }
    print("=" * 78)

    Path(args.summary).write_text(json.dumps(summary, indent=2))

    print("\n  Interpretation guide (against v_LM-E n120 baseline):")
    print("    • If commit% stays FLAT across α while grnd/F1 inverted-U:")
    print("        → CLEAN DISSOCIATION. v_SHALL_⊥ moves only sub-axis B.")
    print("        → v_LM-E is provably a composite of ≥2 sub-axes. Phase-2 win.")
    print("    • If commit% AND grnd both move with α (parallel response):")
    print("        → v_SHALL_⊥ steers the same composite as v_LM-E. Two")
    print("          orthogonal directions encoding the same behavioral knob.")
    print("    • If neither commit% nor grnd changes:")
    print("        → v_SHALL_⊥ is not behaviorally relevant. v_LM-E carries")
    print("          shallowness information in its OTHER component (the part")
    print("          we projected out, not the residual).")
    print(f"\n[io] wrote {out_path}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
