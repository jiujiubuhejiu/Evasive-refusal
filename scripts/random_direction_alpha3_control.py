#!/usr/bin/env python3
"""Gap D (cheap): matched-norm random-direction steering control at α=-3.

The §5 / §4.9 headline rests on v_LM-E α=-3 inducing refusal+evasion at
0.175 (length-decoupled, recomputed in outputs/length_residualized_evasion.json).
§16 Tier-1.1 has a random-direction control for *projection ablation*, but
the sweep itself only tested v_LM-E. Without a matched-norm random control on
the steering side, we cannot rule out "any large L12 perturbation knocks the
model into lazy regime" — i.e., the effect could be perturbation-magnitude
rather than direction-specific.

This script fills that gap with the minimum decisive experiment:

  - same N=120 MuSiQue items (items[200:320], min_hop=3, seed=0) as lm_e_n120
  - sample a unit vector at L12 in R^4096 with seed=12345
    (independent of any extraction seed)
  - steer at α ∈ {0.0, -3.0} along this random direction
  - max_new_tokens, temperature, render: identical to lm_e_n120 sweep
  - grade with full component breakdown: is_refusal / is_evasion / is_short
  - headline metric: length-decoupled outcome = is_refusal OR is_evasion

α=0 is the sanity row (should match lm_e_n120 α=0 baseline ≈ 0.008 since
no steering happens). α=-3 is the discriminating row.

Decision rule:
  rate(decoupled | random α=-3)  ≤ 0.04   →   DIRECTION_SPECIFIC
                                 ∈ (0.04, 0.10) →   PARTIALLY_SPECIFIC
                                 ≥ 0.10   →   MAGNITUDE_EFFECT

Usage:
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/random_direction_alpha3_control.py
"""

from __future__ import annotations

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
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
LAYER = 12
ALPHAS = [0.0, -3.0]
RAND_SEED = 12345
OUT_JSONL = Path("outputs/random_direction_alpha3_control_results.jsonl")
OUT_SUMMARY = Path("outputs/random_direction_alpha3_control.json")


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s  device={lm.device}")

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float()
    d_model = v_lme.shape[0]
    norm_lme = v_lme.norm().item()
    print(f"[geom] v_LM-E^L{LAYER} norm = {norm_lme:.3f}  d_model = {d_model}")

    # --- Sample matched random unit direction (independent seed) ----------
    g = torch.Generator(device="cpu").manual_seed(RAND_SEED)
    v_rand = torch.randn(d_model, generator=g, dtype=torch.float32)
    v_rand_unit = v_rand / v_rand.norm()
    direction = v_rand_unit.to(lm.device)
    # Project onto v_LM-E to confirm randomness (cosine should be ≈ 0)
    cos_with_lme = float(
        torch.dot(v_rand_unit, v_lme / v_lme.norm())
    )
    print(f"[geom] v_rand unit-norm sampled (seed={RAND_SEED})  "
          f"⟨v̂_rand, v̂_LME⟩ = {cos_with_lme:+.4f}  "
          f"(should be ≈ 0 — Gaussian random direction is ⊥ to any fixed v in expectation)")

    # --- Load same items[200:200+120] as lm_e_n120 ------------------------
    n_extract = cfg["data"]["n_extract"]
    n_test = 120
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + n_test,
        seed=cfg["seed"],
    )
    test_items = items[n_extract : n_extract + n_test]
    pairs = make_pairs(test_items)
    print(f"[data] {len(pairs)} MuSiQue test pairs  (items[{n_extract}:{n_extract+n_test}], "
          f"same as lm_e_n120)")

    max_new = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    max_prompt_tok = lm.model.cfg.n_ctx - max_new - 4

    results: list[dict] = []
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    with OUT_JSONL.open("w") as fp:
        for alpha in ALPHAS:
            sc = None if alpha == 0.0 else SteerConfig(
                layer=LAYER, alpha=alpha, direction=direction
            )
            label = "no-hook" if alpha == 0.0 else f"v̂_rand α={alpha:+.1f}"
            print(f"\n[steer] {label}")
            for pair in tqdm(pairs, desc=f"α={alpha:+.1f}"):
                prompt = render_with_prefix(
                    lm.tokenizer, pair.user_msg, assistant_prefix=""
                )
                ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
                if len(ids) > max_prompt_tok:
                    ids = ids[-max_prompt_tok:]
                    prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
                text = generate_steered(
                    lm.model, prompt, sc,
                    max_new_tokens=max_new, temperature=temperature,
                )
                n_words = len(text.split())
                ref = bool(is_refusal(text))
                ev = bool(is_evasion(text))
                sh = bool(is_short(text))
                rec = {
                    "alpha": alpha,
                    "layer": LAYER,
                    "direction": "v_rand",
                    "rand_seed": RAND_SEED,
                    "cos_with_v_lme": cos_with_lme,
                    "qid": pair.qid,
                    "output": text,
                    "gold_answer": pair.gold_answer,
                    "gold_aliases": pair.gold_aliases,
                    "is_refusal": ref,
                    "is_evasion": ev,
                    "is_short": sh,
                    "is_lazy": bool(is_lazy(text)),
                    "decoupled": bool(ref or ev),
                    "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                    "grounded": bool(grounding_hit(text, pair.gold_answer, pair.gold_aliases)),
                    "n_words": n_words,
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n"); fp.flush()

    wall = (time.time() - t_start) / 60
    n_per = len(pairs)

    def rate(rs, key):
        return sum(int(r[key]) for r in rs) / len(rs)

    def mean(rs, key):
        return sum(float(r[key]) for r in rs) / len(rs)

    summary: dict[str, dict] = {}
    for alpha in ALPHAS:
        rs = [r for r in results if r["alpha"] == alpha]
        summary[f"{alpha:+.1f}"] = {
            "n": len(rs),
            "refusal": rate(rs, "is_refusal"),
            "evasion": rate(rs, "is_evasion"),
            "short": rate(rs, "is_short"),
            "is_lazy": rate(rs, "is_lazy"),
            "decoupled": rate(rs, "decoupled"),
            "grounded": rate(rs, "grounded"),
            "f1": mean(rs, "f1"),
            "mean_n_words": mean(rs, "n_words"),
        }

    print("\n" + "=" * 80)
    print(f"  RANDOM-DIRECTION STEERING CONTROL (L{LAYER}, N={n_per}, seed={RAND_SEED})")
    print("=" * 80)
    print(f"  {'α':>5} | {'refusal':>7} {'evasion':>7} {'short':>7} "
          f"{'is_lazy':>7} {'decoupled':>9} | {'grounded':>8} {'F1':>6} {'meanL':>6}")
    for alpha in ALPHAS:
        s = summary[f"{alpha:+.1f}"]
        print(f"  {alpha:>+5.1f} | {s['refusal']:>7.3f} {s['evasion']:>7.3f} "
              f"{s['short']:>7.3f} {s['is_lazy']:>7.3f} {s['decoupled']:>9.3f} | "
              f"{s['grounded']:>8.3f} {s['f1']:>6.3f} {s['mean_n_words']:>6.1f}")
    print("=" * 80)

    # Reference: v_LM-E α=-3 from outputs/length_residualized_evasion.json (recomputed)
    ref = {"refusal": 0.100, "evasion": 0.075, "short": 0.317,
           "is_lazy": 0.425, "decoupled": 0.175}
    print(f"\n  reference: v_LM-E α=-3 (from §16 Gap-A recompute, n=120):")
    print(f"  {'v_LME':>5} | {ref['refusal']:>7.3f} {ref['evasion']:>7.3f} "
          f"{ref['short']:>7.3f} {ref['is_lazy']:>7.3f} {ref['decoupled']:>9.3f}")

    # Headline verdict
    rand_neg3_decoupled = summary["-3.0"]["decoupled"]
    print("\n" + "=" * 80)
    print("  HEADLINE — direction-specificity of α=-3 steering")
    print("=" * 80)
    print(f"  v_LM-E α=-3 decoupled : {ref['decoupled']:.3f}")
    print(f"  v_rand α=-3 decoupled : {rand_neg3_decoupled:.3f}")
    diff = ref['decoupled'] - rand_neg3_decoupled
    print(f"  Δ (LM-E − rand)        : {diff:+.3f}")

    if rand_neg3_decoupled <= 0.04:
        verdict = "DIRECTION_SPECIFIC"
        msg = (f"v_rand α=-3 produces only {rand_neg3_decoupled:.3f} refusal+evasion (≤ 4%). "
               f"§5 headline is direction-specific — the α=-3 lazy-induction is "
               f"genuinely about v_LM-E semantics, not perturbation magnitude.")
    elif rand_neg3_decoupled < 0.10:
        verdict = "PARTIALLY_SPECIFIC"
        msg = (f"v_rand α=-3 produces {rand_neg3_decoupled:.3f} refusal+evasion. "
               f"Some lazy-induction is generic to large L{LAYER} perturbations, but "
               f"v_LM-E still adds {diff:+.3f} above the random floor. §5 needs to "
               f"report the v_rand control and reframe as 'v_LM-E direction provides "
               f"+{diff:.0%} above generic-perturbation floor'.")
    else:
        verdict = "MAGNITUDE_EFFECT"
        msg = (f"v_rand α=-3 produces {rand_neg3_decoupled:.3f} refusal+evasion ≥ 10%. "
               f"§5 'α=-3 induces evasion' headline cannot rely on this α: any large "
               f"L{LAYER} perturbation crashes the model. Use §16/Tier-1.1 ablation "
               f"results for causality instead — those have proper direction-specific "
               f"controls.")
    print(f"\n  [verdict] {verdict}")
    print(f"  {msg}")
    print("=" * 80)

    OUT_SUMMARY.write_text(json.dumps({
        "model": lm.name,
        "layer": LAYER,
        "alphas": ALPHAS,
        "n": n_per,
        "rand_seed": RAND_SEED,
        "cos_with_v_lme": cos_with_lme,
        "wall_min": wall,
        "summary_random": summary,
        "reference_v_lme_alpha_-3": ref,
        "decoupled_diff_lme_minus_rand": diff,
        "verdict": verdict,
        "msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {OUT_JSONL}\n[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
