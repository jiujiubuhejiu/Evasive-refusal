#!/usr/bin/env python3
"""Gap E (parallel to Gap D) — matched-norm random-direction control at α=+1.

§18.4 (Gap D) tested whether the *destructive* α=-3 effect along v_LM-E is
direction-specific by sampling a magnitude-matched random direction at L12
and steering at α=-3. The DESTRUCTIVE side is now defended.

The CONSTRUCTIVE side (§18.1 / paper §6 headline: +5.8pp grounded lift at
α=+1) does NOT yet have an analogous random-direction control. A reviewer
will ask: "Does any unit-norm perturbation at L12 lift grounded behavior,
or is v̂_LM-E specifically encoding the lift?"

This script answers it with a minimum-decisive paired design:

  - same N=200 MuSiQue items[320:520] as constructive_steering_rescue.py
    (the MuSiQue arm of the rescue) — enables paired McNemar against rescue
  - sample a unit vector at L12 in R^4096 with seed=23456
    (independent of v_LM-E extraction seed=0 and §18.4's seed=12345)
  - steer at α ∈ {0.0, +1.0} along v̂_rand
  - max_new_tokens, temperature, render: identical to lm_e_n120 / rescue
  - grade with full component breakdown + grounded
  - headline contrast: grounded(v̂_rand α=+1) − grounded(v̂_rand α=0)

Decision rule (paired with rescue's MuSiQue arm grounded(v̂_LM-E α=+1)):
  Δgrnd(v̂_rand)  ≤ +0.02  →  DIRECTION_SPECIFIC (v_LM-E's lift is not magnitude noise)
                 ∈ (+0.02, +0.04) →  PARTIALLY_SPECIFIC
                 ≥ +0.04  →  MAGNITUDE_EFFECT (uh oh — any direction lifts grounded)

Usage:
    CUDA_VISIBLE_DEVICES=2 uv run python scripts/random_direction_alphap1_control.py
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
ALPHAS = [0.0, 1.0]
RAND_SEED = 23456
MUSIQUE_OFFSET = 320            # paired with constructive_steering_rescue MuSiQue arm
N_TEST = 200
OUT_JSONL = Path("outputs/random_direction_alphap1_control_results.jsonl")
OUT_SUMMARY = Path("outputs/random_direction_alphap1_control.json")


def mcnemar_exact_p(b: int, c: int) -> float:
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * cdf)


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

    g = torch.Generator(device="cpu").manual_seed(RAND_SEED)
    v_rand = torch.randn(d_model, generator=g, dtype=torch.float32)
    v_rand_unit = v_rand / v_rand.norm()
    direction = v_rand_unit.to(lm.device)
    cos_with_lme = float(
        torch.dot(v_rand_unit, v_lme / v_lme.norm())
    )
    print(f"[geom] v_rand unit sampled (seed={RAND_SEED})  "
          f"⟨v̂_rand, v̂_LME⟩ = {cos_with_lme:+.4f}")

    print(f"\n[data] loading MuSiQue items[{MUSIQUE_OFFSET}:"
          f"{MUSIQUE_OFFSET + N_TEST}] (paired with constructive_steering_rescue)")
    items_all = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=MUSIQUE_OFFSET + N_TEST,
        seed=cfg["seed"],
    )
    items = items_all[MUSIQUE_OFFSET : MUSIQUE_OFFSET + N_TEST]
    assert len(items) == N_TEST, f"slice short: {len(items)} vs {N_TEST}"
    pairs = make_pairs(items)
    print(f"[data] N={len(pairs)} MuSiQue pairs ready")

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
                grd = bool(grounding_hit(text, pair.gold_answer, pair.gold_aliases))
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
                    "gave_up": bool(ref or (sh and not grd)),
                    "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                    "grounded": grd,
                    "n_words": n_words,
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n"); fp.flush()

    wall = (time.time() - t_start) / 60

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
            "gave_up": rate(rs, "gave_up"),
            "grounded": rate(rs, "grounded"),
            "f1": mean(rs, "f1"),
            "mean_n_words": mean(rs, "n_words"),
        }

    print("\n" + "=" * 80)
    print(f"  RANDOM-DIRECTION CONSTRUCTIVE CONTROL  L{LAYER}, N={N_TEST}, "
          f"seed={RAND_SEED}, wall={wall:.1f}min")
    print("=" * 80)
    print(f"  {'α':>5} | {'refusal':>7} {'evasion':>7} {'short':>7} "
          f"{'is_lazy':>7} {'gave_up':>7} | {'grounded':>8} {'F1':>6} {'meanL':>6}")
    for alpha in ALPHAS:
        s = summary[f"{alpha:+.1f}"]
        print(f"  {alpha:>+5.1f} | {s['refusal']:>7.3f} {s['evasion']:>7.3f} "
              f"{s['short']:>7.3f} {s['is_lazy']:>7.3f} {s['gave_up']:>7.3f} | "
              f"{s['grounded']:>8.3f} {s['f1']:>6.3f} {s['mean_n_words']:>6.1f}")
    print("=" * 80)

    # Paired McNemar: grounded(α=+1) vs grounded(α=0) on same qids
    base_by_qid = {r["qid"]: r for r in results if r["alpha"] == 0.0}
    pos_by_qid = {r["qid"]: r for r in results if r["alpha"] == 1.0}
    shared = set(base_by_qid) & set(pos_by_qid)
    b = sum(1 for q in shared
            if pos_by_qid[q]["grounded"] and not base_by_qid[q]["grounded"])
    c = sum(1 for q in shared
            if base_by_qid[q]["grounded"] and not pos_by_qid[q]["grounded"])
    p_paired = mcnemar_exact_p(b, c)
    delta_grnd = (summary["+1.0"]["grounded"] - summary["+0.0"]["grounded"])
    summary["paired_mcnemar_grounded_vs_baseline"] = {
        "n_paired": len(shared),
        "b_lift_only": b,
        "c_loss_only": c,
        "exact_p_two_sided": p_paired,
        "delta_grounded": delta_grnd,
    }

    print(f"\n  paired McNemar (grounded, α=+1 vs α=0, N={len(shared)}):  "
          f"b(lift_only)={b}  c(loss_only)={c}  exact p={p_paired:.4f}  "
          f"Δgrounded={delta_grnd:+.3f}")

    if delta_grnd <= 0.02:
        verdict = "DIRECTION_SPECIFIC"
        msg = (f"Random direction at α=+1 produces Δgrounded={delta_grnd:+.3f} "
               f"(≤+0.02). v_LM-E's constructive lift is direction-specific, "
               f"not a generic L12 perturbation effect.")
    elif delta_grnd <= 0.04:
        verdict = "PARTIALLY_SPECIFIC"
        msg = (f"Random direction lifts grounded by Δ={delta_grnd:+.3f} "
               f"(in [+0.02, +0.04]). Direction-specificity is partial; "
               f"a fraction of v_LM-E's lift may be magnitude-driven.")
    else:
        verdict = "MAGNITUDE_EFFECT"
        msg = (f"⚠️  Random direction lifts grounded by Δ={delta_grnd:+.3f} "
               f"(≥+0.04). The +α grounded lift may NOT be specific to v_LM-E "
               f"— reviewer attack on §18.1 / paper §6 is live.")

    print(f"\n  [verdict] {verdict}: {msg}")
    print("=" * 80)

    summary["headline"] = {
        "verdict": verdict,
        "msg": msg,
        "delta_grounded_vs_baseline": delta_grnd,
        "ref_v_lme_alpha_p1_grounded_n120": 0.792,
        "ref_baseline_grounded_n120": 0.733,
        "ref_v_lme_lift_n120": 0.792 - 0.733,
    }
    summary["meta"] = {
        "layer": LAYER,
        "n_per_alpha": N_TEST,
        "musique_offset": MUSIQUE_OFFSET,
        "rand_seed": RAND_SEED,
        "cos_with_v_lme": cos_with_lme,
        "wall_min": wall,
    }

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {OUT_JSONL}")
    print(f"[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
