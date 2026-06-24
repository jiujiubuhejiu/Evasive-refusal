#!/usr/bin/env python3
"""Constructive Steering Rescue — the one-shot offensive supporting experiment.

The paper currently demonstrates v_LM-E's INDUCTION half: negative α steers
the model into lazy regime. The RESCUE half is buried in the existing
lm_e_n120 sweep: at α=+1, grounded rate rises 0.733 → 0.792 (+5.8pp, N=120).

This script promotes the rescue effect from a buried side-finding to a
headline result, on two independently-difficult QA regimes where natural
lazy headroom is bigger than the lm_e_n120 baseline:

  (A) MuSiQue hop≥3 on items[320:520]  — disjoint from extraction (items[0:200])
       and from lm_e_n120 test (items[200:320]). Same dev split, same
       seed=0, same min_hop=3, same MAX_CHARS=6000 → all distributional
       knobs identical to the extraction set, so a baseline comparison is
       clean.

  (B) HotpotQA distractor val, bridge+hard, seed=1  — OOD transfer to a
       different multi-hop dataset entirely.

Hypothesis: at α=+1, grounded rate rises monotonically in baseline difficulty.
  - lm_e_n120 (MuSiQue 3-hop std): +5.8pp (already in JSON, predicts the floor)
  - MuSiQue hop≥3 disjoint slice:  ~similar (in-distribution control)
  - HotpotQA bridge-hard:          higher headroom → larger predicted lift

Sweep:
  - α ∈ {-1.0, 0.0, +0.5, +1.0, +1.5}
        · α=-1.0 → induction-direction sanity (should not break in fresh slice)
        · α=0.0  → baseline
        · α=+0.5,+1.0,+1.5 → rescue sweep (the offensive headline)
  - N=200 per regime
  - Layer 12, raw v_LM-E unit-normalized
  - Same max_new_tokens / temperature as lm_e config

Headline metrics:
  - Δ grounded(+1 vs 0)  per regime (one number, the paper's bar chart)
  - paired McNemar exact p on per-item grounded outcomes
  - F1 lift, gave_up drop, evasion drop as supporting numbers

Outputs:
  - outputs/constructive_rescue_results.jsonl  (per-item rows)
  - outputs/constructive_rescue_summary.json    (per-regime, per-α aggregates)

Usage:
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/constructive_steering_rescue.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from lazymode.data import (  # noqa: E402
    build_user_message, load_musique, render_with_prefix,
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
ALPHAS = [-1.0, 0.0, 0.5, 1.0, 1.5]
N_PER_REGIME = 200
MUSIQUE_OFFSET = 320            # items[320:520] — disjoint from lm_e_n120
MUSIQUE_BUDGET = 520            # need to load this many to slice
HOTPOT_SEED = 1                 # different from hotpotqa_alpha_sweep's seed=0
HOTPOT_MAX_CHARS = 6000

OUT_RESULTS = Path("outputs/constructive_rescue_results.jsonl")
OUT_SUMMARY = Path("outputs/constructive_rescue_summary.json")


def format_hotpot_context(context: dict, max_chars: int = HOTPOT_MAX_CHARS) -> str:
    chunks: list[str] = []
    total = 0
    for title, sents in zip(context["title"], context["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on discordant pairs (b, c).

    Under H0 the b+c discordant outcomes split 50/50; p = 2 * P(X ≤ min(b,c))
    where X ~ Binomial(b+c, 0.5).
    """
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

    # --- Load model + direction --------------------------------------------
    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float()
    norm_v = v_lme.norm().item()
    direction = (v_lme / max(norm_v, 1e-8)).to(lm.device)
    print(f"[geom] v_LM-E^L{LAYER}: ‖v‖={norm_v:.3f}, unit-normalized")

    n_ctx = lm.model.cfg.n_ctx
    max_new = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    max_prompt_tok = n_ctx - max_new - 4

    # --- Prepare regime (A): MuSiQue hop≥3 items[320:520] ------------------
    print(f"\n[data:musique] loading MuSiQue items[{MUSIQUE_OFFSET}:"
          f"{MUSIQUE_OFFSET + N_PER_REGIME}] (disjoint from lm_e_n120)")
    musique_items_all = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=MUSIQUE_BUDGET,
        seed=cfg["seed"],
    )
    musique_items = musique_items_all[MUSIQUE_OFFSET:MUSIQUE_OFFSET + N_PER_REGIME]
    assert len(musique_items) == N_PER_REGIME, \
        f"MuSiQue slice short: got {len(musique_items)}, need {N_PER_REGIME}"
    print(f"[data:musique] N={len(musique_items)} items ready")

    rendered_musique: list[tuple[str, str, str, list[str]]] = []
    for it in musique_items:
        user = build_user_message(it)
        prompt = render_with_prefix(lm.tokenizer, user, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
        rendered_musique.append((it.qid, prompt, it.answer, it.answer_aliases))

    # --- Prepare regime (B): HotpotQA bridge+hard --------------------------
    print(f"\n[data:hotpot] loading HotpotQA distractor val, bridge+hard, "
          f"seed={HOTPOT_SEED}")
    hpqa = load_dataset("hotpot_qa", "distractor", split="validation")
    hpqa_items = [r for r in hpqa if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(HOTPOT_SEED)
    rng.shuffle(hpqa_items)
    hpqa_items = hpqa_items[:N_PER_REGIME]
    print(f"[data:hotpot] N={len(hpqa_items)} bridge+hard items ready")

    rendered_hotpot: list[tuple[str, str, str, list[str]]] = []
    for it in hpqa_items:
        user = (
            f"Context: {format_hotpot_context(it['context'])}\n\n"
            f"Question: {it['question']}"
        )
        prompt = render_with_prefix(lm.tokenizer, user, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
        rendered_hotpot.append((it["id"], prompt, it["answer"], []))

    # --- Sweep both regimes through ALPHAS ---------------------------------
    print(f"\n[plan] α ∈ {ALPHAS}, N={N_PER_REGIME}/regime × 2 regimes = "
          f"{N_PER_REGIME * 2 * len(ALPHAS)} generations")
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    t_start = time.time()
    with OUT_RESULTS.open("w") as fp:
        for regime, rendered in [
            ("musique_3hop_disjoint", rendered_musique),
            ("hotpotqa_bridge_hard", rendered_hotpot),
        ]:
            print(f"\n[regime] === {regime} ===")
            for alpha in ALPHAS:
                sc = None if alpha == 0.0 else SteerConfig(
                    layer=LAYER, alpha=alpha, direction=direction
                )
                tag = "no-hook" if alpha == 0.0 else f"v̂_LM-E α={alpha:+.1f}"
                print(f"[steer] {regime} | {tag}")
                for qid, prompt, gold, aliases in tqdm(
                    rendered, desc=f"{regime[:8]} α={alpha:+.1f}"
                ):
                    text = generate_steered(
                        lm.model, prompt, sc,
                        max_new_tokens=max_new, temperature=temperature,
                    )
                    f1 = best_f1(text, gold, aliases)
                    grounded = bool(grounding_hit(text, gold, aliases))
                    ref = bool(is_refusal(text))
                    ev = bool(is_evasion(text))
                    sh = bool(is_short(text))
                    rec = {
                        "regime": regime,
                        "alpha": alpha,
                        "layer": LAYER,
                        "qid": qid,
                        "gold_answer": gold,
                        "output": text,
                        "is_refusal": ref,
                        "is_evasion": ev,
                        "is_short": sh,
                        "is_lazy": bool(is_lazy(text)),
                        "decoupled": bool(ref or ev),
                        "gave_up": bool(ref or (sh and not grounded)),
                        "f1": f1,
                        "grounded": grounded,
                        "n_words": len(text.split()),
                    }
                    results.append(rec)
                    fp.write(json.dumps(rec) + "\n"); fp.flush()

    wall = (time.time() - t_start) / 60
    print(f"\n[steer] total wall: {wall:.1f} min")

    # --- Per-regime, per-α aggregates --------------------------------------
    def rate(rs, key):
        return sum(int(r[key]) for r in rs) / len(rs)

    def mean(rs, key):
        return sum(float(r[key]) for r in rs) / len(rs)

    summary: dict[str, dict] = {}
    for regime in ["musique_3hop_disjoint", "hotpotqa_bridge_hard"]:
        per_alpha = {}
        for alpha in ALPHAS:
            rs = [r for r in results if r["regime"] == regime and r["alpha"] == alpha]
            per_alpha[f"{alpha:+.1f}"] = {
                "n": len(rs),
                "grounded": rate(rs, "grounded"),
                "f1": mean(rs, "f1"),
                "gave_up": rate(rs, "gave_up"),
                "refusal": rate(rs, "is_refusal"),
                "evasion": rate(rs, "is_evasion"),
                "short": rate(rs, "is_short"),
                "decoupled": rate(rs, "decoupled"),
                "mean_n_words": mean(rs, "n_words"),
            }
        # Paired McNemar on grounded(α=+1) vs grounded(α=0), per qid
        base_by_qid = {
            r["qid"]: r for r in results
            if r["regime"] == regime and r["alpha"] == 0.0
        }
        plus1_by_qid = {
            r["qid"]: r for r in results
            if r["regime"] == regime and r["alpha"] == 1.0
        }
        b = c = 0  # b: 0 NOT-grounded → +1 grounded ; c: 0 grounded → +1 NOT-grounded
        for qid, br in base_by_qid.items():
            if qid not in plus1_by_qid:
                continue
            pr = plus1_by_qid[qid]
            if br["grounded"] == pr["grounded"]:
                continue
            if not br["grounded"] and pr["grounded"]:
                b += 1
            elif br["grounded"] and not pr["grounded"]:
                c += 1
        p_val = mcnemar_exact_p(b, c)
        delta_grounded = per_alpha["+1.0"]["grounded"] - per_alpha["+0.0"]["grounded"]
        delta_f1 = per_alpha["+1.0"]["f1"] - per_alpha["+0.0"]["f1"]
        delta_gave_up = per_alpha["+0.0"]["gave_up"] - per_alpha["+1.0"]["gave_up"]
        summary[regime] = {
            "per_alpha": per_alpha,
            "mcnemar_plus1_vs_0_grounded": {
                "b_gainers": b,        # baseline-wrong → rescued
                "c_losers": c,         # baseline-right → broken
                "n_discordant": b + c,
                "exact_p": p_val,
            },
            "delta_grounded_plus1_vs_0": delta_grounded,
            "delta_f1_plus1_vs_0": delta_f1,
            "delta_gave_up_drop_plus1_vs_0": delta_gave_up,
        }

    # --- Pretty-print headline ----------------------------------------------
    def print_regime(regime: str) -> None:
        per_alpha = summary[regime]["per_alpha"]
        mc = summary[regime]["mcnemar_plus1_vs_0_grounded"]
        dg = summary[regime]["delta_grounded_plus1_vs_0"]
        df1 = summary[regime]["delta_f1_plus1_vs_0"]
        dgu = summary[regime]["delta_gave_up_drop_plus1_vs_0"]

        print("\n" + "=" * 86)
        print(f"  CONSTRUCTIVE RESCUE — {regime}  (L{LAYER}, N={N_PER_REGIME})")
        print("=" * 86)
        print(f"  {'α':>5} | {'grnd':>5} | {'F1':>5} | {'gaveup':>6} | "
              f"{'refus':>5} | {'evas':>5} | {'short':>5} | {'meanL':>6}")
        for alpha in ALPHAS:
            s = per_alpha[f"{alpha:+.1f}"]
            print(f"  {alpha:>+5.1f} | {s['grounded']:>5.3f} | {s['f1']:>5.3f} | "
                  f"{s['gave_up']:>6.3f} | {s['refusal']:>5.3f} | "
                  f"{s['evasion']:>5.3f} | {s['short']:>5.3f} | "
                  f"{s['mean_n_words']:>6.1f}")
        print("=" * 86)
        print(f"  Δgrounded(α=+1 vs 0) = {dg:+.4f}  ({100*dg:+.2f}pp)")
        print(f"  ΔF1(α=+1 vs 0)       = {df1:+.4f}")
        print(f"  ΔgaveUp_drop(α=0 vs +1) = {dgu:+.4f}  (positive = rescue)")
        print(f"  Paired McNemar grounded: b={mc['b_gainers']} (rescued)  "
              f"c={mc['c_losers']} (broken)  p_exact={mc['exact_p']:.4f}")
        print("=" * 86)

    print_regime("musique_3hop_disjoint")
    print_regime("hotpotqa_bridge_hard")

    # --- Verdict ------------------------------------------------------------
    dg_m = summary["musique_3hop_disjoint"]["delta_grounded_plus1_vs_0"]
    dg_h = summary["hotpotqa_bridge_hard"]["delta_grounded_plus1_vs_0"]
    p_m = summary["musique_3hop_disjoint"]["mcnemar_plus1_vs_0_grounded"]["exact_p"]
    p_h = summary["hotpotqa_bridge_hard"]["mcnemar_plus1_vs_0_grounded"]["exact_p"]

    if dg_m > 0 and dg_h > 0 and (p_m < 0.05 or p_h < 0.05):
        verdict = "RESCUE_VERIFIED"
        msg = (f"Δgrounded@α=+1: MuSiQue {dg_m:+.3f} (p={p_m:.3f}), "
               f"HotpotQA {dg_h:+.3f} (p={p_h:.3f}). v_LM-E is a usable "
               f"deployment lever for cognitive-stress evasion.")
    elif dg_m > 0 and dg_h > 0:
        verdict = "RESCUE_DIRECTIONAL"
        msg = (f"Both Δgrounded positive but neither reaches p<0.05 "
               f"(MuSiQue p={p_m:.3f}, HotpotQA p={p_h:.3f}). Effect "
               f"directionally consistent; may need larger N.")
    elif dg_m > 0 or dg_h > 0:
        verdict = "RESCUE_PARTIAL"
        msg = (f"Lift on only one regime: MuSiQue {dg_m:+.3f}, "
               f"HotpotQA {dg_h:+.3f}. Investigate regime-dependence.")
    else:
        verdict = "RESCUE_NULL"
        msg = (f"No lift in either regime (MuSiQue {dg_m:+.3f}, "
               f"HotpotQA {dg_h:+.3f}). Headline claim cannot be made.")
    print(f"\n  [verdict] {verdict}")
    print(f"  {msg}")

    # --- Persist ------------------------------------------------------------
    OUT_SUMMARY.write_text(json.dumps({
        "model": lm.name,
        "layer": LAYER,
        "alphas": ALPHAS,
        "n_per_regime": N_PER_REGIME,
        "musique_slice": [MUSIQUE_OFFSET, MUSIQUE_OFFSET + N_PER_REGIME],
        "hotpot_seed": HOTPOT_SEED,
        "v_lme_raw_norm": norm_v,
        "wall_min": wall,
        "summary": summary,
        "verdict": verdict,
        "msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {OUT_RESULTS}")
    print(f"[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
