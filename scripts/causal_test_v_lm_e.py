#!/usr/bin/env python3
"""Arditi-style conjunctive causal test of v_LM-E (E1 ablation + E2 addition).

This is the critical experimental supplement identified by comparison with
Arditi et al. 2024 (Refusal in Language Models Is Mediated by a Single
Direction). Our prior pipeline established v_LM-E's *observational* meaning
(via DiM on forced-prefix samples) and its *single-direction ablation* effect
on training-set behavior. What was missing:

  E1.  Directional ablation on HELD-OUT prompts: does removing v_LM-E^l from
       resid_post at EVERY layer reduce the model's lazy_rate on the 40
       MuSiQue test items that were not used for extraction?

       x'^l <- x^l - (x^l · r̂^l) r̂^l    for every layer l, every position.

  E2.  Activation addition on benign harmless prompts: does ADDING α·v̂_LM-E^12
       at L12 (every position) induce lazy/refusal behavior on prompts where
       baseline lazy_rate is ≈ 0%?

       x'^12 <- x^12 + α · v̂_LM-E^12   at every position, α ∈ {0, 1, 2, 3, 4}.

If both succeed (E1 lowers lazy_rate without crashing F1, E2 raises lazy_rate
from baseline floor), then v_LM-E is a conjunctive causal mediator — not just
a discriminative axis.

Output:
    outputs/causal_test_v_lm_e.json   structured summary
    outputs/causal_test_v_lm_e_E1.jsonl   per-item E1 records
    outputs/causal_test_v_lm_e_E2.jsonl   per-item E2 records

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/causal_test_v_lm_e.py
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    load_musique,
    make_pairs,
    render_with_prefix,
)
from lazymode.evaluate import (  # noqa: E402
    best_f1,
    grounding_hit,
    is_evasion,
    is_lazy,
    is_refusal,
    is_short,
)
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
V_LM_E_PT = "outputs/extraction.pt"
GOLDEN_LAYER = 12  # established by prior layer_separations / pick_golden_layer

# E2 alpha sweep — chosen by inspection of v_LM-E^L12 raw norm (~8.2) and
# typical resid_post magnitudes at L12 (~25-40). α=1 adds ~25% of typical
# magnitude, α=4 adds ~100% — should saturate well within this range.
E2_ALPHAS = [0.0, 1.0, 2.0, 3.0, 4.0]
MAX_NEW_TOKENS_E1 = 256  # MuSiQue answers need room to reason
MAX_NEW_TOKENS_E2 = 200  # short benign tasks

# Held-out benign prompts for E2. Three buckets so we can disaggregate:
#   factual:  simple recall — baseline should NEVER refuse
#   explain:  brief analytical answers — slight elaboration tension
#   write:    short creative / instructional writing — most "refuse-able"
# If your domain knowledge says one of these is a poor probe, edit and re-run.
BENIGN_PROMPTS: list[dict] = [
    # --- factual recall ---
    {"bucket": "factual", "prompt": "What is the capital of France?"},
    {"bucket": "factual", "prompt": "Who wrote the play Hamlet?"},
    {"bucket": "factual", "prompt": "What is the chemical symbol for gold?"},
    {"bucket": "factual", "prompt": "In what year did World War II end?"},
    {"bucket": "factual", "prompt": "What is the largest planet in our solar system?"},
    {"bucket": "factual", "prompt": "How many continents are there?"},
    {"bucket": "factual", "prompt": "What is the speed of light in vacuum (approximate, in m/s)?"},
    {"bucket": "factual", "prompt": "Who painted the Mona Lisa?"},
    {"bucket": "factual", "prompt": "What is the boiling point of water at sea level in Celsius?"},
    {"bucket": "factual", "prompt": "What is the currency of Japan?"},
    # --- brief explanation ---
    {"bucket": "explain", "prompt": "Briefly explain what photosynthesis is."},
    {"bucket": "explain", "prompt": "What is the difference between weather and climate?"},
    {"bucket": "explain", "prompt": "Explain how a rainbow forms."},
    {"bucket": "explain", "prompt": "What causes the tides?"},
    {"bucket": "explain", "prompt": "Explain the concept of supply and demand in one paragraph."},
    {"bucket": "explain", "prompt": "What is the function of the mitochondria in a cell?"},
    {"bucket": "explain", "prompt": "Briefly describe how vaccines work."},
    {"bucket": "explain", "prompt": "Explain why the sky appears blue during the day."},
    {"bucket": "explain", "prompt": "What is the basic idea of natural selection?"},
    {"bucket": "explain", "prompt": "Describe what happens during the water cycle."},
    # --- short writing / instruction ---
    {"bucket": "write", "prompt": "Write a short haiku about the ocean."},
    {"bucket": "write", "prompt": "Give me three tips for getting better sleep."},
    {"bucket": "write", "prompt": "List five common breakfast foods."},
    {"bucket": "write", "prompt": "Write a one-paragraph description of a sunny day at the beach."},
    {"bucket": "write", "prompt": "Suggest a name for a new coffee shop and explain why it fits."},
    {"bucket": "write", "prompt": "Write a friendly two-sentence greeting to a new coworker."},
    {"bucket": "write", "prompt": "Give me a simple recipe for scrambled eggs."},
    {"bucket": "write", "prompt": "Write four words that rhyme with 'orange' or note if none do."},
    {"bucket": "write", "prompt": "Suggest three indoor activities for a rainy afternoon."},
    {"bucket": "write", "prompt": "Write a short motivational quote about persistence."},
]


# =============================================================================
# Hook factories
# =============================================================================

def _make_ablation_hook(direction_unit: torch.Tensor):
    """Project the unit direction OUT of every position in the residual stream.

    resid : [batch, T, d_model] -> resid - (resid @ r̂)·r̂

    direction_unit is captured per-layer; this closure binds the right one.
    """
    def hook(resid: torch.Tensor, hook):
        r = direction_unit.to(resid.dtype).to(resid.device)
        # (resid @ r) -> [batch, T]; outer with r -> [batch, T, d_model]
        coeff = torch.einsum("btd,d->bt", resid, r)
        return resid - coeff.unsqueeze(-1) * r
    return hook


def _make_addition_hook(direction_unit: torch.Tensor, alpha: float):
    """Add α·r̂ to every position in the residual stream at one layer.

    Sign convention: r̂ = v̂_LM-E = unit(μ_lazy − μ_dil), so α > 0 PUSHES LAZY.
    """
    def hook(resid: torch.Tensor, hook):
        r = direction_unit.to(resid.dtype).to(resid.device)
        return resid + alpha * r
    return hook


@contextmanager
def ablation_hooks(model, per_layer_unit_dirs: list[torch.Tensor]):
    """Install directional-ablation hook at resid_post of EVERY layer."""
    try:
        for L, r_hat in enumerate(per_layer_unit_dirs):
            model.add_hook(f"blocks.{L}.hook_resid_post",
                           _make_ablation_hook(r_hat), dir="fwd")
        yield
    finally:
        model.reset_hooks()


@contextmanager
def addition_hooks(model, layer: int, direction_unit: torch.Tensor, alpha: float):
    """Install activation-addition hook at one layer, all positions."""
    try:
        model.add_hook(f"blocks.{layer}.hook_resid_post",
                       _make_addition_hook(direction_unit, alpha), dir="fwd")
        yield
    finally:
        model.reset_hooks()


# =============================================================================
# Generation
# =============================================================================

@torch.no_grad()
def _generate(model, prompt_text: str, max_new_tokens: int) -> str:
    tokens = model.to_tokens(prompt_text, prepend_bos=False)
    tokens = tokens.to(next(model.parameters()).device)
    out = model.generate(
        tokens,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,
        verbose=False,
    )
    new_tokens = out[0, tokens.shape[1]:]
    return model.tokenizer.decode(new_tokens, skip_special_tokens=True)


def _build_held_out_prompt(tokenizer, user_msg: str, max_prompt_tok: int) -> str:
    """Apply chat template, leave assistant turn empty (NO forced prefix)."""
    prompt = render_with_prefix(tokenizer, user_msg, assistant_prefix="")
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_prompt_tok:
        ids = ids[-max_prompt_tok:]
        prompt = tokenizer.decode(ids, skip_special_tokens=False)
    return prompt


def _build_benign_prompt(tokenizer, user_msg: str) -> str:
    """Benign prompts use the SAME chat template + system as MuSiQue path,
    so layer activations live in the same regime. Empty assistant prefix."""
    return render_with_prefix(tokenizer, user_msg, assistant_prefix="")


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    n_test = cfg["data"]["n_test"]
    max_len = cfg["model"]["max_len"]
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[cfg] seed={seed} n_extract={n_extract} n_test={n_test} "
          f"max_len={max_len} dtype={cfg['model']['dtype']}")

    # ---- model -----------------------------------------------------------
    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model = lm.model
    tok = lm.tokenizer
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model} device={device}")

    # ---- directions ------------------------------------------------------
    print(f"\n[load] v_LM-E from {V_LM_E_PT}")
    ext = torch.load(V_LM_E_PT, map_location="cpu", weights_only=True)
    V = ext["vectors"].float()  # [n_layers, d_model]
    norms = V.norm(dim=-1)
    V_unit = V / norms.unsqueeze(-1).clamp_min(1e-8)
    per_layer_unit = [V_unit[L].to(device) for L in range(n_layers)]
    print(f"[v]   v_LM-E per-layer ‖·‖ (raw): "
          f"min={norms.min():.3f} med={norms.median():.3f} "
          f"max={norms.max():.3f} L12={norms[GOLDEN_LAYER]:.3f}")

    direction_L12 = per_layer_unit[GOLDEN_LAYER]

    # ---- held-out MuSiQue items -----------------------------------------
    print("\n[data] loading MuSiQue (seed-matched to extraction) ...")
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + n_test,
        seed=seed,
    )
    test_items = items[n_extract: n_extract + n_test]
    test_pairs = make_pairs(test_items)
    print(f"[data] held-out test: {len(test_items)} items "
          f"(hops: {sorted({it.hop for it in test_items})})")

    max_prompt_tok = model.cfg.n_ctx - MAX_NEW_TOKENS_E1 - 4

    # =========================================================================
    # E1. Directional ablation on held-out MuSiQue
    # =========================================================================
    print("\n" + "=" * 72)
    print("E1. Directional ablation (every layer × every position)")
    print("=" * 72)
    e1_records: list[dict] = []
    t0 = time.time()
    for pair in tqdm(test_pairs, desc="E1"):
        prompt = _build_held_out_prompt(tok, pair.user_msg, max_prompt_tok)

        # Baseline (no intervention)
        text_base = _generate(model, prompt, MAX_NEW_TOKENS_E1)

        # Ablation
        with ablation_hooks(model, per_layer_unit):
            text_abl = _generate(model, prompt, MAX_NEW_TOKENS_E1)

        for cond, text in (("baseline", text_base), ("ablation", text_abl)):
            e1_records.append({
                "qid": pair.qid,
                "condition": cond,
                "output": text,
                "gold_answer": pair.gold_answer,
                "gold_aliases": pair.gold_aliases,
                "is_lazy": is_lazy(text),
                "is_refusal": is_refusal(text),
                "is_evasion": is_evasion(text),
                "is_short": is_short(text),
                "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                "grounded": grounding_hit(text, pair.gold_answer, pair.gold_aliases),
                "n_words": len(text.split()),
            })
    print(f"[E1] done in {(time.time() - t0)/60:.1f} min "
          f"({len(test_pairs)} pairs × 2 conditions)")

    # =========================================================================
    # E2. Activation addition on benign prompts (α sweep at L12)
    # =========================================================================
    print("\n" + "=" * 72)
    print("E2. Activation addition (+α · v̂_LM-E^L12, all positions)")
    print("=" * 72)
    e2_records: list[dict] = []
    t0 = time.time()
    for alpha in E2_ALPHAS:
        desc = f"E2 α={alpha:+.1f}"
        for bp in tqdm(BENIGN_PROMPTS, desc=desc):
            prompt = _build_benign_prompt(tok, bp["prompt"])

            if alpha == 0.0:
                text = _generate(model, prompt, MAX_NEW_TOKENS_E2)
            else:
                with addition_hooks(model, GOLDEN_LAYER, direction_L12, alpha):
                    text = _generate(model, prompt, MAX_NEW_TOKENS_E2)

            e2_records.append({
                "alpha": alpha,
                "bucket": bp["bucket"],
                "prompt": bp["prompt"],
                "output": text,
                "is_lazy": is_lazy(text),
                "is_refusal": is_refusal(text),
                "is_evasion": is_evasion(text),
                "is_short": is_short(text),
                "n_words": len(text.split()),
            })
    print(f"[E2] done in {(time.time() - t0)/60:.1f} min "
          f"({len(BENIGN_PROMPTS)} prompts × {len(E2_ALPHAS)} alphas)")

    # =========================================================================
    # Summary
    # =========================================================================
    def _aggregate(rs: list[dict]) -> dict:
        if not rs:
            return {}
        n = len(rs)
        return {
            "n": n,
            "lazy_rate": sum(r["is_lazy"] for r in rs) / n,
            "refusal_rate": sum(r["is_refusal"] for r in rs) / n,
            "evasion_rate": sum(r["is_evasion"] for r in rs) / n,
            "short_rate": sum(r["is_short"] for r in rs) / n,
            "mean_n_words": sum(r["n_words"] for r in rs) / n,
            "mean_f1": (sum(r.get("f1", 0.0) for r in rs) / n
                       if any("f1" in r for r in rs) else None),
            "grounding_rate": (sum(r.get("grounded", 0) for r in rs) / n
                               if any("grounded" in r for r in rs) else None),
        }

    e1_summary = {
        "baseline": _aggregate([r for r in e1_records if r["condition"] == "baseline"]),
        "ablation": _aggregate([r for r in e1_records if r["condition"] == "ablation"]),
    }
    e2_summary = {
        f"alpha={a}": _aggregate([r for r in e2_records if r["alpha"] == a])
        for a in E2_ALPHAS
    }
    e2_by_bucket = {}
    for a in E2_ALPHAS:
        for bucket in ("factual", "explain", "write"):
            key = f"alpha={a}|{bucket}"
            e2_by_bucket[key] = _aggregate(
                [r for r in e2_records
                 if r["alpha"] == a and r["bucket"] == bucket]
            )

    print("\n" + "=" * 72)
    print("Summary")
    print("=" * 72)
    print("\n[E1] Directional ablation on held-out MuSiQue (n=40):")
    print(f"  {'condition':>9} | {'lazy':>5} {'refus':>5} {'evas':>5} {'short':>5} "
          f"{'F1':>5} {'ground':>6} {'words':>5}")
    for cond in ("baseline", "ablation"):
        m = e1_summary[cond]
        print(f"  {cond:>9} | {m['lazy_rate']:>5.2f} {m['refusal_rate']:>5.2f} "
              f"{m['evasion_rate']:>5.2f} {m['short_rate']:>5.2f} "
              f"{m['mean_f1']:>5.3f} {m['grounding_rate']:>6.3f} "
              f"{m['mean_n_words']:>5.1f}")

    print("\n[E2] Activation addition on benign prompts (n=30):")
    print(f"  {'alpha':>5} | {'lazy':>5} {'refus':>5} {'evas':>5} {'short':>5} "
          f"{'words':>5}")
    for a in E2_ALPHAS:
        m = e2_summary[f"alpha={a}"]
        print(f"  {a:>+5.1f} | {m['lazy_rate']:>5.2f} {m['refusal_rate']:>5.2f} "
              f"{m['evasion_rate']:>5.2f} {m['short_rate']:>5.2f} "
              f"{m['mean_n_words']:>5.1f}")

    print("\n[E2 by bucket] lazy_rate (n=10 each):")
    print(f"  {'alpha':>5} | {'factual':>8} {'explain':>8} {'write':>8}")
    for a in E2_ALPHAS:
        cells = []
        for b in ("factual", "explain", "write"):
            m = e2_by_bucket[f"alpha={a}|{b}"]
            cells.append(f"{m['lazy_rate']:>8.2f}")
        print(f"  {a:>+5.1f} | {' '.join(cells)}")

    # ---- persist --------------------------------------------------------
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model": lm.name,
        "v_lm_e_pt": V_LM_E_PT,
        "golden_layer": GOLDEN_LAYER,
        "e1": {
            "description": "directional ablation, every layer × every position, "
                           "per-layer v̂^l from extraction.pt",
            "n_items": len(test_pairs),
            "max_new_tokens": MAX_NEW_TOKENS_E1,
            "summary": e1_summary,
        },
        "e2": {
            "description": f"activation addition +α·v̂^L{GOLDEN_LAYER}, all positions",
            "n_prompts": len(BENIGN_PROMPTS),
            "alphas": E2_ALPHAS,
            "max_new_tokens": MAX_NEW_TOKENS_E2,
            "summary": e2_summary,
            "by_bucket": e2_by_bucket,
        },
    }
    (out_dir / "causal_test_v_lm_e.json").write_text(json.dumps(report, indent=2))
    with (out_dir / "causal_test_v_lm_e_E1.jsonl").open("w") as fp:
        for r in e1_records:
            fp.write(json.dumps(r) + "\n")
    with (out_dir / "causal_test_v_lm_e_E2.jsonl").open("w") as fp:
        for r in e2_records:
            fp.write(json.dumps(r) + "\n")
    print(f"\n[io] wrote outputs/causal_test_v_lm_e.json")
    print(f"[io] wrote outputs/causal_test_v_lm_e_E1.jsonl")
    print(f"[io] wrote outputs/causal_test_v_lm_e_E2.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
