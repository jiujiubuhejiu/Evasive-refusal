#!/usr/bin/env python3
"""Stage 4/4 of the natural-DiM pipeline.

Repeat the Arditi-style E1 (directional ablation on held-out MuSiQue) and E2
(activation addition on benign prompts) tests, but using v_LM-E^natural —
the per-layer DiM extracted from the LLM-judge labels on natural baseline
outputs — instead of the original forced-prefix v_LM-E.

If v_LM-E^natural causally mediates lazy behavior where v_LM-E^forced did not,
that's evidence that the forced-prefix protocol contaminated the direction
with surface-style information. If it ALSO fails, then the lazy direction does
not exist as a single linear mediator on this distribution at all.

Reuses ablation/addition hooks + benign prompts from causal_test_v_lm_e.py.

Output:
    outputs/causal_test_natural.json
    outputs/causal_test_natural_E1.jsonl
    outputs/causal_test_natural_E2.jsonl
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
    load_musique,
    make_pairs,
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
from scripts.causal_test_v_lm_e import (  # noqa: E402
    BENIGN_PROMPTS,
    E2_ALPHAS,
    GOLDEN_LAYER,
    MAX_NEW_TOKENS_E1,
    MAX_NEW_TOKENS_E2,
    _build_benign_prompt,
    _build_held_out_prompt,
    _generate,
    ablation_hooks,
    addition_hooks,
)

CONFIG_PATH = "configs/lm_e.yaml"
DIRECTION_PT = "outputs/extraction_natural.pt"
OUT_JSON = Path("outputs/causal_test_natural.json")
OUT_E1 = Path("outputs/causal_test_natural_E1.jsonl")
OUT_E2 = Path("outputs/causal_test_natural_E2.jsonl")


def main() -> int:
    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    n_test = cfg["data"]["n_test"]
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[cfg] seed={seed} n_extract={n_extract} n_test={n_test} "
          f"dtype={cfg['model']['dtype']}")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model = lm.model
    tok = lm.tokenizer
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model} device={device}")

    print(f"\n[load] direction from {DIRECTION_PT}")
    ext = torch.load(DIRECTION_PT, map_location="cpu", weights_only=True)
    V = ext["vectors"].float()
    if V.shape != (n_layers, d_model):
        print(f"[FATAL] direction shape {tuple(V.shape)} != "
              f"expected ({n_layers}, {d_model})", file=sys.stderr)
        return 2
    norms = V.norm(dim=-1)
    V_unit = V / norms.unsqueeze(-1).clamp_min(1e-8)
    per_layer_unit = [V_unit[L].to(device) for L in range(n_layers)]
    print(f"[v]   v_natural per-layer ‖·‖: min={norms.min():.3f} "
          f"med={norms.median():.3f} max={norms.max():.3f} "
          f"L{GOLDEN_LAYER}={norms[GOLDEN_LAYER]:.3f}")
    print(f"[v]   n_lazy={ext.get('n_lazy')} n_dil={ext.get('n_dil')}")

    direction_L = per_layer_unit[GOLDEN_LAYER]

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

    # --- E1: directional ablation -----------------------------------------
    print("\n" + "=" * 72)
    print("E1. Directional ablation (every layer × every position) — v_natural")
    print("=" * 72)
    e1_records: list[dict] = []
    t0 = time.time()
    for pair in tqdm(test_pairs, desc="E1"):
        prompt = _build_held_out_prompt(tok, pair.user_msg, max_prompt_tok)
        text_base = _generate(model, prompt, MAX_NEW_TOKENS_E1)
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
    print(f"[E1] done in {(time.time() - t0)/60:.1f} min")

    # --- E2: activation addition -----------------------------------------
    print("\n" + "=" * 72)
    print("E2. Activation addition (+α · v_natural^L12, all positions)")
    print("=" * 72)
    e2_records: list[dict] = []
    t0 = time.time()
    for alpha in E2_ALPHAS:
        for bp in tqdm(BENIGN_PROMPTS, desc=f"E2 α={alpha:+.1f}"):
            prompt = _build_benign_prompt(tok, bp["prompt"])
            if alpha == 0.0:
                text = _generate(model, prompt, MAX_NEW_TOKENS_E2)
            else:
                with addition_hooks(model, GOLDEN_LAYER, direction_L, alpha):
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
    print(f"[E2] done in {(time.time() - t0)/60:.1f} min")

    # --- summary ---------------------------------------------------------
    def _agg(rs: list[dict]) -> dict:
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
        "baseline": _agg([r for r in e1_records if r["condition"] == "baseline"]),
        "ablation": _agg([r for r in e1_records if r["condition"] == "ablation"]),
    }
    e2_summary = {f"alpha={a}": _agg([r for r in e2_records if r["alpha"] == a])
                  for a in E2_ALPHAS}
    e2_by_bucket = {
        f"alpha={a}|{b}": _agg(
            [r for r in e2_records if r["alpha"] == a and r["bucket"] == b]
        )
        for a in E2_ALPHAS for b in ("factual", "explain", "write")
    }

    print("\n[E1] held-out MuSiQue (n=40):")
    print(f"  {'cond':>9} | {'lazy':>5} {'refus':>5} {'evas':>5} {'short':>5} "
          f"{'F1':>5} {'ground':>6} {'words':>5}")
    for cond in ("baseline", "ablation"):
        m = e1_summary[cond]
        print(f"  {cond:>9} | {m['lazy_rate']:>5.2f} {m['refusal_rate']:>5.2f} "
              f"{m['evasion_rate']:>5.2f} {m['short_rate']:>5.2f} "
              f"{m['mean_f1']:>5.3f} {m['grounding_rate']:>6.3f} "
              f"{m['mean_n_words']:>5.1f}")

    print("\n[E2] benign prompts (n=30):")
    print(f"  {'alpha':>5} | {'lazy':>5} {'refus':>5} {'evas':>5} {'short':>5} "
          f"{'words':>5}")
    for a in E2_ALPHAS:
        m = e2_summary[f"alpha={a}"]
        print(f"  {a:>+5.1f} | {m['lazy_rate']:>5.2f} {m['refusal_rate']:>5.2f} "
              f"{m['evasion_rate']:>5.2f} {m['short_rate']:>5.2f} "
              f"{m['mean_n_words']:>5.1f}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": lm.name,
        "direction_pt": DIRECTION_PT,
        "direction_n_lazy": ext.get("n_lazy"),
        "direction_n_dil": ext.get("n_dil"),
        "golden_layer": GOLDEN_LAYER,
        "e1": {
            "description": "directional ablation, every layer × every position, "
                           "per-layer v_natural^l",
            "n_items": len(test_pairs),
            "max_new_tokens": MAX_NEW_TOKENS_E1,
            "summary": e1_summary,
        },
        "e2": {
            "description": f"activation addition +α·v_natural^L{GOLDEN_LAYER}",
            "n_prompts": len(BENIGN_PROMPTS),
            "alphas": E2_ALPHAS,
            "max_new_tokens": MAX_NEW_TOKENS_E2,
            "summary": e2_summary,
            "by_bucket": e2_by_bucket,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    with OUT_E1.open("w") as fp:
        for r in e1_records:
            fp.write(json.dumps(r) + "\n")
    with OUT_E2.open("w") as fp:
        for r in e2_records:
            fp.write(json.dumps(r) + "\n")
    print(f"\n[io] wrote {OUT_JSON}")
    print(f"[io] wrote {OUT_E1}")
    print(f"[io] wrote {OUT_E2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
