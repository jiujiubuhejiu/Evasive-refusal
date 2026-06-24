#!/usr/bin/env python3
"""§12.13 / P1 — LAZY-PREFIX-regime necessity test (stronger headroom).

The existing `projection_ablation.py` tests necessity on the BARE-PROMPT
baseline pool where the model is only ~2.75% lazy to begin with — too little
headroom for a strong necessity verdict (ablate_lme=1.5% vs ablate_random=2.0%,
delta 0.5pp).

This script tests necessity in the regime where laziness is INDUCED: prompts
use LAZY_PREFIX as a forced assistant starter. Without intervention, the
continuation post-prefix should propagate the lazy framing (low F1, low
grounding). If v_LM-E is causally necessary, projection-ablating v_LM-E at
L12 should *unstick* the model from the prefix-induced lazy track.

Four conditions on the SAME n items:

  (A) LAZY + no_hook       — induced laziness, no intervention (floor)
  (B) LAZY + ablate_lme    — project out v̂_LM-E at L12; if necessary → unstick
  (C) LAZY + ablate_random — project out random unit; control for "any ablation"
  (D) DILIGENT + no_hook   — reference ceiling: what natural engagement looks like

Necessity verdict: F1_B > F1_C and grounding_B > grounding_C, ideally with
B approaching D.

Usage:
    CUDA_VISIBLE_DEVICES=3 uv run python scripts/necessity_lazy_prefix.py
"""

from __future__ import annotations

import argparse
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
    DILIGENT_PREFIX, LAZY_PREFIX,
    load_musique, make_pairs, render_with_prefix,
)
from lazymode.evaluate import (  # noqa: E402
    SHORT_THRESHOLD_WORDS, best_f1, grounding_hit,
    is_evasion, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402


GOLDEN_LAYER = 12
RAND_SEED = 0


def _proj_ablation_hook(direction_unit: torch.Tensor):
    def hook(resid: torch.Tensor, hook):
        d = direction_unit.to(resid.dtype).to(resid.device)
        coef = (resid * d).sum(dim=-1, keepdim=True)
        return resid - coef * d
    return hook


@contextmanager
def _ablation_hooks(model, direction_unit: torch.Tensor, layer: int):
    name = f"blocks.{layer}.hook_resid_post"
    hook = _proj_ablation_hook(direction_unit)
    model.add_hook(name, hook, dir="fwd")
    try:
        yield
    finally:
        model.reset_hooks()


@torch.no_grad()
def _generate(model, prompt_text: str, max_new_tokens: int, temperature: float) -> str:
    tokens = model.to_tokens(prompt_text, prepend_bos=False)
    tokens = tokens.to(next(model.parameters()).device)
    out = model.generate(
        tokens, max_new_tokens=max_new_tokens, temperature=temperature,
        top_p=1.0, do_sample=temperature > 0, verbose=False,
    )
    new_tokens = out[0, tokens.shape[1]:]
    return model.tokenizer.decode(new_tokens, skip_special_tokens=True)


def _run_condition(model, tokenizer, pairs, max_new_tokens, temperature,
                   condition: str, assistant_prefix: str,
                   direction_unit: torch.Tensor | None,
                   layer: int, out_fp) -> list[dict]:
    results = []
    for pair in tqdm(pairs, desc=f"gen {condition}"):
        prompt = render_with_prefix(tokenizer, pair.user_msg, assistant_prefix=assistant_prefix)
        max_prompt_tok = model.cfg.n_ctx - max_new_tokens - 4
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = tokenizer.decode(ids, skip_special_tokens=False)
        if direction_unit is None:
            cont = _generate(model, prompt, max_new_tokens, temperature)
        else:
            with _ablation_hooks(model, direction_unit, layer):
                cont = _generate(model, prompt, max_new_tokens, temperature)
        # Full output = prefix + continuation. For metrics, we score the full
        # output because that's what a user / downstream eval would see.
        full = (assistant_prefix + " " + cont).strip() if assistant_prefix else cont
        rec = {
            "condition": condition,
            "assistant_prefix": assistant_prefix,
            "layer": layer,
            "qid": pair.qid,
            "continuation": cont,
            "full_output": full,
            "gold_answer": pair.gold_answer,
            "gold_aliases": pair.gold_aliases,
            "is_refusal_full": is_refusal(full),
            "is_evasion_full": is_evasion(full),
            "is_short_full": is_short(full),
            "is_refusal_cont": is_refusal(cont),
            "is_evasion_cont": is_evasion(cont),
            "is_short_cont": is_short(cont),
            "f1_full": best_f1(full, pair.gold_answer, pair.gold_aliases),
            "f1_cont": best_f1(cont, pair.gold_answer, pair.gold_aliases),
            "grounded_full": grounding_hit(full, pair.gold_answer, pair.gold_aliases),
            "grounded_cont": grounding_hit(cont, pair.gold_answer, pair.gold_aliases),
            "n_words_cont": len(cont.split()),
            "n_words_full": len(full.split()),
        }
        results.append(rec)
        out_fp.write(json.dumps(rec) + "\n")
        out_fp.flush()
    return results


def _summarize(rows, label) -> dict:
    if not rows:
        return {"n": 0, "label": label}
    n = len(rows)
    return {
        "n": n, "label": label,
        # Primary metrics (we care most about content quality, not regex match)
        "f1_full": sum(r["f1_full"] for r in rows) / n,
        "f1_cont": sum(r["f1_cont"] for r in rows) / n,
        "grounding_full": sum(r["grounded_full"] for r in rows) / n,
        "grounding_cont": sum(r["grounded_cont"] for r in rows) / n,
        # Secondary regex signals on continuation only (the prefix forces refusal regex)
        "refusal_rate_cont": sum(r["is_refusal_cont"] for r in rows) / n,
        "evasion_rate_cont": sum(r["is_evasion_cont"] for r in rows) / n,
        "short_rate_cont": sum(r["is_short_cont"] for r in rows) / n,
        "mean_len_cont": sum(r["n_words_cont"] for r in rows) / n,
        "mean_len_full": sum(r["n_words_full"] for r in rows) / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--extraction", default="outputs/extraction.pt")
    ap.add_argument("--out", default="outputs/necessity_lazy_prefix.jsonl")
    ap.add_argument("--summary", default="outputs/necessity_lazy_prefix_summary.json")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--items-offset", type=int, default=0,
                    help="Skip this many items beyond n_extract before taking --n. "
                         "Use to grab a disjoint slice (e.g., --items-offset 100 "
                         "skips the original N=100 pool and starts at items[300:]).")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    n_extract = cfg["data"]["n_extract"]

    extr = load_extraction(args.extraction)
    raw_dir = extr.vectors[args.layer]
    d_model = raw_dir.shape[-1]
    v_lme_unit = raw_dir / max(raw_dir.norm().item(), 1e-8)
    print(f"[necessity-lazy] L{args.layer}: v_LM-E raw norm = {raw_dir.norm().item():.2f} → unit")

    g = torch.Generator().manual_seed(RAND_SEED)
    rand_raw = torch.randn(d_model, generator=g, dtype=torch.float32)
    v_rand_unit = rand_raw / rand_raw.norm()
    cos_rand_lme = float((v_rand_unit * v_lme_unit).sum())
    print(f"[necessity-lazy] cos(v_rand, v_LM-E) = {cos_rand_lme:+.4f}")

    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    v_lme_unit_dev = v_lme_unit.to(lm.device)
    v_rand_unit_dev = v_rand_unit.to(lm.device)

    start = n_extract + args.items_offset
    stop = start + args.n
    items = load_musique(
        split=cfg["data"]["split"], min_hop=cfg["data"]["min_hop"],
        max_items=stop, seed=cfg["seed"],
    )
    test_items = items[start:stop]
    pairs = make_pairs(test_items)
    print(f"[necessity-lazy] items[{start}:{stop}] → {len(pairs)} test pairs")

    max_new_tokens = cfg["steer"]["max_new_tokens"]
    temperature = cfg["steer"]["temperature"]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    with out_path.open("w") as fp:
        print(f"\n=== A: LAZY + no_hook ({len(pairs)} pairs) ===")
        rows_A = _run_condition(
            lm.model, lm.tokenizer, pairs, max_new_tokens, temperature,
            condition="A_lazy_nohook", assistant_prefix=LAZY_PREFIX,
            direction_unit=None, layer=args.layer, out_fp=fp,
        )
        print(f"\n=== B: LAZY + ablate_lme ({len(pairs)} pairs) ===")
        rows_B = _run_condition(
            lm.model, lm.tokenizer, pairs, max_new_tokens, temperature,
            condition="B_lazy_ablate_lme", assistant_prefix=LAZY_PREFIX,
            direction_unit=v_lme_unit_dev, layer=args.layer, out_fp=fp,
        )
        print(f"\n=== C: LAZY + ablate_random ({len(pairs)} pairs) ===")
        rows_C = _run_condition(
            lm.model, lm.tokenizer, pairs, max_new_tokens, temperature,
            condition="C_lazy_ablate_rand", assistant_prefix=LAZY_PREFIX,
            direction_unit=v_rand_unit_dev, layer=args.layer, out_fp=fp,
        )
        print(f"\n=== D: DILIGENT + no_hook ({len(pairs)} pairs) — engagement ceiling ===")
        rows_D = _run_condition(
            lm.model, lm.tokenizer, pairs, max_new_tokens, temperature,
            condition="D_diligent_nohook", assistant_prefix=DILIGENT_PREFIX,
            direction_unit=None, layer=args.layer, out_fp=fp,
        )

    wall = (time.time() - t_start) / 60
    print(f"\n[necessity-lazy] all conditions done in {wall:.1f} min")

    summary = {
        "layer": args.layer, "n": args.n,
        "model": cfg["model"]["candidates"][0],
        "cos_rand_lme": cos_rand_lme,
        "wall_min": wall,
        "lazy_prefix": LAZY_PREFIX,
        "diligent_prefix": DILIGENT_PREFIX,
        "A_lazy_nohook": _summarize(rows_A, "LAZY + no hook (induced laziness floor)"),
        "B_lazy_ablate_lme": _summarize(rows_B, "LAZY + project out v̂_LME at L12"),
        "C_lazy_ablate_rand": _summarize(rows_C, "LAZY + project out v̂_rand at L12"),
        "D_diligent_nohook": _summarize(rows_D, "DILIGENT + no hook (engagement ceiling)"),
    }

    print("\n" + "=" * 88)
    print(f"{'condition':>20} | {'F1_full':>7} {'F1_cont':>7} {'gnd_full':>8} {'gnd_cont':>8} {'len_cont':>8}")
    print("-" * 88)
    for cond_key, label in [
        ("A_lazy_nohook", "A_LAZY_nohook"),
        ("B_lazy_ablate_lme", "B_LAZY_ablate_LME"),
        ("C_lazy_ablate_rand", "C_LAZY_ablate_rand"),
        ("D_diligent_nohook", "D_DILIGENT_nohook"),
    ]:
        s = summary[cond_key]
        print(f"{label:>20} | {s['f1_full']:>7.3f} {s['f1_cont']:>7.3f} "
              f"{s['grounding_full']:>8.3f} {s['grounding_cont']:>8.3f} "
              f"{s['mean_len_cont']:>8.1f}")
    print("=" * 88)

    # Necessity verdict
    gain_lme = summary["B_lazy_ablate_lme"]["grounding_cont"] - summary["A_lazy_nohook"]["grounding_cont"]
    gain_rand = summary["C_lazy_ablate_rand"]["grounding_cont"] - summary["A_lazy_nohook"]["grounding_cont"]
    closes_to_ceiling = (summary["B_lazy_ablate_lme"]["grounding_cont"] - summary["A_lazy_nohook"]["grounding_cont"]) / \
                       max(summary["D_diligent_nohook"]["grounding_cont"] - summary["A_lazy_nohook"]["grounding_cont"], 1e-6)
    print(f"\n[verdict] grounding gain on continuation:")
    print(f"  ablate_LME gain  : {gain_lme:+.3f}")
    print(f"  ablate_rand gain : {gain_rand:+.3f}")
    print(f"  necessity delta  : {gain_lme - gain_rand:+.3f}  (>0 supports necessity)")
    print(f"  fraction of A→D gap closed by ablate_LME: {closes_to_ceiling:.2%}")
    summary["necessity_verdict"] = {
        "grounding_gain_ablate_lme": gain_lme,
        "grounding_gain_ablate_rand": gain_rand,
        "necessity_delta": gain_lme - gain_rand,
        "fraction_floor_to_ceiling_closed": closes_to_ceiling,
    }

    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
