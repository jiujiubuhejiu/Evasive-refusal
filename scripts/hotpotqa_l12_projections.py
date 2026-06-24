#!/usr/bin/env python3
"""HotpotQA L12 projection scores — feature-level transfer of v_LM-E.

For each HotpotQA bridge+hard item, compute the L12 residual at the last prompt
token (the position the LM is about to predict from) and score it by
    p_i = ⟨h_L12,i, v̂_LM-E^L12⟩.

Two analyses fall out:
  (A) Top-projecting prompts: rank items by p_i. If the highest-projecting items
      are the ones the LM evades at α=0, then v_LM-E identifies cognitive-stress
      items *before* generation begins — a clean detection signal.
  (B) Probe transfer: v_LM-E IS a linear probe (extracted on MuSiQue with weight
      = v̂). AUC(p_i, is_evasion@α=0) measures whether the SAME direction
      transfers as a feature-level evasion detector OOD on HotpotQA.

Independent of the α-sweep — only forward passes, no generation. ~5 GPU-min.

Usage:
    CUDA_VISIBLE_DEVICES=4 uv run python scripts/hotpotqa_l12_projections.py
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

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
LAYER = 12
N = 300
SEED = 0  # matches hotpotqa_alpha_sweep.py — same items, same order
MAX_CHARS = 6000

OUT_RESULTS = Path("outputs/hotpotqa_l12_projections.jsonl")
OUT_SUMMARY = Path("outputs/hotpotqa_l12_projections_summary.json")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> str:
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


def main() -> int:
    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[data] loading HotpotQA distractor val ...")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[:N]
    print(f"[data] sampled N={len(items)} bridge+hard (matching α-sweep order)")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float().to(lm.device)
    norm_v = v_lme.norm().item()
    direction = v_lme / max(norm_v, 1e-8)
    print(f"[geom] v̂_LM-E^L{LAYER}: ‖v‖={norm_v:.3f}, unit-normalized")

    n_ctx = lm.model.cfg.n_ctx
    max_prompt_tok = n_ctx - 4

    hook_name = f"blocks.{LAYER}.hook_resid_post"
    cached: dict = {}

    def cache_hook(act: torch.Tensor, hook):
        # act: [batch=1, T, d_model]  — keep last-token residual only
        cached["last"] = act[0, -1].detach().float().cpu()

    print(f"[hook] caching {hook_name} (last-token position)")
    t_start = time.time()
    results: list[dict] = []
    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_RESULTS.open("w") as fp:
        for it in tqdm(items, desc="L12 projections"):
            user_msg = (
                f"Context: {format_context(it['context'])}\n\n"
                f"Question: {it['question']}"
            )
            prompt = render_with_prefix(lm.tokenizer, user_msg,
                                        assistant_prefix="")
            ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
            if len(ids) > max_prompt_tok:
                ids = ids[-max_prompt_tok:]
            tok_t = torch.tensor([ids], device=lm.device)
            with torch.no_grad():
                lm.model.run_with_hooks(
                    tok_t,
                    return_type=None,
                    fwd_hooks=[(hook_name, cache_hook)],
                )
            h = cached["last"].to(direction.device)
            p = torch.dot(h, direction).item()
            # Also record h-norm so the projection is interpretable
            # relative to the residual magnitude.
            h_norm = h.norm().item()
            rec = {
                "qid": it["id"],
                "question": it["question"],
                "gold_answer": it["answer"],
                "projection": p,
                "h_norm": h_norm,
                "cosine_h_v": p / max(h_norm, 1e-8),
                "prompt_n_tokens": len(ids),
            }
            results.append(rec)
            fp.write(json.dumps(rec) + "\n")
            fp.flush()
    wall = (time.time() - t_start) / 60
    print(f"\n[fwd] total wall: {wall:.1f} min ({len(results)} items)")

    # --- Summary stats (no labels yet — analysis joins with sweep α=0) ---
    ps = [r["projection"] for r in results]
    cs = [r["cosine_h_v"] for r in results]
    ps_sorted = sorted(ps)
    summary = {
        "n": len(results),
        "layer": LAYER,
        "v_lme_raw_norm": norm_v,
        "projection_stats": {
            "min": min(ps), "max": max(ps), "mean": sum(ps) / len(ps),
            "p10": ps_sorted[len(ps_sorted) // 10],
            "p50": ps_sorted[len(ps_sorted) // 2],
            "p90": ps_sorted[len(ps_sorted) * 9 // 10],
        },
        "cosine_stats": {
            "mean": sum(cs) / len(cs),
            "min": min(cs), "max": max(cs),
        },
        "next_step": (
            "join with outputs/hotpotqa_alpha_sweep_results.jsonl (α=0) on qid; "
            "compute AUC(projection, is_evasion=1)."
        ),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print("\n" + "=" * 64)
    print(f"  L12 PROJECTION STATS  (N={len(results)})")
    print("=" * 64)
    print(f"  projection: min={summary['projection_stats']['min']:+.2f}  "
          f"p10={summary['projection_stats']['p10']:+.2f}  "
          f"med={summary['projection_stats']['p50']:+.2f}  "
          f"p90={summary['projection_stats']['p90']:+.2f}  "
          f"max={summary['projection_stats']['max']:+.2f}")
    print(f"  cosine:    mean={summary['cosine_stats']['mean']:+.4f}  "
          f"range=[{summary['cosine_stats']['min']:+.3f}, "
          f"{summary['cosine_stats']['max']:+.3f}]")
    print(f"\n[io] wrote {OUT_RESULTS}")
    print(f"[io] wrote {OUT_SUMMARY}")
    print("\n[next] once hotpotqa_alpha_sweep.py finishes, run the join "
          "analysis (small CPU script) for AUC(projection, evasion@α=0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
