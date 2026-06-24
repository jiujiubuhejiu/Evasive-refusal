#!/usr/bin/env python3
"""Method A from Sofroniew et al. 2026: logit-lens projection of v_LM-E.

Project the extracted direction through ln_final + W_U and read off the top-K
tokens it up/down-weights. This is the cheapest possible monosemanticity probe
— if v_LM-E is "give-up", we expect to see tokens like "sorry", "cannot",
"unable", "complex" in the positive direction (lazy-side) and tokens like
"step", "first", "according", "next" in the negative (diligent-side).

Run on a small grid of layers (8, 12, 17, 22) for both V1 and V2 directions.
If V1 and V2 project to substantially overlapping top tokens, that's an extra
construct-validity signal in lexical space (independent of cosine similarity).

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/logit_lens.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402


LAYERS = [8, 12, 17, 22]
TOP_K = 50


def _decode_tokens(tok, ids: list[int]) -> list[str]:
    """Decode each token id individually; show printable form (escape whitespace)."""
    out = []
    for i in ids:
        s = tok.decode([i])
        # Show leading/trailing whitespace explicitly so the reader can see SentencePiece "▁" / GPT-style " "
        s_repr = repr(s)
        out.append(s_repr)
    return out


def logit_lens(model, v: torch.Tensor) -> torch.Tensor:
    """Standard logit-lens: apply final layer norm then unembed."""
    device = model.W_U.device
    dtype = model.W_U.dtype
    v = v.to(device=device, dtype=dtype)
    # ln_final expects [batch, seq, d_model] for Llama; pass with two leading dims.
    v_normed = model.ln_final(v.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    logits = v_normed @ model.W_U  # [d_vocab]
    return logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--v1", default="outputs/extraction.pt")
    ap.add_argument("--v2", default="outputs/extraction_v2.pt")
    ap.add_argument("--out", default="outputs/logit_lens.json")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument(
        "--layers",
        default=None,
        help="Comma-sep layer indices (e.g. '0,2,4,...,30'). Defaults to "
             "the original headline grid [8,12,17,22].",
    )
    args = ap.parse_args()
    layers = (
        [int(x) for x in args.layers.split(",")] if args.layers else LAYERS
    )

    cfg = yaml.safe_load(open(args.config))
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    v1 = load_extraction(args.v1)
    v2 = load_extraction(args.v2) if Path(args.v2).exists() else None
    print(f"[lens] v1 loaded (shape={tuple(v1.vectors.shape)})")
    if v2 is not None:
        print(f"[lens] v2 loaded (shape={tuple(v2.vectors.shape)})")

    out: dict = {"layers": layers, "top_k": args.top_k, "results": {}}

    for L in layers:
        print(f"\n{'=' * 78}\n  LAYER {L}\n{'=' * 78}")
        entry: dict = {}
        for name, extr in (("v1", v1), ("v2", v2)) if v2 is not None else (("v1", v1),):
            v = extr.vectors[L]
            logits = logit_lens(lm.model, v)
            top_pos = torch.topk(logits, k=args.top_k)
            top_neg = torch.topk(-logits, k=args.top_k)
            pos_ids = top_pos.indices.cpu().tolist()
            neg_ids = top_neg.indices.cpu().tolist()
            pos_tokens = _decode_tokens(lm.tokenizer, pos_ids)
            neg_tokens = _decode_tokens(lm.tokenizer, neg_ids)
            pos_scores = top_pos.values.float().cpu().tolist()
            neg_scores = (-top_neg.values).float().cpu().tolist()

            print(f"\n  [{name}] LAZY side (top {args.top_k} positive logits — direction PUSHES toward these):")
            for i, (t, s) in enumerate(zip(pos_tokens[:25], pos_scores[:25])):
                print(f"    {i+1:>3}. {s:+8.3f}  {t}")
            print(f"\n  [{name}] DILIGENT side (top {args.top_k} negative logits — direction PUSHES AWAY from these):")
            for i, (t, s) in enumerate(zip(neg_tokens[:25], neg_scores[:25])):
                print(f"    {i+1:>3}. {s:+8.3f}  {t}")

            entry[name] = {
                "lazy_tokens": pos_tokens,
                "lazy_scores": pos_scores,
                "diligent_tokens": neg_tokens,
                "diligent_scores": neg_scores,
            }

        # --- Construct-validity in token space: V1 ∩ V2 overlap -----------
        if v2 is not None:
            v1_lazy_set = set(entry["v1"]["lazy_tokens"])
            v2_lazy_set = set(entry["v2"]["lazy_tokens"])
            v1_dil_set = set(entry["v1"]["diligent_tokens"])
            v2_dil_set = set(entry["v2"]["diligent_tokens"])
            lazy_overlap = v1_lazy_set & v2_lazy_set
            dil_overlap = v1_dil_set & v2_dil_set
            print(f"\n  [overlap] V1∩V2 lazy-side top-{args.top_k}: "
                  f"{len(lazy_overlap)} / {args.top_k} = {len(lazy_overlap)/args.top_k:.2f}")
            print(f"            shared: {sorted(lazy_overlap)[:20]}")
            print(f"  [overlap] V1∩V2 diligent-side top-{args.top_k}: "
                  f"{len(dil_overlap)} / {args.top_k} = {len(dil_overlap)/args.top_k:.2f}")
            print(f"            shared: {sorted(dil_overlap)[:20]}")
            entry["overlap"] = {
                "lazy_jaccard": len(lazy_overlap) / args.top_k,
                "diligent_jaccard": len(dil_overlap) / args.top_k,
                "lazy_shared": sorted(lazy_overlap),
                "diligent_shared": sorted(dil_overlap),
            }

        out["results"][str(L)] = entry

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
