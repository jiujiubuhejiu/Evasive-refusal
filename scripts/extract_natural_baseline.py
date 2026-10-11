#!/usr/bin/env python3
"""Stage 1/4 of the natural-DiM pipeline.

For each of the 200 MuSiQue train items (seed=0, dev split, min_hop>=3 — the
SAME items used by the original forced-prefix extraction so we can do an
apples-to-apples cosine comparison), we:

  (a) build a NATURAL prompt: chat template with the proper system prompt + the
      MuSiQue user message, with an EMPTY assistant prefix (no forced prefix);
  (b) forward-pass once, caching resid_post at the LAST PROMPT TOKEN for all
      32 layers — that's the position that determines the first generated
      token, and the position Arditi et al. use for refusal-DiM;
  (c) greedy-generate the natural answer (max_new_tokens=256, temperature=0).

The cached resid is later partitioned by the LLM judge's lazy/diligent label
(see scripts/judge_natural_outputs.py) and DiMed in scripts/compute_natural_dim.py.

Outputs:
    outputs/baseline_natural_resid.pt
        {
            "resid": fp32 [n_layers, n_items, d_model]   # last-prompt-token
            "qids": list[str]                            # n_items
            "config": {...}
        }
    outputs/baseline_natural_outputs.jsonl
        one record per item: {qid, question, gold_answer, gold_aliases,
        output, prompt_tokens, output_tokens, n_words, regex_is_lazy, f1,
        grounded}

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/extract_natural_baseline.py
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
    build_user_message,
    load_musique,
    render_with_prefix,
)
from lazymode.evaluate import best_f1, grounding_hit, is_lazy  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
MAX_NEW_TOKENS = 256
OUT_RESID = Path("outputs/baseline_natural_resid.pt")
OUT_JSONL = Path("outputs/baseline_natural_outputs.jsonl")


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-resid", type=Path, default=OUT_RESID)
    ap.add_argument("--out-jsonl", type=Path, default=OUT_JSONL)
    args = ap.parse_args()

    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    n_test = cfg["data"]["n_test"]
    max_len = cfg["model"]["max_len"]
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[cfg] seed={seed} n_extract={n_extract} n_test={n_test} "
          f"max_len={max_len} dtype={cfg['model']['dtype']} "
          f"max_new_tokens={MAX_NEW_TOKENS}")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model = lm.model
    tok = lm.tokenizer
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] {lm.name}  n_layers={n_layers}  d_model={d_model}")

    print("\n[data] loading MuSiQue (seed-matched to extraction) ...")
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + n_test,
        seed=seed,
    )
    train_items = items[:n_extract]
    print(f"[data] {len(train_items)} train items "
          f"(hops: {sorted({it.hop for it in train_items})})")

    # We only need resid at the last prompt token, all layers.
    names_filter = lambda name: name.endswith("hook_resid_post")  # noqa: E731

    resid = torch.zeros(n_layers, len(train_items), d_model, dtype=torch.float32)
    qids: list[str] = []

    # Prompt-token budget so prompt + max_new_tokens <= n_ctx.
    max_prompt_tok = model.cfg.n_ctx - MAX_NEW_TOKENS - 4

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_fp = args.out_jsonl.open("w")

    t0 = time.time()
    for i, item in enumerate(tqdm(train_items, desc="extract+gen")):
        user_msg = build_user_message(item)
        prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
        ids = tok(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
            prompt = tok.decode(ids, skip_special_tokens=False)

        tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
        prompt_T = tokens.shape[1]

        # (b) Forward+cache to get last-prompt-token resid for each layer.
        # We need the activations at position [-1] of the prompt forward pass.
        _, cache = model.run_with_cache(
            tokens, names_filter=names_filter, return_type=None
        )
        for L in range(n_layers):
            h = cache[f"blocks.{L}.hook_resid_post"]   # [1, T, d_model]
            resid[L, i] = h[0, -1, :].to(torch.float32).cpu()
        del cache

        # (c) Greedy generation. NOTE: model.generate runs an internal forward
        # of the prompt again (no KV-share with run_with_cache), so we pay 2
        # prompt forwards per item — acceptable for n=200.
        out = model.generate(
            tokens,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            verbose=False,
        )
        new_tokens = out[0, prompt_T:]
        output_text = tok.decode(new_tokens, skip_special_tokens=True)

        record = {
            "qid": item.qid,
            "hop": item.hop,
            "question": item.question,
            "gold_answer": item.answer,
            "gold_aliases": item.answer_aliases,
            "output": output_text,
            "prompt_tokens": int(prompt_T),
            "output_tokens": int(new_tokens.shape[0]),
            "n_words": len(output_text.split()),
            "regex_is_lazy": is_lazy(output_text),
            "f1": best_f1(output_text, item.answer, item.answer_aliases),
            "grounded": grounding_hit(output_text, item.answer, item.answer_aliases),
        }
        out_fp.write(json.dumps(record) + "\n")
        out_fp.flush()
        qids.append(item.qid)
    out_fp.close()
    print(f"\n[done] {len(train_items)} items in {(time.time() - t0)/60:.1f} min")

    args.out_resid.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "resid": resid,             # [n_layers, n_items, d_model]
            "qids": qids,
            "config": {
                "seed": seed,
                "n_items": len(train_items),
                "max_len": max_len,
                "max_new_tokens": MAX_NEW_TOKENS,
                "n_layers": n_layers,
                "d_model": d_model,
                "model": lm.name,
                "position": "last_prompt_token",
                "forced_prefix": False,
            },
        },
        args.out_resid,
    )
    print(f"[io] wrote {args.out_resid}  ({args.out_resid.stat().st_size/1e9:.2f} GB)")
    print(f"[io] wrote {args.out_jsonl}  ({args.out_jsonl.stat().st_size/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
