#!/usr/bin/env python3
"""Pre-tokenize chat-template instruct data for Instruct-SAE training at L12.

Why a custom prep step:
    The Base-SAE preflight (outputs/sae_preflight*.json) verdict was PIVOT —
    the Llama-Scope Base+SlimPajama-trained SAE does not capture v_LM-E.
    The diagnosis: distribution shift between Base/SlimPajama and our
    Instruct+chat-template+MuSiQue activation distribution.
    To recover an SAE that DOES capture v_LM-E, we must train on activations
    drawn from the same distribution we steer in — namely, Llama-3.1-8B-
    Instruct residuals on chat-template-formatted conversations.

What this script produces:
    A pre-tokenized HuggingFace dataset on disk at data/sae_train_ultrachat_llama31/
    with rows {"input_ids": list[int], "n_tokens": int}. The token sequences are
    Llama-3.1 chat-template renderings of UltraChat-200k dialogues, truncated
    to --seq-len (default 1024). sae_lens consumes this with
    is_dataset_tokenized=True.

Why UltraChat-200k:
    - High-quality multi-turn assistant dialogues (Zheng et al. 2023)
    - Broad topical coverage → diverse activation distribution
    - Already split by HF (train_sft / test_sft)
    - 200K dialogues × ~2K tokens each = 400M raw tokens (we use a slice)

Token budget:
    Default --n-dialogues 30_000 yields ~30M–60M tokens after truncation,
    enough for a 50M-training-token SAE pass. Bump for longer training.

Usage:
    uv run python scripts/prepare_sae_train_data.py            # default 30K dialogues
    uv run python scripts/prepare_sae_train_data.py --n-dialogues 50000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from datasets import Dataset, load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_DATASET = "HuggingFaceH4/ultrachat_200k"
DEFAULT_SPLIT = "train_sft"
DEFAULT_OUT = "data/sae_train_ultrachat_llama31"
DEFAULT_N = 30_000
DEFAULT_SEQ_LEN = 1024
MIN_TOKENS = 64  # drop dialogues that render to fewer tokens than this


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n-dialogues", type=int, default=DEFAULT_N)
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"[tok] loading tokenizer {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[data] streaming {args.dataset} :: {args.split} ...")
    ds = load_dataset(args.dataset, split=args.split, streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=5000)

    print(f"[plan] target N={args.n_dialogues} dialogues, seq_len={args.seq_len}, "
          f"min_tokens={MIN_TOKENS}")

    rows: list[dict] = []
    skipped_empty = 0
    skipped_short = 0
    skipped_err = 0
    total_tokens = 0
    t0 = time.time()

    for i, ex in enumerate(ds):
        if len(rows) >= args.n_dialogues:
            break
        # UltraChat-200k schema: {"prompt": ..., "messages": [{"role","content"}, ...]}
        messages = ex.get("messages")
        if not messages:
            skipped_empty += 1
            continue
        try:
            text = tok.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            skipped_err += 1
            continue
        ids = tok(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=args.seq_len,
            padding=False,
        ).input_ids
        if len(ids) < MIN_TOKENS:
            skipped_short += 1
            continue
        rows.append({"input_ids": ids, "n_tokens": len(ids)})
        total_tokens += len(ids)
        if (len(rows)) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"[prog] kept={len(rows)}/{args.n_dialogues} "
                  f"tokens={total_tokens:,} elapsed={elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"\n[done] streaming: kept={len(rows)} tokens={total_tokens:,} "
          f"elapsed={elapsed:.1f}s")
    print(f"[done] skipped: empty={skipped_empty} short={skipped_short} "
          f"err={skipped_err}")

    print(f"[io] building HF dataset and saving to {out_dir} ...")
    out_ds = Dataset.from_list(rows)
    out_ds.save_to_disk(str(out_dir))
    mean_len = total_tokens / max(len(rows), 1)
    print(f"[io] saved {len(out_ds)} rows, mean_seq_len={mean_len:.1f} tokens")
    print(f"[io] total budget ≈ {total_tokens:,} tokens "
          f"(SAE training typically uses 50M–200M; bump --n-dialogues if needed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
