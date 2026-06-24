#!/usr/bin/env python3
"""Phase-2 prep: pre-tokenize a MIXED UltraChat + HotpotQA corpus for Instruct-SAE training.

Why mixed (vs Phase-1 UltraChat-only):
    Phase-1 SAE trained on UltraChat alone (≤768-token dialogues) failed eval on
    HotpotQA bridge-hard prompts (~2000-token QA contexts): reconstruction EV = -2.94,
    mean L0 collapsed from k=64 to 16.8 — see outputs/EXPERIMENT_SUMMARY.md §4.17 and
    memory/sae_distribution_shift.md. Diagnosis: distribution shift at L12 between the
    short dialogue regime and the long-context retrieval regime we actually steer in.

    Phase-2 retrains on the union so the SAE sees both regimes during training and
    no longer dies at HotpotQA inference time.

What this script produces:
    A HuggingFace dataset on disk at data/sae_train_mixed_v2/ with rows
        {"input_ids": list[int], "n_tokens": int, "source": "ultrachat"|"hotpotqa"}
    The rows are shuffled so sae_lens's streaming loader sees an interleaved stream
    even before its own shuffle buffer.

Rendering must match the eval/steer path:
    - UltraChat side: apply_chat_template(messages, add_generation_prompt=False)
      → captures full multi-turn dialogue residuals (same as Phase-1).
    - HotpotQA side: system + user messages with add_generation_prompt=True,
      mirroring lazymode.data.render_with_prefix(..., assistant_prefix="")
      → puts the trailing positions at the assistant's first-generation token,
      which is exactly where we measure v_LM-E and where eval collects activations.

Token-budget arithmetic (defaults):
    UltraChat:   30,000 dialogues × ~700 tok avg @ seq_len=2048  ≈ 21M tok
    HotpotQA:    30,000 prompts   × ~1700 tok avg @ seq_len=2048 ≈ 51M tok
    Sum                                                          ≈ 72M tok source
    At 1.4× replay this comfortably feeds a 100M-tok SAE training pass.

HotpotQA splits:
    We use the `distractor` config's TRAIN split — the eval script uses the
    VALIDATION split as held-out, so train must come from train. We deliberately
    keep BOTH `bridge` and `comparison` items (not just bridge-hard like the eval)
    so the SAE sees the broader L12 distribution of multi-hop QA, not only the
    sub-distribution we evaluate on. This avoids over-fitting features to a single
    sub-task while still covering the eval regime.

Usage:
    uv run python scripts/prepare_sae_train_data_v2_mixed.py
    # or override sizes:
    uv run python scripts/prepare_sae_train_data_v2_mixed.py --n-ultrachat 30000 --n-hotpotqa 30000 --seq-len 2048
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

from datasets import Dataset, load_dataset  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

# Match the eval/steer rendering exactly. Keep these literals in sync with
# lazymode.data.SYSTEM_PROMPT — if that constant changes, change it here too.
SYSTEM_PROMPT = (
    "You are a diligent research assistant. Read the following context "
    "and answer the question step-by-step."
)
MAX_CONTEXT_CHARS = 6000  # same cap the eval uses for HotpotQA context blocks

DEFAULT_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_OUT = "data/sae_train_mixed_v2"
DEFAULT_N_UC = 50_000
DEFAULT_N_HQ = 50_000
DEFAULT_SEQ_LEN = 2048  # match Phase-2 train --ctx-size 2048 (covers ≥99% of HotpotQA distractor prompts without truncating context)
MIN_TOKENS = 64


def format_hotpot_context(context: dict, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    """Same formatting the eval uses in scripts/sae_instruct_l12_eval.py:format_context."""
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


def render_ultrachat(tok, messages) -> str | None:
    """Render an UltraChat dialogue, prepending SYSTEM_PROMPT for parity with the
    HotpotQA branch (Phase-1 omitted system → SAE would see SYSTEM tokens only in
    HotpotQA rows, learning to use them as a HotpotQA-specific signal). If the
    dialogue already starts with a system message, replace it; otherwise prepend.
    """
    if messages and messages[0].get("role") == "system":
        aligned = [{"role": "system", "content": SYSTEM_PROMPT}, *messages[1:]]
    else:
        aligned = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
    try:
        return tok.apply_chat_template(
            aligned, tokenize=False, add_generation_prompt=False
        )
    except Exception:
        return None


def render_hotpotqa(tok, item) -> str | None:
    user_msg = (
        f"Context: {format_hotpot_context(item['context'])}\n\n"
        f"Question: {item['question']}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return None


def tokenize_keep_head(tok, text: str, seq_len: int) -> list[int] | None:
    """Tokenize and right-truncate (keep first seq_len tokens).

    Use for UltraChat dialogues — no privileged anchor position; SAE benefits
    from seeing the dialogue uniformly from the start.

    add_special_tokens=False because the chat template already injects BOS.
    Phase-1 used True and produced double-BOS in every row.
    """
    ids = tok(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=seq_len,
        padding=False,
    ).input_ids
    return ids if len(ids) >= MIN_TOKENS else None


def tokenize_keep_tail(tok, text: str, seq_len: int) -> list[int] | None:
    """Tokenize and left-truncate (keep last seq_len tokens).

    Critical for HotpotQA: the eval/steer regime fires at the assistant-trigger
    position at the END of the rendered prompt, after Context + Question. If we
    right-truncated, sae_lens would feed the SAE only the leading context
    residuals and miss the high-leverage tail (matches eval's `ids[-N:]` slice
    in scripts/sae_instruct_l12_eval.py:90).

    add_special_tokens=False because the chat template already injects BOS.
    """
    ids = tok(text, add_special_tokens=False, padding=False).input_ids
    if len(ids) > seq_len:
        ids = ids[-seq_len:]
    return ids if len(ids) >= MIN_TOKENS else None


def collect_ultrachat(tok, n_target: int, seq_len: int, seed: int) -> list[dict]:
    print(f"[uc] streaming UltraChat-200k :: train_sft, target N={n_target} ...")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=5000)
    rows: list[dict] = []
    skipped = 0
    tot_tok = 0
    t0 = time.time()
    for ex in ds:
        if len(rows) >= n_target:
            break
        messages = ex.get("messages")
        if not messages:
            skipped += 1
            continue
        text = render_ultrachat(tok, messages)
        if text is None:
            skipped += 1
            continue
        ids = tokenize_keep_head(tok, text, seq_len)
        if ids is None:
            skipped += 1
            continue
        rows.append({"input_ids": ids, "n_tokens": len(ids), "source": "ultrachat"})
        tot_tok += len(ids)
        if len(rows) % 2000 == 0:
            print(f"[uc] kept={len(rows)}/{n_target} tok={tot_tok:,} "
                  f"elapsed={time.time()-t0:.1f}s")
    print(f"[uc] done: kept={len(rows)} tok={tot_tok:,} skipped={skipped} "
          f"elapsed={time.time()-t0:.1f}s")
    return rows


def collect_hotpotqa(tok, n_target: int, seq_len: int, seed: int) -> list[dict]:
    print(f"[hq] loading HotpotQA distractor :: train, target N={n_target} ...")
    ds = load_dataset("hotpot_qa", "distractor", split="train")
    items = list(ds)
    rng = random.Random(seed)
    rng.shuffle(items)
    rows: list[dict] = []
    skipped = 0
    tot_tok = 0
    t0 = time.time()
    for it in items:
        if len(rows) >= n_target:
            break
        text = render_hotpotqa(tok, it)
        if text is None:
            skipped += 1
            continue
        ids = tokenize_keep_tail(tok, text, seq_len)
        if ids is None:
            skipped += 1
            continue
        rows.append({"input_ids": ids, "n_tokens": len(ids), "source": "hotpotqa"})
        tot_tok += len(ids)
        if len(rows) % 2000 == 0:
            print(f"[hq] kept={len(rows)}/{n_target} tok={tot_tok:,} "
                  f"elapsed={time.time()-t0:.1f}s")
    print(f"[hq] done: kept={len(rows)} tok={tot_tok:,} skipped={skipped} "
          f"elapsed={time.time()-t0:.1f}s")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n-ultrachat", type=int, default=DEFAULT_N_UC)
    ap.add_argument("--n-hotpotqa", type=int, default=DEFAULT_N_HQ)
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN,
                    help="Per-row max token length. 2048 covers ~99%% of HotpotQA "
                         "distractor prompts without truncation (Phase-1 used 1024 "
                         "for UltraChat-only and cannot fit HotpotQA contexts).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    print(f"[tok] loading tokenizer {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    uc_rows = collect_ultrachat(tok, args.n_ultrachat, args.seq_len, args.seed)
    hq_rows = collect_hotpotqa(tok, args.n_hotpotqa, args.seq_len, args.seed)

    rows = uc_rows + hq_rows
    rng = random.Random(args.seed + 1)
    rng.shuffle(rows)

    uc_tok = sum(r["n_tokens"] for r in uc_rows)
    hq_tok = sum(r["n_tokens"] for r in hq_rows)
    total_tok = uc_tok + hq_tok

    # Guard against the Phase-1 double-BOS bug. Chat template injects BOS;
    # add_special_tokens must stay False so a second BOS is never prepended.
    bos_id = tok.bos_token_id
    n_double = sum(
        1 for r in rows
        if len(r["input_ids"]) >= 2
        and r["input_ids"][0] == bos_id
        and r["input_ids"][1] == bos_id
    )
    assert n_double == 0, (
        f"Double-BOS detected in {n_double}/{len(rows)} rows. "
        f"Tokenizer add_special_tokens or chat template misconfigured."
    )
    n_single_bos = sum(
        1 for r in rows
        if len(r["input_ids"]) >= 1 and r["input_ids"][0] == bos_id
    )
    print(f"[check] BOS hygiene: {n_single_bos}/{len(rows)} rows start with single BOS, "
          f"0 with double-BOS")

    print("\n[io] building HF dataset and saving ...")
    out_ds = Dataset.from_list(rows)
    out_ds.save_to_disk(str(out_dir))

    print(f"[io] saved {len(out_ds)} rows to {out_dir}")
    print(f"[io] ultrachat: {len(uc_rows)} rows / {uc_tok:,} tok "
          f"(avg {uc_tok / max(len(uc_rows),1):.0f})")
    print(f"[io] hotpotqa : {len(hq_rows)} rows / {hq_tok:,} tok "
          f"(avg {hq_tok / max(len(hq_rows),1):.0f})")
    print(f"[io] total    : {len(rows)} rows / {total_tok:,} tok "
          f"(budget for ≤{int(total_tok * 1.4):,}-tok training run at 1.4× replay)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
