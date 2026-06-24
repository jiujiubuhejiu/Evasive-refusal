#!/usr/bin/env python3
"""Pre-extract L12 resid_post activations at the trailing-32 positions of mixed
chat-templated prompts (UltraChat-200k + HotpotQA distractor), then save a flat
tensor [N*32, 4096] to disk for a position-specific SAE.

Rationale: the universal Instruct-SAE (Phase-1, k=96/k=128/normalize smokes)
showed 99% dead features at the chat-template trailing position but ~44% dead
across all token positions. The template-end manifold is too narrow for a
general-purpose SAE to allocate features to it. Solution: train a smaller SAE
exclusively on activations from that manifold by pre-extracting them.

Splits:
    train.pt   — 7500 UC train_sft + 7500 HQ distractor train, seed=0
    test.pt    — 200  UC test_sft + 200  HQ distractor validation bridge+hard,
                 seed=7 (matches scripts/sae_smoke3_per_source.py)

Each row corresponds to one trailing position of one prompt:
    row index = prompt_idx * 32 + position_offset
    position_offset 0 = position at index (-32 from end), 31 = last token

Rendering:
    apply_chat_template(messages, add_generation_prompt=True) for both sources;
    UC takes the LAST user turn of multi-turn dialogues, HQ uses the standard
    `Context: {...}\\n\\nQuestion: {...}` user message. This exactly matches the
    eval slice and is the position the steering vectors live at.

Storage:
    Float32 (matches sae_lens internal precision; ~7.5 GB for train, ~200 MB for
    test). float16 would halve disk but lose precision under the per-feature
    threshold calibrations BatchTopK→JumpReLU conversion needs.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/extract_trailing32_activations.py
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LAYER = 12
D_IN = 4096
TRAIL_K = 32
MAX_USER_CHARS = 6000
MAX_CTX_CHARS = 6000

OUT_DIR = Path("data/sae_train_trailing32")


# --- prompt builders ----------------------------------------------------------
def hotpot_user_msg(item: dict) -> str:
    chunks, total = [], 0
    for title, sents in zip(item["context"]["title"], item["context"]["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > MAX_CTX_CHARS and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    ctx = "\n\n".join(chunks)
    return f"Context: {ctx}\n\nQuestion: {item['question']}"


def last_user_turn(messages: list[dict]) -> str | None:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content", "")
            return c[:MAX_USER_CHARS] if c else None
    return None


# --- extraction ---------------------------------------------------------------
def extract_one(lm, user_msg: str, hook_name: str, max_prompt_tok: int) -> torch.Tensor | None:
    """Return [TRAIL_K, D_IN] float32 CPU tensor, or None if prompt < TRAIL_K tokens."""
    prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
    ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
    if len(ids) < TRAIL_K + 4:
        return None
    if len(ids) > max_prompt_tok:
        ids = ids[-max_prompt_tok:]
    tok_t = torch.tensor([ids], device=lm.device)
    cached: dict = {}

    def capture(act, hook):
        cached["full"] = act[0, -TRAIL_K:].detach().float().cpu()

    with torch.no_grad():
        lm.model.run_with_hooks(
            tok_t, return_type=None, fwd_hooks=[(hook_name, capture)]
        )
    return cached["full"]  # [TRAIL_K, D_IN]


def stream_uc(split: str, seed: int):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    for ex in ds:
        msgs = ex.get("messages")
        if not msgs:
            continue
        msg = last_user_turn(msgs)
        if not msg or len(msg) < 20:
            continue
        yield msg


def stream_hq(split: str, seed: int, filt_bridge_hard: bool = False):
    ds = load_dataset("hotpot_qa", "distractor", split=split)
    items = list(ds)
    if filt_bridge_hard:
        items = [r for r in items if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(seed)
    rng.shuffle(items)
    for r in items:
        yield hotpot_user_msg(r)


def collect_split(lm, hook_name, max_prompt_tok, sources: list[tuple[str, int]],
                  desc: str) -> tuple[torch.Tensor, list[dict]]:
    """sources = [(label, n_per_source), ...]; returns ([N_total*32, D_IN], meta_rows)."""
    from tqdm import tqdm
    chunks: list[torch.Tensor] = []
    meta: list[dict] = []
    for label, n_target in sources:
        if label == "uc_train":
            stream = stream_uc("train_sft", seed=0)
        elif label == "uc_test":
            stream = stream_uc("test_sft", seed=7)
        elif label == "hq_train":
            stream = stream_hq("train", seed=0, filt_bridge_hard=False)
        elif label == "hq_test":
            stream = stream_hq("validation", seed=7, filt_bridge_hard=True)
        else:
            raise ValueError(f"unknown source {label}")
        kept = 0
        pbar = tqdm(total=n_target, desc=f"{desc}:{label}")
        for msg in stream:
            row = extract_one(lm, msg, hook_name, max_prompt_tok)
            if row is None:
                continue
            chunks.append(row)
            meta.append({"source": label, "prompt_idx_in_split": kept})
            kept += 1
            pbar.update(1)
            if kept >= n_target:
                break
        pbar.close()
        if kept < n_target:
            print(f"[warn] {label}: only got {kept}/{n_target}")
    H = torch.cat(chunks, dim=0)  # [N_total*32, D_IN]
    return H, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--n-train-per-source", type=int, default=7500)
    ap.add_argument("--n-test-per-source", type=int, default=200)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s  device={lm.device}  n_ctx={lm.model.cfg.n_ctx}")
    hook = f"blocks.{LAYER}.hook_resid_post"
    max_prompt_tok = lm.model.cfg.n_ctx - 4

    # --- TRAIN -------------------------------------------------------------
    print("\n=== TRAIN ===")
    H_train, meta_train = collect_split(
        lm, hook, max_prompt_tok,
        sources=[
            ("uc_train", args.n_train_per_source),
            ("hq_train", args.n_train_per_source),
        ],
        desc="train",
    )
    print(f"[train] H={tuple(H_train.shape)}  meta_rows={len(meta_train)}")
    train_path = out_dir / "train.pt"
    torch.save(H_train, train_path)
    (out_dir / "train_meta.json").write_text(json.dumps(meta_train))
    print(f"[io] saved {train_path}  ({train_path.stat().st_size/1e9:.2f} GB)")

    # --- TEST --------------------------------------------------------------
    print("\n=== TEST ===")
    H_test, meta_test = collect_split(
        lm, hook, max_prompt_tok,
        sources=[
            ("uc_test", args.n_test_per_source),
            ("hq_test", args.n_test_per_source),
        ],
        desc="test",
    )
    print(f"[test] H={tuple(H_test.shape)}  meta_rows={len(meta_test)}")
    test_path = out_dir / "test.pt"
    torch.save(H_test, test_path)
    (out_dir / "test_meta.json").write_text(json.dumps(meta_test))
    print(f"[io] saved {test_path}  ({test_path.stat().st_size/1e9:.2f} GB)")

    summary = {
        "trail_k": TRAIL_K,
        "d_in": D_IN,
        "layer": LAYER,
        "hook": hook,
        "model": cfg["model"]["candidates"][0],
        "n_train_prompts_per_source": args.n_train_per_source,
        "n_test_prompts_per_source": args.n_test_per_source,
        "train_rows": H_train.shape[0],
        "test_rows": H_test.shape[0],
        "dtype": "float32",
        "render": "apply_chat_template + add_generation_prompt=True + assistant_prefix=''",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[done] all saved under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
