#!/usr/bin/env python3
"""Diagnostic 2: encode ALL token positions (not just last) for held-out sequences.

For each of N held-out HotpotQA sequences:
  - run Llama-3.1-8B-Instruct forward
  - capture FULL [seq_len, 4096] L12 resid_post (not just the last-token row)
  - encode through SAE → z [seq_len, d_sae]
  - record which features fired anywhere in the sequence

Report:
  - mean / median L0 per position
  - total positions covered
  - n_alive (union across all positions × all sequences)
  - last-token-only alive count on the same N seqs (direct comparator)

This discriminates position-narrowness (eval artifact: many features fire at
non-last positions but our 200-item HQ eval reads only the last token) from a
fundamental representational floor (few alive across any position).

Default SAE: latest BatchTopK intermediate checkpoint (token 17,100,800 from
Smoke 3). Pass --final to use the JumpReLU final checkpoint.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_all_positions_diag.py \\
        --smoke-root outputs/sae_instruct_l12_smoke_normalize \\
        --n-seq 50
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
from sae_lens import TrainingSAE  # noqa: E402

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LAYER = 12
SEED = 7
MAX_CTX_CHARS = 6000

OUT_JSON = Path("outputs/sae_all_positions_diag.json")


def format_context(context: dict, max_chars: int = MAX_CTX_CHARS) -> str:
    chunks, total = [], 0
    for title, sents in zip(context["title"], context["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks)


def pick_latest_intermediate(smoke_root: Path) -> Path:
    """Return the highest-token intermediate checkpoint (excluding final_*)."""
    best = None
    best_n = -1
    for run_dir in smoke_root.iterdir():
        if not run_dir.is_dir():
            continue
        for ckpt in run_dir.iterdir():
            if not ckpt.is_dir():
                continue
            name = ckpt.name
            if name.startswith("final_"):
                continue
            if name.isdigit() and (ckpt / "cfg.json").exists():
                n = int(name)
                if n > best_n:
                    best_n = n
                    best = ckpt
    if best is None:
        raise FileNotFoundError(f"no intermediate ckpt under {smoke_root}")
    return best


def pick_final(smoke_root: Path) -> Path:
    for run_dir in smoke_root.iterdir():
        if not run_dir.is_dir():
            continue
        for ckpt in run_dir.iterdir():
            if (ckpt.is_dir() and ckpt.name.startswith("final_") and
                    (ckpt / "cfg.json").exists()):
                return ckpt
    raise FileNotFoundError(f"no final_* ckpt under {smoke_root}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-root", default="outputs/sae_instruct_l12_smoke_normalize")
    ap.add_argument("--n-seq", type=int, default=50)
    ap.add_argument("--final", action="store_true",
                    help="use final JumpReLU ckpt instead of latest BatchTopK intermediate")
    args = ap.parse_args()

    smoke_root = Path(args.smoke_root)
    ckpt = pick_final(smoke_root) if args.final else pick_latest_intermediate(smoke_root)
    print(f"[ckpt] {ckpt}")

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")
    hook = f"blocks.{LAYER}.hook_resid_post"
    max_prompt_tok = lm.model.cfg.n_ctx - 4

    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[: args.n_seq]
    print(f"[data] {len(items)} HotpotQA bridge+hard items, seed={SEED}")

    print("[sae] loading ...")
    sae = TrainingSAE.load_from_disk(str(ckpt)).to("cuda")
    d_sae = sae.cfg.d_sae
    print(f"[sae] d_sae={d_sae}")

    # Union mask: True if feature has ever fired across any (seq, pos)
    union_all = torch.zeros(d_sae, dtype=torch.bool, device="cuda")
    union_last = torch.zeros(d_sae, dtype=torch.bool, device="cuda")
    total_positions = 0
    l0_per_pos = []  # mean L0 sampled per position across all seqs
    per_seq_alive = []  # for variance reporting

    capt: dict = {}

    def capture(act, hook):
        capt["full"] = act[0].detach().float()  # [seq_len, 4096], on GPU

    for i, it in enumerate(items):
        user_msg = f"Context: {format_context(it['context'])}\n\nQuestion: {it['question']}"
        prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
        tok_t = torch.tensor([ids], device=lm.device)
        with torch.no_grad():
            lm.model.run_with_hooks(
                tok_t, return_type=None, fwd_hooks=[(hook, capture)]
            )
            H = capt["full"]  # [seq_len, 4096], cuda
            z = sae.encode(H)  # [seq_len, d_sae]
            fired_per_pos = (z != 0)  # [seq_len, d_sae]
            seq_union = fired_per_pos.any(dim=0)  # [d_sae]
            union_all |= seq_union
            union_last |= fired_per_pos[-1]
            seq_l0 = fired_per_pos.float().sum(dim=-1)  # [seq_len]
            l0_per_pos.append(seq_l0.cpu())
            total_positions += H.shape[0]
            per_seq_alive.append(int(seq_union.sum().item()))
        if (i + 1) % 10 == 0:
            print(f"  [{i+1:>3}/{len(items)}]  seq_len={H.shape[0]:>4}  "
                  f"this-seq-alive={per_seq_alive[-1]}  "
                  f"running-union={int(union_all.sum().item())}")

    l0_flat = torch.cat(l0_per_pos)
    n_alive_all_pos = int(union_all.sum().item())
    n_alive_last_only = int(union_last.sum().item())
    n_dead_all_pos = d_sae - n_alive_all_pos
    n_dead_last_only = d_sae - n_alive_last_only

    report = {
        "ckpt": str(ckpt),
        "d_sae": d_sae,
        "n_seq": len(items),
        "total_positions": total_positions,
        "mean_positions_per_seq": total_positions / len(items),
        "mean_L0_per_pos": float(l0_flat.mean().item()),
        "median_L0_per_pos": float(l0_flat.median().item()),
        "all_positions": {
            "n_alive_union": n_alive_all_pos,
            "n_dead": n_dead_all_pos,
            "frac_dead": n_dead_all_pos / d_sae,
        },
        "last_token_only": {
            "n_alive_union": n_alive_last_only,
            "n_dead": n_dead_last_only,
            "frac_dead": n_dead_last_only / d_sae,
        },
        "per_seq_alive": {
            "mean": float(sum(per_seq_alive) / len(per_seq_alive)),
            "min": min(per_seq_alive),
            "max": max(per_seq_alive),
        },
    }
    print()
    print("=== All-positions diagnostic ===")
    print(f"  d_sae               = {d_sae}")
    print(f"  N sequences         = {len(items)}")
    print(f"  total positions     = {total_positions}")
    print(f"  mean positions/seq  = {total_positions/len(items):.0f}")
    print(f"  mean L0 per pos     = {l0_flat.mean().item():.2f}")
    print(f"  per-seq alive  mean = {report['per_seq_alive']['mean']:.0f}, "
          f"min={report['per_seq_alive']['min']}, "
          f"max={report['per_seq_alive']['max']}")
    print()
    print(f"  ALL positions  union alive = {n_alive_all_pos:>6}  "
          f"(dead {n_dead_all_pos:>5} = {n_dead_all_pos/d_sae*100:5.2f}%)")
    print(f"  LAST tok only  union alive = {n_alive_last_only:>6}  "
          f"(dead {n_dead_last_only:>5} = {n_dead_last_only/d_sae*100:5.2f}%)")
    print()
    delta = n_alive_all_pos - n_alive_last_only
    pct_lift = (n_alive_all_pos / max(n_alive_last_only, 1) - 1) * 100
    print(f"  Δ (all − last) = +{delta} features  "
          f"({pct_lift:+.1f}% lift from broader sampling)")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
