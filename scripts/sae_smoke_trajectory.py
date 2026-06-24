#!/usr/bin/env python3
"""Post-smoke trajectory: held-out EV / L0 / dead-feature count per checkpoint.

Reads every intermediate checkpoint saved by train_instruct_sae_l12.py and
evaluates each on the same held-out HotpotQA activation tensor H (same items,
same seed, same hook as scripts/sae_instruct_l12_eval.py). Produces:

    outputs/sae_smoke_trajectory.csv  — one row per checkpoint
    outputs/sae_smoke_trajectory.json — summary + acceptance verdict

Acceptance criteria (set by user on 2026-05-21 for the 15-20M smoke):
    1. Held-out EV monotone increasing (small jitter OK; sustained drops fail)
    2. End-of-smoke EV ≥ 0
    3. No dead-feature avalanche after step 3000 (≤2× growth between ckpts
       past the lr peak; Phase-1 saw 5.8× in 500 steps)

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_smoke_trajectory.py \\
        --smoke-root outputs/sae_instruct_l12_smoke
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

# BatchTopK intermediate checkpoints register in SAE_TRAINING_CLASS_REGISTRY,
# not SAE_CLASS_REGISTRY. SAE.load_from_disk routes through the inference
# registry and raises KeyError('batchtopk'); TrainingSAE.load_from_disk routes
# through the training registry via TrainingSAEConfig.from_dict's override.

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LAYER = 12
N_ACT = 200          # match scripts/sae_instruct_l12_eval.py exactly
SEED = 7             # held-out seed (eval-matched)
MAX_CHARS = 6000

OUT_CSV = Path("outputs/sae_smoke_trajectory.csv")
OUT_JSON = Path("outputs/sae_smoke_trajectory.json")
H_CACHE = Path("outputs/sae_smoke_trajectory_H_cache.pt")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> str:
    chunks, total = [], 0
    for title, sents in zip(context["title"], context["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks)


def collect_H(lm, items, hook_name, max_prompt_tok) -> torch.Tensor:
    from tqdm import tqdm
    cached: dict = {}

    def capture(act, hook):
        cached["last"] = act[0, -1].detach().float().cpu()

    rows = []
    for it in tqdm(items, desc="collect L12 last-tok"):
        user_msg = (
            f"Context: {format_context(it['context'])}\n\n"
            f"Question: {it['question']}"
        )
        prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
        tok_t = torch.tensor([ids], device=lm.device)
        with torch.no_grad():
            lm.model.run_with_hooks(
                tok_t, return_type=None, fwd_hooks=[(hook_name, capture)]
            )
        rows.append(cached["last"])
    return torch.stack(rows)


def list_checkpoints(smoke_root: Path) -> list[tuple[int, Path]]:
    """Find all <run_id>/<n_tokens>/ subdirs; return [(tokens_int, path), ...]
    sorted ascending. Includes `final_*` paths.
    """
    out: list[tuple[int, Path]] = []
    for run_dir in smoke_root.iterdir():
        if not run_dir.is_dir():
            continue
        for ckpt in run_dir.iterdir():
            if not ckpt.is_dir():
                continue
            name = ckpt.name
            digits = name.replace("final_", "")
            if digits.isdigit() and (ckpt / "cfg.json").exists():
                out.append((int(digits), ckpt))
    out.sort(key=lambda x: x[0])
    return out


def evaluate_ckpt(ckpt_path: Path, H: torch.Tensor) -> dict:
    sae = TrainingSAE.load_from_disk(str(ckpt_path)).to(H.device)
    with torch.no_grad():
        z = sae.encode(H)
        Hr = sae.decode(z)
        err = (H - Hr).pow(2).sum(-1)
        tot = (H - H.mean(0)).pow(2).sum(-1)
        ev = (1 - err.mean() / tot.mean()).item()
        b_dec = sae.b_dec.detach().float()
        err_bdec = (H - b_dec).pow(2).sum(-1)
        ev_bdec = (1 - err_bdec.mean() / tot.mean()).item()
        l0 = (z != 0).float().sum(-1).mean().item()
        # dead = features that never fire across all 200 held-out activations
        feat_fired = (z != 0).any(dim=0)  # [d_sae]
        n_dead = int((~feat_fired).sum().item())
        d_sae = z.shape[-1]
    del sae
    torch.cuda.empty_cache()
    return {
        "ev": ev,
        "ev_bdec": ev_bdec,
        "ev_gain": ev - ev_bdec,
        "mean_L0": l0,
        "n_dead": n_dead,
        "d_sae": d_sae,
        "frac_dead": n_dead / d_sae,
    }


def verdict(rows: list[dict]) -> tuple[str, str]:
    """Apply the 3 acceptance criteria. Returns (PASS|PARTIAL|FAIL, msg)."""
    if not rows:
        return "FAIL", "no checkpoints found"
    evs = [r["ev"] for r in rows]
    deads = [r["n_dead"] for r in rows]
    # crit 2 — end EV ≥ 0
    end_ok = evs[-1] >= 0
    # crit 1 — EV monotone-ish (allow up to 2 drops of >0.02)
    drops = sum(1 for i in range(1, len(evs)) if evs[i] < evs[i - 1] - 0.02)
    monotone_ok = drops <= 2
    # crit 3 — no dead avalanche after step 3000 (post-warmup). We approximate
    # by post-warmup token threshold: warmup_steps × batch_tokens = 3000×4096
    # = 12,288,000 tokens. Among ckpts past 12.3M, no ≥2× jump between
    # consecutive checkpoints.
    POST_WARMUP_TOK = 3000 * 4096
    avalanche = False
    prev_dead = None
    for r in rows:
        if r["step_tokens"] < POST_WARMUP_TOK:
            continue
        if prev_dead is not None and r["n_dead"] >= max(prev_dead * 2, 100):
            avalanche = True
            break
        prev_dead = r["n_dead"]
    no_avalanche_ok = not avalanche
    parts = []
    if end_ok:
        parts.append(f"end-EV={evs[-1]:.3f}≥0 ✓")
    else:
        parts.append(f"end-EV={evs[-1]:.3f}<0 ✗")
    if monotone_ok:
        parts.append(f"monotone (drops={drops}≤2) ✓")
    else:
        parts.append(f"monotone FAIL (drops={drops}) ✗")
    if no_avalanche_ok:
        parts.append("no post-warmup dead avalanche ✓")
    else:
        parts.append("post-warmup dead avalanche ✗")
    msg = "; ".join(parts)
    if end_ok and monotone_ok and no_avalanche_ok:
        return "PASS", msg
    if end_ok and (monotone_ok or no_avalanche_ok):
        return "PARTIAL", msg
    return "FAIL", msg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-root", default="outputs/sae_instruct_l12_smoke")
    ap.add_argument("--n-act", type=int, default=N_ACT)
    ap.add_argument("--rebuild-H", action="store_true",
                    help="ignore cached H tensor and recompute")
    args = ap.parse_args()

    smoke_root = Path(args.smoke_root)
    ckpts = list_checkpoints(smoke_root)
    if not ckpts:
        print(f"[err] no checkpoints found under {smoke_root}", file=sys.stderr)
        return 1
    print(f"[ckpt] found {len(ckpts)} checkpoints, "
          f"range {ckpts[0][0]:,} → {ckpts[-1][0]:,} tokens")

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    if H_CACHE.exists() and not args.rebuild_H:
        print(f"[H] loading cached activation tensor {H_CACHE}")
        H = torch.load(H_CACHE).to("cuda")
    else:
        print("[model] loading Llama-3.1-8B-Instruct ...")
        t0 = time.time()
        lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
        print(f"[model] loaded in {time.time()-t0:.1f}s")
        print(f"[data] HotpotQA bridge+hard, N={args.n_act}, seed={SEED}")
        ds = load_dataset("hotpot_qa", "distractor", split="validation")
        items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
        rng = random.Random(SEED)
        rng.shuffle(items)
        items = items[: args.n_act]
        hook = f"blocks.{LAYER}.hook_resid_post"
        max_prompt_tok = lm.model.cfg.n_ctx - 4
        H = collect_H(lm, items, hook, max_prompt_tok)
        H_CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(H, H_CACHE)
        print(f"[H] saved {H.shape} → {H_CACHE}")
        H = H.to("cuda")
        del lm  # free the LM before loading SAEs
        torch.cuda.empty_cache()

    rows = []
    for tokens, ckpt in ckpts:
        t0 = time.time()
        m = evaluate_ckpt(ckpt, H)
        m["step_tokens"] = tokens
        m["ckpt"] = str(ckpt)
        rows.append(m)
        print(f"[{tokens:>10,}]  EV={m['ev']:+.4f}  "
              f"b_dec={m['ev_bdec']:+.4f}  gain={m['ev_gain']:+.4f}  "
              f"L0={m['mean_L0']:6.2f}  dead={m['n_dead']:>5}"
              f" ({m['frac_dead']*100:4.1f}%)  ({time.time()-t0:.1f}s)")

    # CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w") as f:
        f.write("step_tokens,ev,ev_bdec,ev_gain,mean_L0,n_dead,d_sae,frac_dead,ckpt\n")
        for r in rows:
            f.write(f"{r['step_tokens']},{r['ev']:.6f},{r['ev_bdec']:.6f},"
                    f"{r['ev_gain']:.6f},{r['mean_L0']:.4f},{r['n_dead']},"
                    f"{r['d_sae']},{r['frac_dead']:.6f},{r['ckpt']}\n")
    print(f"[io] wrote {OUT_CSV}")

    v, msg = verdict(rows)
    print(f"\n[verdict] {v}\n  {msg}")

    OUT_JSON.write_text(json.dumps({
        "smoke_root": str(smoke_root),
        "n_checkpoints": len(rows),
        "n_held_out": args.n_act,
        "rows": rows,
        "verdict": v,
        "verdict_msg": msg,
    }, indent=2))
    print(f"[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
