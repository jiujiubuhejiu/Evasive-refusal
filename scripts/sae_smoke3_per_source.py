#!/usr/bin/env python3
"""Per-source L0 / EV / dead-fraction for Smoke 3's final SAE.

Tests the UC-bias hypothesis: if Phase-2's `normalize=none` made the SAE learn
UC-dominated features, then UC-distributed inputs should fire many more features
than HQ-distributed inputs at the same SAE. This script measures that directly.

For both sources we use the same position type:
    render(<user message>, assistant_prefix="") → last token of the prompt,
which is the same position the held-out HQ eval reads.

- HQ side: reuses cached outputs/sae_smoke_trajectory_H_cache.pt (200 items,
  seed=7, bridge+hard), takes the first 100 rows. No LM re-run.
- UC side: streams HuggingFaceH4/ultrachat_200k test_sft, takes 100 items
  (deterministic shuffle, seed=7), uses the LAST user turn of each multi-turn
  dialogue as the prompt, runs the LM with a hook at L12.

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_smoke3_per_source.py \\
        --smoke-root outputs/sae_instruct_l12_smoke_normalize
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
N_PER_SOURCE = 100
SEED = 7
MAX_USER_CHARS = 6000

H_HQ_CACHE = Path("outputs/sae_smoke_trajectory_H_cache.pt")
H_UC_CACHE = Path("outputs/sae_smoke3_uc_H_cache.pt")
OUT_CSV = Path("outputs/sae_smoke3_per_source.csv")
OUT_JSON = Path("outputs/sae_smoke3_per_source.json")


def last_user_message(messages: list[dict]) -> str | None:
    """Return the last user turn's content, or None if there isn't one."""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content", "")
            return content[:MAX_USER_CHARS] if content else None
    return None


def collect_uc(lm, n: int, seed: int, hook_name: str, max_prompt_tok: int) -> torch.Tensor:
    from tqdm import tqdm
    print(f"[uc] streaming UltraChat-200k test_sft, target N={n}")
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)

    cached: dict = {}

    def capture(act, hook):
        cached["last"] = act[0, -1].detach().float().cpu()

    rows = []
    pbar = tqdm(total=n, desc="collect UC L12 last-tok")
    for ex in ds:
        msgs = ex.get("messages")
        if not msgs:
            continue
        user_msg = last_user_message(msgs)
        if not user_msg or len(user_msg) < 20:
            continue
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
        pbar.update(1)
        if len(rows) >= n:
            break
    pbar.close()
    return torch.stack(rows)


def encode_and_stats(sae, H: torch.Tensor, source: str) -> dict:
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
        l0_std = (z != 0).float().sum(-1).std().item()
        feat_fired = (z != 0).any(dim=0)
        n_dead = int((~feat_fired).sum().item())
        d_sae = z.shape[-1]
        # Per-feature firing rate over this source's N samples
        feat_fire_rate = (z != 0).float().mean(dim=0)
        # Features that fire on >0.5 of samples for this source (very common)
        n_dominant = int((feat_fire_rate > 0.5).sum().item())
    return {
        "source": source,
        "n": H.shape[0],
        "mean_L0": l0,
        "std_L0": l0_std,
        "ev": ev,
        "ev_bdec": ev_bdec,
        "ev_gain": ev - ev_bdec,
        "n_dead": n_dead,
        "d_sae": d_sae,
        "frac_dead": n_dead / d_sae,
        "n_dominant": n_dominant,
        "frac_dominant": n_dominant / d_sae,
    }


def find_final_ckpt(smoke_root: Path) -> Path:
    """Locate <run_id>/final_<digits>/ under smoke_root."""
    candidates = []
    for run_dir in smoke_root.iterdir():
        if not run_dir.is_dir():
            continue
        for ckpt in run_dir.iterdir():
            if ckpt.is_dir() and ckpt.name.startswith("final_") and \
               (ckpt / "cfg.json").exists():
                candidates.append(ckpt)
    if not candidates:
        raise FileNotFoundError(f"no final_* checkpoint under {smoke_root}")
    if len(candidates) > 1:
        candidates.sort()
    return candidates[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-root", default="outputs/sae_instruct_l12_smoke_normalize")
    ap.add_argument("--n-per-source", type=int, default=N_PER_SOURCE)
    ap.add_argument("--rebuild-uc", action="store_true",
                    help="ignore cached UC activations and recompute")
    args = ap.parse_args()

    smoke_root = Path(args.smoke_root)
    final_ckpt = find_final_ckpt(smoke_root)
    print(f"[ckpt] {final_ckpt}")

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    # --- HQ activations: reuse trajectory cache, take first N ---
    if not H_HQ_CACHE.exists():
        print(f"[err] HQ cache {H_HQ_CACHE} not found. "
              f"Run scripts/sae_smoke_trajectory.py first to populate it.",
              file=sys.stderr)
        return 1
    H_hq = torch.load(H_HQ_CACHE)[:args.n_per_source].to("cuda")
    print(f"[hq] loaded {H_hq.shape} from cache")

    # --- UC activations: rebuild or load cache ---
    need_lm = args.rebuild_uc or not H_UC_CACHE.exists()
    if need_lm:
        print(f"[model] loading Llama-3.1-8B-Instruct ...")
        t0 = time.time()
        lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
        print(f"[model] loaded in {time.time()-t0:.1f}s")
        hook = f"blocks.{LAYER}.hook_resid_post"
        max_prompt_tok = lm.model.cfg.n_ctx - 4
        H_uc = collect_uc(lm, args.n_per_source, SEED, hook, max_prompt_tok)
        H_UC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        torch.save(H_uc, H_UC_CACHE)
        print(f"[uc] saved {H_uc.shape} → {H_UC_CACHE}")
        del lm
        torch.cuda.empty_cache()
    else:
        print(f"[uc] loading cached UC activations {H_UC_CACHE}")
        H_uc = torch.load(H_UC_CACHE)
    H_uc = H_uc[:args.n_per_source].to("cuda")

    # --- Load SAE ---
    sae = TrainingSAE.load_from_disk(str(final_ckpt)).to("cuda")
    print(f"[sae] loaded final ckpt; d_sae={sae.cfg.d_sae}")

    # --- Encode & stats ---
    stats_uc = encode_and_stats(sae, H_uc, "ultrachat_test_sft")
    stats_hq = encode_and_stats(sae, H_hq, "hotpotqa_validation_bridge_hard")

    # --- Cross-source feature overlap ---
    with torch.no_grad():
        z_uc = sae.encode(H_uc)
        z_hq = sae.encode(H_hq)
        fired_uc = (z_uc != 0).any(dim=0)
        fired_hq = (z_hq != 0).any(dim=0)
        n_uc_only = int((fired_uc & ~fired_hq).sum().item())
        n_hq_only = int((~fired_uc & fired_hq).sum().item())
        n_shared = int((fired_uc & fired_hq).sum().item())
        n_either_dead = int((~fired_uc & ~fired_hq).sum().item())

    overlap = {
        "n_uc_only": n_uc_only,
        "n_hq_only": n_hq_only,
        "n_shared": n_shared,
        "n_dead_both": n_either_dead,
        "uc_only_frac_of_alive_uc": n_uc_only / max(int(fired_uc.sum().item()), 1),
        "hq_only_frac_of_alive_hq": n_hq_only / max(int(fired_hq.sum().item()), 1),
    }

    # --- Report ---
    print()
    print("=== Per-source stats (Smoke 3 final SAE) ===")
    for s in (stats_uc, stats_hq):
        print(f"  [{s['source']:35s}]  "
              f"L0={s['mean_L0']:5.2f}±{s['std_L0']:.2f}  "
              f"EV={s['ev']:+.4f}  b_dec={s['ev_bdec']:+.4f}  "
              f"dead={s['n_dead']:>5} ({s['frac_dead']*100:4.1f}%)")
    print()
    print("=== Cross-source feature overlap ===")
    print(f"  UC-only:    {overlap['n_uc_only']:>5}  "
          f"({overlap['uc_only_frac_of_alive_uc']*100:4.1f}% of UC-alive)")
    print(f"  HQ-only:    {overlap['n_hq_only']:>5}  "
          f"({overlap['hq_only_frac_of_alive_hq']*100:4.1f}% of HQ-alive)")
    print(f"  Shared:     {overlap['n_shared']:>5}")
    print(f"  Dead-both:  {overlap['n_dead_both']:>5}  "
          f"({overlap['n_dead_both']/stats_uc['d_sae']*100:4.1f}% of d_sae)")

    # CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w") as f:
        f.write("source,n,mean_L0,std_L0,ev,ev_bdec,ev_gain,n_dead,d_sae,"
                "frac_dead,n_dominant,frac_dominant\n")
        for s in (stats_uc, stats_hq):
            f.write(f"{s['source']},{s['n']},{s['mean_L0']:.4f},"
                    f"{s['std_L0']:.4f},{s['ev']:.6f},{s['ev_bdec']:.6f},"
                    f"{s['ev_gain']:.6f},{s['n_dead']},{s['d_sae']},"
                    f"{s['frac_dead']:.6f},{s['n_dominant']},"
                    f"{s['frac_dominant']:.6f}\n")
    print(f"\n[io] wrote {OUT_CSV}")

    OUT_JSON.write_text(json.dumps({
        "smoke_root": str(smoke_root),
        "final_ckpt": str(final_ckpt),
        "n_per_source": args.n_per_source,
        "seed": SEED,
        "ultrachat": stats_uc,
        "hotpotqa": stats_hq,
        "overlap": overlap,
    }, indent=2))
    print(f"[io] wrote {OUT_JSON}")

    # --- Verdict on UC bias hypothesis ---
    l0_ratio = stats_uc["mean_L0"] / max(stats_hq["mean_L0"], 1e-6)
    dead_ratio = stats_hq["frac_dead"] / max(stats_uc["frac_dead"], 1e-6)
    print()
    print(f"[verdict] UC/HQ L0 ratio   = {l0_ratio:.2f}x"
          f"  (>1.3 → UC features dominate)")
    print(f"[verdict] HQ/UC dead ratio = {dead_ratio:.2f}x"
          f"  (>1.5 → many features silent on HQ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
