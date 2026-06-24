#!/usr/bin/env python3
"""Normalize-fold hot-fix experiment for Phase-1 Instruct-SAE.

Hypothesis (from review 2026-05-20):
    Phase-1 train requested normalize_activations="expected_average_only_in";
    sae_lens 6.5 folds the UltraChat-derived scaling factor into W_enc/W_dec
    at save time (final/cfg.json reports "normalize_activations": "none").
    Inference therefore applies UltraChat-calibrated weights to HotpotQA
    activations whose L2 norm may differ — JumpReLU thresholds mis-fire,
    L0 collapses, reconstruction EV explodes negative.

Test:
    Re-run reconstruction EV under three input scales of the held-out
    HotpotQA activation tensor H (shape [N, d_model]):

      (0) baseline    : H unchanged (matches scripts/sae_instruct_l12_eval.py)
      (1) u_global rescale : H * (u_global / h_last)
              where u_global = mean ‖a‖ over ALL positions of a UltraChat
              sample of n_uc rows × first 768 tokens — this is the true
              training-time distribution the SAE was calibrated on.
      (2) u_last rescale   : H * (u_last / h_last)
              where u_last = mean ‖a‖ at the LAST position of those same
              UltraChat rows. This is a "matched-position" sanity check;
              not the training distribution but a reasonable alternative.

If (1) or (2) EV jumps from −2.94 to a positive number, the dominant
failure mode is normalize-fold mismatch and Phase-2 should disable
normalize_activations (or refit at the mixed distribution).

Usage:
    uv run python scripts/sae_normalize_hotfix.py \
        --sae-path outputs/sae_instruct_l12/final_inference \
        --n-ultrachat 200 --n-hotpotqa 200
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

from datasets import load_dataset, load_from_disk  # noqa: E402
from sae_lens import SAE  # noqa: E402

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LAYER = 12
SEED = 7  # match eval seed exactly for apples-to-apples HotpotQA
MAX_CHARS = 6000
CTX_SIZE = 768  # match Phase-1 training ctx
OUT_JSON = Path("outputs/sae_normalize_hotfix.json")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> str:
    """Mirror of eval's format_context (must stay byte-identical)."""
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


def collect_hotpotqa_last(lm, items, hook_name, max_prompt_tok) -> torch.Tensor:
    """Replicate eval's collect_l12_activations exactly (last-token only)."""
    from tqdm import tqdm
    cached: dict = {}

    def capture(act, hook):
        cached["last"] = act[0, -1].detach().float().cpu()

    rows: list[torch.Tensor] = []
    for it in tqdm(items, desc="hotpot L12 last-tok"):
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
    return torch.stack(rows)  # [N, d_model]


def collect_ultrachat_norms(lm, hook_name, n_rows: int, ctx: int, seed: int):
    """Return (u_global, u_last, n_positions_seen) by running n_rows of the
    saved tokenized UltraChat data through Llama and capturing L12 residuals
    at every position of the first `ctx` tokens. Matches what the SAE saw
    during training: same data path, same ctx slice, same model dtype.
    """
    from tqdm import tqdm
    cached: dict = {}

    def capture(act, hook):
        # act shape: [1, seq, d_model] — keep full sequence on CPU as float32
        cached["seq"] = act[0].detach().float().cpu()

    ds = load_from_disk("data/sae_train_ultrachat_llama31")
    ds = ds.filter(lambda x: x["n_tokens"] >= ctx)
    rng = random.Random(seed)
    idxs = list(range(len(ds)))
    rng.shuffle(idxs)
    idxs = idxs[:n_rows]

    all_norms: list[torch.Tensor] = []
    last_norms: list[float] = []
    n_pos = 0
    for i in tqdm(idxs, desc="ultrachat L12 norms"):
        ids = ds[i]["input_ids"][:ctx]
        tok_t = torch.tensor([ids], device=lm.device)
        with torch.no_grad():
            lm.model.run_with_hooks(
                tok_t, return_type=None, fwd_hooks=[(hook_name, capture)]
            )
        seq = cached["seq"]  # [ctx, d_model]
        norms = seq.norm(dim=-1)  # [ctx]
        all_norms.append(norms)
        last_norms.append(norms[-1].item())
        n_pos += norms.shape[0]

    all_cat = torch.cat(all_norms)
    return float(all_cat.mean()), float(sum(last_norms) / len(last_norms)), n_pos


def sae_reconstruct(sae, H: torch.Tensor):
    """Return (ev, mean_L0, mean_h_norm_input) for the given H."""
    with torch.no_grad():
        z = sae.encode(H)
        Hr = sae.decode(z)
    err = (H - Hr).pow(2).sum(-1)
    tot = (H - H.mean(0)).pow(2).sum(-1)
    ev = (1 - err.mean() / tot.mean()).item()
    l0 = (z != 0).float().sum(-1).mean().item()
    return ev, l0, float(H.norm(dim=-1).mean())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae-path", default="outputs/sae_instruct_l12/final_inference")
    ap.add_argument("--n-ultrachat", type=int, default=200)
    ap.add_argument("--n-hotpotqa", type=int, default=200)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[sae] loading {args.sae_path} ...")
    sae = SAE.load_from_disk(args.sae_path).to("cuda")
    print(f"[sae] d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}, "
          f"normalize_activations={getattr(sae.cfg, 'normalize_activations', '?')}")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    hook = f"blocks.{LAYER}.hook_resid_post"
    max_prompt_tok = lm.model.cfg.n_ctx - 4

    # --- HotpotQA H (held-out, eval-matched seed) ---
    print(f"\n[hq] HotpotQA bridge+hard, N={args.n_hotpotqa}, seed={SEED}")
    ds_hq = load_dataset("hotpot_qa", "distractor", split="validation")
    items = [r for r in ds_hq if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[: args.n_hotpotqa]
    H = collect_hotpotqa_last(lm, items, hook, max_prompt_tok).to("cuda")
    h_last = float(H.norm(dim=-1).mean())
    print(f"[hq] H shape={tuple(H.shape)}, mean ‖h‖_last = {h_last:.4f}")

    # --- UltraChat norms (training-distribution-matched) ---
    print(f"\n[uc] sampling N={args.n_ultrachat} UltraChat rows × ctx={CTX_SIZE}")
    u_global, u_last, n_pos = collect_ultrachat_norms(
        lm, hook, args.n_ultrachat, CTX_SIZE, seed=0
    )
    print(f"[uc] u_global (all positions, n={n_pos:,}) = {u_global:.4f}")
    print(f"[uc] u_last   (last position,  n={args.n_ultrachat}) = {u_last:.4f}")

    # --- Three eval passes ---
    r_global = u_global / h_last
    r_last = u_last / h_last
    print(f"\n[scale] rescale ratios:  u_global/h_last = {r_global:.4f}, "
          f"u_last/h_last = {r_last:.4f}")

    print("\n[eval] running SAE.encode/decode on three input scales ...")
    results = {}
    for name, H_in in [
        ("baseline", H),
        ("u_global_rescale", H * r_global),
        ("u_last_rescale", H * r_last),
    ]:
        ev, l0, mean_norm = sae_reconstruct(sae, H_in)
        results[name] = {
            "reconstruction_ev": ev,
            "mean_L0": l0,
            "mean_input_norm": mean_norm,
        }
        print(f"  {name:20s}  EV = {ev:+.4f}   mean L0 = {l0:6.2f}   "
              f"mean ‖input‖ = {mean_norm:.4f}")

    summary = {
        "sae_path": args.sae_path,
        "n_ultrachat": args.n_ultrachat,
        "n_hotpotqa": args.n_hotpotqa,
        "ctx_size": CTX_SIZE,
        "u_global": u_global,
        "u_last": u_last,
        "h_last": h_last,
        "ratio_u_global_over_h": r_global,
        "ratio_u_last_over_h": r_last,
        "n_ultrachat_positions_sampled": n_pos,
        "results": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
