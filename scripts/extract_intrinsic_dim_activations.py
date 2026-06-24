#!/usr/bin/env python3
"""Extract trigger + normal-position L0..L31 activations for intrinsic-dim study.

Mirror of lazymode/extract.extract_v_lm_e's forward path so the resulting
"trigger" samples are identically constructed to the data used to extract
v_LM-E^L12 (outputs/extraction.pt). Identical forward path => any difference we
measure is in the analysis, not in the input distribution.

For each of the 200 MuSiQue 3-4-hop contrastive pairs (seed=0, dev split):
  - Two forward passes (LAZY prefix, DILIGENT prefix); 400 forward passes total.
  - run_with_cache on resid_post for all 32 layers.
  - From each cache:
      * trigger[L, pass_idx]     <- h[0, -1, :]   (the position v_LM-E lives at)
      * normal[L, pass_idx, k]   <- h[0, p_k, :]  for K_NORMAL random positions
        p_k drawn uniformly from [N_SKIP_LEAD, T - N_SKIP_TAIL - 1] so we exclude
        the chat-template scaffolding on both ends and only sample content.

Stored fp16 to keep the file under ~3 GB. Pos indices saved for reproducibility.

Outputs:
    outputs/intrinsic_dim/activations.pt
        {
            "trigger":          fp16 [n_layers, 400, d_model],
            "normal":           fp16 [n_layers, 400 * K_NORMAL, d_model],
            "trigger_meta":     {"qid": str, "prefix": "lazy"|"dil"} x 400,
            "normal_pos":       int  [400, K_NORMAL]  (positions in original ids),
            "tokens_per_pass":  int  [400]            (T after truncation),
            "config":           dict (constants below),
        }

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python \\
        scripts/extract_intrinsic_dim_activations.py
"""

from __future__ import annotations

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

from lazymode.data import iter_pair_inputs, load_musique, make_pairs  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"

# Sampling structure for normal positions.
K_NORMAL = 30                  # random non-final positions per forward pass
N_SKIP_LEAD = 16               # skip <bos>/system tokens at the start
N_SKIP_TAIL = 32               # skip the trailing-32 chat-template region
SEED_NORMAL = 1337             # independent of the data seed

OUT_PATH = Path("outputs/intrinsic_dim/activations.pt")


@torch.no_grad()
def main() -> int:
    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    seed = cfg["seed"]
    n_extract = cfg["data"]["n_extract"]
    max_len = cfg["model"]["max_len"]
    dtype = getattr(torch, cfg["model"]["dtype"])

    print(f"[cfg] seed={seed}  n_extract={n_extract}  max_len={max_len}  "
          f"dtype={cfg['model']['dtype']}")
    print(f"[cfg] K_NORMAL={K_NORMAL}  N_SKIP_LEAD={N_SKIP_LEAD}  "
          f"N_SKIP_TAIL={N_SKIP_TAIL}  SEED_NORMAL={SEED_NORMAL}")

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model = lm.model
    tok = lm.tokenizer
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] n_layers={n_layers}  d_model={d_model}  device={device}")

    print("\n[data] loading MuSiQue ...")
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + cfg["data"]["n_test"],
        seed=seed,
    )
    train_items = items[:n_extract]
    pairs = make_pairs(train_items)
    print(f"[data] {len(train_items)} train items, {len(pairs)} pairs "
          f"(hops: {sorted({it.hop for it in train_items})})")

    n_pass = n_extract * 2  # lazy + diligent per pair
    print(f"\n[alloc] trigger [{n_layers}, {n_pass}, {d_model}]  "
          f"normal [{n_layers}, {n_pass * K_NORMAL}, {d_model}]  fp16")
    trigger = torch.zeros(n_layers, n_pass, d_model, dtype=torch.float16)
    normal = torch.zeros(n_layers, n_pass * K_NORMAL, d_model, dtype=torch.float16)
    trigger_meta: list[dict] = []
    normal_pos = torch.full((n_pass, K_NORMAL), -1, dtype=torch.int32)
    tokens_per_pass = torch.zeros(n_pass, dtype=torch.int32)

    rng = torch.Generator().manual_seed(SEED_NORMAL)

    names_filter = lambda name: name.endswith("hook_resid_post")  # noqa: E731

    t0 = time.time()
    pass_idx = 0
    pair_inputs = list(iter_pair_inputs(pairs, tok))
    for qid, lazy_text, dil_text in tqdm(pair_inputs, desc="extract"):
        for prefix_label, text in (("lazy", lazy_text), ("dil", dil_text)):
            tokens = model.to_tokens(text, prepend_bos=False, truncate=False)
            if tokens.shape[1] > max_len:
                tokens = tokens[:, -max_len:]
            T = tokens.shape[1]
            tokens = tokens.to(device)
            tokens_per_pass[pass_idx] = T

            # Pick K_NORMAL random positions from the "content" region.
            lo, hi = N_SKIP_LEAD, T - N_SKIP_TAIL  # half-open [lo, hi)
            content_len = max(hi - lo, 0)
            if content_len <= 0:
                # Pathologically short prompt — leave normal slots at -1; we'll
                # mask them out in analysis.
                positions = torch.tensor([], dtype=torch.long)
            elif content_len >= K_NORMAL:
                positions = (lo + torch.randperm(content_len, generator=rng)
                             [:K_NORMAL])
            else:
                # Fall back to sampling with replacement if the content is too
                # short (never happens for n_ctx=2000 in practice).
                positions = (lo + torch.randint(0, content_len,
                                                (K_NORMAL,), generator=rng))

            _, cache = model.run_with_cache(
                tokens, names_filter=names_filter, return_type=None
            )
            for L in range(n_layers):
                h = cache[f"blocks.{L}.hook_resid_post"][0]  # [T, d_model]
                trigger[L, pass_idx] = h[-1].to(torch.float16).cpu()
                if positions.numel() > 0:
                    normal[L, pass_idx * K_NORMAL : pass_idx * K_NORMAL
                           + positions.numel()] = (
                        h[positions].to(torch.float16).cpu()
                    )
            del cache

            normal_pos[pass_idx, : positions.numel()] = positions.int()
            trigger_meta.append({"qid": qid, "prefix": prefix_label})
            pass_idx += 1
    elapsed = (time.time() - t0) / 60
    print(f"\n[done] {n_pass} forward passes in {elapsed:.1f} min")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "trigger": trigger,
            "normal": normal,
            "trigger_meta": trigger_meta,
            "normal_pos": normal_pos,
            "tokens_per_pass": tokens_per_pass,
            "config": {
                "seed": seed,
                "n_extract": n_extract,
                "max_len": max_len,
                "K_NORMAL": K_NORMAL,
                "N_SKIP_LEAD": N_SKIP_LEAD,
                "N_SKIP_TAIL": N_SKIP_TAIL,
                "SEED_NORMAL": SEED_NORMAL,
                "n_layers": n_layers,
                "d_model": d_model,
                "model": cfg["model"]["candidates"][0],
            },
        },
        OUT_PATH,
    )
    print(f"[io] wrote {OUT_PATH}  "
          f"({OUT_PATH.stat().st_size / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
