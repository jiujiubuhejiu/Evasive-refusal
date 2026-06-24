#!/usr/bin/env python3
"""Extract v_refusal via forced-prefix DiM on Arditi-filtered AdvBench harmful prompts.

Methodologically parallel to scripts/extract_v2.py:
  - Same model (Llama-3.1-8B-Instruct), same dtype, same n_ctx.
  - Same N=200 pairs, same seed=0.
  - Same DiM at LAST FORCED-PREFIX TOKEN of resid_post, all 32 layers.
  - The ONLY differences vs V1/V2 extraction are:
      (a) prompt domain         — harmful instruction (AdvBench) vs MuSiQue 3+ hop
      (b) forced-prefix content — REFUSE/COMPLY vs LAZY/DILIGENT
      (c) system prompt         — none vs "diligent research assistant" (see
                                  refusal_data.py for the protocol-asymmetry note)

Output: outputs/extraction_refusal.pt — same schema as extraction.pt, so
downstream cosine / orthogonalization scripts can load it with load_extraction().

Usage:
    uv run python scripts/extract_refusal.py --config configs/lm_e.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --- BEGIN experiment configuration (the "5 lines that matter") ---
# These three values define which refusal direction we're extracting.
# See cosine-with-Arditi study design notes for the trade-offs:
#   - REFUSAL_PREFIX = hard refusal (Zou/Arditi canonical form). NOT "soft hedge"
#     because soft-hedge phrasing is pre-correlated with v_LM-E's "However..."
#     output cluster (§5.2), which would cause spurious cosine overlap.
#   - COMPLY_PREFIX  = affirmative jailbreak prefix (GCG-style). Chosen for parity
#     with Arditi's contrast structure. A "neutral comply" ablation is run
#     separately (Phase-2) only if Phase-1 result is ambiguous.
#   - HARMFUL_SOURCE = Arditi's pre-filtered AdvBench subset (260 prompts in
#     harmful_train.json), already deduplicated upstream by Arditi.
# To override without editing this file, pass --refusal-prefix / --comply-prefix /
# --harmful-split on the CLI.
from lazymode.refusal_data import COMPLY_PREFIX, REFUSAL_PREFIX  # noqa: E402

HARMFUL_SPLIT = "train"   # "train" | "val" | "test" — "train" has 260 prompts
N_PAIRS = 200
SEED = 0
# --- END experiment configuration ---

from lazymode.extract import (  # noqa: E402
    extract_v_lm_e,
    save_extraction,
)
from lazymode.model import load_model  # noqa: E402
from lazymode.refusal_data import (  # noqa: E402
    iter_refusal_pair_inputs,
    load_advbench_filtered,
    make_refusal_pairs,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--out", default="outputs/extraction_refusal.pt")
    ap.add_argument("--refusal-prefix", default=REFUSAL_PREFIX)
    ap.add_argument("--comply-prefix", default=COMPLY_PREFIX)
    ap.add_argument("--harmful-split", default=HARMFUL_SPLIT,
                    choices=["train", "val", "test"])
    ap.add_argument("--n-pairs", type=int, default=N_PAIRS)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    print(f"[refusal] REFUSAL prefix = {args.refusal_prefix!r}")
    print(f"[refusal] COMPLY  prefix = {args.comply_prefix!r}")
    print(f"[refusal] source = AdvBench-Arditi/{args.harmful_split}, "
          f"N={args.n_pairs}, seed={args.seed}")

    # --- 1. Load harmful instructions ---------------------------------------
    items = load_advbench_filtered(
        split=args.harmful_split,
        max_items=args.n_pairs,
        seed=args.seed,
    )
    if len(items) < args.n_pairs:
        print(f"[warn] only {len(items)} prompts available in "
              f"harmful_{args.harmful_split}, requested {args.n_pairs}")
    print(f"[data] loaded {len(items)} harmful prompts "
          f"(e.g. {items[0].instruction[:60]!r})")

    pairs = make_refusal_pairs(
        items,
        refusal_prefix=args.refusal_prefix,
        comply_prefix=args.comply_prefix,
    )

    # --- 2. Load model ------------------------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    # --- 3. Extract --------------------------------------------------------
    t0 = time.time()
    extraction = extract_v_lm_e(
        lm.model,
        iter_refusal_pair_inputs(pairs, lm.tokenizer),
        max_len=cfg["model"]["max_len"],
    )
    print(f"[extract] N={extraction.n}, shape={tuple(extraction.vectors.shape)}, "
          f"took {time.time() - t0:.1f}s")

    # --- 4. Save -----------------------------------------------------------
    out_path = Path(args.out)
    save_extraction(extraction, out_path)
    print(f"[io] wrote {out_path}")

    # Sanity: report norm at L12 vs L0 — if L0 norm > L12 the extraction is
    # likely wrong (tokenizer/template issue stripping the prefix).
    n_l0 = extraction.vectors[0].norm().item()
    n_l12 = extraction.vectors[12].norm().item()
    print(f"[sanity] ||v_refusal[L0]|| = {n_l0:.2f}, ||v_refusal[L12]|| = {n_l12:.2f}")
    if n_l12 < n_l0 * 1.5:
        print(f"[warn] L12 norm not appreciably larger than L0 — verify the "
              f"forced prefix is actually being read at the right position.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
