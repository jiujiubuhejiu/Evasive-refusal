#!/usr/bin/env python3
"""Convert a BatchTopK *training-format* checkpoint to JumpReLU *inference-format*.

The training runner saves via ``SAE.save_model`` which writes the training class
(`architecture="batchtopk"`, scalar `topk_threshold`). ``SAE.load_from_disk``
only knows the inference registry, so it cannot load that file.

BatchTopK's `get_inference_config_class()` returns `JumpReLUSAEConfig`, and
`process_state_dict_for_saving_inference` turns the scalar `topk_threshold` into
a per-feature `threshold` vector. This script just calls
`save_inference_model()` to do that conversion on disk.

Usage:
    uv run python scripts/sae_batchtopk_to_inference.py \\
        --src outputs/sae_instruct_l12/final \\
        --dst outputs/sae_instruct_l12/final_inference
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sae_lens.saes.sae import TrainingSAE


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Training-format SAE dir (cfg.json + sae_weights.safetensors)")
    ap.add_argument("--dst", required=True, help="Output dir for inference-format SAE")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    print(f"[load] training-format SAE from {args.src}")
    sae = TrainingSAE.load_from_disk(args.src, device=args.device)
    print(f"       loaded {type(sae).__name__} (arch={sae.cfg.architecture()})")

    Path(args.dst).mkdir(parents=True, exist_ok=True)
    w_path, c_path = sae.save_inference_model(args.dst)
    print(f"[save] weights -> {w_path}")
    print(f"       config  -> {c_path}")
    print(f"[done] now load with: SAE.load_from_disk('{args.dst}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
