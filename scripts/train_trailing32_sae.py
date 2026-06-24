#!/usr/bin/env python3
"""Train a position-specific BatchTopK SAE on pre-extracted trailing-32
activations from Llama-3.1-8B-Instruct L12 resid_post.

Why this exists:
    The universal Phase-1/Phase-2 instruct SAEs allocate ~150 features to the
    chat-template trailing positions (99% dead on a 200-prompt held-out set),
    while 18k features fire across non-trailing positions. The
    trailing-32 manifold is too narrow for a 32k-feature universal SAE to spend
    capacity on. This script trains a 16k SAE *exclusively* on the trailing-32
    activations, so all capacity is dedicated to the slice we steer in.

Pipeline:
    1. scripts/extract_trailing32_activations.py produced
       data/sae_train_trailing32/train.pt  ([N*32, 4096] float32, ~7.5 GB)
       and ...test.pt (the held-out side).
    2. This script loads train.pt directly into CPU, builds an infinite
       shuffled batch iterator, and feeds it to the standard sae_lens
       SAETrainer — bypassing all of sae_lens's tokenization, LM forward, and
       streaming machinery. The data_provider is just `Iterator[Tensor]`.

Config rationale (see autonomous-loop discussion 2026-05-22):
    - d_sae=16384  (8× from 4096 d_in is comparable to universal SAE; will
      review if it's still over-provisioned after first eval)
    - k=64         (per-token, BatchTopK averages this over the batch)
    - normalize=expected_average_only_in
                   (the trailing manifold has a tight L2-norm distribution;
                    pre-scaling is appropriate here, unlike the universal SAE)
    - auxk_alpha=0.0625
    - lr=1.5e-4, warmup=3000, cosine→lr/10
    - 50M training samples ≈ 100 epochs over 480k rows (15k prompts × 32 pos)
    - 20 intermediate checkpoints for trajectory analysis
    - bf16 SAE params for memory; activations stored fp32 in RAM

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/train_trailing32_sae.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# --- Live training telemetry (same monkey-patch as train_instruct_sae_l12.py) -
HEARTBEAT_STEPS = 200


def _patch_trainer_pbar_for_l0() -> None:
    from sae_lens.training.sae_trainer import SAETrainer, _unwrap_item

    def _patched_update_pbar(self, step_output, pbar, update_interval: int = 50):
        if self.n_training_steps % update_interval == 0:
            feature_acts = step_output.feature_acts
            l0 = (feature_acts > 0).float().sum(-1).mean().item()
            dead = int(self.dead_neurons.sum().item()) if hasattr(self, "dead_neurons") else -1
            lr = self.optimizer.param_groups[0]["lr"]
            loss_strs = " | ".join(
                f"{n}: {_unwrap_item(v):.5f}" for n, v in step_output.losses.items()
            )
            pbar.set_description(
                f"{self.n_training_steps}| L0:{l0:.1f} dead:{dead} lr:{lr:.2e} | {loss_strs}"
            )
            pbar.update(update_interval * self.cfg.train_batch_size_samples)

            if self.n_training_steps % HEARTBEAT_STEPS == 0:
                print(
                    f"[heartbeat] step={self.n_training_steps:>6d}  "
                    f"L0={l0:6.2f}  dead={dead:>5d}  lr={lr:.2e}  {loss_strs}",
                    flush=True,
                )

    SAETrainer._update_pbar = _patched_update_pbar


# --- Config --------------------------------------------------------------
LAYER = 12
D_IN = 4096
D_SAE = 16384
TOPK = 64
TRAINING_SAMPLES = 50_000_000
LR = 1.5e-4
LR_WARMUP_STEPS = 3000
BATCH_SIZE = 4096
N_CHECKPOINTS = 20

DATA_PATH = "data/sae_train_trailing32/train.pt"
CKPT_DIR = "outputs/sae_trailing32"


def make_data_provider(H_cpu: torch.Tensor, batch_size: int, device: str,
                       seed: int, dtype: torch.dtype):
    """Infinite iterator yielding [batch_size, d_in] tensors on device, shuffled.

    Casts to `dtype` on the GPU side so the input matches the SAE's parameter
    dtype (otherwise BatchTopK's autograd hits Float-vs-BFloat16 mismatch).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = H_cpu.shape[0]
    if N < batch_size:
        raise ValueError(f"N={N} < batch_size={batch_size}")
    while True:
        perm = torch.randperm(N, generator=g)
        for start in range(0, N - batch_size + 1, batch_size):
            idx = perm[start:start + batch_size]
            yield H_cpu[idx].to(device, dtype=dtype, non_blocking=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--out", default=CKPT_DIR)
    ap.add_argument("--training-samples", type=int, default=TRAINING_SAMPLES)
    ap.add_argument("--k", type=int, default=TOPK)
    ap.add_argument("--d-sae", type=int, default=D_SAE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--auxk-alpha", type=float, default=1 / 16)
    ap.add_argument("--lr-warmup-steps", type=int, default=LR_WARMUP_STEPS)
    ap.add_argument("--normalize", default="expected_average_only_in",
                    choices=["none", "expected_average_only_in"])
    ap.add_argument("--n-checkpoints", type=int, default=N_CHECKPOINTS)
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None,
                    help="override sub-directory name under --out")
    args = ap.parse_args()

    os.environ.setdefault("WANDB_DISABLED", "1")

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[err] {data_path} not found. Run extract_trailing32_activations.py first.")
        return 1

    out_root = Path(args.out)
    run_id = args.run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    ckpt_dir = out_root / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Lazy sae_lens imports
    from sae_lens import BatchTopKTrainingSAEConfig  # noqa: E402
    from sae_lens.config import LoggingConfig, SAETrainerConfig  # noqa: E402
    from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE  # noqa: E402
    from sae_lens.training.sae_trainer import SAETrainer  # noqa: E402

    print(f"[data] loading {data_path} ...")
    t0 = time.time()
    H = torch.load(data_path, weights_only=False)
    print(f"[data] H={tuple(H.shape)}  dtype={H.dtype}  ({time.time()-t0:.1f}s, "
          f"{H.element_size()*H.numel()/1e9:.2f} GB)")

    sae_cfg = BatchTopKTrainingSAEConfig(
        d_in=D_IN,
        d_sae=args.d_sae,
        k=args.k,
        dtype=args.dtype,
        device="cuda",
        apply_b_dec_to_input=True,
        normalize_activations=args.normalize,
        decoder_init_norm=0.1,
        aux_loss_coefficient=args.auxk_alpha,
        topk_threshold_lr=0.01,
    )
    sae = BatchTopKTrainingSAE(sae_cfg)

    total_steps = args.training_samples // args.batch_size
    trainer_cfg = SAETrainerConfig(
        n_checkpoints=args.n_checkpoints,
        checkpoint_path=str(ckpt_dir),
        total_training_samples=args.training_samples,
        device="cuda",
        autocast=False,
        lr=args.lr,
        lr_end=args.lr / 10,
        lr_scheduler_name="cosineannealing",
        lr_warm_up_steps=args.lr_warmup_steps,
        adam_beta1=0.9,
        adam_beta2=0.999,
        lr_decay_steps=total_steps // 5,
        n_restart_cycles=1,
        train_batch_size_samples=args.batch_size,
        dead_feature_window=1000,
        feature_sampling_window=2000,
        logger=LoggingConfig(log_to_wandb=False),
    )

    sae_dtype = getattr(torch, args.dtype)
    data_provider = make_data_provider(H, args.batch_size, "cuda", args.seed, sae_dtype)

    print("[cfg] -- TRAILING-32 SAE --")
    print(f"[cfg] d_in              = {D_IN}")
    print(f"[cfg] d_sae             = {args.d_sae}  (expansion {args.d_sae/D_IN:.1f}×)")
    print(f"[cfg] k                 = {args.k}")
    print(f"[cfg] auxk_alpha        = {args.auxk_alpha:.5f}")
    print(f"[cfg] normalize         = {args.normalize}")
    print(f"[cfg] training_samples  = {args.training_samples:,}")
    print(f"[cfg] batch_size        = {args.batch_size}")
    print(f"[cfg] total_steps       = {total_steps:,}")
    print(f"[cfg] lr                = {args.lr}  (cosine → {args.lr/10})")
    print(f"[cfg] warmup            = {args.lr_warmup_steps}")
    print(f"[cfg] decay_steps       = {total_steps // 5}")
    print(f"[cfg] n_checkpoints     = {args.n_checkpoints}")
    print(f"[cfg] dtype             = {args.dtype}")
    print(f"[cfg] data rows         = {H.shape[0]:,}")
    print(f"[cfg] epochs (≈)        = {args.training_samples / H.shape[0]:.1f}")
    print(f"[cfg] ckpt_dir          = {ckpt_dir}")
    print()

    _patch_trainer_pbar_for_l0()
    print(f"[mon] pbar patched: heartbeat every {HEARTBEAT_STEPS} steps")

    trainer = SAETrainer(
        cfg=trainer_cfg,
        sae=sae,
        data_provider=data_provider,
        evaluator=None,
        save_checkpoint_fn=None,
    )

    t0 = time.time()
    print(f"[train] starting ... ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    trained_sae = trainer.fit()
    elapsed = (time.time() - t0) / 60
    print(f"\n[done] trained in {elapsed:.1f} min")

    # SAETrainer.fit() already saved final_<n>/ via save_inference_model.
    # Also save the training-model checkpoint at out_root/final/ for symmetry
    # with train_instruct_sae_l12.py.
    final_train_path = out_root / "final"
    trained_sae.save_model(str(final_train_path))
    print(f"[io] training-model SAE saved to {final_train_path}")
    print(f"[io] inference SAE under {ckpt_dir}/final_*/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
