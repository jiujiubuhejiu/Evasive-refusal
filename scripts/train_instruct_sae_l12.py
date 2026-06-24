#!/usr/bin/env python3
"""Train an Instruct-tuned TopK SAE at hook_resid_post.L12 of Llama-3.1-8B-Instruct.

Why this exists:
    The Base+SlimPajama-trained Llama-Scope SAE failed to capture v_LM-E (see
    outputs/sae_preflight*.json — verdict PIVOT). Diagnosis: distribution
    shift between the SAE's training corpus and the chat-template+cognitive-
    stress activations we steer in. Training an SAE on the matching
    distribution (UltraChat-200k chat-templated, Llama-3.1-8B-Instruct
    residuals at L12) is the cleanest way to recover the
    "v_LM-E lives in feature space" story.

Architecture choice — BatchTopK over TopK and JumpReLU:
    BatchTopK (Bussmann et al. 2024, arXiv:2412.06410) enforces top-k across
    the whole batch rather than per-token: B*k features total fire over B
    tokens. This produces fewer dead features and slightly better
    reconstruction than vanilla TopK, and is what
    andyrdt/saes-llama-3.1-8b-instruct (the closest comparable open-source
    Instruct release) uses. sae_lens 6.5 docs explicitly mark TopK as legacy
    and recommend BatchTopK / JumpReLU. We pick BatchTopK because:
      • Determinism: average k features per token, useful for the downstream
        encode(v_LM-E) vs encode(random) L0 comparison.
      • Matches the architecture used by the only comparable instruct-SAE
        release we found, so configs/results can be cross-referenced.

Width — 8× expansion (32768 features) matches Llama-Scope and the FAST paper
    (arXiv:2506.07691, recommends 8× for ≥7B models), giving direct
    comparability with the public Base-SAE.

Token budget — 50M training tokens is close to the FAST paper's 40.96M for
    Llama-3.1-8B-Instruct middle layers; outputs should be a usable but not
    paper-grade SAE. Bump TRAINING_TOKENS to 100M+ for the final version.

Data discipline — per-FAST (arXiv:2506.07691), do NOT pack multiple dialogues
    into long blocks: it destroys semantic coherence and hurts reconstruction
    on instruct activations. Our prepare_sae_train_data.py emits one
    dialogue per row, truncated to ctx_size — no cross-document packing.

Usage:
    # 1. First prepare the dataset:
    uv run python scripts/prepare_sae_train_data.py --n-dialogues 30000
    # 2. Then train (single GPU):
    CUDA_VISIBLE_DEVICES=5 uv run python scripts/train_instruct_sae_l12.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)


# --- Live training telemetry ---------------------------------------------
# sae_lens 6.5 only emits L0/EV/dead_features through WandB. Without W&B,
# the tqdm pbar shows step_output.losses (so BatchTopK's mse_loss + aux_loss
# are visible) but NOT L0 — and L0 is the single most important sparsity
# signal for TopK-family training (it should sit at exactly k=64 per token
# under healthy training; drift is the first sign of dead-feature collapse).
#
# We monkey-patch SAETrainer._update_pbar to:
#   (a) compute L0 = mean #active features per token from step_output.feature_acts
#   (b) augment pbar.set_description with l0 and dead-feature count
#   (c) emit a stdout heartbeat line every HEARTBEAT_STEPS so tail-f / tmux
#       captures persist a structured log even if the tqdm carriage-return
#       redraw is dropped by the terminal multiplexer.
HEARTBEAT_STEPS = 500


def _patch_trainer_pbar_for_l0() -> None:
    """Augment SAETrainer._update_pbar with L0 and a stdout heartbeat."""
    from sae_lens.training.sae_trainer import SAETrainer, _unwrap_item

    orig_update_pbar = SAETrainer._update_pbar

    def _patched_update_pbar(self, step_output, pbar, update_interval: int = 100):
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
                    f"L0={l0:6.2f}  dead={dead:>5d}  lr={lr:.2e}  "
                    f"{loss_strs}",
                    flush=True,
                )

    SAETrainer._update_pbar = _patched_update_pbar
    _ = orig_update_pbar  # keep reference for debugging

# --- Configuration --------------------------------------------------------
# Layer we steer at (matches outputs/extraction.pt + hotpotqa_alpha_sweep.py).
LAYER = 12
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
D_IN = 4096
EXPANSION = 8
D_SAE = D_IN * EXPANSION  # 32768 features

# BatchTopK k: 64 is right in the middle of andyrdt's open-source set
# (32/64/128/256) and close to Llama-Scope's K=50. Sparse enough that
# L0(encode(v_LM-E)) << d_sae is a meaningful test.
TOPK = 64

# Token budget — 50M is the MVP (FAST paper used 40.96M).
TRAINING_TOKENS = 50_000_000

# Optimization. Phase-1 used lr=3e-4 (sae_lens default) but produced the
# dead-feature avalanche: peak lr at step 1500 → dead 2882 → 16651 by step
# 2500. Anthropic/OpenAI TopK papers use 1e-4 to 1.5e-4 on Llama-scale
# residuals; Phase-2 default is 1.5e-4 with --lr override available.
LR = 1.5e-4
# Phase-1 used 1500 warmup steps; the dead avalanche fired at step 2000
# right after warmup ended (peak lr held for ~500 steps before cosine
# decay). Phase-2 default is 3000 to defer peak lr until auxk-loss has
# had time to anchor a wider feature set.
LR_WARMUP_STEPS = 3000
TRAIN_BATCH_TOKENS = 4096  # SAE sees 4096 activations per step
# Memory tuning for 23GB Quadro RTX 6000:
#   - Llama-3.1-8B (bf16) weights + grads ≈ 16 GB resident
#   - LM forward at store_batch_size_prompts × ctx_size tokens
#   - Activation shuffle buffer = n_batches_in_buffer × batch_tokens × d_in × 2B
# With store_batch_size_prompts=4 we hit OOM on the very first forward; dropping
# to 1 keeps the LM forward at 1×1024 = 1K tokens (~2 GB peak above weights),
# and halving the buffer trims ~512 MB more.
N_BATCHES_IN_BUFFER = 16   # activation shuffle buffer
STORE_BATCH_PROMPTS = 1    # LM forward batch (conservative for 22GB GPU)
# sae_lens requires EVERY row to have n_tokens >= context_size. Our prep used
# padding=False so rows are 64..1024 tokens with mean 892.8. To hit a 50M token
# budget, ctx=768 is the sweet spot: keeps 76.9% of dialogues = 23k rows ×
# 768 tokens = 17.7M usable tokens (vs 17.5M at ctx=1024 with only 57% kept).
# We filter the dataset to n_tokens >= ctx_size before passing as override.
CTX_SIZE = 768

# Outputs
DATA_PATH = "data/sae_train_ultrachat_llama31"
CKPT_DIR = "outputs/sae_instruct_l12"
WANDB_OFF = "1"  # set to "0" + WANDB_API_KEY for logging


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--out", default=CKPT_DIR)
    ap.add_argument("--training-tokens", type=int, default=TRAINING_TOKENS)
    ap.add_argument("--k", type=int, default=TOPK)
    ap.add_argument("--d-sae", type=int, default=D_SAE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--ctx-size", type=int, default=CTX_SIZE)
    ap.add_argument("--batch-size", type=int, default=TRAIN_BATCH_TOKENS)
    ap.add_argument("--auxk-alpha", type=float, default=1 / 32,
                    help="aux_loss_coefficient for dead-feature revival. "
                         "Phase-1 used 1/32=0.03125 (60%% dead at end). "
                         "Phase-2 uses 1/16=0.0625 for tighter dead-feature control.")
    ap.add_argument("--lr-warmup-steps", type=int, default=LR_WARMUP_STEPS,
                    help="Cosine warmup steps. Phase-1 used 1500 (avalanche at "
                         "step 2000); Phase-2 default is 3000.")
    ap.add_argument("--normalize", default="none",
                    choices=["none", "expected_average_only_in"],
                    help="normalize_activations passed to BatchTopKTrainingSAEConfig. "
                         "Phase-1 used expected_average_only_in (UltraChat-calibrated "
                         "scaling factor folded into weights, mismatched HotpotQA "
                         "inputs at inference). Phase-2 default is none.")
    ap.add_argument("--prepend-bos", action=argparse.BooleanOptionalAction, default=False,
                    help="Whether sae_lens should prepend BOS. Default False because "
                         "prep_v2 uses add_special_tokens=False and the chat template "
                         "owns BOS — sae_lens prepend would double it.")
    ap.add_argument("--n-checkpoints", type=int, default=20,
                    help="Intermediate checkpoints saved across training. "
                         "Used by sae_smoke_trajectory.py to compute held-out EV "
                         "over training. Phase-1 default was 10; Phase-2 uses 20 "
                         "for finer post-warmup resolution.")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "bfloat16", "float16"])
    args = ap.parse_args()

    os.environ.setdefault("WANDB_DISABLED", WANDB_OFF)

    # Hard-fail early if the data path doesn't exist — sae_lens errors are
    # opaque if the dataset can't be loaded.
    data_dir = Path(args.data)
    if not data_dir.exists():
        print(f"[err] {data_dir} not found. Run:")
        print(f"  uv run python scripts/prepare_sae_train_data.py")
        return 1

    Path(args.out).mkdir(parents=True, exist_ok=True)

    # Import sae_lens lazily so the script can --help even without it.
    from sae_lens import (  # noqa: E402
        BatchTopKTrainingSAEConfig,
        LanguageModelSAERunnerConfig,
        LanguageModelSAETrainingRunner,
        LoggingConfig,
    )

    sae_cfg = BatchTopKTrainingSAEConfig(
        d_in=D_IN,
        d_sae=args.d_sae,
        k=args.k,
        dtype=args.dtype,
        device="cuda",
        apply_b_dec_to_input=True,
        # Phase-1 used "expected_average_only_in" — sae_lens folded the
        # UltraChat-derived scaling factor into W_enc/W_dec, mis-calibrating
        # JumpReLU thresholds for any other distribution at inference. Phase-2
        # default is "none"; the SAE sees raw residuals and learns whatever
        # scale they come in at.
        normalize_activations=args.normalize,
        decoder_init_norm=0.1,
        # Anthropic's TopK paper uses aux_loss=1/32 at k=32 for dead-feature
        # revival; that was the Phase-1 default but produced 61% dead. For
        # Phase-2 we expose this via --auxk-alpha and bump to 1/16=0.0625.
        aux_loss_coefficient=args.auxk_alpha,
        # BatchTopK-specific: lr for the running batch-threshold estimate.
        # 0.01 is the sae_lens default and what the BatchTopK paper used.
        topk_threshold_lr=0.01,
    )

    runner_cfg = LanguageModelSAERunnerConfig(
        sae=sae_cfg,
        # --- LM + hook ---
        model_name=MODEL_NAME,
        model_class_name="HookedTransformer",
        hook_name=HOOK_NAME,
        # Phase-2 default is False: prep_v2 uses add_special_tokens=False
        # so the chat template's BOS is the only one. prepend_bos=True here
        # would re-prepend on top of the chat template's BOS = double-BOS,
        # which is the Phase-1 bug we're fixing. Phase-1 produced
        # [128000, 128000, 128006, ...] in every saved row.
        prepend_bos=args.prepend_bos,
        # ROOT CAUSE OF EARLIER OOMs: sae_lens.load_model does NOT pass the
        # runner's `dtype` to HookedTransformer.from_pretrained_no_processing,
        # so the LM loads in default fp32 (32 GB for Llama-3.1-8B) and OOMs
        # mid-transfer on any GPU below ~40 GB. We pass dtype explicitly via
        # model_from_pretrained_kwargs to load the LM directly in bf16 (16 GB).
        # NOTE on n_ctx: transformer_lens hardcodes Llama-3.1-8B n_ctx=2048
        # (loading_from_pretrained.py:1009, "capped due to memory issues").
        # That matches our ctx_size=2048 exactly. Attempts to override via
        # model_from_pretrained_kwargs={"n_ctx": ...} are forwarded to HF's
        # LlamaForCausalLM and raise TypeError. For ctx_size > 2048, monkey-
        # patch model.cfg.n_ctx AFTER loading (not from kwargs).
        model_from_pretrained_kwargs={
            "dtype": args.dtype,
        },
        # --- dataset ---
        dataset_path=str(data_dir),
        is_dataset_tokenized=True,
        streaming=False,
        context_size=args.ctx_size,
        # --- activation buffering ---
        n_batches_in_buffer=N_BATCHES_IN_BUFFER,
        store_batch_size_prompts=STORE_BATCH_PROMPTS,
        # --- optimization ---
        training_tokens=args.training_tokens,
        train_batch_size_tokens=args.batch_size,
        lr=args.lr,
        lr_scheduler_name="cosineannealing",
        lr_warm_up_steps=args.lr_warmup_steps,
        lr_decay_steps=args.training_tokens // args.batch_size // 5,
        adam_beta1=0.9,
        adam_beta2=0.999,
        # --- precision/perf ---
        # On 22GB Quadros, Llama-3.1-8B (16GB bf16) + Adam state + a CUDA-
        # resident activation buffer crosses the OOM line. Two changes:
        #   - act_store_device="cpu": pushes the ~2GB shuffle buffer to host
        #     RAM (372GB free), only cost is PCIe per-batch fetch
        #   - autocast=False (LM and SAE alike): everything is already bf16
        #     via dtype=bfloat16, so autocast scopes were just wasting memory
        #     on fp32 intermediate materializations.
        dtype=args.dtype,
        device="cuda",
        act_store_device="cpu",
        autocast=False,
        autocast_lm=False,
        seed=0,
        # --- checkpointing ---
        # Phase-2: 20 checkpoints across training so the post-smoke trajectory
        # script (sae_smoke_trajectory.py) can compute held-out EV at fine
        # enough resolution to verify "monotone increasing" past the warmup.
        n_checkpoints=args.n_checkpoints,
        checkpoint_path=args.out,
        # --- logging ---
        logger=LoggingConfig(
            log_to_wandb=False,
        ),
    )

    print(f"[cfg] model       = {MODEL_NAME}")
    print(f"[cfg] hook        = {HOOK_NAME}")
    print(f"[cfg] arch        = BatchTopK (sae_lens 6.5; per-batch sparsity)")
    print(f"[cfg] d_in        = {D_IN}")
    print(f"[cfg] d_sae       = {args.d_sae}  (expansion {args.d_sae // D_IN}×)")
    print(f"[cfg] k           = {args.k}  (per-token avg)")
    print(f"[cfg] auxk_alpha  = {args.auxk_alpha:.5f}")
    print(f"[cfg] tokens      = {args.training_tokens:,}")
    print(f"[cfg] lr          = {args.lr}")
    print(f"[cfg] warmup      = {args.lr_warmup_steps} steps")
    print(f"[cfg] normalize   = {args.normalize}")
    print(f"[cfg] prepend_bos = {args.prepend_bos}")
    print(f"[cfg] batch_tok   = {args.batch_size}")
    print(f"[cfg] ctx_size    = {args.ctx_size}")
    print(f"[cfg] n_ckpts     = {args.n_checkpoints}")
    print(f"[cfg] dtype       = {args.dtype}")
    print(f"[cfg] data        = {args.data}")
    print(f"[cfg] ckpt_dir    = {args.out}")
    print()

    _patch_trainer_pbar_for_l0()
    print(f"[mon] pbar augmented: L0 + dead-feature count every 100 steps; "
          f"stdout heartbeat every {HEARTBEAT_STEPS} steps")

    # sae_lens hardcodes `load_dataset(path, split="train")` for string-typed
    # dataset_path, which fails for datasets written by `Dataset.save_to_disk`
    # (different on-disk layout). Workaround: load with `load_from_disk` and
    # pass the in-memory Dataset via `override_dataset` — the activations store
    # accepts a Dataset object directly and skips the load_dataset call.
    from datasets import load_from_disk  # noqa: E402
    print(f"[data] load_from_disk({args.data}) ...")
    dataset_obj = load_from_disk(str(data_dir))
    n_before = len(dataset_obj)
    # sae_lens validates that every row has n_tokens >= context_size and errors
    # otherwise (sae_lens 6.5 activations_store.py:294). Filter so we only keep
    # rows with enough tokens, then sae_lens reads the first ctx_size of each.
    dataset_obj = dataset_obj.filter(lambda x: x["n_tokens"] >= args.ctx_size)
    print(f"[data] loaded {n_before:,} rows; filtered to "
          f"{len(dataset_obj):,} with n_tokens ≥ {args.ctx_size} "
          f"({100 * len(dataset_obj) / n_before:.1f}% kept)")

    t0 = time.time()
    print(f"[train] starting ... ({time.strftime('%Y-%m-%d %H:%M:%S')})")
    runner = LanguageModelSAETrainingRunner(runner_cfg, override_dataset=dataset_obj)
    trained_sae = runner.run()
    elapsed = (time.time() - t0) / 3600

    final_path = Path(args.out) / "final"
    trained_sae.save_model(str(final_path))
    print(f"\n[done] trained in {elapsed:.2f} hr")
    print(f"[io] final SAE saved to {final_path}")
    print(f"\n[next] evaluate with:")
    print(f"  CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_instruct_l12_eval.py")
    print(f"       --sae-path {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
