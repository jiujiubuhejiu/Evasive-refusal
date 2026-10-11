#!/usr/bin/env python3
"""Run controlled fp32 TopK-family SAE ablations on cached L12 activations.

The input tensor is the trailing-32 activation corpus extracted from
Llama-3.1-8B-Instruct ``blocks.12.hook_resid_post``.  This trainer addresses
three confounds in the original run:

* SAE parameters and optimizer state are float32 rather than bfloat16;
* UltraChat and HotpotQA are balanced in every minibatch;
* the assistant-boundary row (offset 31, token id 271) can be explicitly
  oversampled without changing the validation distribution.

The architecture switch supports a controlled comparison between BatchTopK
and per-sample fixed TopK.  Defaults implement the Gate-1 recipe documented in
``context/SURVEY.md``: 8x width, k=64, fp32, no activation normalization,
LR=1e-4, 5% warmup, and 10M activation samples.

Examples:
    # Precision control: natural endpoint frequency (1/32).
    CUDA_VISIBLE_DEVICES=1 uv run python scripts/train_sae_gate1_fp32.py \
      --architecture batchtopk --target-fraction 0.03125 \
      --run-id batchtopk_uniform_seed0

    # Objective + sampling control: fixed TopK, 50% endpoint rows.
    CUDA_VISIBLE_DEVICES=2 uv run python scripts/train_sae_gate1_fp32.py \
      --architecture topk --target-fraction 0.5 \
      --run-id topk_target50_seed0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TRAIL_K = 32
TARGET_OFFSET = 31
TARGET_TOKEN_ID = 271
D_IN = 4096

DEFAULT_DATA = Path("data/sae_train_trailing32/train.pt")
DEFAULT_META = Path("data/sae_train_trailing32/train_meta.json")
DEFAULT_OUT = Path("outputs/sae_gate1_fp32")

HEARTBEAT_STEPS = 100


def _patch_trainer_progress() -> None:
    """Add sparse-training diagnostics to SAE Lens' progress output."""
    from sae_lens.training.sae_trainer import SAETrainer, _unwrap_item

    def _patched_update_pbar(self, step_output, pbar, update_interval: int = 50):
        if self.n_training_steps % update_interval != 0:
            return
        acts = step_output.feature_acts
        l0 = (acts > 0).float().sum(-1).mean().item()
        dead = int(self.dead_neurons.sum().item())
        lr = self.optimizer.param_groups[0]["lr"]
        losses = " | ".join(
            f"{name}: {_unwrap_item(value):.6f}"
            for name, value in step_output.losses.items()
        )
        pbar.set_description(
            f"{self.n_training_steps}| L0:{l0:.1f} dead:{dead} "
            f"lr:{lr:.2e} | {losses}"
        )
        pbar.update(update_interval * self.cfg.train_batch_size_samples)
        if self.n_training_steps % HEARTBEAT_STEPS == 0:
            print(
                f"[heartbeat] step={self.n_training_steps:>6d} "
                f"L0={l0:7.2f} dead={dead:>6d} lr={lr:.3e} {losses}",
                flush=True,
            )

    SAETrainer._update_pbar = _patched_update_pbar


class _IndexPool:
    """Cycle through a row-index stratum without replacement."""

    def __init__(self, indices: torch.Tensor, seed: int) -> None:
        if indices.ndim != 1 or indices.numel() == 0:
            raise ValueError("Each sampling stratum must contain row indices")
        self.indices = indices.to(dtype=torch.long, device="cpu")
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.long)
        self.cursor = 0

    def _reshuffle(self) -> None:
        perm = torch.randperm(self.indices.numel(), generator=self.generator)
        self.order = self.indices[perm]
        self.cursor = 0

    def draw(self, n: int) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        remaining = n
        while remaining:
            if self.cursor >= self.order.numel():
                self._reshuffle()
            take = min(remaining, self.order.numel() - self.cursor)
            chunks.append(self.order[self.cursor : self.cursor + take])
            self.cursor += take
            remaining -= take
        return torch.cat(chunks)


class StratifiedRowSampler:
    """Balance source and control the fraction of endpoint activations."""

    source_names = ("uc_train", "hq_train")

    def __init__(
        self,
        prompt_meta: list[dict],
        n_rows: int,
        target_fraction: float,
        seed: int,
    ) -> None:
        if not 0.0 <= target_fraction <= 1.0:
            raise ValueError("target_fraction must be in [0, 1]")
        if n_rows != len(prompt_meta) * TRAIL_K:
            raise ValueError(
                f"activation rows {n_rows} != prompts {len(prompt_meta)} "
                f"* trailing positions {TRAIL_K}"
            )
        unknown = sorted(
            {str(row.get("source")) for row in prompt_meta}
            - set(self.source_names)
        )
        if unknown:
            raise ValueError(f"unknown prompt sources: {unknown}")

        self.target_fraction = target_fraction
        self.mix_generator = torch.Generator(device="cpu").manual_seed(seed + 99)
        prompt_bases = torch.arange(len(prompt_meta), dtype=torch.long) * TRAIL_K
        offsets = torch.arange(TRAIL_K - 1, dtype=torch.long)
        self.pools: dict[tuple[str, str], _IndexPool] = {}
        self.counts: dict[str, dict[str, int]] = {}

        for source_i, source in enumerate(self.source_names):
            prompt_ids = torch.tensor(
                [
                    i
                    for i, row in enumerate(prompt_meta)
                    if row["source"] == source
                ],
                dtype=torch.long,
            )
            bases = prompt_bases[prompt_ids]
            target_rows = bases + TARGET_OFFSET
            context_rows = (bases[:, None] + offsets[None, :]).reshape(-1)
            self.pools[(source, "target")] = _IndexPool(
                target_rows, seed + 1000 * source_i + 1
            )
            self.pools[(source, "context")] = _IndexPool(
                context_rows, seed + 1000 * source_i + 2
            )
            self.counts[source] = {
                "prompts": int(prompt_ids.numel()),
                "target_rows": int(target_rows.numel()),
                "context_rows": int(context_rows.numel()),
            }

    @staticmethod
    def _split_sources(n: int) -> tuple[int, int]:
        return n // 2, n - n // 2

    def draw(self, n: int) -> torch.Tensor:
        n_target = int(round(n * self.target_fraction))
        n_context = n - n_target
        target_counts = self._split_sources(n_target)
        context_counts = self._split_sources(n_context)
        chunks: list[torch.Tensor] = []
        for source, count in zip(self.source_names, target_counts):
            if count:
                chunks.append(self.pools[(source, "target")].draw(count))
        for source, count in zip(self.source_names, context_counts):
            if count:
                chunks.append(self.pools[(source, "context")].draw(count))
        rows = torch.cat(chunks)
        if rows.numel() != n:
            raise RuntimeError(f"sampler emitted {rows.numel()} rows, expected {n}")
        return rows[torch.randperm(n, generator=self.mix_generator)]


def make_data_provider(
    activations: torch.Tensor,
    sampler: StratifiedRowSampler,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Iterator[torch.Tensor]:
    while True:
        indices = sampler.draw(batch_size)
        yield activations[indices].to(
            device=device, dtype=dtype, non_blocking=True
        )


def approximate_geometric_median(
    points: torch.Tensor,
    *,
    steps: int,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Weiszfeld geometric median for a modest GPU-resident sample."""
    estimate = points.mean(dim=0)
    for _ in range(steps):
        distances = (points - estimate).norm(dim=1).clamp_min(epsilon)
        weights = distances.reciprocal()
        updated = (points * weights[:, None]).sum(dim=0) / weights.sum()
        scale = estimate.norm().clamp_min(1.0)
        if (updated - estimate).norm() <= epsilon * scale:
            estimate = updated
            break
        estimate = updated
    return estimate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--architecture", choices=("batchtopk", "topk"), default="topk"
    )
    parser.add_argument("--training-samples", type=int, default=10_000_000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--d-sae", type=int, default=32768)
    parser.add_argument("--k", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-end-ratio", type=float, default=0.1)
    parser.add_argument(
        "--warmup-fraction",
        type=float,
        default=0.05,
        help="Fraction of optimizer steps used for linear LR warmup",
    )
    parser.add_argument(
        "--final-decay-fraction",
        type=float,
        default=0.20,
        help="SAE Lens final linear-to-zero phase after cosine annealing",
    )
    parser.add_argument("--auxk-alpha", type=float, default=1 / 32)
    parser.add_argument(
        "--target-fraction",
        type=float,
        default=1 / TRAIL_K,
        help="Minibatch fraction drawn from offset 31/token 271",
    )
    parser.add_argument(
        "--normalize",
        choices=("none", "expected_average_only_in"),
        default="none",
    )
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="float32"
    )
    parser.add_argument("--decoder-init-norm", type=float, default=1.0)
    parser.add_argument("--median-samples", type=int, default=4096)
    parser.add_argument("--median-steps", type=int, default=20)
    parser.add_argument("--n-checkpoints", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("WANDB_DISABLED", "1")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if not args.data.exists() or not args.meta.exists():
        print(f"[err] missing data or metadata: {args.data}, {args.meta}")
        return 1
    if args.training_samples < args.batch_size:
        raise ValueError("training_samples must be at least one batch")
    if not 0.0 <= args.warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be in [0, 1)")
    if not 0.0 <= args.final_decay_fraction < 1.0:
        raise ValueError("final_decay_fraction must be in [0, 1)")
    if args.warmup_fraction + args.final_decay_fraction >= 1.0:
        raise ValueError("warmup + final decay fractions must be below 1")

    run_id = args.run_id or (
        f"{args.architecture}_target{args.target_fraction:g}_seed{args.seed}_"
        f"{time.strftime('%Y%m%d_%H%M%S')}"
    )
    run_dir = args.out / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    print(f"[data] loading {args.data} ...")
    started = time.time()
    activations = torch.load(args.data, weights_only=False, map_location="cpu")
    prompt_meta = json.loads(args.meta.read_text())
    if activations.ndim != 2 or activations.shape[1] != D_IN:
        raise ValueError(f"expected [N, {D_IN}] activations, got {activations.shape}")
    print(
        f"[data] H={tuple(activations.shape)} dtype={activations.dtype} "
        f"size={activations.nbytes / 1e9:.2f} GB loaded={time.time()-started:.1f}s"
    )

    sampler = StratifiedRowSampler(
        prompt_meta,
        activations.shape[0],
        args.target_fraction,
        args.seed,
    )
    device = torch.device("cuda")
    sae_dtype = getattr(torch, args.dtype)

    from sae_lens import BatchTopKTrainingSAEConfig, TopKTrainingSAEConfig
    from sae_lens.config import LoggingConfig, SAETrainerConfig
    from sae_lens.saes.batchtopk_sae import BatchTopKTrainingSAE
    from sae_lens.saes.topk_sae import TopKTrainingSAE
    from sae_lens.training.sae_trainer import SAETrainer

    common_sae = dict(
        d_in=D_IN,
        d_sae=args.d_sae,
        k=args.k,
        dtype=args.dtype,
        device="cuda",
        apply_b_dec_to_input=True,
        normalize_activations=args.normalize,
        decoder_init_norm=args.decoder_init_norm,
        aux_loss_coefficient=args.auxk_alpha,
    )
    if args.architecture == "batchtopk":
        sae_cfg = BatchTopKTrainingSAEConfig(
            **common_sae, topk_threshold_lr=0.01
        )
        sae = BatchTopKTrainingSAE(sae_cfg)
    else:
        sae_cfg = TopKTrainingSAEConfig(**common_sae)
        sae = TopKTrainingSAE(sae_cfg)

    if args.median_samples > 0:
        bias_sampler = StratifiedRowSampler(
            prompt_meta,
            activations.shape[0],
            args.target_fraction,
            args.seed + 100_000,
        )
        bias_rows = bias_sampler.draw(args.median_samples)
        bias_points = activations[bias_rows].to(device=device, dtype=torch.float32)
        with torch.no_grad():
            b_dec = approximate_geometric_median(
                bias_points, steps=args.median_steps
            )
            sae.b_dec.copy_(b_dec.to(dtype=sae_dtype))
        del bias_points, b_dec
        print(
            f"[init] b_dec=geometric_median sample={args.median_samples} "
            f"steps<={args.median_steps}"
        )

    total_steps = args.training_samples // args.batch_size
    warmup_steps = max(1, round(total_steps * args.warmup_fraction))
    decay_steps = round(total_steps * args.final_decay_fraction)
    trainer_cfg = SAETrainerConfig(
        n_checkpoints=args.n_checkpoints,
        checkpoint_path=str(run_dir),
        total_training_samples=args.training_samples,
        device="cuda",
        autocast=False,
        lr=args.lr,
        lr_end=args.lr * args.lr_end_ratio,
        lr_scheduler_name="cosineannealing",
        lr_warm_up_steps=warmup_steps,
        adam_beta1=0.9,
        adam_beta2=0.999,
        lr_decay_steps=decay_steps,
        n_restart_cycles=1,
        train_batch_size_samples=args.batch_size,
        dead_feature_window=1000,
        feature_sampling_window=2000,
        logger=LoggingConfig(log_to_wandb=False),
    )

    manifest = {
        "schema_version": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "starting",
        "architecture": args.architecture,
        "hook": "blocks.12.hook_resid_post",
        "target": {"offset": TARGET_OFFSET, "token_id": TARGET_TOKEN_ID},
        "data": str(args.data),
        "meta": str(args.meta),
        "data_shape": list(activations.shape),
        "strata": sampler.counts,
        "config": {
            "training_samples": args.training_samples,
            "batch_size": args.batch_size,
            "total_steps_floor": total_steps,
            "d_in": D_IN,
            "d_sae": args.d_sae,
            "k": args.k,
            "dtype": args.dtype,
            "lr": args.lr,
            "lr_end": args.lr * args.lr_end_ratio,
            "warmup_steps": warmup_steps,
            "final_decay_steps": decay_steps,
            "auxk_alpha": args.auxk_alpha,
            "target_fraction": args.target_fraction,
            "source_fraction": {"uc_train": 0.5, "hq_train": 0.5},
            "normalize_activations": args.normalize,
            "apply_b_dec_to_input": True,
            "decoder_init_norm": args.decoder_init_norm,
            "b_dec_init": "geometric_median",
            "median_samples": args.median_samples,
            "median_steps": args.median_steps,
            "seed": args.seed,
        },
    }
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print("[cfg] -- SAE GATE 1 --")
    print(f"[cfg] architecture      = {args.architecture}")
    print(f"[cfg] d_sae / k         = {args.d_sae} / {args.k}")
    print(f"[cfg] dtype / autocast  = {args.dtype} / False")
    print(f"[cfg] target_fraction   = {args.target_fraction:.6f}")
    print("[cfg] source_fraction   = UC 0.5 / HQ 0.5")
    print(f"[cfg] normalize         = {args.normalize}")
    print(f"[cfg] samples / batch   = {args.training_samples:,} / {args.batch_size}")
    print(f"[cfg] steps             = {total_steps:,}")
    print(
        f"[cfg] lr                = {args.lr:.3e}; cosine end "
        f"{args.lr * args.lr_end_ratio:.3e}; final linear-to-zero"
    )
    print(f"[cfg] warmup / decay    = {warmup_steps} / {decay_steps} steps")
    print(f"[cfg] decoder init norm = {args.decoder_init_norm}")
    print(f"[cfg] run_dir           = {run_dir}")

    provider = make_data_provider(
        activations, sampler, args.batch_size, device, sae_dtype
    )
    _patch_trainer_progress()
    trainer = SAETrainer(
        cfg=trainer_cfg,
        sae=sae,
        data_provider=provider,
        evaluator=None,
        save_checkpoint_fn=None,
    )

    train_started = time.time()
    print(f"[train] starting at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    try:
        trained_sae = trainer.fit()
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["elapsed_minutes"] = (time.time() - train_started) / 60
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        raise

    elapsed_minutes = (time.time() - train_started) / 60
    training_model_path = run_dir / "training_model"
    trained_sae.save_model(str(training_model_path))
    final_paths = sorted(str(path) for path in run_dir.glob("final_*"))
    manifest["status"] = "completed"
    manifest["elapsed_minutes"] = elapsed_minutes
    manifest["final_inference_paths"] = final_paths
    manifest["training_model_path"] = str(training_model_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"[done] elapsed={elapsed_minutes:.2f} min")
    print(f"[io] manifest={manifest_path}")
    print(f"[io] final inference checkpoints={final_paths}")
    print(f"[io] training model={training_model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
