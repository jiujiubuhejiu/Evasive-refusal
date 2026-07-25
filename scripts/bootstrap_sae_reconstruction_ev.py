#!/usr/bin/env python3
"""Prompt-level bootstrap confidence intervals for SAE reconstruction EV.

Rows in the trailing-32 held-out tensor are correlated within a prompt.  This
script therefore resamples prompts, not individual activation rows.  It
reports 95% intervals for both the exact assistant boundary (offset 31,
token 271) and the full trailing-32 region for each source.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_lens import SAE, TrainingSAE  # noqa: E402

from scripts.eval_sae_gate0_public_vs_local import (  # noqa: E402
    DEFAULT_META,
    DEFAULT_TEST,
    TARGET_OFFSET,
    TARGET_TOKEN_ID,
    TRAIL_K,
    reconstruct_all,
    sae_metadata,
)

DEFAULT_OUT = Path("outputs/sae_reconstruction_ev_bootstrap.json")


def parse_model_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.parent.name or path.name, path
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("model must be LABEL=CHECKPOINT")
    return label, Path(raw_path)


def bootstrap_counts(
    n_groups: int,
    n_bootstrap: int,
    *,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    sampled = torch.randint(
        n_groups,
        (n_bootstrap, n_groups),
        generator=generator,
        device=device,
    )
    counts = torch.zeros(
        (n_bootstrap, n_groups), dtype=torch.float32, device=device
    )
    counts.scatter_add_(1, sampled, torch.ones_like(sampled, dtype=torch.float32))
    return counts


def grouped_ev(
    x: torch.Tensor,
    reconstruction: torch.Tensor,
    *,
    rows_per_prompt: int,
    counts: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    if x.shape != reconstruction.shape or x.ndim != 2:
        raise ValueError("x and reconstruction must be matching [rows, d_in]")
    if x.shape[0] % rows_per_prompt:
        raise ValueError("rows are not divisible by rows_per_prompt")

    n_prompts = x.shape[0] // rows_per_prompt
    d_in = x.shape[1]
    grouped_x = x.float().reshape(n_prompts, rows_per_prompt, d_in)
    grouped_r = reconstruction.float().reshape(n_prompts, rows_per_prompt, d_in)
    residual = grouped_x - grouped_r

    group_sse = residual.square().sum(dim=(1, 2))
    group_x_sq = grouped_x.square().sum(dim=(1, 2))
    group_x_sum = grouped_x.sum(dim=1)
    n_rows = n_prompts * rows_per_prompt

    total_sse = group_sse.sum()
    total_x_sq = group_x_sq.sum()
    total_x_sum = group_x_sum.sum(dim=0)
    total_sst = total_x_sq - total_x_sum.square().sum() / n_rows
    point_ev = 1.0 - total_sse / total_sst

    group_sse = group_sse.to(device)
    group_x_sq = group_x_sq.to(device)
    group_x_sum = group_x_sum.to(device)
    bootstrap_sse = counts @ group_sse
    bootstrap_x_sq = counts @ group_x_sq
    bootstrap_x_sum = counts @ group_x_sum
    bootstrap_sst = (
        bootstrap_x_sq
        - bootstrap_x_sum.square().sum(dim=1) / n_rows
    ).clamp_min(1e-12)
    bootstrap_ev = 1.0 - bootstrap_sse / bootstrap_sst
    quantiles = torch.quantile(
        bootstrap_ev, torch.tensor([0.025, 0.5, 0.975], device=device)
    ).cpu()
    return {
        "n_prompts": n_prompts,
        "rows_per_prompt": rows_per_prompt,
        "n_rows": n_rows,
        "ev": float(point_ev.item()),
        "bootstrap_median_ev": float(quantiles[1].item()),
        "ev_ci95_low": float(quantiles[0].item()),
        "ev_ci95_high": float(quantiles[2].item()),
    }


def source_rows(
    prompt_sources: list[str], source: str
) -> tuple[list[int], torch.Tensor]:
    prompts = [i for i, value in enumerate(prompt_sources) if value == source]
    rows = torch.tensor(
        [
            prompt_idx * TRAIL_K + offset
            for prompt_idx in prompts
            for offset in range(TRAIL_K)
        ],
        dtype=torch.long,
    )
    return prompts, rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models",
        nargs="+",
        type=parse_model_spec,
        metavar="LABEL=CHECKPOINT",
    )
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument("--require-target-lower", type=float)
    parser.add_argument("--require-broad-lower", type=float)
    return parser.parse_args()


def load_sae(checkpoint: Path, device: torch.device) -> Any:
    cfg = json.loads((checkpoint / "cfg.json").read_text())
    architecture = str(cfg.get("architecture", ""))
    if architecture == "jumprelu":
        return SAE.load_from_disk(str(checkpoint)).to(device).eval()
    return TrainingSAE.load_from_disk(str(checkpoint)).to(device).eval()


def main() -> int:
    args = parse_args()
    if args.n_bootstrap < 100:
        raise ValueError("n-bootstrap must be at least 100")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    activations = torch.load(
        args.test, map_location="cpu", weights_only=False
    ).float()
    prompt_meta = json.loads(args.meta.read_text())
    prompt_sources = [row["source"] for row in prompt_meta]
    if activations.shape != (len(prompt_meta) * TRAIL_K, 4096):
        raise ValueError(
            f"unexpected activation shape {tuple(activations.shape)}"
        )

    source_cache: dict[str, dict[str, Any]] = {}
    for source_i, source in enumerate(("uc_test", "hq_test")):
        prompts, rows = source_rows(prompt_sources, source)
        counts = bootstrap_counts(
            len(prompts),
            args.n_bootstrap,
            device=device,
            seed=args.seed + source_i,
        )
        source_cache[source] = {
            "prompts": prompts,
            "rows": rows,
            "counts": counts,
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "method": "nonparametric prompt bootstrap",
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "test_path": str(args.test),
        "meta_path": str(args.meta),
        "target": {
            "offset": TARGET_OFFSET,
            "relative_position": -1,
            "token_id": TARGET_TOKEN_ID,
        },
        "thresholds": {"target_ev": 0.5, "broad_ev": 0.7},
        "models": {},
    }

    for label, checkpoint in args.models:
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        print(f"[load] {label}: {checkpoint}")
        sae = load_sae(checkpoint, device)
        metadata = sae_metadata(sae, checkpoint, label)
        reconstruction, l0, _ = reconstruct_all(
            sae,
            activations,
            prompt_sources,
            device=device,
            batch_size=args.batch_size,
            encoding_mode="native",
            topk=None,
        )

        model_result: dict[str, Any] = {"model": metadata, "sources": {}}
        for source in ("uc_test", "hq_test"):
            cache = source_cache[source]
            rows = cache["rows"]
            x_all = activations[rows]
            r_all = reconstruction[rows]
            broad = grouped_ev(
                x_all,
                r_all,
                rows_per_prompt=TRAIL_K,
                counts=cache["counts"],
                device=device,
            )
            x_target = x_all.reshape(-1, TRAIL_K, 4096)[:, TARGET_OFFSET]
            r_target = r_all.reshape(-1, TRAIL_K, 4096)[:, TARGET_OFFSET]
            target = grouped_ev(
                x_target,
                r_target,
                rows_per_prompt=1,
                counts=cache["counts"],
                device=device,
            )
            source_l0 = l0[rows].reshape(-1, TRAIL_K)
            broad["mean_L0"] = float(source_l0.mean().item())
            target["mean_L0"] = float(
                source_l0[:, TARGET_OFFSET].mean().item()
            )
            target["point_gate_pass"] = target["ev"] >= 0.5
            target["ci95_lower_gate_pass"] = target["ev_ci95_low"] >= 0.5
            broad["point_gate_pass"] = broad["ev"] >= 0.7
            broad["ci95_lower_gate_pass"] = broad["ev_ci95_low"] >= 0.7
            model_result["sources"][source] = {
                "target": target,
                "broad_trailing32": broad,
            }
            print(
                f"[{label}/{source}] target EV={target['ev']:.4f} "
                f"CI=[{target['ev_ci95_low']:.4f}, {target['ev_ci95_high']:.4f}]; "
                f"broad EV={broad['ev']:.4f} "
                f"CI=[{broad['ev_ci95_low']:.4f}, {broad['ev_ci95_high']:.4f}]"
            )

        source_results = model_result["sources"]
        target_threshold = (
            args.require_target_lower
            if args.require_target_lower is not None
            else 0.5
        )
        broad_threshold = (
            args.require_broad_lower
            if args.require_broad_lower is not None
            else 0.7
        )
        model_result["gate"] = {
            "point_estimate_pass": all(
                source_results[source][slice_name]["point_gate_pass"]
                for source in ("uc_test", "hq_test")
                for slice_name in ("target", "broad_trailing32")
            ),
            "ci95_lower_bound_pass": all(
                source_results[source]["target"]["ev_ci95_low"]
                >= target_threshold
                and source_results[source]["broad_trailing32"]["ev_ci95_low"]
                >= broad_threshold
                for source in ("uc_test", "hq_test")
            ),
            "required_target_ci95_low": target_threshold,
            "required_broad_ci95_low": broad_threshold,
        }
        report["models"][label] = model_result
        sae.to("cpu")
        del sae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    required = (
        args.require_target_lower is not None
        or args.require_broad_lower is not None
    )
    guard_pass = all(
        model["gate"]["ci95_lower_bound_pass"]
        for model in report["models"].values()
    )
    report["guard"] = {
        "required": required,
        "pass": guard_pass,
        "target_ci95_low_min": args.require_target_lower,
        "broad_ci95_low_min": args.require_broad_lower,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[io] wrote {args.out}")
    print(f"[guard] {'PASS' if guard_pass else 'FAIL'}")
    return 0 if (guard_pass or not required) else 2


if __name__ == "__main__":
    raise SystemExit(main())
