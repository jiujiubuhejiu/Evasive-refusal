#!/usr/bin/env python3
"""Evaluate every checkpoint from one or more Gate-1 SAE training runs.

This script deliberately reuses the metric implementation in
``eval_sae_gate0_public_vs_local.py`` so the new fp32 results are directly
comparable with the public FAST and local bf16 baselines.  It evaluates the
native encoding of each saved model on the unchanged held-out UC/HQ tensor.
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

from sae_lens import TrainingSAE  # noqa: E402

from scripts.eval_sae_gate0_public_vs_local import (  # noqa: E402
    DEFAULT_META,
    DEFAULT_TEST,
    TARGET_OFFSET,
    TRAIL_K,
    evaluate_model,
    sae_metadata,
)

DEFAULT_OUT = Path("outputs/sae_gate1_trajectory.json")


def checkpoint_sample_count(path: Path) -> int:
    name = path.name
    if name.startswith("final_"):
        name = name.removeprefix("final_")
    if not name.isdigit():
        raise ValueError(f"not a checkpoint directory: {path}")
    return int(name)


def discover_checkpoints(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)
    candidates: list[Path] = []
    for path in run_dir.iterdir():
        name = path.name.removeprefix("final_")
        if path.is_dir() and name.isdigit() and (path / "cfg.json").exists():
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(f"no inference checkpoints under {run_dir}")
    return sorted(candidates, key=checkpoint_sample_count)


def target_stats(result: dict[str, Any], source: str) -> dict[str, Any]:
    return result["sources"][source]["per_offset"][TARGET_OFFSET]


def compact_row(result: dict[str, Any], samples: int) -> dict[str, Any]:
    uc_all = result["sources"]["uc_test"]["all_positions"]
    hq_all = result["sources"]["hq_test"]["all_positions"]
    uc_target = target_stats(result, "uc_test")
    hq_target = target_stats(result, "hq_test")
    return {
        "samples": samples,
        "uc_all_ev": uc_all["ev"],
        "hq_all_ev": hq_all["ev"],
        "uc_target_ev": uc_target["ev"],
        "hq_target_ev": hq_target["ev"],
        "uc_target_l0": uc_target["mean_L0"],
        "hq_target_l0": hq_target["mean_L0"],
        "uc_target_cosine": uc_target["cosine"],
        "hq_target_cosine": hq_target["cosine"],
        "target_pass": bool(
            uc_target["ev"] >= 0.5 and hq_target["ev"] >= 0.5
        ),
        "broad_pass": bool(uc_all["ev"] >= 0.7 and hq_all["ev"] >= 0.7),
    }


def monotonic(values: list[float], tolerance: float) -> bool:
    return all(
        current + tolerance >= previous
        for previous, current in zip(values, values[1:])
    )


def summarize_run(rows: list[dict[str, Any]], tolerance: float) -> dict[str, Any]:
    best = max(
        rows,
        key=lambda row: (
            min(row["uc_target_ev"], row["hq_target_ev"]),
            min(row["uc_all_ev"], row["hq_all_ev"]),
        ),
    )
    uc_curve = [row["uc_target_ev"] for row in rows]
    hq_curve = [row["hq_target_ev"] for row in rows]
    advancing = [row for row in rows if row["target_pass"] and row["broad_pass"]]
    return {
        "best_checkpoint_samples": best["samples"],
        "best_min_target_ev": min(best["uc_target_ev"], best["hq_target_ev"]),
        "target_ev_monotonic_with_tolerance": {
            "tolerance": tolerance,
            "uc_test": monotonic(uc_curve, tolerance),
            "hq_test": monotonic(hq_curve, tolerance),
        },
        "n_checkpoints_passing_target": sum(row["target_pass"] for row in rows),
        "n_checkpoints_passing_broad": sum(row["broad_pass"] for row in rows),
        "advancing_checkpoint_samples": [row["samples"] for row in advancing],
        "overall_gate": bool(advancing),
    }


def print_table(run_id: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== Gate-1 trajectory: {run_id} ===")
    print(
        "samples      UC-all   HQ-all   UC-target HQ-target "
        "UC-L0  HQ-L0  target broad"
    )
    for row in rows:
        print(
            f"{row['samples']:>10,}  {row['uc_all_ev']:+.4f}  "
            f"{row['hq_all_ev']:+.4f}    {row['uc_target_ev']:+.4f}   "
            f"{row['hq_target_ev']:+.4f}  {row['uc_target_l0']:6.1f} "
            f"{row['hq_target_l0']:6.1f}  "
            f"{'PASS' if row['target_pass'] else 'FAIL':>4}   "
            f"{'PASS' if row['broad_pass'] else 'FAIL':>4}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--monotonic-tolerance",
        type=float,
        default=0.01,
        help="Allowed EV dip between adjacent checkpoints",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    print(f"[data] loading {args.test}")
    activations = torch.load(
        args.test, map_location="cpu", weights_only=False
    ).float()
    prompt_meta = json.loads(args.meta.read_text())
    prompt_sources = [row["source"] for row in prompt_meta]
    if activations.shape != (len(prompt_meta) * TRAIL_K, 4096):
        raise ValueError(
            f"unexpected activation shape {tuple(activations.shape)} for "
            f"{len(prompt_meta)} prompts"
        )

    report: dict[str, Any] = {
        "schema_version": 1,
        "test_path": str(args.test),
        "meta_path": str(args.meta),
        "acceptance": {
            "target_ev_min_each_source": 0.5,
            "broad_trailing_ev_min_each_source": 0.7,
            "target_offset": TARGET_OFFSET,
            "target_token_id": 271,
        },
        "runs": {},
    }

    for run_dir in args.run_dirs:
        manifest_path = run_dir / "run_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        detailed: list[dict[str, Any]] = []
        compact: list[dict[str, Any]] = []
        checkpoints = discover_checkpoints(run_dir)
        print(f"[run] {run_dir.name}: {len(checkpoints)} checkpoints")

        for checkpoint in checkpoints:
            samples = checkpoint_sample_count(checkpoint)
            print(f"[load] {checkpoint}")
            sae = TrainingSAE.load_from_disk(str(checkpoint)).to(device).eval()
            metadata = sae_metadata(
                sae,
                checkpoint,
                f"{run_dir.name}@{samples}",
            )
            result = evaluate_model(
                sae,
                metadata,
                activations,
                prompt_sources,
                device=device,
                batch_size=args.batch_size,
            )
            detailed.append(result)
            compact.append(compact_row(result, samples))
            sae.to("cpu")
            del sae
            if device.type == "cuda":
                torch.cuda.empty_cache()

        print_table(run_dir.name, compact)
        report["runs"][run_dir.name] = {
            "run_dir": str(run_dir),
            "manifest": manifest,
            "trajectory": compact,
            "summary": summarize_run(compact, args.monotonic_tolerance),
            "detailed_results": detailed,
        }

    advancing = [
        run_id
        for run_id, result in report["runs"].items()
        if result["summary"]["overall_gate"]
    ]
    report["decision"] = {
        "advancing_runs": advancing,
        "any_run_passes": bool(advancing),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"\n[io] wrote {args.out}")
    print(f"[decision] advancing_runs={advancing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
