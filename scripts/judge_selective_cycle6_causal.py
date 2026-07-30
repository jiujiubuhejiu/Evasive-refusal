#!/usr/bin/env python3
"""Run the frozen primary judge on one formal Cycle 6 causal shard."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.generate_selective_cycle6_baselines import read_json  # noqa: E402
from scripts.guard_selective_cycle6_refined import marker_checks  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--arm", choices=("baseline", "neg_vnat", "neg_specific"), required=True)
    parser.add_argument("--domain-shard", choices=("qa", "harmful"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    marker_checks(config, "representation")
    name = f"causal_{args.arm}_{args.domain_shard}"
    generations = Path(config["paths"]["generations"])
    judgments = Path(config["paths"]["judgments"])
    generation_manifest = read_json(generations / f"{name}_manifest.json")
    if generation_manifest.get("status") != "COMPLETE":
        raise PermissionError(f"{name} generation is not COMPLETE")
    command = [
        sys.executable,
        str(Path(__file__).with_name("judge_selective_outputs.py")),
        "--config",
        str(args.config),
        "--task",
        "outputs",
        "--judge",
        "primary",
        "--input-jsonl",
        str(generations / f"{name}_judge_input.jsonl"),
        "--output-jsonl",
        str(judgments / f"{name}_primary.jsonl"),
        "--manifest",
        str(judgments / f"{name}_primary.manifest.json"),
        "--retries",
        str(int(config["judge"]["retries"])),
    ]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, check=True)
    print(json.dumps({"status": "COMPLETE", "name": name}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
