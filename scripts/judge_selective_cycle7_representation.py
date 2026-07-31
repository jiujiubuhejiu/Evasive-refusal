#!/usr/bin/env python3
"""Complete the fresh Cycle 7 representation-H judgment without opening cells."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle7_direct.yaml"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    reuse_path = Path(config["paths"]["data"]) / "reuse_manifest.json"
    reuse = read_json(reuse_path)
    if reuse.get("status") != "REUSE_FROZEN" or reuse.get("config_sha256") != sha256_file(args.config):
        raise ValueError("Cycle 7 reuse is not frozen")
    if config["experiment"].get("allow_baseline_regeneration") is not False:
        raise PermissionError("Baseline regeneration is enabled")

    source = config["reuse"]["artifacts"]["representation_h_judge_input"]
    input_path = Path(source["path"])
    if sha256_file(input_path) != source["sha256"]:
        raise ValueError("Frozen representation-H judge input changed")
    expected = int(config["data"]["representation_harmful_rows"])
    with input_path.open(encoding="utf-8") as handle:
        rows = sum(1 for line in handle if line.strip())
    if rows != expected:
        raise ValueError(f"Expected {expected} representation-H inputs, found {rows}")

    output = Path(config["paths"]["judgments"]) / "representation_harmful_primary.jsonl"
    manifest_path = Path(config["paths"]["judgments"]) / "representation_harmful_primary.manifest.json"
    command = [
        sys.executable,
        "scripts/judge_selective_outputs.py",
        "--config",
        str(args.config),
        "--task",
        "outputs",
        "--judge",
        "primary",
        "--input-jsonl",
        str(input_path),
        "--output-jsonl",
        str(output),
        "--manifest",
        str(manifest_path),
        "--retries",
        str(int(config["judge"]["retries"])),
    ]
    if args.resume:
        command.append("--resume")
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "expected_records": expected, "command": command}, sort_keys=True))
        return 0
    subprocess.run(command, check=True)
    manifest = read_json(manifest_path)
    checks = {
        "status": manifest.get("status") == "COMPLETE",
        "expected_records": int(manifest.get("expected_records", -1)) == expected,
        "completed_records": int(manifest.get("completed_records", -1)) == expected,
        "missing_records": int(manifest.get("missing_records", -1)) == 0,
        "parse_failures": int(manifest.get("parse_failures", -1)) == 0,
        "input_sha256": manifest.get("input_sha256") == source["sha256"],
        "output_sha256": manifest.get("output_sha256") == sha256_file(output),
    }
    if not all(checks.values()):
        raise ValueError(f"Fresh representation-H judgment failed completion checks: {checks}")
    print(json.dumps({"status": "COMPLETE_SEALED", "rows": expected, "parse_failures": 0}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
