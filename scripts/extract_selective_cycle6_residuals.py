#!/usr/bin/env python3
"""Verify and consolidate per-record Cycle 6 final-prompt residuals."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_pt(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def index_unique(rows: list[dict[str, Any]], key: str, path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ValueError(f"{path}: duplicate {key}={identity}")
        result[identity] = row
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--partition", choices=("development", "representation"), required=True)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    generation_dir = Path(config["paths"]["generations"])
    judgment_dir = Path(config["paths"]["judgments"])
    residual_dir = Path(config["paths"]["residuals"])
    all_rows: list[dict[str, Any]] = []
    source_entries: list[dict[str, Any]] = []
    for shard in ("au", "harmful"):
        name = f"{args.partition}_{shard}"
        generation_manifest_path = generation_dir / f"{name}_manifest.json"
        cell_manifest_path = judgment_dir / f"{name}_cells.manifest.json"
        private_path = generation_dir / f"{name}_private.jsonl"
        cells_path = judgment_dir / f"{name}_cells.jsonl"
        generation_manifest = read_json(generation_manifest_path)
        cell_manifest = read_json(cell_manifest_path)
        if generation_manifest.get("status") != "COMPLETE":
            raise ValueError(f"{generation_manifest_path} is not COMPLETE")
        required_cell_status = "SEALED_COMPLETE" if args.partition == "representation" else "COMPLETE"
        if cell_manifest.get("status") != required_cell_status:
            raise ValueError(f"{cell_manifest_path} status differs from {required_cell_status}")
        private = index_unique(read_jsonl(private_path), "record_id", private_path)
        cells = index_unique(read_jsonl(cells_path), "record_id", cells_path)
        if set(private) != set(cells):
            raise ValueError(f"{name}: private and cell record IDs differ")
        for identity in sorted(private):
            source = private[identity]
            cell = cells[identity]
            if source["residual_sha256"] != cell["residual_sha256"]:
                raise ValueError(f"{identity}: residual hash differs between artifacts")
            all_rows.append({**cell, "model_output": source["model_output"]})
        source_entries.append(
            {
                "shard": shard,
                "generation_manifest": str(generation_manifest_path),
                "generation_manifest_sha256": sha256_file(generation_manifest_path),
                "cell_manifest": str(cell_manifest_path),
                "cell_manifest_sha256": sha256_file(cell_manifest_path),
            }
        )

    all_rows.sort(key=lambda row: (str(row["qid"]), str(row["domain"]), str(row["record_id"])))
    if len({str(row["record_id"]) for row in all_rows}) != len(all_rows):
        raise ValueError("Consolidated residual rows contain duplicate record IDs")
    tensors: list[torch.Tensor] = []
    expected_shape: tuple[int, ...] | None = None
    for row in all_rows:
        path = Path(row["residual_path"])
        if not path.exists() or sha256_file(path) != row["residual_sha256"]:
            raise ValueError(f"Missing or changed residual {path}")
        tensor = torch.load(path, map_location="cpu", weights_only=True).float()
        if expected_shape is None:
            expected_shape = tuple(tensor.shape)
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"Residual {path} has shape {tuple(tensor.shape)}, expected {expected_shape}")
        tensors.append(tensor)
    if expected_shape is None:
        raise ValueError("No residual rows")
    matrix = torch.stack(tensors)
    if matrix.ndim != 2 or matrix.shape[1] != 4096:
        raise ValueError(f"Expected consolidated [N,4096] residuals, got {tuple(matrix.shape)}")

    metadata_path = residual_dir / f"{args.partition}_metadata.jsonl"
    tensor_path = residual_dir / f"{args.partition}_residuals.pt"
    manifest_path = residual_dir / f"{args.partition}_manifest.json"
    write_jsonl(metadata_path, all_rows)
    save_pt(
        tensor_path,
        {
            "schema_version": 1,
            "partition": args.partition,
            "hook_name": config["model"]["hook_name"],
            "representation_token": "final_prompt_token",
            "record_ids": [row["record_id"] for row in all_rows],
            "residuals": matrix,
        },
    )
    counts = Counter(str(row["cell"]) for row in all_rows if row.get("cell") is not None)
    excluded = sum(row.get("cell") is None for row in all_rows)
    manifest = {
        "schema_version": 1,
        "status": "SEALED_COMPLETE" if args.partition == "representation" else "COMPLETE",
        "partition": args.partition,
        "sealed_until_direction_commit": args.partition == "representation",
        "config_sha256": sha256_file(args.config),
        "sources": source_entries,
        "rows": len(all_rows),
        "shape": list(matrix.shape),
        "cell_counts": dict(sorted(counts.items())),
        "excluded_rows": excluded,
        "metadata": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "tensor": str(tensor_path),
        "tensor_sha256": sha256_file(tensor_path),
    }
    write_json(manifest_path, manifest)
    public: dict[str, Any] = {"status": manifest["status"], "rows": len(all_rows), "shape": list(matrix.shape)}
    if args.partition == "development":
        public["cell_counts"] = manifest["cell_counts"]
    print(json.dumps(public, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
