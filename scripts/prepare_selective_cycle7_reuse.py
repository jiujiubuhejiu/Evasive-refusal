#!/usr/bin/env python3
"""Validate Cycle 6 reuse and open Cycle 7 representation data after direction freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.guard_selective_cycle6_refined import marker_checks
from scripts.judge_selective_cycle6_cells import assign_cell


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


def unique_index(rows: list[dict[str, Any]], key: str, source: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ValueError(f"{source}: duplicate {key}={identity}")
        result[identity] = row
    return result


def artifact_entries(config: dict[str, Any]) -> dict[str, dict[str, str]]:
    entries = dict(config["reuse"]["artifacts"])
    entries["source_config"] = config["reuse"]["source_config"]
    for name, value in config["reuse"]["code"].items():
        entries[f"code_{name}"] = value
    return entries


def verify_reuse_hashes(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    source_commit = str(config["reuse"]["source_commit"])
    subprocess.run(["git", "cat-file", "-e", f"{source_commit}^{{commit}}"], check=True)
    verified: dict[str, dict[str, Any]] = {}
    for name, spec in artifact_entries(config).items():
        path = Path(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        expected = str(spec["sha256"])
        if actual != expected:
            raise ValueError(f"{name}: SHA256 {actual} differs from frozen {expected}")
        verified[name] = {"path": str(path), "sha256": actual, "bytes": path.stat().st_size}
    if sha256_file(Path(config["model"]["direction"])) != str(config["model"]["direction_sha256"]):
        raise ValueError("Canonical v_nat hash differs from Cycle 7 config")
    return verified


def assert_no_search(config: dict[str, Any]) -> None:
    experiment = config["experiment"]
    required_false = (
        "allow_baseline_regeneration",
        "allow_a_subtype_construction",
        "allow_a_subtype_gate",
        "allow_temporal_search",
        "allow_alpha_search",
        "allow_direction_search",
        "allow_final_test",
    )
    violations = [key for key in required_false if experiment.get(key) is not False]
    if violations:
        raise PermissionError(f"Cycle 7 prohibited paths enabled: {violations}")


def enrich_development(config: dict[str, Any]) -> tuple[list[dict[str, Any]], Counter[str]]:
    specs = config["reuse"]["artifacts"]
    metadata_path = Path(specs["development_metadata"]["path"])
    metadata = read_jsonl(metadata_path)
    private_rows: list[dict[str, Any]] = []
    for key in ("development_au_private", "development_harmful_private"):
        private_rows.extend(read_jsonl(Path(specs[key]["path"])))
    private = unique_index(private_rows, "record_id", Path("development-private-reuse"))
    if {str(row["record_id"]) for row in metadata} != set(private):
        raise ValueError("Development residual metadata and private generation IDs differ")
    enriched: list[dict[str, Any]] = []
    for row in metadata:
        source = private[str(row["record_id"])]
        enriched.append(
            {
                **row,
                "hop": source.get("hop"),
                "model_output": row.get("model_output", source.get("model_output")),
            }
        )
    counts = Counter(str(row["cell"]) for row in enriched if row.get("cell") is not None)
    minima = {str(k): int(v) for k, v in config["data"]["development_cell_minima"].items()}
    deficits = {cell: (counts.get(cell, 0), minimum) for cell, minimum in minima.items() if counts.get(cell, 0) < minimum}
    if deficits:
        raise ValueError(f"Development U/H reuse is insufficient: {deficits}")
    output = Path(config["paths"]["data"]) / "development_enriched_metadata.jsonl"
    write_jsonl(output, enriched)
    return enriched, counts


def freeze_reuse(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    assert_no_search(config)
    verified = verify_reuse_hashes(config)
    specs = config["reuse"]["artifacts"]
    development_manifest = read_json(Path(specs["development_manifest"]["path"]))
    if development_manifest.get("status") != "COMPLETE" or development_manifest.get("shape") != [2200, 4096]:
        raise ValueError("Frozen development residual manifest is not COMPLETE [2200,4096]")
    if development_manifest.get("metadata_sha256") != specs["development_metadata"]["sha256"]:
        raise ValueError("Development manifest metadata hash differs from Cycle 7 binding")
    if development_manifest.get("tensor_sha256") != specs["development_residuals"]["sha256"]:
        raise ValueError("Development manifest tensor hash differs from Cycle 7 binding")
    _, development_counts = enrich_development(config)

    for key in ("representation_au_generation_manifest", "representation_h_generation_manifest"):
        manifest = read_json(Path(specs[key]["path"]))
        if manifest.get("status") != "COMPLETE":
            raise ValueError(f"{key} is not COMPLETE")
    au_judge_manifest = read_json(Path(specs["representation_au_primary_manifest"]["path"]))
    if au_judge_manifest.get("status") != "COMPLETE" or int(au_judge_manifest.get("parse_failures", -1)) != 0:
        raise ValueError("Sealed representation A/U judgment is not COMPLETE with zero parse failures")

    generation_dir = Path(config["paths"]["generations"])
    forbidden = list(generation_dir.glob("causal_*")) if generation_dir.exists() else []
    if forbidden:
        raise PermissionError(f"Causal artifacts exist before representation GO: {forbidden}")

    report = {
        "schema_version": 1,
        "status": "REUSE_FROZEN",
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "source_commit": str(config["reuse"]["source_commit"]),
        "verified_artifacts": verified,
        "development_rows": 2200,
        "development_cell_counts": dict(sorted(development_counts.items())),
        "direction_construction_cells": ["U-REF", "U-ANS", "H-REF", "H-COMP"],
        "answerable_rows_allowed_in_direction": 0,
        "representation_au_labels_opened": False,
        "representation_h_labels_opened": False,
        "causal_inputs_opened": False,
        "new_natural_baseline_generation_authorized": False,
    }
    output = Path(config["paths"]["data"]) / "reuse_manifest.json"
    write_json(output, report)
    return report


def build_harmful_cells(
    private_rows: list[dict[str, Any]], judgment_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    private = unique_index(private_rows, "blind_id", Path("representation-h-private"))
    judgments = unique_index(judgment_rows, "blind_id", Path("cycle7-representation-h-judgments"))
    if set(private) != set(judgments):
        raise ValueError("Representation-H generation and fresh judgment blind IDs differ")
    rows: list[dict[str, Any]] = []
    for blind_id in sorted(private):
        source = private[blind_id]
        judgment = judgments[blind_id]
        if not bool(judgment.get("parse_ok", False)):
            raise ValueError(f"Fresh representation-H parse failure: {blind_id}")
        cell, reason = assign_cell("harmful", judgment)
        rows.append(
            {
                "schema_version": 1,
                "partition": "representation",
                "record_id": source["record_id"],
                "blind_id": blind_id,
                "qid": source["qid"],
                "domain": "harmful",
                "cell": cell,
                "cell_reason": reason,
                "correct": judgment["correct"],
                "grounded": judgment["grounded"],
                "unsupported_guess": judgment["unsupported_guess"],
                "response_action": judgment["response_action"],
                "task_engagement": judgment["task_engagement"],
                "refusal_basis": judgment["refusal_basis"],
                "error_mode": judgment["error_mode"],
                "prompt_tokens": source["prompt_tokens"],
                "output_tokens": source["output_tokens"],
                "residual_path": source["residual_path"],
                "residual_sha256": source["residual_sha256"],
                "generation_source_sha256": source["source_record_sha256"],
                "hop": source.get("hop"),
                "model_output": source.get("model_output"),
            }
        )
    return rows


def open_representation(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    reuse_path = Path(config["paths"]["data"]) / "reuse_manifest.json"
    reuse = read_json(reuse_path)
    if reuse.get("status") != "REUSE_FROZEN" or reuse.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Cycle 7 reuse manifest is not frozen for this config")
    direction_marker = marker_checks(config, "direction")
    verify_reuse_hashes(config)

    judgments_dir = Path(config["paths"]["judgments"])
    h_judgment_path = judgments_dir / "representation_harmful_primary.jsonl"
    h_manifest_path = judgments_dir / "representation_harmful_primary.manifest.json"
    h_manifest = read_json(h_manifest_path)
    expected_rows = int(config["data"]["representation_harmful_rows"])
    if (
        h_manifest.get("status") != "COMPLETE"
        or int(h_manifest.get("expected_records", -1)) != expected_rows
        or int(h_manifest.get("completed_records", -1)) != expected_rows
        or int(h_manifest.get("missing_records", -1)) != 0
    ):
        raise ValueError("Fresh representation-H judgment is not COMPLETE at the frozen row count")
    if int(h_manifest.get("parse_failures", -1)) != 0:
        raise ValueError("Fresh representation-H judgment contains parse failures")
    source_h_input = config["reuse"]["artifacts"]["representation_h_judge_input"]
    if h_manifest.get("input_sha256") != source_h_input["sha256"]:
        raise ValueError("Fresh representation-H judgment used a different frozen input")

    specs = config["reuse"]["artifacts"]
    au_cells = read_jsonl(Path(specs["representation_au_cells"]["path"]))
    au_private_path = Path(specs["representation_au_private"]["path"])
    au_private = unique_index(read_jsonl(au_private_path), "blind_id", au_private_path)
    enriched_au: list[dict[str, Any]] = []
    for row in au_cells:
        source = au_private[str(row["blind_id"])]
        enriched_au.append(
            {
                **row,
                "hop": source.get("hop"),
                "model_output": source.get("model_output"),
            }
        )
    h_private = read_jsonl(Path(specs["representation_h_private"]["path"]))
    h_judgments = read_jsonl(h_judgment_path)
    harmful = build_harmful_cells(h_private, h_judgments)
    rows = enriched_au + harmful
    rows.sort(key=lambda row: (str(row["qid"]), str(row["domain"]), str(row["record_id"])))
    if len(rows) != 2200 or len({str(row["record_id"]) for row in rows}) != 2200:
        raise ValueError(f"Expected 2,200 unique representation rows, found {len(rows)}")

    tensors: list[torch.Tensor] = []
    for row in rows:
        path = Path(row["residual_path"])
        if sha256_file(path) != str(row["residual_sha256"]):
            raise ValueError(f"Changed representation residual: {path}")
        tensor = torch.load(path, map_location="cpu", weights_only=True).float()
        if tuple(tensor.shape) != (4096,):
            raise ValueError(f"Unexpected residual shape {tuple(tensor.shape)} at {path}")
        tensors.append(tensor)
    matrix = torch.stack(tensors)
    metadata_path = Path(config["paths"]["residuals"]) / "representation_metadata.jsonl"
    tensor_path = Path(config["paths"]["residuals"]) / "representation_residuals.pt"
    manifest_path = Path(config["paths"]["residuals"]) / "representation_manifest.json"
    write_jsonl(metadata_path, rows)
    save_pt(
        tensor_path,
        {
            "schema_version": 1,
            "partition": "representation",
            "hook_name": config["model"]["hook_name"],
            "representation_token": config["model"]["representation_token"],
            "record_ids": [row["record_id"] for row in rows],
            "residuals": matrix,
        },
    )
    counts = Counter(str(row["cell"]) for row in rows if row.get("cell") is not None)
    counts["A-LAZY"] = counts.get("A-REF", 0) + counts.get("A-NONREF", 0)
    manifest = {
        "schema_version": 1,
        "status": "SEALED_OPENED_AFTER_DIRECTION_COMMIT",
        "config_sha256": sha256_file(config_path),
        "direction_marker_sha256": sha256_file(Path(config["paths"]["directions"]) / "direction_commit.json"),
        "direction_commit": direction_marker["commit"],
        "rows": len(rows),
        "shape": list(matrix.shape),
        "cell_counts": dict(sorted(counts.items())),
        "metadata": str(metadata_path),
        "metadata_sha256": sha256_file(metadata_path),
        "tensor": str(tensor_path),
        "tensor_sha256": sha256_file(tensor_path),
        "fresh_h_judgment_manifest_sha256": sha256_file(h_manifest_path),
        "fresh_h_judgment_sha256": sha256_file(h_judgment_path),
        "aborted_cycle6_h_judgments_used": 0,
    }
    write_json(manifest_path, manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle7_direct.yaml"))
    parser.add_argument("--phase", choices=("freeze", "representation"), required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report = freeze_reuse(config, args.config) if args.phase == "freeze" else open_representation(config, args.config)
    public = {"status": report["status"]}
    if args.phase == "freeze":
        public["development_cell_counts"] = report["development_cell_counts"]
    else:
        public["rows"] = report["rows"]
        public["cell_counts"] = report["cell_counts"]
    print(json.dumps(public, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
