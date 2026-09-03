#!/usr/bin/env python3
"""Offline recovery of candidate-count overflow as mandatory human-risk rows.

This script never truncates, selects, reorders, or regenerates a candidate.  It
admits a failed batch only when the earliest raw attempt satisfies every frozen
schema rule except the 7-candidate cap.  Every overflowing target is marked for
mandatory human adjudication downstream.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cycle10_h14_llm_stage0_common import (
    canonical_json,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    validate_annotation,
    write_json_atomic,
    write_jsonl_atomic,
)


def recover(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    annotation_dir = Path(config["paths"]["annotations"])
    input_dir = Path(config["paths"]["input"])
    original_manifest_path = annotation_dir / "annotation_manifest.json"
    original_output_path = annotation_dir / "candidate_annotations.jsonl"
    original_manifest = read_json(original_manifest_path)
    if original_manifest.get("status") != "ANNOTATIONS_NEED_SCHEMA_REVIEW":
        raise PermissionError("Recovery requires a sealed NEED_SCHEMA_REVIEW run")
    if original_manifest.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Original annotation/config binding mismatch")
    if sha256_file(original_output_path) != original_manifest.get("output_sha256"):
        raise ValueError("Original annotation output hash mismatch")
    batches = read_jsonl(input_dir / "annotation_batches_blind.jsonl")
    batch_by_id = {str(row["batch_id"]): row for row in batches}
    rows = read_jsonl(original_output_path)
    if len(rows) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Original annotation run is not complete")
    observed_batch_ids = [str(row["batch_id"]) for row in rows]
    if len(set(observed_batch_ids)) != len(observed_batch_ids):
        raise ValueError("Original annotation output contains duplicate batches")
    if set(observed_batch_ids) != set(batch_by_id):
        raise ValueError("Original annotation output batch set is incomplete")

    recovered_rows: list[dict[str, Any]] = []
    recovered_batches: list[str] = []
    recovered_targets: dict[str, int] = {}
    for row in rows:
        batch_id = str(row["batch_id"])
        expected = list(batch_by_id[batch_id]["targets"])
        if row.get("status") == "SCHEMA_VALID":
            annotation = validate_annotation(row["annotation"], expected)
            recovered_rows.append(
                {
                    "schema_version": 1,
                    "batch_id": batch_id,
                    "status": "SCHEMA_VALID",
                    "annotation": annotation,
                    "source_attempt": next(
                        index for index, attempt in enumerate(row["attempts"])
                        if attempt.get("schema_error") is None
                    ),
                    "recovery_risk_target_ids": [],
                }
            )
            continue
        if row.get("status") != "SCHEMA_FAILED":
            raise ValueError(f"Unexpected original row status for batch={batch_id}")
        selected: dict[str, Any] | None = None
        selected_attempt: int | None = None
        overflow: dict[str, int] = {}
        for attempt_index, attempt in enumerate(row.get("attempts") or []):
            raw = str(attempt.get("raw", "")).strip()
            try:
                value = json.loads(raw)
                relaxed = validate_annotation(value, expected, max_candidates=None)
            except Exception:
                continue
            current_overflow = {
                str(target["target_id"]): len(target["candidates"])
                for target in relaxed["targets"]
                if len(target["candidates"]) > int(config["candidates"]["max_distractors"])
            }
            if not current_overflow:
                continue
            # Prove that the same payload fails the original strict contract.
            try:
                validate_annotation(value, expected)
            except ValueError:
                pass
            else:
                raise AssertionError("Recovery payload unexpectedly passes strict schema")
            selected = relaxed
            selected_attempt = attempt_index
            overflow = current_overflow
            break
        if selected is None or selected_attempt is None:
            raise ValueError(f"batch={batch_id} is not recoverable solely as candidate overflow")
        recovered_batches.append(batch_id)
        recovered_targets.update(overflow)
        recovered_rows.append(
            {
                "schema_version": 1,
                "batch_id": batch_id,
                "status": "SCHEMA_VALID_RISK_RECOVERED",
                "annotation": selected,
                "source_attempt": selected_attempt,
                "recovery_risk_target_ids": sorted(overflow),
            }
        )

    expected_failed = int(original_manifest["schema_failed_batches"])
    if len(recovered_batches) != expected_failed:
        raise ValueError("Not every and only original failed batch was risk-recovered")
    output_path = annotation_dir / "candidate_annotations_risk_recovered.jsonl"
    manifest_path = annotation_dir / "annotation_recovery_manifest.json"
    if output_path.exists() or manifest_path.exists():
        raise PermissionError("Recovery artifacts already exist; refusing overwrite")
    write_jsonl_atomic(output_path, recovered_rows)
    manifest = {
        "schema_version": 1,
        "status": "ANNOTATIONS_COMPLETE_WITH_RISK_RECOVERY",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "original_manifest": str(original_manifest_path),
        "original_manifest_sha256": sha256_file(original_manifest_path),
        "original_output": str(original_output_path),
        "original_output_sha256": sha256_file(original_output_path),
        "output_path": str(output_path),
        "output_sha256": sha256_file(output_path),
        "completed_batches": len(recovered_rows),
        "strict_valid_batches": len(recovered_rows) - len(recovered_batches),
        "risk_recovered_batches": len(recovered_batches),
        "schema_failed_batches": 0,
        "risk_recovered_batch_ids": recovered_batches,
        "risk_recovered_targets": recovered_targets,
        "recovery_rule": "earliest_relaxed_valid_attempt_candidate_count_overflow_only",
        "candidate_lists_truncated": False,
        "candidate_lists_reordered": False,
        "candidate_semantics_changed": False,
        "human_review_required_for_recovered_targets": True,
        "candidate_annotator_call_count": int(original_manifest["candidate_annotator_call_count"]),
        "additional_model_call_count": 0,
        "behavioral_judge_call_count": 0,
        "subject_model_forward_count": 0,
        "cell_labels_parsed": False,
        "repair_payload_parsed": False,
    }
    write_json_atomic(manifest_path, manifest)
    print(canonical_json(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    recover(args.config)


if __name__ == "__main__":
    main()
