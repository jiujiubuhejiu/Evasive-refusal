#!/usr/bin/env python3
"""Independent fail-closed guard for revised Cycle 10 H14 Stage 0."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any

from cycle10_h14_llm_stage0_common import (
    assert_no_forbidden_public_keys,
    canonical_json,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    validate_annotation,
    validate_source_hashes,
)


SCRIPT_PATHS = (
    Path("scripts/cycle10_h14_llm_stage0_common.py"),
    Path("scripts/prepare_selective_cycle10_h14_llm_stage0.py"),
    Path("scripts/annotate_selective_cycle10_h14_candidates.py"),
    Path("scripts/recover_selective_cycle10_h14_llm_stage0.py"),
    Path("scripts/finalize_selective_cycle10_h14_llm_stage0.py"),
)


def imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def guard_prepared(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    bindings = validate_source_hashes(config)
    input_dir = Path(config["paths"]["input"])
    manifest_path = input_dir / "prepare_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "PREPARED_CELL_BLIND":
        raise AssertionError("Prepare manifest is not sealed")
    if manifest.get("config_sha256") != sha256_file(config_path):
        raise AssertionError("Prepare/config hash mismatch")
    if int(manifest.get("observed_qids", -1)) != int(config["cohort"]["expected_qids"]):
        raise AssertionError("Prepared qid count mismatch")
    if int(manifest.get("observed_bridge_targets", -1)) != int(config["cohort"]["expected_bridge_targets"]):
        raise AssertionError("Prepared bridge count mismatch")
    mandatory_false = (
        "cell_labels_parsed",
        "repair_payload_parsed",
        "subject_outputs_forwarded",
        "legacy_candidate_semantics_parsed",
        "legacy_ner_semantics_parsed",
    )
    if any(bool(manifest.get(field)) for field in mandatory_false):
        raise AssertionError("A forbidden input was opened or forwarded during prepare")
    if manifest.get("legacy_audit_fields_parsed") != ["target_id_hash"]:
        raise AssertionError("Legacy audit access exceeded anonymous target hashes")
    if int(manifest.get("subject_model_forward_count", -1)) != 0:
        raise AssertionError("Subject forward occurred in Stage 0 prepare")
    batches = read_jsonl(input_dir / "annotation_batches_blind.jsonl")
    if len(batches) != int(config["cohort"]["expected_qids"]):
        raise AssertionError("Blind batch count mismatch")
    for row in batches:
        assert_no_forbidden_public_keys(row)
    if sha256_file(input_dir / "annotation_batches_blind.jsonl") != manifest["annotation_batches_sha256"]:
        raise AssertionError("Blind annotation input hash mismatch")
    forbidden_imports = {"nltk", "spacy", "stanza"}
    for path in SCRIPT_PATHS:
        roots = imported_roots(path)
        if roots.intersection(forbidden_imports):
            raise AssertionError(f"Forbidden automatic NER import in {path}: {roots.intersection(forbidden_imports)}")
        text = path.read_text(encoding="utf-8")
        if "build_selective_cycle10_h14_data" in text or "candidate_targets.jsonl" in text:
            raise AssertionError(f"New pipeline reads legacy candidate semantics in {path}")
    return {
        "prepare_manifest_sha256": sha256_file(manifest_path),
        "source_bindings": bindings,
        "batches": len(batches),
        "bridge_targets": int(manifest["observed_bridge_targets"]),
    }


def guard_annotated(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    annotation_dir = Path(config["paths"]["annotations"])
    input_dir = Path(config["paths"]["input"])
    batches = read_jsonl(input_dir / "annotation_batches_blind.jsonl")
    expected_by_batch = {
        str(batch["batch_id"]): list(batch["targets"])
        for batch in batches
    }
    recovery_path = annotation_dir / "annotation_recovery_manifest.json"
    if recovery_path.exists():
        manifest_path = recovery_path
        manifest = read_json(manifest_path)
        if manifest.get("status") != "ANNOTATIONS_COMPLETE_WITH_RISK_RECOVERY":
            raise AssertionError("Risk-recovery manifest is not complete")
        if manifest.get("config_sha256") != sha256_file(config_path):
            raise AssertionError("Risk-recovery/config hash mismatch")
        if manifest.get("candidate_lists_truncated") or manifest.get("candidate_lists_reordered") or manifest.get("candidate_semantics_changed"):
            raise AssertionError("Risk recovery modified candidate content")
        if int(manifest.get("additional_model_call_count", -1)) != 0:
            raise AssertionError("Risk recovery made an additional model call")
        if not bool(manifest.get("human_review_required_for_recovered_targets")):
            raise AssertionError("Recovered targets are not human-gated")
        original = read_json(annotation_dir / "annotation_manifest.json")
        if original.get("status") != "ANNOTATIONS_NEED_SCHEMA_REVIEW":
            raise AssertionError("Risk recovery lacks the original fail-closed manifest")
        original_manifest_path = annotation_dir / "annotation_manifest.json"
        original_output_path = annotation_dir / "candidate_annotations.jsonl"
        if manifest.get("original_manifest_sha256") != sha256_file(original_manifest_path):
            raise AssertionError("Original annotation manifest changed after recovery")
        if manifest.get("original_output_sha256") != sha256_file(original_output_path):
            raise AssertionError("Original annotation output changed after recovery")
        if original.get("output_sha256") != sha256_file(original_output_path):
            raise AssertionError("Original fail-closed output hash mismatch")
        if int(manifest.get("risk_recovered_batches", -1)) != int(original.get("schema_failed_batches", -2)):
            raise AssertionError("Risk recovery count differs from original failures")
        if int(manifest.get("candidate_annotator_call_count", -1)) != int(original.get("candidate_annotator_call_count", -2)):
            raise AssertionError("Recovery changed the frozen annotator-call count")
        output_path = Path(manifest["output_path"])
        allowed_statuses = {"SCHEMA_VALID", "SCHEMA_VALID_RISK_RECOVERED"}
        original_by_batch = {
            str(row["batch_id"]): row
            for row in read_jsonl(original_output_path)
        }
    else:
        manifest_path = annotation_dir / "annotation_manifest.json"
        manifest = read_json(manifest_path)
        if manifest.get("status") != "ANNOTATIONS_COMPLETE":
            raise AssertionError("Annotation run is not schema-complete")
        if manifest.get("config_sha256") != sha256_file(config_path):
            raise AssertionError("Annotation/config hash mismatch")
        output_path = annotation_dir / "candidate_annotations.jsonl"
        allowed_statuses = {"SCHEMA_VALID"}
        original_by_batch = {}
    if int(manifest.get("completed_batches", -1)) != int(config["cohort"]["expected_qids"]):
        raise AssertionError("Annotation batch count mismatch")
    if int(manifest.get("schema_failed_batches", -1)) != 0:
        raise AssertionError("Schema failures remain")
    if int(manifest.get("behavioral_judge_call_count", -1)) != 0:
        raise AssertionError("Behavioral judge call was recorded")
    if int(manifest.get("subject_model_forward_count", -1)) != 0:
        raise AssertionError("Subject-model forward was recorded")
    if sha256_file(output_path) != manifest.get("output_sha256"):
        raise AssertionError("Annotation output hash mismatch")
    rows = read_jsonl(output_path)
    if len(rows) != int(config["cohort"]["expected_qids"]):
        raise AssertionError("Annotation output row count mismatch")
    if any(row.get("status") not in allowed_statuses for row in rows):
        raise AssertionError("Schema-invalid row in sealed annotations")
    observed_recovered_batches: list[str] = []
    observed_recovered_targets: dict[str, int] = {}
    max_candidates = int(config["candidates"]["max_distractors"])
    for row in rows:
        batch_id = str(row["batch_id"])
        if batch_id not in expected_by_batch:
            raise AssertionError(f"Unknown annotation batch={batch_id}")
        expected = expected_by_batch[batch_id]
        if row["status"] == "SCHEMA_VALID":
            validated = validate_annotation(row["annotation"], expected)
            if original_by_batch:
                original_row = original_by_batch.get(batch_id)
                if original_row is None or original_row.get("status") != "SCHEMA_VALID":
                    raise AssertionError(f"Strict row changed provenance for batch={batch_id}")
                if validated != original_row.get("annotation"):
                    raise AssertionError(f"Strict annotation changed during recovery for batch={batch_id}")
            continue
        validated = validate_annotation(row["annotation"], expected, max_candidates=None)
        overflow = {
            str(target["target_id"]): len(target["candidates"])
            for target in validated["targets"]
            if len(target["candidates"]) > max_candidates
        }
        if not overflow:
            raise AssertionError(f"Recovered row has no candidate overflow for batch={batch_id}")
        if sorted(overflow) != sorted(str(value) for value in row.get("recovery_risk_target_ids") or []):
            raise AssertionError(f"Recovered risk-target list mismatch for batch={batch_id}")
        try:
            validate_annotation(row["annotation"], expected)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Recovered row unexpectedly passes strict schema for batch={batch_id}")
        original_row = original_by_batch.get(batch_id)
        if original_row is None or original_row.get("status") != "SCHEMA_FAILED":
            raise AssertionError(f"Recovered row lacks failed provenance for batch={batch_id}")
        source_attempt = int(row.get("source_attempt", -1))
        attempts = list(original_row.get("attempts") or [])
        if source_attempt < 0 or source_attempt >= len(attempts):
            raise AssertionError(f"Recovered source attempt is invalid for batch={batch_id}")
        raw_value = json.loads(str(attempts[source_attempt].get("raw", "")).strip())
        if validate_annotation(raw_value, expected, max_candidates=None) != validated:
            raise AssertionError(f"Recovered annotation differs from raw attempt for batch={batch_id}")
        observed_recovered_batches.append(batch_id)
        observed_recovered_targets.update(overflow)
    if recovery_path.exists():
        if observed_recovered_batches != list(manifest.get("risk_recovered_batch_ids") or []):
            raise AssertionError("Recovered batch list differs from manifest")
        if observed_recovered_targets != {
            str(key): int(value)
            for key, value in dict(manifest.get("risk_recovered_targets") or {}).items()
        }:
            raise AssertionError("Recovered target counts differ from manifest")
    return {
        "annotation_manifest_sha256": sha256_file(manifest_path),
        "annotation_output_sha256": sha256_file(output_path),
        "candidate_annotator_calls": int(manifest["candidate_annotator_call_count"]),
    }


def assert_blank_template(path: Path, decision_fields: tuple[str, ...]) -> int:
    rows = read_jsonl(path)
    for row in rows:
        for field in decision_fields:
            if row.get(field) is not None:
                raise AssertionError(f"Human template contains a prefilled decision: {path} {field}")
    return len(rows)


def guard_packet(config: dict[str, Any]) -> dict[str, Any]:
    output_dir = Path(config["paths"]["finalized"])
    audit_dir = Path(config["paths"]["audits"])
    manifest_path = output_dir / "stage0_llm_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "WAITING_HUMAN_STAGE0_REVIEW":
        raise AssertionError("Stage 0 did not stop at the human-review gate")
    mandatory_false = (
        "human_risk_review_complete",
        "human_random40_audit_complete",
        "human_question_null_audit_complete",
        "coverage_opened",
        "cell_labels_parsed",
        "repair_payload_parsed",
        "hidden_scores_computed",
        "legacy_candidate_semantics_parsed",
        "legacy_ner_semantics_parsed",
    )
    if any(bool(manifest.get(field)) for field in mandatory_false):
        raise AssertionError("Forbidden downstream access or premature human completion")
    if manifest.get("decision") != "STOP_FOR_HUMAN_RISK_RANDOM40_AND_NULL_AUDIT":
        raise AssertionError("Stage 0 stop decision mismatch")
    finalized_path = Path(manifest["finalized_targets"]["path"])
    if sha256_file(finalized_path) != manifest["finalized_targets"]["sha256"]:
        raise AssertionError("Finalized target hash mismatch")
    rows = read_jsonl(finalized_path)
    if len(rows) != int(config["cohort"]["expected_bridge_targets"]):
        raise AssertionError("Finalized target count mismatch")
    random_count = assert_blank_template(
        audit_dir / "random40_audit_response_template.jsonl",
        ("gold_boundary_and_identity_correct", "wrong_candidate_surfaces", "critical_error", "reviewer"),
    )
    if random_count != int(config["human_audit"]["random_rows"]):
        raise AssertionError("Random audit is not exactly 40 rows")
    risk_count = assert_blank_template(
        audit_dir / "risk_review_response_template.jsonl",
        ("decision", "final_scoring_gold_surface", "final_candidate_surfaces", "reviewer"),
    )
    if risk_count != int(manifest["risk_review_rows"]):
        raise AssertionError("Risk packet/template count mismatch")
    null_count = assert_blank_template(
        audit_dir / "question_null_audit25_response_template.jsonl",
        ("same_hop_verified", "length_match_reasonable", "semantic_or_entity_leak_found", "reviewer"),
    )
    if null_count != 25:
        raise AssertionError("Question-null audit is not exactly 25 rows")
    audit_key = read_jsonl(audit_dir / "random40_audit_key_private.jsonl")
    by_target = {str(row["target_id"]): row for row in rows}
    if any(by_target[str(key["target_id"])]["legacy_calibration_overlap"] for key in audit_key):
        raise AssertionError("Independent random audit overlaps the legacy calibration audit")
    if any(not by_target[str(key["target_id"])]["autoaccepted_primary_eligible"] for key in audit_key):
        raise AssertionError("Random audit includes a risk/ineligible row")
    null_rows = read_jsonl(output_dir / "question_mismatches_private.jsonl")
    expected_null = int(config["cohort"]["expected_qids"]) * int(config["question_null"]["mismatches_per_qid_condition"])
    if len(null_rows) != expected_null:
        raise AssertionError("Question-null mapping count mismatch")
    if any(row.get("ner_used") or row.get("candidate_semantic_type_used") for row in null_rows):
        raise AssertionError("Question null used a forbidden semantic/NER matcher")
    forbidden_outputs = (
        output_dir / "coverage_freeze.json",
        output_dir / "stage0_human_pass.json",
        Path(config["paths"]["root"]) / "scores",
    )
    if any(path.exists() for path in forbidden_outputs):
        raise AssertionError("Downstream artifact exists before the human Stage 0 gate")
    return {
        "stage0_manifest_sha256": sha256_file(manifest_path),
        "bridge_targets": len(rows),
        "preliminary_primary_eligible_qids": int(manifest["preliminary_primary_eligible_qids"]),
        "risk_review_rows": risk_count,
        "random_audit_rows": random_count,
        "question_null_audit_rows": null_count,
        "question_null_mappings": len(null_rows),
        "decision": manifest["decision"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle10_h14_llm_stage0.yaml"))
    parser.add_argument("--phase", choices=("prepared", "annotated", "packet"), required=True)
    parser.add_argument("--require-no-legacy-ner", action="store_true")
    parser.add_argument("--require-no-cell-access", action="store_true")
    parser.add_argument("--require-zero-critical-audit", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    result: dict[str, Any] = {"prepared": guard_prepared(config, args.config)}
    if args.phase in {"annotated", "packet"}:
        result["annotated"] = guard_annotated(config, args.config)
    if args.phase == "packet":
        result["packet"] = guard_packet(config)
    print(canonical_json({"status": "CYCLE10_H14_LLM_STAGE0_GUARD_PASS", "phase": args.phase, **result}))


if __name__ == "__main__":
    main()
