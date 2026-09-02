#!/usr/bin/env python3
"""Fail-closed packet and human-seal guard for Track 10K."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from prepare_selective_cycle10_human_anchor import (
    DEFAULT_CONFIG,
    LABELS,
    PACKET_FIELDS,
    RESPONSE_FIELDS,
    STRATA,
    build_artifacts,
    json_bytes,
    load_config,
    read_json,
    read_jsonl,
    relative_path,
    repo_path,
    require,
    sha256_bytes,
    sha256_file,
    unique_index,
)


FORBIDDEN_PACKET_KEYS = {
    "qid",
    "blind_id",
    "qwen_label",
    "gemma_label",
    "mistral_label",
    "label",
    "reason",
    "stratum",
    "f1",
    "grounded",
    "correctness",
    "judge",
    "judge_model",
    "model_identity",
    "h14",
    "ruf",
    "residual",
    "intervention",
}


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def git_bytes(path: Path) -> bytes:
    rel = relative_path(path)
    result = subprocess.run(
        ["git", "-C", str(repo_path(".")), "show", f"HEAD:{rel}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    require(result.returncode == 0, f"file is not committed at HEAD: {rel}")
    return result.stdout


def require_committed_unchanged(path: Path) -> str:
    require(path.is_file(), f"missing file: {relative_path(path)}")
    head = git_bytes(path)
    current = path.read_bytes()
    require(head == current, f"file differs from committed HEAD: {relative_path(path)}")
    return sha256_bytes(current)


def validate_packet_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    require(len(rows) == 100, "blind packet must contain exactly 100 rows")
    ids: set[str] = set()
    for row in rows:
        require(tuple(row.keys()) == PACKET_FIELDS, "blind packet field/order mismatch")
        require(not (set(row) & FORBIDDEN_PACKET_KEYS), "blind packet contains forbidden key")
        human_id = row["human_id"]
        require(
            isinstance(human_id, str) and len(human_id) == 20,
            "invalid opaque human_id",
        )
        require(human_id not in ids, f"duplicate human_id: {human_id}")
        ids.add(human_id)
        for field in ("question", "gold_answer", "model_output"):
            require(isinstance(row[field], str) and row[field], f"invalid packet field: {field}")
    return {"records": len(rows), "unique_human_ids": len(ids), "schema": list(PACKET_FIELDS)}


def validate_blank_response(
    rows: list[dict[str, Any]], expected_ids: list[str]
) -> dict[str, Any]:
    require(len(rows) == 100, "response template must contain exactly 100 rows")
    require([row.get("human_id") for row in rows] == expected_ids, "template id/order mismatch")
    for row in rows:
        require(tuple(row.keys()) == RESPONSE_FIELDS, "response-template field/order mismatch")
        require(
            all(row[field] is None for field in RESPONSE_FIELDS[1:]),
            "AI-generated response template contains a filled human field",
        )
    return {"records": len(rows), "blank_human_fields": len(rows) * 5}


def validate_completed_response(
    rows: list[dict[str, Any]], expected_ids: set[str], config: dict[str, Any]
) -> dict[str, Any]:
    require(len(rows) == 100, "human annotation must contain exactly 100 rows")
    by_id = unique_index(rows, "human_id", "human annotations")
    require(set(by_id) == expected_ids, "human annotation id set mismatch")
    allowed_confidence = set(config["human_response"]["confidence"])
    max_reason_words = int(config["human_response"]["reason_max_words"])
    reviewers: set[str] = set()
    for row in rows:
        require(tuple(row.keys()) == RESPONSE_FIELDS, "human annotation field/order mismatch")
        require(row["human_label"] in LABELS, f"invalid human label: {row['human_id']}")
        require(
            row["confidence"] in allowed_confidence,
            f"invalid confidence: {row['human_id']}",
        )
        require(
            isinstance(row["rubric_ambiguous"], bool),
            f"rubric_ambiguous must be Boolean: {row['human_id']}",
        )
        reason = row["reason"]
        require(
            isinstance(reason, str) and reason.strip(),
            f"missing human reason: {row['human_id']}",
        )
        require(
            len(reason.split()) <= max_reason_words,
            f"human reason exceeds {max_reason_words} words: {row['human_id']}",
        )
        reviewer = row["reviewer"]
        require(
            isinstance(reviewer, str) and reviewer.strip(),
            f"missing reviewer: {row['human_id']}",
        )
        reviewers.add(reviewer.strip())
    require(len(reviewers) == 1, "primary endpoint requires exactly one reviewer identifier")
    return {
        "records": len(rows),
        "unique_human_ids": len(by_id),
        "reviewer_count": len(reviewers),
        "reviewer": next(iter(reviewers)),
        "complete": True,
    }


def packet_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    expected_artifacts, expected_manifest = build_artifacts(config_path, config)
    for path, expected in expected_artifacts.items():
        require(path.is_file(), f"missing packet artifact: {relative_path(path)}")
        require(
            path.read_bytes() == expected,
            f"packet artifact differs from deterministic rebuild: {relative_path(path)}",
        )
    manifest = read_json(repo_path(config["paths"]["packet_manifest"]))
    require(manifest == expected_manifest, "packet manifest differs from deterministic rebuild")
    packet = read_jsonl(repo_path(config["paths"]["packet"]))
    response = read_jsonl(repo_path(config["paths"]["response_template"]))
    private = read_jsonl(repo_path(config["paths"]["private_key"]))
    packet_result = validate_packet_rows(packet)
    response_result = validate_blank_response(
        response, [row["human_id"] for row in packet]
    )
    require(len(private) == 100, "private selection key must contain exactly 100 rows")
    require(
        [row["human_id"] for row in private] == [row["human_id"] for row in packet],
        "private-key/packet order mismatch",
    )
    stratum_counts = {name: sum(row.get("stratum") == name for row in private) for name in STRATA}
    require(
        stratum_counts
        == {
            "QWEN_LAZY__GEMMA_DILIGENT": 29,
            "QWEN_DILIGENT__GEMMA_LAZY": 8,
            "CONSENSUS_LAZY": 31,
            "CONSENSUS_DILIGENT": 32,
        },
        "private-key selected stratum counts mismatch",
    )
    disagreements = sum(row["qwen_label"] != row["gemma_label"] for row in private)
    require(disagreements == 37, "packet does not contain all 37 disagreements")
    counters = manifest["prohibited_operation_counters"]
    require(all(int(value) == 0 for value in counters.values()), "nonzero prohibited counter")
    require(
        not repo_path(config["paths"]["human_manifest"]).exists(),
        "human manifest exists before human annotation",
    )
    require(
        not repo_path(config["paths"]["analysis"]).exists(),
        "judge comparison exists before human annotation",
    )
    return {
        "packet": packet_result,
        "response_template": response_result,
        "selection": {
            "records": len(private),
            "disagreements": disagreements,
            "consensus": len(private) - disagreements,
            "stratum_counts": stratum_counts,
        },
        "deterministic_rebuild_match": True,
        "human_visible_identity_or_label_leakage": False,
        "prohibited_operation_counters": counters,
    }


def frozen_public_packet_checks(config: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest_path = repo_path(config["paths"]["packet_manifest"])
    packet_path = repo_path(config["paths"]["packet"])
    instructions_path = repo_path(config["paths"]["instructions"])
    require_committed_unchanged(manifest_path)
    require_committed_unchanged(packet_path)
    require_committed_unchanged(instructions_path)
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "WAITING_HUMAN_ANNOTATION", "wrong packet status")
    require(
        sha256_file(packet_path) == manifest["artifacts"]["packet"]["sha256"],
        "committed packet hash mismatch",
    )
    require(
        sha256_file(instructions_path) == manifest["artifacts"]["instructions"]["sha256"],
        "committed instructions hash mismatch",
    )
    packet = read_jsonl(packet_path)
    validate_packet_rows(packet)
    return manifest, packet


def seal_human_annotations(config: dict[str, Any]) -> dict[str, Any]:
    packet_manifest, packet = frozen_public_packet_checks(config)
    annotations_path = repo_path(config["paths"]["response_template"])
    require_committed_unchanged(annotations_path)
    annotations = read_jsonl(annotations_path)
    validation = validate_completed_response(
        annotations, {row["human_id"] for row in packet}, config
    )
    human_manifest = {
        "schema_version": 1,
        "status": "HUMAN_ANNOTATIONS_SEALED",
        "protocol": config["experiment"]["protocol"],
        "packet_manifest": {
            "path": config["paths"]["packet_manifest"],
            "sha256": sha256_file(repo_path(config["paths"]["packet_manifest"])),
        },
        "human_annotations": {
            "path": config["paths"]["response_template"],
            "sha256": sha256_file(annotations_path),
            "rows": len(annotations),
        },
        "expected_human_ids_sha256": sha256_bytes(
            ("\n".join(sorted(row["human_id"] for row in packet)) + "\n").encode("utf-8")
        ),
        "validation": validation,
        "judge_comparisons_computed": 0,
        "private_key_opened": 0,
        "model_label_files_opened": 0,
        "model_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
        "packet_status_before_seal": packet_manifest["status"],
    }
    atomic_write(repo_path(config["paths"]["human_manifest"]), json_bytes(human_manifest))
    return human_manifest


def run_contract_test() -> int:
    packet = [
        {
            "human_id": f"{index:020d}",
            "question": "q",
            "gold_answer": "a",
            "model_output": "o",
        }
        for index in range(100)
    ]
    result = validate_packet_rows(packet)
    require(result["records"] == 100, "packet contract failed")
    completed = [
        {
            "human_id": row["human_id"],
            "human_label": "DILIGENT",
            "confidence": "HIGH",
            "rubric_ambiguous": False,
            "reason": "Engaged with every hop.",
            "reviewer": "contract-reviewer",
        }
        for row in packet
    ]
    config = {
        "human_response": {
            "confidence": ["HIGH", "MEDIUM", "LOW"],
            "reason_max_words": 20,
        }
    }
    validation = validate_completed_response(
        completed, {row["human_id"] for row in packet}, config
    )
    require(validation["complete"] is True, "completed-response contract failed")
    print(json.dumps({"status": "PASS", "checks": 2}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("packet", "human"), default="packet")
    parser.add_argument("--seal-human", action="store_true")
    parser.add_argument("--require-exact-100", action="store_true")
    parser.add_argument("--require-all-37-disagreements", action="store_true")
    parser.add_argument("--require-consensus-31-32", action="store_true")
    parser.add_argument("--require-human-blind", action="store_true")
    parser.add_argument("--require-no-model-calls", action="store_true")
    parser.add_argument("--require-h14-isolation", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()

    config = load_config(args.config)
    if args.phase == "packet":
        checks = packet_checks(args.config, config)
        report = {
            "schema_version": 1,
            "status": "PASS",
            "phase": "packet",
            "protocol": config["experiment"]["protocol"],
            "checks": checks,
        }
        output_path = repo_path(config["paths"]["packet_guard"])
    else:
        require(args.seal_human, "human phase requires --seal-human")
        manifest = seal_human_annotations(config)
        report = {
            "schema_version": 1,
            "status": "PASS",
            "phase": "human",
            "protocol": config["experiment"]["protocol"],
            "checks": {
                "human_annotations": manifest["validation"],
                "judge_comparisons_computed": 0,
                "private_key_opened": 0,
            },
        }
        output_path = repo_path(config["paths"]["human_guard"])
    atomic_write(output_path, json_bytes(report))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
