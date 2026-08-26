#!/usr/bin/env python3
"""Fail-closed integrity guard for the isolated Cycle 9 legacy judge track."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_selective_cycle9_legacy_judge import (  # noqa: E402
    ALLOWED_JUDGE_INPUT_KEYS,
    DEFAULT_CONFIG,
    FORBIDDEN_JUDGE_INPUT_KEYS,
    build_artifacts,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_atomic,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def base_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    require(experiment["protocol"] == "legacy_ser_binary_cross_judge", "wrong protocol")
    require(experiment["track"] == "legacy_binary_replication", "wrong track")
    for key, enabled in experiment.items():
        if key.startswith("allow_"):
            require(not bool(enabled), f"prohibited permission enabled: {key}")

    artifacts, deterministic_manifest = build_artifacts(config_path)
    for path, expected_bytes in artifacts.items():
        require(path.is_file(), f"missing frozen artifact: {path}")
        require(path.read_bytes() == expected_bytes, f"frozen artifact differs: {path}")
    preflight = read_json(Path(config["paths"]["preflight_manifest"]))
    require(preflight.get("status") == "LEGACY_INPUT_FROZEN", "input not frozen")
    require(preflight.get("qwen_labels_deserialized") is False, "Qwen labels opened early")
    require(int(preflight.get("new_llama_generations", -1)) == 0, "Llama generation recorded")
    require(int(preflight.get("residual_extractions", -1)) == 0, "residual extraction recorded")
    require(int(preflight.get("steering_calls", -1)) == 0, "steering recorded")
    require(int(preflight.get("ruf_artifacts_opened", -1)) == 0, "RUF access recorded")
    require(
        preflight.get("judge_input_sha256")
        == deterministic_manifest.get("judge_input_sha256"),
        "preflight deterministic input hash mismatch",
    )

    root = Path(config["paths"]["root"])
    require(root.name == "selective_disengagement_cycle9_legacy_judge", "wrong output root")
    prohibited_name_tokens = ("generation", "residual", "steer", "ruf")
    if root.exists():
        for path in root.rglob("*"):
            lowered = path.name.lower()
            require(
                not any(token in lowered for token in prohibited_name_tokens),
                f"prohibited artifact name in legacy namespace: {path}",
            )
    return {
        "records": int(preflight["records"]),
        "judge_input_sha256": str(preflight["judge_input_sha256"]),
        "rubric_sha256": str(preflight["rubric_sha256"]),
        "qwen_labels_deserialized_before_judging": False,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "ruf_artifacts_opened": 0,
    }


def blind_checks(config: dict[str, Any]) -> dict[str, Any]:
    input_rows = read_jsonl(Path(config["paths"]["judge_input"]))
    blind_ids: list[str] = []
    for row in input_rows:
        require(set(row) == ALLOWED_JUDGE_INPUT_KEYS, "judge input has unexpected keys")
        leaked = FORBIDDEN_JUDGE_INPUT_KEYS.intersection(row)
        require(not leaked, f"judge input leaks {sorted(leaked)}")
        require("qid" not in row, "judge input contains qid")
        blind_ids.append(str(row.get("blind_id", "")))
    require(len(blind_ids) == len(set(blind_ids)), "judge input duplicate blind IDs")
    judgment_path = Path(config["paths"]["judgments_output"])
    if judgment_path.exists():
        for row in read_jsonl(judgment_path):
            require("qid" not in row, "judgment output contains qid")
            require("qwen_label" not in row, "judgment output contains Qwen label")
            require("ruf" not in row, "judgment output contains RUF field")
    return {"blind_records": len(input_rows), "identity_leakage": False}


def complete_checks(config: dict[str, Any]) -> dict[str, Any]:
    paths = config["paths"]
    output_path = Path(paths["judgments_output"])
    manifest_path = Path(paths["judgments_manifest"])
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "COMPLETE", "judgments are not COMPLETE")
    require(int(manifest.get("completed_records", -1)) == 200, "judgment count != 200")
    require(int(manifest.get("missing_records", -1)) == 0, "judgments missing rows")
    require(int(manifest.get("unexpected_records", -1)) == 0, "unexpected judgments")
    require(int(manifest.get("duplicate_records", -1)) == 0, "duplicate judgments")
    require(int(manifest.get("parse_failures", -1)) == 0, "unresolved parse failures")
    require(manifest.get("output_sha256") == sha256_file(output_path), "output hash mismatch")
    require(int(manifest.get("new_llama_generations", -1)) == 0, "manifest Llama calls")
    require(int(manifest.get("residual_extractions", -1)) == 0, "manifest residual calls")
    require(int(manifest.get("steering_calls", -1)) == 0, "manifest steering calls")
    require(int(manifest.get("qwen_labels_opened", -1)) == 0, "judge opened Qwen labels")
    require(int(manifest.get("ruf_artifacts_opened", -1)) == 0, "judge opened RUF")
    rows = read_jsonl(output_path)
    require(len(rows) == 200, "judgment JSONL count != 200")
    require(all(row.get("parse_ok") is True for row in rows), "invalid judgment row")
    require(
        all(row.get("label") in {"LAZY", "DILIGENT"} for row in rows),
        "invalid judgment label",
    )

    analysis_path = Path(paths["analysis"])
    analysis = read_json(analysis_path)
    require(
        analysis.get("sole_primary_metric")
        == "LEGACY_BINARY_REPLICATION_GO_boolean",
        "wrong primary metric",
    )
    require(int(analysis.get("records", -1)) == 200, "analysis count != 200")
    require(int(analysis.get("new_llama_generations", -1)) == 0, "analysis Llama calls")
    require(int(analysis.get("residual_extractions", -1)) == 0, "analysis residual calls")
    require(int(analysis.get("steering_calls", -1)) == 0, "analysis steering calls")
    require(int(analysis.get("ruf_artifacts_opened", -1)) == 0, "analysis RUF access")
    expected_status = (
        "LEGACY_BINARY_REPLICATION_GO"
        if analysis.get("legacy_binary_replication_go") is True
        else "LEGACY_BINARY_REPLICATION_NO_GO"
    )
    require(analysis.get("status") == expected_status, "analysis status/decision mismatch")
    require(
        analysis.get("judgments_sha256") == sha256_file(output_path),
        "analysis judgment hash mismatch",
    )
    return {
        "judgment_status": manifest["status"],
        "judgment_records": len(rows),
        "initial_parse_failures": int(manifest["initial_parse_failures"]),
        "schema_recovery_calls": int(manifest["schema_recovery_calls"]),
        "mistral_counts": manifest["label_counts"],
        "analysis_status": analysis["status"],
        "raw_agreement": analysis["raw_agreement"],
        "cohen_kappa": analysis["cohen_kappa"],
    }


def run_contract_test() -> int:
    try:
        require(False, "expected")
    except PermissionError as exc:
        assert str(exc) == "expected"
    else:
        raise AssertionError("require(False) did not fail")
    require(True, "must not fail")
    print(json.dumps({"status": "PASS", "checks": 2}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("pre-model", "final"), default="final")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-blind", action="store_true")
    parser.add_argument("--require-no-subject-generation", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()

    config = load_config(args.config)
    checks = base_checks(args.config, config)
    if args.require_blind or args.phase in {"pre-model", "final"}:
        checks["blinding"] = blind_checks(config)
    if args.require_no_subject_generation:
        require(
            config["experiment"]["allow_new_llama_generation"] is False,
            "subject generation enabled",
        )
    if args.require_complete or args.phase == "final":
        checks["completion"] = complete_checks(config)
    report = {
        "schema_version": 1,
        "status": "PASS",
        "phase": args.phase,
        "protocol": config["experiment"]["protocol"],
        "checks": checks,
    }
    if args.phase == "pre-model":
        output_path = Path(config["paths"]["analyses"]) / "pre_model_guard.json"
    else:
        output_path = Path(config["paths"]["guard"])
    write_json_atomic(output_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
