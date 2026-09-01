#!/usr/bin/env python3
"""Fail-closed integrity guard for the isolated Track 10J Gemma judge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_selective_cycle10_gemma4_legacy_judge import (  # noqa: E402
    analyze,
    validate_sealed_judgments,
)
from scripts.cycle10_gemma4_legacy_common import (  # noqa: E402
    DEFAULT_CONFIG,
    LABELS,
    load_config,
    read_json,
    read_jsonl,
    require,
    require_committed_files,
    sha256_file,
    validate_environment_lock,
    write_json_atomic,
)
from scripts.judge_selective_cycle10_gemma4_legacy_judge import (  # noqa: E402
    open_blind_input_after_j0,
    validate_committed_j0,
)
from scripts.prepare_selective_cycle10_gemma4_legacy_judge import (  # noqa: E402
    source_bindings_hash_only,
    validate_pre_model_gate,
)


TRACK_FILES = [
    Path("configs/selective_disengagement_cycle10_gemma4_legacy_judge.yaml"),
    Path("scripts/cycle10_gemma4_legacy_common.py"),
    Path("scripts/prepare_selective_cycle10_gemma4_legacy_judge.py"),
    Path("scripts/judge_selective_cycle10_gemma4_legacy_judge.py"),
    Path("scripts/analyze_selective_cycle10_gemma4_legacy_judge.py"),
    Path("scripts/guard_selective_cycle10_gemma4_legacy_judge.py"),
    Path("scripts/run_selective_cycle10_gemma4_legacy_judge_tmux.sh"),
]


def base_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    committed = require_committed_files(TRACK_FILES)
    pre_model = validate_pre_model_gate(config_path, config)
    environment = validate_environment_lock(config)
    require(pre_model["manifest"]["source_bindings"] == source_bindings_hash_only(config), "source drift")
    root = Path(config["paths"]["root"])
    require(root.name == "selective_disengagement_cycle10_gemma4_legacy_judge", "wrong root")
    require(config["experiment"]["execution_mode"] == "manual", "wrong execution mode")
    return {
        "track_file_hashes": committed,
        "environment_fingerprint": environment["environment_fingerprint"],
        "source_bindings": pre_model["manifest"]["source_bindings"],
        "model_repository": config["model"]["repository"],
        "model_revision": config["model"]["revision"],
        "model_dtype": config["model"]["dtype"],
        "quantization": config["model"]["quantization"],
        "adapter": config["model"]["adapter"],
    }


def resource_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    j0 = validate_committed_j0(config_path, config)
    report = j0["report"]
    return {
        "status": report["status"],
        "j0_report_sha256": j0["report_sha256"],
        "j0_attempts_sha256": j0["attempts_sha256"],
        "synthetic_parse_ok": report["synthetic_parse_ok"],
        "synthetic_label": report["synthetic_label"],
        "peak_memory_mib": report["peak_memory_mib"],
        "peak_memory_limit_mib": report["peak_memory_limit_mib"],
        "parameter_count": report["loaded_model"]["parameter_count"],
    }


def blind_checks(config: dict[str, Any]) -> dict[str, Any]:
    rows, _ = open_blind_input_after_j0(config)
    judgment_path = Path(config["paths"]["judgments_output"])
    if judgment_path.exists():
        for row in read_jsonl(judgment_path):
            require("qid" not in row, "Gemma output leaks qid")
            require("qwen_label" not in row, "Gemma output leaks Qwen label")
            require("ruf" not in row, "Gemma output leaks RUF")
    return {"blind_records": len(rows), "identity_leakage": False}


def isolation_checks(config: dict[str, Any], manifests: list[dict[str, Any]]) -> dict[str, Any]:
    require(config["experiment"]["allow_new_llama_generation"] is False, "subject generation enabled")
    require(config["experiment"]["allow_cycle10_h14_access"] is False, "Cycle 10 access enabled")
    for manifest in manifests:
        for key in ("new_llama_generations", "residual_extractions", "steering_calls"):
            require(int(manifest.get(key, -1)) == 0, f"nonzero prohibited counter: {key}")
        require(
            int(manifest.get("cycle10_h14_artifacts_opened", -1)) == 0,
            "manifest reports Cycle 10 H14 access",
        )
    return {
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
    }


def complete_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    judgments, manifest, committed = validate_sealed_judgments(config)
    expected = int(config["sources"]["judge_input"]["rows"])
    require(len(judgments) == expected, "final Gemma row count mismatch")
    label_counts = {label: sum(row["label"] == label for row in judgments) for label in LABELS}
    require(label_counts == manifest["label_counts"], "manifest label marginal mismatch")
    analysis_path = Path(config["paths"]["analysis"])
    require(analysis_path.is_file(), "analysis artifact is missing")
    recorded = read_json(analysis_path)
    recomputed = analyze(config_path)
    require(recorded == recomputed, "analysis differs from deterministic recomputation")
    expected_status = (
        "GEMMA4_LEGACY_BINARY_REPLICATION_GO"
        if recorded.get("gemma4_legacy_binary_replication_go") is True
        else "GEMMA4_LEGACY_BINARY_REPLICATION_NO_GO"
    )
    require(recorded.get("status") == expected_status, "analysis status/decision mismatch")
    require(
        recorded.get("sole_primary_metric") == "GEMMA4_LEGACY_BINARY_REPLICATION_GO_boolean",
        "wrong primary metric",
    )
    return {
        "judgment_status": manifest["status"],
        "judgment_records": len(judgments),
        "judgments_sha256": committed[str(Path(config["paths"]["judgments_output"]))],
        "judgment_manifest_sha256": committed[str(Path(config["paths"]["judgments_manifest"]))],
        "initial_parse_failures": manifest["initial_parse_failures"],
        "schema_recovery_calls": manifest["schema_recovery_calls"],
        "gemma_counts": label_counts,
        "analysis_sha256": sha256_file(analysis_path),
        "analysis_status": recorded["status"],
        "primary_boolean": recorded["gemma4_legacy_binary_replication_go"],
        "raw_agreement": recorded["raw_agreement"],
        "cohen_kappa": recorded["cohen_kappa"],
        "failed_gates": [name for name, gate in recorded["gates"].items() if not gate["pass"]],
    }


def run_contract_test() -> int:
    try:
        require(False, "expected")
    except PermissionError as exc:
        assert str(exc) == "expected"
    else:
        raise AssertionError("require(False) did not fail")
    require(True, "must pass")
    print(json.dumps({"status": "PASS", "checks": 2}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("pre-model", "pre-judge", "final"), default="final")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--require-blind", action="store_true")
    parser.add_argument("--require-resource-pass", action="store_true")
    parser.add_argument("--require-no-subject-generation", action="store_true")
    parser.add_argument("--require-no-cycle10-h14-access", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()

    config = load_config(args.config)
    checks: dict[str, Any] = {"base": base_checks(args.config, config)}
    pre_model_manifest = read_json(Path(config["paths"]["pre_model_manifest"]))
    manifests = [pre_model_manifest]
    if args.require_resource_pass or args.phase in {"pre-judge", "final"}:
        checks["resource"] = resource_checks(args.config, config)
        manifests.append(read_json(Path(config["paths"]["j0_report"])))
    if args.require_blind or args.phase in {"pre-judge", "final"}:
        require(args.phase != "pre-model", "pre-model guard must not deserialize blind input")
        checks["blinding"] = blind_checks(config)
    if args.require_complete or args.phase == "final":
        checks["completion"] = complete_checks(args.config, config)
        manifests.append(read_json(Path(config["paths"]["judgments_manifest"])))
        manifests.append(read_json(Path(config["paths"]["analysis"])))
    if args.require_no_subject_generation or args.require_no_cycle10_h14_access or args.phase == "final":
        checks["isolation"] = isolation_checks(config, manifests)

    report = {
        "schema_version": 1,
        "status": "PASS",
        "phase": args.phase,
        "protocol": config["experiment"]["protocol"],
        "checks": checks,
    }
    if args.phase == "pre-model":
        output_path = Path(config["paths"]["analyses"]) / "pre_model_guard.json"
    elif args.phase == "pre-judge":
        output_path = Path(config["paths"]["analyses"]) / "pre_judge_guard.json"
    else:
        output_path = Path(config["paths"]["guard"])
    write_json_atomic(output_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
