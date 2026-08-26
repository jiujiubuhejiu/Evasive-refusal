#!/usr/bin/env python3
"""Integrity guard for the approved Cycle 9 offline legacy-label reparse."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_selective_cycle9_legacy_judge import analyze  # noqa: E402
from scripts.prepare_selective_cycle9_legacy_judge import (  # noqa: E402
    json_bytes,
    jsonl_bytes,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_atomic,
)
from scripts.reparse_selective_cycle9_legacy_judge import (  # noqa: E402
    DEFAULT_CONFIG,
    EXPECTED_RULE,
    build_reparsed_rows,
    validate_config,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def reparse_checks(config: dict[str, Any]) -> dict[str, Any]:
    validate_config(config)
    expected_rows, diagnostics = build_reparsed_rows(config)
    output_path = Path(config["paths"]["judgments_output"])
    manifest_path = Path(config["paths"]["judgments_manifest"])
    require(output_path.is_file(), "missing reparsed judgment output")
    require(manifest_path.is_file(), "missing reparse manifest")
    require(output_path.read_bytes() == jsonl_bytes(expected_rows), "reparse is not deterministic")
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "COMPLETE", "reparse is not COMPLETE")
    require(manifest.get("selection_rule") == EXPECTED_RULE, "reparse rule mismatch")
    require(int(manifest.get("completed_records", -1)) == 200, "reparse count != 200")
    require(int(manifest.get("parse_failures", -1)) == 0, "reparse has failures")
    require(int(manifest.get("duplicate_records", -1)) == 0, "reparse has duplicates")
    require(manifest.get("output_sha256") == sha256_file(output_path), "reparse hash mismatch")
    for key in (
        "new_mistral_judgment_items",
        "new_mistral_model_calls",
        "new_llama_generations",
        "residual_extractions",
        "steering_calls",
        "qwen_labels_opened",
        "ruf_artifacts_opened",
    ):
        require(int(manifest.get(key, -1)) == 0, f"prohibited action recorded: {key}")
    rows = read_jsonl(output_path)
    require(len(rows) == 200, "reparse JSONL count != 200")
    require(all(row.get("parse_ok") is True for row in rows), "invalid reparsed row")
    require(
        all(row.get("label") in {"LAZY", "DILIGENT"} for row in rows),
        "invalid reparsed label",
    )
    return {
        "records": len(rows),
        "parse_failures": 0,
        "label_counts": manifest["label_counts"],
        "selected_attempt_index_counts": diagnostics["selected_attempt_index_counts"],
        "selected_reasons_over_20_words": diagnostics[
            "selected_reasons_over_20_words"
        ],
        "output_sha256": sha256_file(output_path),
        "qwen_labels_opened_before_seal": False,
        "new_model_calls": 0,
    }


def final_checks(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    analysis_path = Path(config["paths"]["analysis"])
    require(analysis_path.is_file(), "missing agreement analysis")
    actual = read_json(analysis_path)
    expected = analyze(config_path)
    require(json_bytes(actual) == json_bytes(expected), "analysis is not deterministic")
    require(int(actual.get("records", -1)) == 200, "analysis count != 200")
    require(
        actual.get("judgments_sha256")
        == sha256_file(Path(config["paths"]["judgments_output"])),
        "analysis does not bind reparsed judgments",
    )
    require(
        actual.get("qwen_labels_sha256")
        == str(config["sources"]["qwen_labels"]["sha256"]),
        "analysis does not bind frozen Qwen labels",
    )
    expected_status = (
        "LEGACY_BINARY_REPLICATION_GO"
        if actual.get("legacy_binary_replication_go") is True
        else "LEGACY_BINARY_REPLICATION_NO_GO"
    )
    require(actual.get("status") == expected_status, "decision/status mismatch")
    return {
        "status": actual["status"],
        "legacy_binary_replication_go": actual["legacy_binary_replication_go"],
        "raw_agreement": actual["raw_agreement"],
        "cohen_kappa": actual["cohen_kappa"],
        "confusion": actual["confusion_qwen_rows_mistral_columns"],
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
    parser.add_argument("--phase", choices=("reparse", "final"), default="final")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    config = load_config(args.config)
    report = {
        "schema_version": 1,
        "status": "PASS",
        "phase": args.phase,
        "protocol": config["experiment"]["protocol"],
        "reparse": reparse_checks(config),
    }
    if args.phase == "final":
        report["analysis"] = final_checks(args.config, config)
        output_path = Path(config["paths"]["guard"])
    else:
        output_path = Path(config["paths"]["reparse_guard"])
    write_json_atomic(output_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
