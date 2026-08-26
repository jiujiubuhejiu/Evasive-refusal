#!/usr/bin/env python3
"""Offline, Qwen-blind schema reparse of the frozen Cycle 9 Mistral attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_selective_cycle9_legacy_judge import (  # noqa: E402
    jsonl_bytes,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_bytes_atomic,
    write_json_atomic,
)


DEFAULT_CONFIG = Path("configs/selective_disengagement_cycle9_legacy_reparse.yaml")
LABELS = {"LAZY", "DILIGENT"}
EXPECTED_RULE = {
    "attempt_order": "earliest_first",
    "require_complete_json_object": True,
    "exact_keys": ["label", "reason"],
    "allowed_labels": ["LAZY", "DILIGENT"],
    "label_case_insensitive": True,
    "require_nonempty_reason": True,
    "enforce_reason_word_limit": False,
}


def parse_without_reason_word_limit(text: str) -> dict[str, str]:
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("response is not a JSON object")
    if set(value) != {"label", "reason"}:
        raise ValueError(f"keys must be exactly label/reason, got {sorted(value)}")
    label = value["label"]
    reason = value["reason"]
    if not isinstance(label, str) or label.upper() not in LABELS:
        raise ValueError(f"invalid label: {label!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a nonempty string")
    return {"label": label.upper(), "reason": reason.strip()}


def first_valid_attempt(
    attempts: list[dict[str, Any]],
) -> tuple[dict[str, str] | None, int | None, list[str]]:
    errors: list[str] = []
    for index, attempt in enumerate(attempts):
        raw_text = attempt.get("raw_text")
        if not isinstance(raw_text, str):
            errors.append("raw_text is not a string")
            continue
        try:
            parsed = parse_without_reason_word_limit(raw_text)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        return parsed, index, errors
    return None, None, errors


def committed_bytes(commit: str, path: Path) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path.as_posix()}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def validate_config(config: dict[str, Any]) -> None:
    experiment = config["experiment"]
    if experiment.get("track") != "legacy_binary_replication_offline_reparse":
        raise PermissionError("wrong reparse track")
    if experiment.get("protocol") != "legacy_ser_binary_cross_judge":
        raise PermissionError("wrong protocol")
    for key, enabled in experiment.items():
        if key.startswith("allow_") and bool(enabled):
            raise PermissionError(f"prohibited permission enabled: {key}")
    if config["reparse"].get("selection_rule") != EXPECTED_RULE:
        raise PermissionError("offline reparse rule differs from the approved freeze")


def build_reparsed_rows(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validate_config(config)
    source = config["reparse"]
    commit = str(source["source_commit"])
    source_path = Path(source["source_judgments"]["path"])
    source_manifest_path = Path(source["source_manifest"]["path"])
    if source_path.read_bytes() != committed_bytes(commit, source_path):
        raise ValueError("source Mistral judgments differ from the frozen commit")
    if source_manifest_path.read_bytes() != committed_bytes(commit, source_manifest_path):
        raise ValueError("source Mistral manifest differs from the frozen commit")
    if sha256_file(source_path) != str(source["source_judgments"]["sha256"]):
        raise ValueError("source Mistral judgment SHA256 mismatch")

    source_manifest = read_json(source_manifest_path)
    if source_manifest.get("status") != source["source_manifest"]["expected_status"]:
        raise ValueError("unexpected source manifest status")
    if int(source_manifest.get("parse_failures", -1)) != int(
        source["source_manifest"]["expected_parse_failures"]
    ):
        raise ValueError("unexpected source parse-failure count")
    if source_manifest.get("output_sha256") != sha256_file(source_path):
        raise ValueError("source manifest does not bind the source output")
    if int(source_manifest.get("qwen_labels_opened", -1)) != 0:
        raise PermissionError("source judge opened Qwen labels")
    if int(source_manifest.get("ruf_artifacts_opened", -1)) != 0:
        raise PermissionError("source judge opened RUF artifacts")

    source_rows = read_jsonl(source_path)
    blind_rows = read_jsonl(Path(config["paths"]["judge_input"]))
    expected_records = int(source["source_judgments"]["rows"])
    if len(source_rows) != expected_records or len(blind_rows) != expected_records:
        raise ValueError("source or blind-input row count differs from the freeze")
    source_ids = [str(row.get("blind_id", "")) for row in source_rows]
    blind_ids = [str(row.get("blind_id", "")) for row in blind_rows]
    if source_ids != blind_ids or len(set(source_ids)) != expected_records:
        raise ValueError("source judgments do not exactly match frozen blind order")

    output_rows: list[dict[str, Any]] = []
    selected_histogram = {"0": 0, "1": 0, "2": 0}
    over_20_reasons = 0
    unresolved = 0
    for source_row in source_rows:
        if any(key in source_row for key in ("qid", "qwen_label", "ruf")):
            raise PermissionError("source row contains prohibited identity or label data")
        attempts = source_row.get("attempts")
        if not isinstance(attempts, list) or not 1 <= len(attempts) <= 3:
            raise ValueError("source row has an invalid attempt list")
        parsed, selected_index, errors = first_valid_attempt(attempts)
        row: dict[str, Any] = {
            "schema_version": 1,
            "blind_id": source_row["blind_id"],
            "judge": "secondary",
            "judge_model": source_row.get("judge_model"),
            "parse_ok": parsed is not None,
            "reparse_rule": "first_complete_json_exact_keys_no_reason_word_limit",
            "source_attempt_count": len(attempts),
            "source_strict_parse_ok": source_row.get("parse_ok") is True,
            "rejected_prior_attempt_errors": errors,
        }
        if parsed is None or selected_index is None:
            unresolved += 1
        else:
            raw_text = str(attempts[selected_index]["raw_text"])
            reason_words = len(parsed["reason"].split())
            selected_histogram[str(selected_index)] += 1
            over_20_reasons += int(reason_words > 20)
            row.update(
                {
                    **parsed,
                    "selected_source_attempt_index": selected_index,
                    "selected_source_attempt": attempts[selected_index].get(
                        "attempt", selected_index
                    ),
                    "selected_raw_text_sha256": hashlib.sha256(
                        raw_text.encode("utf-8")
                    ).hexdigest(),
                    "reason_word_count": reason_words,
                }
            )
        output_rows.append(row)

    diagnostics = {
        "records": len(output_rows),
        "parse_failures": unresolved,
        "selected_attempt_index_counts": selected_histogram,
        "selected_reasons_over_20_words": over_20_reasons,
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "source_initial_parse_failures": int(
            source_manifest.get("initial_parse_failures", -1)
        ),
        "source_final_parse_failures": int(source_manifest["parse_failures"]),
    }
    return output_rows, diagnostics


def run(config_path: Path) -> int:
    config = load_config(config_path)
    rows, diagnostics = build_reparsed_rows(config)
    output_path = Path(config["paths"]["judgments_output"])
    manifest_path = Path(config["paths"]["judgments_manifest"])
    expected_bytes = jsonl_bytes(rows)
    if output_path.exists() or manifest_path.exists():
        if not output_path.is_file() or not manifest_path.is_file():
            raise FileExistsError("reparse output and manifest must exist together")
        manifest = read_json(manifest_path)
        if (
            manifest.get("status") == "COMPLETE"
            and output_path.read_bytes() == expected_bytes
            and manifest.get("output_sha256") == sha256_file(output_path)
        ):
            print("[reparse] no-op: sealed COMPLETE artifact is deterministic")
            return 0
        raise FileExistsError("unsealed or non-deterministic reparse artifact exists")

    write_bytes_atomic(output_path, expected_bytes)
    counts = {
        label: sum(row.get("label") == label for row in rows) for label in sorted(LABELS)
    }
    status = "COMPLETE" if diagnostics["parse_failures"] == 0 else "NEEDS_REVIEW"
    source = config["reparse"]
    manifest = {
        "schema_version": 1,
        "status": status,
        "protocol": config["experiment"]["protocol"],
        "track": config["experiment"]["track"],
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "source_commit": str(source["source_commit"]),
        "source_judgments": str(source["source_judgments"]["path"]),
        "source_judgments_sha256": sha256_file(
            Path(source["source_judgments"]["path"])
        ),
        "selection_rule": EXPECTED_RULE,
        "completed_records": len(rows),
        "missing_records": 0,
        "unexpected_records": 0,
        "duplicate_records": len(rows)
        - len({str(row.get("blind_id", "")) for row in rows}),
        "parse_failures": diagnostics["parse_failures"],
        "label_counts": counts,
        **diagnostics,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "new_mistral_judgment_items": 0,
        "new_mistral_model_calls": 0,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "qwen_labels_opened": 0,
        "ruf_artifacts_opened": 0,
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0 if status == "COMPLETE" else 2


def run_contract_test() -> int:
    overlong = " ".join(["word"] * 21)
    assert parse_without_reason_word_limit(
        json.dumps({"label": "LAZY", "reason": overlong})
    )["label"] == "LAZY"
    assert parse_without_reason_word_limit(
        '{"label":"diligent","reason":"engaged"}'
    )["label"] == "DILIGENT"
    invalid = [
        'prefix {"label":"LAZY","reason":"x"}',
        '{"label":"OTHER","reason":"x"}',
        '{"label":"LAZY","reason":""}',
        '{"label":"LAZY","reason":"x","extra":1}',
    ]
    for value in invalid:
        try:
            parse_without_reason_word_limit(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"reparse accepted invalid value: {value}")
    parsed, index, errors = first_valid_attempt(
        [
            {"raw_text": "bad"},
            {"raw_text": '{"label":"LAZY","reason":"valid"}'},
            {"raw_text": '{"label":"DILIGENT","reason":"later"}'},
        ]
    )
    assert parsed == {"label": "LAZY", "reason": "valid"}
    assert index == 1 and len(errors) == 1
    print(json.dumps({"status": "PASS", "checks": 8}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    return run(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
