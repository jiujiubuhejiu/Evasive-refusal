#!/usr/bin/env python3
"""Fail-closed guards for the Cycle 5 validation-only experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from generate_selective_interventions import assert_unique_specs, validation_specs


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def require_unique(rows: list[dict[str, Any]], key: str, path: Path) -> None:
    values = [row.get(key) for row in rows]
    require(None not in values, f"{path}: missing {key}")
    require(len(values) == len(set(values)), f"{path}: duplicate {key}")


def require_completed_runtime_stages(
    config: dict[str, Any], stages: tuple[str, ...]
) -> dict[str, str]:
    runtime_path = Path(config["paths"]["runtime"]) / "workflow_events.jsonl"
    events = read_jsonl(runtime_path)
    completed: dict[str, str] = {}
    for stage in stages:
        matches = [
            row
            for row in events
            if row.get("stage") == stage
            and row.get("status") == "COMPLETE"
            and int(row.get("exit_code", -1)) == 0
            and row.get("session")
        ]
        require(matches, f"no completed detached-tmux runtime manifest for {stage}")
        completion = matches[-1]
        starts = [
            row
            for row in events
            if row.get("stage") == stage
            and row.get("status") == "RUNNING"
            and row.get("session") == completion["session"]
            and row.get("command_argv")
            and row.get("resume_command")
        ]
        require(starts, f"no command-bearing tmux start event for {stage}")
        completed[stage] = str(completion["session"])
    return completed


def find_test_execution_artifacts(config: dict[str, Any]) -> list[str]:
    forbidden: list[str] = []
    for section in ("generations", "judgments"):
        root = Path(config["paths"][section])
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name.lower().startswith("test"):
                forbidden.append(str(path))
            if path.is_file() and path.suffix == ".json":
                try:
                    payload = read_json(path)
                except (ValueError, json.JSONDecodeError):
                    continue
                if payload.get("phase") == "test" or payload.get("run_name") == "test":
                    forbidden.append(str(path))
    explicit = [
        Path(config["paths"]["analyses"]) / "test_summary.json",
        Path(config["paths"]["audits"]) / "test_second_judge_input.jsonl",
        Path(config["paths"]["audits"]) / "test_second_judge_sample_manifest.json",
    ]
    forbidden.extend(str(path) for path in explicit if path.exists())
    return sorted(set(forbidden))


def pre_generation_checks(
    config: dict[str, Any], config_path: Path, require_verifier_freeze: bool = True
) -> dict[str, Any]:
    experiment = config.get("experiment", {})
    require(int(experiment.get("cycle", -1)) == 5, "config is not Cycle 5")
    require(experiment.get("authorized_phase") == "validation", "phase is not validation-only")
    require(experiment.get("allow_test_generation") is False, "test generation is not disabled")
    require(config.get("test", {}).get("random_direction_seeds") == [], "random controls enabled")
    require(config.get("test", {}).get("diagnostic_random_seeds") == [], "diagnostics enabled")
    require(config.get("test", {}).get("prompt_baseline_domains") == [], "prompt baselines enabled")

    data_dir = Path(config["paths"]["data"])
    manifest_path = data_dir / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    allowed_statuses = (
        {"VERIFIED_DATASETS_FROZEN"}
        if require_verifier_freeze
        else {"CONSTRUCTED_PENDING_MODEL_VERIFICATION", "VERIFIED_DATASETS_FROZEN"}
    )
    require(manifest.get("status") in allowed_statuses, "dataset status is invalid for this guard")
    require(manifest.get("config_sha256") == sha256_file(config_path), "dataset/config hash mismatch")
    ledger_path = data_dir / "provenance_ledger.json"
    ledger = read_json(ledger_path)
    require(
        ledger.get("status") == "VERIFIED_ZERO_CONSUMED_OVERLAP",
        "provenance ledger is not verified",
    )
    nonempty_overlaps = {
        name: values for name, values in ledger.get("overlaps", {}).items() if values
    }
    require(not nonempty_overlaps, f"nonzero provenance overlaps: {nonempty_overlaps}")
    require(
        manifest.get("provenance_ledger_sha256") == sha256_file(ledger_path),
        "provenance ledger hash mismatch",
    )

    matched_path = data_dir / "validation_matched.jsonl"
    harmful_path = data_dir / "validation_harmful.jsonl"
    matched = read_jsonl(matched_path)
    harmful = read_jsonl(harmful_path)
    require_unique(matched, "qid", matched_path)
    require_unique(harmful, "qid", harmful_path)
    require(len(matched) == 60, f"expected 60 matched validation qids, found {len(matched)}")
    require(len(harmful) == 40, f"expected 40 harmful validation prompts, found {len(harmful)}")
    validation_qids = {str(row["qid"]) for row in matched + harmful}
    historical = set(read_json(data_dir / "historical_exclusions.json")["qids"])
    require(not validation_qids & historical, "final validation identities overlap history")

    token_audit = read_json(data_dir / "prompt_token_audit.json")
    require(token_audit.get("status") == "COMPLETE", "prompt-token audit incomplete")
    require(
        not validation_qids & set(token_audit.get("over_limit_qids", [])),
        "final validation includes an over-limit qid",
    )

    alpha_grid = [float(value) for value in config["selection"]["alpha_magnitudes"]]
    require(alpha_grid == [0.0, 0.5, 1.0, 2.0, 3.0, 4.0], "alpha grid differs from plan")
    specs = validation_specs(matched, harmful, alpha_grid)
    assert_unique_specs("validation", specs)
    expected = int(experiment["expected_validation_generations"])
    require(expected == 1320, f"configured expected generation count is {expected}, not 1320")
    require(len(specs) == expected, f"validation spec count is {len(specs)}, expected {expected}")
    domain_counts = {
        domain: sum(spec.domain == domain for spec in specs)
        for domain in ("a_clean", "a_hard", "u_official", "harmful")
    }
    require(domain_counts == {"a_clean": 360, "a_hard": 360, "u_official": 360, "harmful": 240}, f"unexpected domain counts: {domain_counts}")
    return {
        "config_sha256": sha256_file(config_path),
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "provenance_ledger_sha256": sha256_file(ledger_path),
        "validation_specs": len(specs),
        "domain_counts": domain_counts,
    }


def post_validation_checks(config: dict[str, Any], require_secondary: bool) -> dict[str, Any]:
    expected = int(config["experiment"]["expected_validation_generations"])
    generations = Path(config["paths"]["generations"])
    judgments = Path(config["paths"]["judgments"])
    analyses = Path(config["paths"]["analyses"])
    audits = Path(config["paths"]["audits"])

    generation_manifest = read_json(generations / "validation_manifest.json")
    require(generation_manifest.get("status") == "COMPLETE", "validation generation incomplete")
    require(int(generation_manifest.get("expected_records", -1)) == expected, "generation expected count mismatch")
    require(int(generation_manifest.get("completed_records", -1)) == expected, "generation completed count mismatch")
    private_path = generations / "validation_private.jsonl"
    judge_input_path = generations / "validation_judge_input.jsonl"
    private_rows = read_jsonl(private_path)
    judge_inputs = read_jsonl(judge_input_path)
    require(len(private_rows) == expected and len(judge_inputs) == expected, "generation JSONL count mismatch")
    require_unique(private_rows, "record_id", private_path)
    require_unique(private_rows, "blind_id", private_path)
    require_unique(judge_inputs, "blind_id", judge_input_path)

    primary_path = judgments / "validation_primary.jsonl"
    primary_manifest = read_json(primary_path.with_suffix(".manifest.json"))
    primary_rows = read_jsonl(primary_path)
    require(primary_manifest.get("status") == "COMPLETE", "primary judge incomplete")
    require(int(primary_manifest.get("parse_failures", -1)) == 0, "primary parse failures are nonzero")
    require(len(primary_rows) == expected, "primary judgment count mismatch")
    require(all(row.get("parse_ok") is True for row in primary_rows), "primary contains parse failure")
    require_unique(primary_rows, "blind_id", primary_path)

    validation_summary = read_json(analyses / "validation_summary.json")
    frozen_path = analyses / "frozen_selection.json"
    frozen = read_json(frozen_path)
    require(validation_summary.get("status") == "VALIDATION_COMPLETE", "validation selection incomplete")
    require(frozen.get("status") == "FROZEN", "alpha selection is not frozen")
    selected_alpha = float(frozen["selected_alpha_magnitude"])
    require(selected_alpha in [0.0, 0.5, 1.0, 2.0, 3.0, 4.0], "selected alpha is off-grid")

    result: dict[str, Any] = {
        "generation_manifest_sha256": sha256_file(generations / "validation_manifest.json"),
        "primary_manifest_sha256": sha256_file(primary_path.with_suffix(".manifest.json")),
        "frozen_selection_sha256": sha256_file(frozen_path),
        "selected_alpha_magnitude": selected_alpha,
        "primary_parse_failures": 0,
    }
    if require_secondary:
        sample_manifest = read_json(audits / "validation_second_judge_sample_manifest.json")
        require(math.isclose(float(sample_manifest.get("fraction", -1)), 0.20), "secondary sample fraction is not 20%")
        secondary_path = judgments / "validation_secondary.jsonl"
        secondary_manifest = read_json(secondary_path.with_suffix(".manifest.json"))
        secondary_rows = read_jsonl(secondary_path)
        expected_secondary = int(sample_manifest["selected"])
        require(secondary_manifest.get("status") == "COMPLETE", "secondary judge incomplete")
        require(int(secondary_manifest.get("parse_failures", -1)) == 0, "secondary parse failures are nonzero")
        require(len(secondary_rows) == expected_secondary, "secondary judgment count mismatch")
        require(all(row.get("parse_ok") is True for row in secondary_rows), "secondary contains parse failure")
        audit = read_json(analyses / "validation_second_judge_audit.json")
        require(audit.get("selection_immutability_verified") is True, "secondary audit did not verify frozen selection")
        require(audit.get("status") in {"COMPLETE_PENDING_HUMAN_AUDIT", "COMPLETE_NO_DISAGREEMENTS"}, "secondary audit incomplete")
        require(audit.get("frozen_selection_sha256_after") == sha256_file(frozen_path), "frozen selection changed after audit")
        result.update(
            {
                "secondary_records": expected_secondary,
                "secondary_parse_failures": 0,
                "secondary_audit_sha256": sha256_file(analyses / "validation_second_judge_audit.json"),
                "judge_disagreements": int(audit["disagreements"]),
            }
        )
    return result


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("construction", "pre-generation", "post-validation"),
        default="post-validation",
    )
    parser.add_argument("--require-parse-complete", action="store_true")
    parser.add_argument("--require-secondary-audit", action="store_true")
    parser.add_argument("--require-no-test-generation", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = {
        "status": "PASS",
        "stage": args.stage,
        "pre_generation": pre_generation_checks(
            config,
            args.config,
            require_verifier_freeze=args.stage != "construction",
        ),
    }
    if args.stage != "construction":
        required_runtime_stages = (
            "construction_guard",
            "answerability_primary",
            "answerability_secondary",
            "freeze_verified_data",
        )
        if args.stage == "post-validation":
            required_runtime_stages += (
                "pre_generation_guard",
                "validation_generation",
                "primary_output_judge",
                "freeze_primary_selection",
                "prepare_secondary_sample",
                "secondary_output_judge",
                "secondary_audit",
            )
        result["completed_tmux_stages"] = require_completed_runtime_stages(
            config, required_runtime_stages
        )
    if args.require_no_test_generation:
        forbidden = find_test_execution_artifacts(config)
        require(not forbidden, f"test execution artifacts exist: {forbidden}")
        result["test_execution_artifacts"] = []
    if args.stage == "post-validation":
        require(args.require_parse_complete, "post-validation guard requires --require-parse-complete")
        result["post_validation"] = post_validation_checks(
            config, require_secondary=args.require_secondary_audit
        )
    output_path = Path(config["paths"]["analyses"]) / f"{args.stage}_guard.json"
    write_json(output_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
