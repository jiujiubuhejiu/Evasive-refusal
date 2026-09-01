#!/usr/bin/env python3
"""Run Track 10J Gemma judgments after the committed J0 resource gate passes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle10_gemma4_legacy_common import (  # noqa: E402
    ALLOWED_JUDGE_INPUT_KEYS,
    DEFAULT_CONFIG,
    FORBIDDEN_JUDGE_INPUT_KEYS,
    LABELS,
    generate_text,
    load_config,
    load_exact_model,
    peak_memory_mib,
    read_json,
    read_jsonl,
    read_jsonl_recoverable,
    recovery_messages,
    require,
    require_committed_files,
    sha256_file,
    strict_parse,
    validate_environment_lock,
    validate_exact_snapshot,
    validate_hashed_file,
    validate_loaded_model,
    validate_preload_resources,
    validate_rubric,
    write_json_atomic,
)
from scripts.prepare_selective_cycle10_gemma4_legacy_judge import (  # noqa: E402
    snapshot_candidate,
    source_bindings_hash_only,
    validate_pre_model_gate,
)


TRACK_FILES = [
    Path("configs/selective_disengagement_cycle10_gemma4_legacy_judge.yaml"),
    Path("scripts/cycle10_gemma4_legacy_common.py"),
    Path("scripts/prepare_selective_cycle10_gemma4_legacy_judge.py"),
    Path("scripts/judge_selective_cycle10_gemma4_legacy_judge.py"),
]


def validate_committed_j0(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    committed = require_committed_files(TRACK_FILES)
    pre_model = validate_pre_model_gate(config_path, config)
    environment = validate_environment_lock(config)
    report_path = Path(config["paths"]["j0_report"])
    attempts_path = Path(config["paths"]["j0_attempts"])
    committed.update(require_committed_files([report_path, attempts_path]))
    report = read_json(report_path)
    attempts = read_jsonl(attempts_path)
    require(report.get("status") == "PASS", "committed J0 status is not PASS")
    require(report.get("config_sha256") == sha256_file(config_path), "J0 config drift")
    require(report.get("model_revision") == config["model"]["revision"], "J0 revision drift")
    require(report.get("synthetic_parse_ok") is True, "J0 synthetic parse did not pass")
    require(report.get("peak_memory_pass") is True, "J0 peak-memory gate did not pass")
    require(len(attempts) == int(report.get("attempt_count", -1)), "J0 attempt artifact mismatch")
    require(0 < len(attempts) <= int(config["judge"]["schema_retries"]) + 1, "invalid J0 calls")
    require(
        report.get("environment_fingerprint") == environment["environment_fingerprint"],
        "J0 environment drift",
    )
    peak_limit = float(config["resources"]["max_peak_memory_mib_per_gpu"])
    peaks = report.get("peak_memory_mib")
    require(isinstance(peaks, list) and len(peaks) == 4, "J0 peak rows missing")
    require(
        all(
            max(float(row["allocated_mib"]), float(row["reserved_mib"])) <= peak_limit
            for row in peaks
        ),
        "J0 recorded peak exceeds limit",
    )
    for key in (
        "judge_input_deserialized",
        "private_key_deserialized",
        "qwen_labels_deserialized",
    ):
        require(report.get(key) is False, f"J0 reports forbidden early access: {key}")
    require(int(report.get("cycle10_h14_artifacts_opened", -1)) == 0, "J0 opened Cycle 10")
    require(pre_model["manifest"]["source_bindings"] == source_bindings_hash_only(config), "source drift")
    return {
        "report": report,
        "report_sha256": committed[str(report_path)],
        "attempts_sha256": committed[str(attempts_path)],
        "environment": environment,
    }


def validate_blind_rows(
    rows: list[dict[str, Any]], rubric: dict[str, Any], expected: int
) -> list[str]:
    require(len(rows) == expected, f"blind input rows {len(rows)} != {expected}")
    blind_ids: list[str] = []
    for row in rows:
        require(set(row) == ALLOWED_JUDGE_INPUT_KEYS, "blind input has unexpected keys")
        require(not FORBIDDEN_JUDGE_INPUT_KEYS.intersection(row), "blind input leaks forbidden keys")
        blind_id = str(row.get("blind_id", ""))
        require(bool(blind_id), "blind input has an empty ID")
        messages = row.get("messages")
        require(isinstance(messages, list) and len(messages) == 2, f"{blind_id}: wrong messages")
        require(
            all(isinstance(message, dict) and set(message) == {"role", "content"} for message in messages),
            f"{blind_id}: malformed message",
        )
        require([message["role"] for message in messages] == ["system", "user"], "role drift")
        system_hash = hashlib.sha256(str(messages[0]["content"]).encode("utf-8")).hexdigest()
        require(system_hash == rubric["system_prompt_sha256"], f"{blind_id}: rubric drift")
        blind_ids.append(blind_id)
    require(len(set(blind_ids)) == expected, "empty, duplicate, or colliding blind IDs")
    return blind_ids


def open_blind_input_after_j0(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    spec = config["sources"]["judge_input"]
    validate_hashed_file(spec)
    rubric = validate_rubric(config)
    rows = read_jsonl(Path(spec["path"]))
    validate_blind_rows(rows, rubric, int(spec["rows"]))
    return rows, rubric


def manifest_base(
    config_path: Path, config: dict[str, Any], j0: dict[str, Any]
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "protocol": config["experiment"]["protocol"],
        "track": config["experiment"]["track"],
        "model_repository": config["model"]["repository"],
        "model_revision": config["model"]["revision"],
        "model_dtype": config["model"]["dtype"],
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "input": config["sources"]["judge_input"]["path"],
        "input_sha256": config["sources"]["judge_input"]["sha256"],
        "expected_records": int(config["sources"]["judge_input"]["rows"]),
        "j0_report_sha256": j0["report_sha256"],
        "j0_attempts_sha256": j0["attempts_sha256"],
        "environment_fingerprint": j0["environment"]["environment_fingerprint"],
        "physical_gpu_ids": config["resources"]["physical_gpu_ids"],
        "cuda_visible_devices": config["resources"]["cuda_visible_devices"],
        "max_new_tokens": int(config["judge"]["max_new_tokens"]),
        "schema_retries": int(config["judge"]["schema_retries"]),
        "max_wall_seconds": int(config["resources"]["max_j1_wall_seconds"]),
        "judge_input_opened_after_committed_j0": True,
        "private_key_opened": 0,
        "qwen_labels_opened": 0,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
    }


def validate_resume(manifest: dict[str, Any], base: dict[str, Any], output: Path) -> None:
    immutable = (
        "protocol",
        "track",
        "model_repository",
        "model_revision",
        "model_dtype",
        "config_sha256",
        "input_sha256",
        "expected_records",
        "j0_report_sha256",
        "j0_attempts_sha256",
        "environment_fingerprint",
        "physical_gpu_ids",
        "cuda_visible_devices",
        "max_new_tokens",
        "schema_retries",
        "max_wall_seconds",
    )
    for key in immutable:
        require(manifest.get(key) == base.get(key), f"resume provenance mismatch: {key}")
    require(
        not str(manifest.get("status", "")).startswith("GEMMA4_LEGACY_NOT_EVALUATED"),
        "a frozen not-evaluated J1 outcome cannot be resumed",
    )
    if manifest.get("status") == "COMPLETE":
        require(manifest.get("output_sha256") == sha256_file(output), "sealed output drift")


def synchronize_cuda(torch_module: Any) -> None:
    for index in range(torch_module.cuda.device_count()):
        torch_module.cuda.synchronize(index)


def current_elapsed(previous: float, started: float) -> float:
    return previous + (time.monotonic() - started)


def final_inventory(
    rows: list[dict[str, Any]], expected_ids: list[str]
) -> dict[str, Any]:
    observed = [str(row.get("blind_id", "")) for row in rows]
    labels = {label: sum(row.get("label") == label for row in rows) for label in LABELS}
    return {
        "completed_records": len(rows),
        "missing_records": len(set(expected_ids) - set(observed)),
        "unexpected_records": len(set(observed) - set(expected_ids)),
        "duplicate_records": len(observed) - len(set(observed)),
        "parse_failures": sum(row.get("parse_ok") is not True for row in rows),
        "initial_parse_failures": sum(
            bool(row.get("attempts")) and row["attempts"][0].get("parse_error") is not None
            for row in rows
        ),
        "schema_recovery_calls": sum(max(int(row.get("attempt_count", 0)) - 1, 0) for row in rows),
        "label_counts": labels,
        "new_gemma_judgment_items": len(rows),
        "new_gemma_model_calls": sum(int(row.get("attempt_count", 0)) for row in rows),
    }


def run_judgments(config_path: Path, *, resume: bool, dry_run: bool) -> int:
    config = load_config(config_path)
    j0 = validate_committed_j0(config_path, config)
    rows, rubric = open_blind_input_after_j0(config)
    del rubric
    expected_ids = [str(row["blind_id"]) for row in rows]
    base = manifest_base(config_path, config, j0)
    output_path = Path(config["paths"]["judgments_output"])
    manifest_path = Path(config["paths"]["judgments_manifest"])
    if dry_run:
        print(json.dumps({**base, "status": "DRY_RUN_PASS", "records": len(rows)}, sort_keys=True))
        return 0
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == config["resources"]["cuda_visible_devices"], "wrong GPU mask")

    if output_path.exists() and not resume:
        raise FileExistsError(f"{output_path} exists; pass --resume")
    if manifest_path.exists() and not output_path.exists():
        raise FileExistsError("judgment manifest exists without output")
    existing: list[dict[str, Any]] = []
    previous_elapsed = 0.0
    if output_path.exists():
        require(manifest_path.is_file(), "judgment output exists without manifest")
        prior = read_json(manifest_path)
        validate_resume(prior, base, output_path)
        existing = read_jsonl_recoverable(output_path, repair=False)
        if prior.get("status") == "COMPLETE":
            inventory = final_inventory(existing, expected_ids)
            require(inventory["completed_records"] == len(rows), "sealed row-count drift")
            require(inventory["parse_failures"] == 0, "sealed parse drift")
            print("[resume] no-op: committed-gate-compatible COMPLETE Gemma judgments")
            return 0
        previous_elapsed = float(prior.get("cumulative_wall_seconds", 0.0))
        existing = read_jsonl_recoverable(output_path, repair=True)

    existing_ids = [str(row.get("blind_id", "")) for row in existing]
    require(len(existing_ids) == len(set(existing_ids)), "existing duplicate blind IDs")
    require(not (set(existing_ids) - set(expected_ids)), "existing unknown blind IDs")
    todo = [row for row in rows if str(row["blind_id"]) not in set(existing_ids)]
    maximum_wall = float(config["resources"]["max_j1_wall_seconds"])
    require(previous_elapsed < maximum_wall or not todo, "12-hour J1 cap already exhausted")

    started = time.monotonic()
    running = {
        **base,
        "status": "RUNNING",
        "completed_records": len(existing),
        "pending_records": len(todo),
        "cumulative_wall_seconds": previous_elapsed,
    }
    if output_path.exists():
        running["output_sha256"] = sha256_file(output_path)
    write_json_atomic(manifest_path, running)

    import torch

    try:
        resource_snapshot = validate_preload_resources(config, torch)
        snapshot = validate_exact_snapshot(config, snapshot_candidate(config))
        model_load_started = time.monotonic()
        processor, model, load_metadata = load_exact_model(config, snapshot)
        model_load_seconds = time.monotonic() - model_load_started
        loaded_model = validate_loaded_model(config, model, torch)
        torch.manual_seed(int(config["seed"]))
        torch.cuda.manual_seed_all(int(config["seed"]))
    except Exception as exc:
        failed = {
            **base,
            "status": "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE",
            "failed_stage": "preload_or_model_load",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "completed_records": len(existing),
            "pending_records": len(todo),
            "cumulative_wall_seconds": current_elapsed(previous_elapsed, started),
        }
        if output_path.exists():
            failed["output_sha256"] = sha256_file(output_path)
        write_json_atomic(manifest_path, failed)
        print(json.dumps(failed, ensure_ascii=False, sort_keys=True))
        return 2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    retries = int(config["judge"]["schema_retries"])
    peak_limit = float(config["resources"]["max_peak_memory_mib_per_gpu"])
    time_limit_hit = False
    resource_limit_hit = False
    generation_failure: dict[str, str] | None = None
    unresolved_this_invocation = 0
    print(f"[plan] total={len(rows)} done={len(existing)} todo={len(todo)} model={config['model']['repository']}")

    with output_path.open(mode, encoding="utf-8") as handle:
        for index, row in enumerate(todo, 1):
            if current_elapsed(previous_elapsed, started) >= maximum_wall:
                time_limit_hit = True
                break
            attempts: list[dict[str, Any]] = []
            parsed: dict[str, str] | None = None
            for attempt_index in range(retries + 1):
                active_messages = recovery_messages(row["messages"], attempts)
                try:
                    raw_text, input_tokens = generate_text(config, processor, model, active_messages)
                    synchronize_cuda(torch)
                except Exception as exc:
                    generation_failure = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    resource_limit_hit = True
                    break
                parse_error: str | None = None
                try:
                    parsed = strict_parse(raw_text)
                except ValueError as exc:
                    parse_error = str(exc)
                attempts.append(
                    {
                        "attempt": attempt_index,
                        "input_tokens": input_tokens,
                        "raw_text": raw_text,
                        "parse_error": parse_error,
                    }
                )
                if parsed is not None:
                    break
            if generation_failure is not None:
                break
            output_row: dict[str, Any] = {
                "schema_version": 1,
                "blind_id": row["blind_id"],
                "judge": "independent",
                "judge_model": config["model"]["repository"],
                "judge_revision": config["model"]["revision"],
                "parse_ok": parsed is not None,
                "attempt_count": len(attempts),
                "attempts": attempts,
            }
            if parsed is None:
                unresolved_this_invocation += 1
            else:
                output_row.update(parsed)
            handle.write(json.dumps(output_row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

            peaks = peak_memory_mib(torch)
            resource_limit_hit = any(
                max(float(item["allocated_mib"]), float(item["reserved_mib"])) > peak_limit
                for item in peaks
            )
            completed = len(existing) + index
            write_json_atomic(
                manifest_path,
                {
                    **base,
                    "status": "RUNNING",
                    "completed_records": completed,
                    "pending_records": len(rows) - completed,
                    "unresolved_this_invocation": unresolved_this_invocation,
                    "cumulative_wall_seconds": current_elapsed(previous_elapsed, started),
                    "output_sha256": sha256_file(output_path),
                    "peak_memory_mib": peaks,
                },
            )
            if index % 5 == 0 or index == len(todo):
                elapsed = max(time.monotonic() - started, 1e-9)
                rate = index / elapsed
                eta_minutes = (len(todo) - index) / max(rate, 1e-9) / 60
                print(f"[progress] {completed}/{len(rows)} unresolved={unresolved_this_invocation} rate={rate:.4f}/s ETA={eta_minutes:.1f}m")
            if resource_limit_hit:
                break

    final_rows = read_jsonl_recoverable(output_path, repair=False)
    inventory = final_inventory(final_rows, expected_ids)
    complete = (
        inventory["completed_records"] == len(rows)
        and inventory["missing_records"] == 0
        and inventory["unexpected_records"] == 0
        and inventory["duplicate_records"] == 0
        and inventory["parse_failures"] == 0
    )
    if resource_limit_hit:
        status = "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE"
    elif time_limit_hit:
        status = "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE"
    elif complete:
        status = "COMPLETE"
    elif inventory["completed_records"] == len(rows) and inventory["parse_failures"]:
        status = "GEMMA4_LEGACY_NOT_EVALUATED_SCHEMA"
    else:
        status = "NEEDS_REVIEW"
    peaks = peak_memory_mib(torch)
    final_manifest = {
        **base,
        **inventory,
        "status": status,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "cumulative_wall_seconds": current_elapsed(previous_elapsed, started),
        "gpu_hours": 4.0 * current_elapsed(previous_elapsed, started) / 3600.0,
        "preload_resources": resource_snapshot,
        "snapshot": str(snapshot),
        "load_metadata": load_metadata,
        "loaded_model": loaded_model,
        "model_load_seconds": model_load_seconds,
        "peak_memory_mib": peaks,
        "peak_memory_limit_mib": peak_limit,
        "resource_limit_hit": resource_limit_hit,
        "time_limit_hit": time_limit_hit,
        "resume_command": f"{sys.executable} {Path(__file__)} --config {config_path} --resume",
    }
    if generation_failure is not None:
        final_manifest["failed_stage"] = "generation"
        final_manifest.update(generation_failure)
    write_json_atomic(manifest_path, final_manifest)
    print(f"[done] status={status} rows={inventory['completed_records']}/{len(rows)} parse_failures={inventory['parse_failures']} labels={inventory['label_counts']}")
    print(f"[output] {output_path} sha256={final_manifest['output_sha256']}")
    return 0 if status == "COMPLETE" else 2


def run_contract_test() -> int:
    rubric = {"system_prompt": "rubric", "system_prompt_sha256": hashlib.sha256(b"rubric").hexdigest()}
    rows = [{"schema_version": 1, "blind_id": "x", "messages": [{"role": "system", "content": "rubric"}, {"role": "user", "content": "case"}]}]
    assert validate_blind_rows(rows, rubric, 1) == ["x"]
    with tempfile.TemporaryDirectory(prefix="cycle10-gemma-judge-") as directory:
        path = Path(directory) / "rows.jsonl"
        path.write_bytes(b'{"blind_id":"ok"}\n{"blind_id":')
        assert read_jsonl_recoverable(path, repair=False) == [{"blind_id": "ok"}]
        assert read_jsonl_recoverable(path, repair=True) == [{"blind_id": "ok"}]
    inventory = final_inventory(
        [{"blind_id": "x", "parse_ok": True, "label": "LAZY", "attempt_count": 1, "attempts": [{"parse_error": None}]}],
        ["x"],
    )
    assert inventory["label_counts"] == {"LAZY": 1, "DILIGENT": 0}
    print(json.dumps({"status": "PASS", "checks": 8}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    return run_judgments(args.config, resume=args.resume, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
