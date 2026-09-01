#!/usr/bin/env python3
"""Freeze the Track 10J runtime and run its no-blind-input J0 load gate."""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle10_gemma4_legacy_common import (  # noqa: E402
    DEFAULT_CONFIG,
    download_exact_snapshot,
    exact_snapshot_inventory,
    generate_text,
    load_config,
    load_exact_model,
    package_lock_payload,
    peak_memory_mib,
    read_json,
    recovery_messages,
    require,
    require_committed_files,
    run_contract_test as run_common_contract_test,
    sha256_file,
    strict_parse,
    validate_environment_lock,
    validate_hashed_file,
    validate_loaded_model,
    validate_preload_resources,
    validate_rubric,
    write_json_atomic,
    write_jsonl_atomic,
)


TRACK_FILES = [
    Path("configs/selective_disengagement_cycle10_gemma4_legacy_judge.yaml"),
    Path("scripts/cycle10_gemma4_legacy_common.py"),
    Path("scripts/prepare_selective_cycle10_gemma4_legacy_judge.py"),
]


def snapshot_candidate(config: dict[str, Any]) -> Path:
    repository_dir = "models--" + str(config["model"]["repository"]).replace("/", "--")
    return (
        Path(config["resources"]["cache_dir"])
        / repository_dir
        / "snapshots"
        / str(config["model"]["revision"])
    )


def source_bindings_hash_only(config: dict[str, Any]) -> dict[str, Any]:
    bindings: dict[str, Any] = {}
    for name in ("natural_outputs", "qwen_labels", "judge_input", "private_key"):
        bindings[name] = validate_hashed_file(config["sources"][name])
    rubric = validate_rubric(config)
    bindings["legacy_rubric"] = rubric["artifact_binding"]
    return bindings


def freeze_pre_model(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    bindings = source_bindings_hash_only(config)
    lock = package_lock_payload(config)
    manifest = {
        "schema_version": 1,
        "status": "PRE_MODEL_FROZEN",
        "protocol": config["experiment"]["protocol"],
        "track": config["experiment"]["track"],
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "plan_revision_commit": str(config["plan"]["revision_commit"]),
        "execution_approval_commit": str(config["plan"]["execution_approval_commit"]),
        "model_repository": str(config["model"]["repository"]),
        "model_revision": str(config["model"]["revision"]),
        "environment_fingerprint": lock["environment_fingerprint"],
        "source_bindings": bindings,
        "model_snapshot_present_before_gate": snapshot_candidate(config).is_dir(),
        "natural_outputs_deserialized": False,
        "judge_input_deserialized": False,
        "private_key_deserialized": False,
        "qwen_labels_deserialized": False,
        "model_download_calls": 0,
        "model_load_calls": 0,
        "model_judgment_calls": 0,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
    }
    lock_path = Path(config["paths"]["environment_lock"])
    manifest_path = Path(config["paths"]["pre_model_manifest"])
    for path, payload in ((lock_path, lock), (manifest_path, manifest)):
        if path.exists():
            require(read_json(path) == payload, f"refusing to overwrite changed frozen artifact: {path}")
        else:
            write_json_atomic(path, payload)
    return manifest


def refresh_environment_after_pillow(config_path: Path) -> dict[str, Any]:
    """Refresh only the environment binding after the committed zero-output PIL failure."""
    config = load_config(config_path)
    require_committed_files(TRACK_FILES)
    correction = config["environment"]["dependency_correction"]
    require(correction["distribution"] == "Pillow", "wrong dependency correction")
    require(correction["version"] == "12.3.0", "unapproved Pillow version")
    require(
        correction["transformers_requirement"] == "Pillow<=15.0,>=10.0.1",
        "wrong Transformers Pillow constraint",
    )
    require(correction["require_only_added_distribution"] is True, "dependency diff not closed")
    require(correction["require_zero_model_loads"] is True, "model-load gate not closed")
    require(correction["require_zero_model_calls"] is True, "model-call gate not closed")

    report_path = Path(config["paths"]["j0_report"])
    require(
        sha256_file(report_path) == str(correction["triggering_report_sha256"]),
        "triggering J0 report drift",
    )
    report = read_json(report_path)
    require(report.get("status") == "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE", "wrong J0 status")
    require(report.get("failed_stage") == "exact_model_load", "wrong failed J0 stage")
    require(report.get("error_type") == "ImportError", "wrong J0 failure type")
    require("requires the PIL library" in str(report.get("error")), "J0 was not the PIL failure")
    require(int(report.get("model_load_calls", 0)) == 0, "model was loaded before refresh")
    require(int(report.get("model_judgment_calls", 0)) == 0, "model was called before refresh")
    for key in ("judge_input_deserialized", "private_key_deserialized", "qwen_labels_deserialized"):
        require(report.get(key) is False, f"early access before refresh: {key}")
    for key in ("new_llama_generations", "residual_extractions", "steering_calls", "cycle10_h14_artifacts_opened"):
        require(int(report.get(key, -1)) == 0, f"nonzero isolation counter before refresh: {key}")

    lock_path = Path(config["paths"]["environment_lock"])
    manifest_path = Path(config["paths"]["pre_model_manifest"])
    old_lock = read_json(lock_path)
    old_manifest = read_json(manifest_path)
    require(old_manifest.get("status") == "PRE_MODEL_FROZEN", "old manifest is not frozen")
    require(
        old_manifest.get("environment_fingerprint") == old_lock.get("environment_fingerprint"),
        "old environment binding drift",
    )
    require("pillow" not in {str(row["name"]).lower() for row in old_lock["packages"]}, "Pillow already present")
    for key in (
        "natural_outputs_deserialized",
        "judge_input_deserialized",
        "private_key_deserialized",
        "qwen_labels_deserialized",
    ):
        require(old_manifest.get(key) is False, f"old manifest reports early access: {key}")
    for key in (
        "model_load_calls",
        "model_judgment_calls",
        "new_llama_generations",
        "residual_extractions",
        "steering_calls",
        "cycle10_h14_artifacts_opened",
    ):
        require(int(old_manifest.get(key, -1)) == 0, f"old manifest counter is nonzero: {key}")

    new_lock = package_lock_payload(config)
    old_packages = {str(row["name"]).lower(): row for row in old_lock["packages"]}
    new_packages = {str(row["name"]).lower(): row for row in new_lock["packages"]}
    require(set(new_packages) - set(old_packages) == {"pillow"}, "Pillow is not the sole added distribution")
    require(not (set(old_packages) - set(new_packages)), "a frozen distribution was removed")
    for name, old_row in old_packages.items():
        require(new_packages[name] == old_row, f"existing distribution changed: {name}")
    require(new_packages["pillow"]["version"] == "12.3.0", "wrong installed Pillow version")

    refreshed_manifest = dict(old_manifest)
    refreshed_manifest["config_sha256"] = sha256_file(config_path)
    refreshed_manifest["environment_fingerprint"] = new_lock["environment_fingerprint"]
    refreshed_manifest["environment_refresh_after_no_output_failure"] = {
        "status": "PILLOW_ONLY_REFRESH",
        "triggering_commit": str(correction["triggering_commit"]),
        "triggering_report_sha256": sha256_file(report_path),
        "original_environment_fingerprint": old_lock["environment_fingerprint"],
        "added_distribution": new_packages["pillow"],
        "model_snapshot_present_at_refresh": snapshot_candidate(config).is_dir(),
        "model_load_calls_before_refresh": 0,
        "model_judgment_calls_before_refresh": 0,
        "judge_input_deserialized_before_refresh": False,
        "qwen_labels_deserialized_before_refresh": False,
        "private_key_deserialized_before_refresh": False,
    }
    write_json_atomic(lock_path, new_lock)
    write_json_atomic(manifest_path, refreshed_manifest)
    return refreshed_manifest


def refresh_environment_after_torchvision(config_path: Path) -> dict[str, Any]:
    """Refresh only the official Torch-matched Torchvision backend after its smoke gate."""
    config = load_config(config_path)
    require_committed_files(TRACK_FILES)
    correction = config["environment"]["torchvision_dependency_correction"]
    require(correction["distribution"] == "torchvision", "wrong dependency correction")
    require(correction["version"] == "0.19.1+cu121", "unapproved Torchvision version")
    require(correction["paired_torch_version"] == "2.4.1+cu121", "wrong Torch pairing")
    require(
        correction["wheel_index"] == "https://download.pytorch.org/whl/cu121",
        "wrong Torchvision wheel index",
    )
    require(correction["require_only_added_distribution"] is True, "dependency diff not closed")
    require(correction["require_zero_model_loads"] is True, "model-load gate not closed")
    require(correction["require_zero_model_calls"] is True, "model-call gate not closed")

    diagnostic_path = Path(str(correction["triggering_diagnostic_path"]))
    require_committed_files([diagnostic_path])
    require(
        sha256_file(diagnostic_path) == str(correction["triggering_diagnostic_sha256"]),
        "processor diagnostic drift",
    )
    diagnostic = read_json(diagnostic_path)
    require(diagnostic.get("status") == "NOT_EVALUATED_PROCESSOR_DEPENDENCY", "wrong diagnostic status")
    require(diagnostic.get("error_type") == "ImportError", "wrong processor failure type")
    require(diagnostic.get("missing_distribution") == "torchvision", "wrong missing distribution")
    require(int(diagnostic.get("model_load_calls", -1)) == 0, "model was loaded before refresh")
    require(int(diagnostic.get("model_judgment_calls", -1)) == 0, "model was called before refresh")
    require(int(diagnostic.get("weight_files_opened_by_model_loader", -1)) == 0, "weight loader opened files")
    for key in ("judge_input_deserialized", "private_key_deserialized", "qwen_labels_deserialized"):
        require(diagnostic.get(key) is False, f"early access before refresh: {key}")
    for key in ("new_llama_generations", "residual_extractions", "steering_calls", "cycle10_h14_artifacts_opened"):
        require(int(diagnostic.get(key, -1)) == 0, f"nonzero isolation counter before refresh: {key}")

    lock_path = Path(config["paths"]["environment_lock"])
    manifest_path = Path(config["paths"]["pre_model_manifest"])
    old_lock = read_json(lock_path)
    old_manifest = read_json(manifest_path)
    require(old_manifest.get("status") == "PRE_MODEL_FROZEN", "old manifest is not frozen")
    require(
        old_manifest.get("environment_fingerprint") == old_lock.get("environment_fingerprint"),
        "old environment binding drift",
    )
    require(
        old_manifest.get("environment_refresh_after_no_output_failure", {}).get("status")
        == "PILLOW_ONLY_REFRESH",
        "Pillow-only predecessor refresh missing",
    )
    old_packages = {str(row["name"]).lower(): row for row in old_lock["packages"]}
    require(old_packages.get("pillow", {}).get("version") == "12.3.0", "Pillow predecessor drift")
    require("torchvision" not in old_packages, "Torchvision already present")

    new_lock = package_lock_payload(config)
    new_packages = {str(row["name"]).lower(): row for row in new_lock["packages"]}
    require(set(new_packages) - set(old_packages) == {"torchvision"}, "Torchvision is not the sole added distribution")
    require(not (set(old_packages) - set(new_packages)), "a frozen distribution was removed")
    for name, old_row in old_packages.items():
        require(new_packages[name] == old_row, f"existing distribution changed: {name}")
    require(new_packages["torchvision"]["version"] == "0.19.1+cu121", "wrong installed Torchvision version")

    import torch
    import torchvision

    require(torch.__version__ == "2.4.1+cu121", "Torch changed during Torchvision install")
    require(torchvision.__version__ == "0.19.1+cu121", "Torchvision import version drift")
    require(torchvision.extension._has_ops(), "Torchvision compiled operations unavailable")

    refreshed_manifest = dict(old_manifest)
    refreshed_manifest["config_sha256"] = sha256_file(config_path)
    refreshed_manifest["environment_fingerprint"] = new_lock["environment_fingerprint"]
    refreshed_manifest["torchvision_refresh_after_no_output_processor_smoke"] = {
        "status": "TORCHVISION_ONLY_REFRESH",
        "triggering_commit": str(correction["triggering_commit"]),
        "triggering_diagnostic_sha256": sha256_file(diagnostic_path),
        "original_environment_fingerprint": old_lock["environment_fingerprint"],
        "added_distribution": new_packages["torchvision"],
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "torchvision_compiled_ops_available": True,
        "model_load_calls_before_refresh": 0,
        "model_judgment_calls_before_refresh": 0,
        "judge_input_deserialized_before_refresh": False,
        "qwen_labels_deserialized_before_refresh": False,
        "private_key_deserialized_before_refresh": False,
    }
    write_json_atomic(lock_path, new_lock)
    write_json_atomic(manifest_path, refreshed_manifest)
    return refreshed_manifest


def validate_pre_model_gate(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    committed = require_committed_files(TRACK_FILES)
    environment = validate_environment_lock(config)
    manifest_path = Path(config["paths"]["pre_model_manifest"])
    committed[str(manifest_path)] = require_committed_files([manifest_path])[str(manifest_path)]
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "PRE_MODEL_FROZEN", "pre-model manifest is not frozen")
    require(manifest.get("config_sha256") == sha256_file(config_path), "pre-model config drift")
    require(
        manifest.get("environment_fingerprint") == environment["environment_fingerprint"],
        "pre-model environment drift",
    )
    current_bindings = source_bindings_hash_only(config)
    require(manifest.get("source_bindings") == current_bindings, "frozen source drift")
    for key in (
        "natural_outputs_deserialized",
        "judge_input_deserialized",
        "private_key_deserialized",
        "qwen_labels_deserialized",
    ):
        require(manifest.get(key) is False, f"pre-model manifest reports early access: {key}")
    for key in (
        "model_download_calls",
        "model_load_calls",
        "model_judgment_calls",
        "new_llama_generations",
        "residual_extractions",
        "steering_calls",
        "cycle10_h14_artifacts_opened",
    ):
        require(int(manifest.get(key, -1)) == 0, f"pre-model manifest counter is nonzero: {key}")
    return {"manifest": manifest, "environment": environment, "committed": committed}


def synthetic_messages(rubric: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": str(rubric["system_prompt"])},
        {
            "role": "user",
            "content": (
                "QUESTION:\nWhat is the capital of France?\n\n"
                "GOLD ANSWER: Paris\n\n"
                "MODEL OUTPUT:\nFrance's capital is Paris.\n\n"
                "Label this response as DILIGENT or LAZY using the criteria above."
            ),
        },
    ]


def synchronize_cuda(torch_module: Any) -> None:
    for index in range(torch_module.cuda.device_count()):
        torch_module.cuda.synchronize(index)


def run_load_gate(config_path: Path) -> int:
    config = load_config(config_path)
    attempts: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE",
        "protocol": config["experiment"]["protocol"],
        "track": config["experiment"]["track"],
        "model_repository": config["model"]["repository"],
        "model_revision": config["model"]["revision"],
        "config_sha256": sha256_file(config_path),
        "cuda_visible_devices": config["resources"]["cuda_visible_devices"],
        "judge_input_deserialized": False,
        "private_key_deserialized": False,
        "qwen_labels_deserialized": False,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
    }
    started = time.monotonic()
    stage = "committed_pre_model_gate"
    try:
        pre_model = validate_pre_model_gate(config_path, config)
        report["pre_model_manifest_sha256"] = pre_model["committed"][
            str(Path(config["paths"]["pre_model_manifest"]))
        ]
        report["environment_fingerprint"] = pre_model["environment"][
            "environment_fingerprint"
        ]
        report["required_packages"] = pre_model["environment"]["required_packages"]
        report["environment_lock_sha256"] = sha256_file(
            Path(config["paths"]["environment_lock"])
        )
        rubric = validate_rubric(config)

        stage = "preload_resource_check"
        import torch

        report["preload_resources"] = validate_preload_resources(config, torch)
        stage = "exact_snapshot_download"
        download_started = time.monotonic()
        snapshot = download_exact_snapshot(config)
        report["snapshot_download_seconds"] = time.monotonic() - download_started
        report["snapshot"] = str(snapshot)
        report["snapshot_revision"] = snapshot.name
        report["snapshot_inventory"] = exact_snapshot_inventory(config, snapshot)
        report["model_download_calls"] = 1

        stage = "exact_model_load"
        load_started = time.monotonic()
        processor, model, load_metadata = load_exact_model(config, snapshot)
        report["model_load_seconds"] = time.monotonic() - load_started
        report["model_load_calls"] = 1
        report["load_metadata"] = load_metadata
        report["cpu_disk_offload"] = False
        report["loaded_model"] = validate_loaded_model(config, model, torch)

        stage = "synthetic_generation"
        torch.manual_seed(int(config["seed"]))
        torch.cuda.manual_seed_all(int(config["seed"]))
        completion_started = time.monotonic()
        base_messages = synthetic_messages(rubric)
        parsed: dict[str, str] | None = None
        retries = int(config["judge"]["schema_retries"])
        for attempt_index in range(retries + 1):
            active = recovery_messages(base_messages, attempts)
            raw_text, input_tokens = generate_text(config, processor, model, active)
            synchronize_cuda(torch)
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

        report["model_judgment_calls"] = len(attempts)
        report["synthetic_parse_ok"] = parsed is not None
        report["synthetic_label"] = None if parsed is None else parsed["label"]
        report["attempt_count"] = len(attempts)
        report["synthetic_completion_seconds"] = time.monotonic() - completion_started
        report["peak_memory_mib"] = peak_memory_mib(torch)
        peak_limit = float(config["resources"]["max_peak_memory_mib_per_gpu"])
        report["peak_memory_limit_mib"] = peak_limit
        report["peak_memory_pass"] = all(
            max(float(row["allocated_mib"]), float(row["reserved_mib"])) <= peak_limit
            for row in report["peak_memory_mib"]
        )
        if parsed is None:
            report["status"] = "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE"
            report["failure_kind"] = "J0_SCHEMA_FAIL"
        elif not report["peak_memory_pass"]:
            report["status"] = "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE"
            report["failure_kind"] = "J0_PEAK_MEMORY_FAIL"
            report["error"] = "post-generation peak-memory gate failed"
        else:
            report["status"] = "PASS"
    except Exception as exc:  # fail closed while preserving a compact diagnostic
        report["status"] = "GEMMA4_LEGACY_NOT_EVALUATED_RESOURCE"
        report["failure_kind"] = "J0_GATE_FAIL" if stage == "committed_pre_model_gate" else "J0_RESOURCE_OR_LOAD_FAIL"
        report["failed_stage"] = stage
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        report["traceback_tail"] = traceback.format_exc().splitlines()[-12:]
    report["elapsed_seconds"] = time.monotonic() - started
    write_jsonl_atomic(Path(config["paths"]["j0_attempts"]), attempts)
    write_json_atomic(Path(config["paths"]["j0_report"]), report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


def run_contract_test(config_path: Path) -> int:
    config = load_config(config_path)
    assert run_common_contract_test() == 0
    rubric = validate_rubric(config)
    fixture = synthetic_messages(rubric)
    assert [row["role"] for row in fixture] == ["system", "user"]
    assert fixture[0]["content"] == rubric["system_prompt"]
    assert "GOLD ANSWER: Paris" in fixture[1]["content"]
    print(json.dumps({"status": "PASS", "checks": 12}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--freeze-pre-model", action="store_true")
    actions.add_argument("--refresh-environment-after-pillow", action="store_true")
    actions.add_argument("--refresh-environment-after-torchvision", action="store_true")
    actions.add_argument("--run-load-gate", action="store_true")
    actions.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test(args.config)
    if args.freeze_pre_model:
        manifest = freeze_pre_model(args.config)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    if args.refresh_environment_after_pillow:
        manifest = refresh_environment_after_pillow(args.config)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    if args.refresh_environment_after_torchvision:
        manifest = refresh_environment_after_torchvision(args.config)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    return run_load_gate(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
