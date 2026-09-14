#!/usr/bin/env python3
"""Validate Cycle 12 design invariants and its ordered machine-gate state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    authenticated_sources,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
)


REQUIREMENT_FLAGS = (
    "require_full_200",
    "require_official_support_spans",
    "require_prefix_equality",
    "require_recipient_norm_controls",
    "require_fixed_final_question_recipient",
    "require_robust_only_layer_dev",
    "require_no_head_or_alpha_search",
    "require_neutral_filler",
    "require_ordered_machine_gates",
    "require_cag_preservation",
    "require_no_human_review",
    "require_direction_after_primary_go",
)


def files_below(path: Path) -> list[Path]:
    return sorted(candidate for candidate in path.rglob("*") if candidate.is_file()) if path.exists() else []


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    for name in REQUIREMENT_FLAGS:
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")
    args = parser.parse_args()
    if not all(bool(getattr(args, name)) for name in REQUIREMENT_FLAGS):
        parser.error("The formal guard requires every frozen PLAN requirement flag")

    config = load_config(args.config)
    sources = authenticated_sources(config)
    source_resolved = [path.resolve() for path in sources.values()]
    for prohibited in config["prohibited_roots"]:
        prohibited_path = Path(prohibited).resolve()
        if any(
            source == prohibited_path or prohibited_path in source.parents
            for source in source_resolved
        ):
            raise PermissionError(f"Source enters prohibited root {prohibited}")

    assert config["annotation"]["primary_source"] == "full_official_support_title_and_text"
    assert config["annotation"]["primary_recipient"] == "final_question_content_token"
    assert config["cohort"]["robust_development_folds"] == [0, 1]
    assert config["cohort"]["robust_heldout_folds"] == [2, 3, 4]
    assert config["localization"]["center_layers"] == [1, 30]
    assert int(config["localization"]["region_radius"]) == 1
    experiment = config["experiment"]
    assert not experiment["allow_head_search"]
    assert not experiment["allow_alpha_search"]
    assert not experiment["allow_itemwise_layer_search"]
    assert not experiment["allow_human_review"]
    assert not experiment["allow_direction_before_primary_go"]
    assert config["conditions"]["names"] == ["k0", "k4R", "k4F", "k1D"]
    assert int(config["conditions"]["neutral_paragraphs"]) == 4
    controls = config["controls"]
    assert controls["space"] == "recipient_attention_output"
    assert float(controls["epsilon"]) == 1.0e-8
    assert controls["random_generator"] == "PCG64"
    assert controls["random_condition_reuse"] is True
    assert controls["exact_same_norm"] is True
    assert controls["permit_raw_token_matching"] is False
    assert controls["retain_zero_gold_delta"] is True
    assert config["oracle"]["arms"] == ["self", "gold", "distractor", "random"]
    assert int(config["behavior"]["robust_loss_max_count"]) == 4
    assert config["behavior"]["judge"]["manual_fallback"] is False
    assert config["transfer"]["enabled_only_after"] == "H16_ROUTING_CAUSAL_GO_V2"
    runtime = config["runtime_revision"]
    assert runtime["mode"] == "shared_prefix_kv_branching"
    assert runtime["predecessor_status"] == "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE"
    assert runtime["preserve_predecessor_artifacts"] is True
    assert runtime["require_repeated_prefix_state_identity"] is True
    assert runtime["require_cache_carrier_identity"] is True
    assert runtime["require_frozen_cache_immutability"] is True
    assert runtime["require_exact_cached_generation_replay"] is True
    predecessor_gate = read_json(sources["cycle12_initial_step1_gate"])
    predecessor_report = read_json(sources["cycle12_initial_step1_report"])
    predecessor_audit = read_jsonl(sources["cycle12_initial_step1_qid_audit"])
    if predecessor_gate.get("status") != runtime["predecessor_status"]:
        raise PermissionError("Shared-prefix retry predecessor gate changed")
    if predecessor_report.get("status") != runtime["predecessor_status"]:
        raise PermissionError("Shared-prefix retry predecessor report changed")
    if len(predecessor_audit) != int(config["cohort"]["expected_qids"]):
        raise PermissionError("Shared-prefix retry predecessor audit is incomplete")

    data_dir = Path(config["paths"]["data"])
    gate_path = data_dir / "preparation_gate.json"
    manifest_path = data_dir / "preparation_manifest.json"
    if not gate_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Cycle 12 preparation gate/manifest is missing")
    gate = read_json(gate_path)
    manifest = read_json(manifest_path)
    if gate.get("config_sha256") != sha256_file(args.config):
        raise PermissionError("Preparation gate/config hash mismatch")
    if gate.get("preparation_manifest_sha256") != sha256_file(manifest_path):
        raise PermissionError("Preparation gate/manifest hash mismatch")
    if manifest.get("script_sha256") != sha256_file(
        Path("scripts/prepare_selective_cycle12_official_paths.py")
    ):
        raise PermissionError("Preparation manifest/script hash mismatch")
    if manifest.get("common_sha256") != sha256_file(
        Path("scripts/cycle12_routing_common.py")
    ):
        raise PermissionError("Preparation manifest/common hash mismatch")
    common_source = Path("scripts/cycle12_routing_common.py").read_text(encoding="utf-8")
    prepare_source = Path(
        "scripts/prepare_selective_cycle12_official_paths.py"
    ).read_text(encoding="utf-8")
    if "stratified_token_sample" in common_source + prepare_source:
        raise PermissionError("Cycle 12 retains prohibited raw-token matching code")
    if "distractor_mask_seed" in config["conditions"]:
        raise PermissionError("Cycle 12 config retains a raw-token mask seed")

    status = str(gate.get("status"))
    valid_statuses = {
        "CYCLE12_PREPARATION_PASS",
        "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
        "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
        "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
    }
    if status not in valid_statuses:
        raise ValueError(f"Unexpected Cycle 12 preparation status {status}")

    details: dict[str, object] = {}
    if status.startswith("H16_NOT_EVALUATED"):
        if gate.get("next_stage") is not None:
            raise PermissionError("Failed preparation gate incorrectly opens a next stage")
        failure_path = Path(str(gate["preparation_failures"]))
        if sha256_file(failure_path) != gate["preparation_failures_sha256"]:
            raise PermissionError("Preparation failure audit hash mismatch")
        failures = read_jsonl(failure_path)
        if len(failures) != int(gate["failed_qids"]):
            raise ValueError("Preparation failure count mismatch")
        if len({str(row["qid"]) for row in failures}) != len(failures):
            raise ValueError("Preparation failure audit has duplicate qids")
        if any(str(row["decision"]) != status for row in failures):
            raise ValueError("Preparation failure audit mixes decision values")
        downstream_files: dict[str, list[str]] = {}
        for key in (
            "sanity",
            "localization",
            "utilization",
            "oracle",
            "generations",
            "judgments",
            "transfer",
        ):
            found = files_below(Path(config["paths"][key]))
            if found:
                downstream_files[key] = [str(path) for path in found]
        if downstream_files:
            raise PermissionError(
                f"Failed Stage A has prohibited downstream artifacts: {downstream_files}"
            )
        details = {
            "failed_qids": len(failures),
            "valid_control_qids": int(manifest["valid_control_qids"]),
            "downstream_files": 0,
        }
    else:
        records_path = Path(str(gate["official_paths"]))
        if sha256_file(records_path) != gate["official_paths_sha256"]:
            raise PermissionError("Official path artifact hash mismatch")
        records = read_jsonl(records_path)
        if len(records) != int(config["cohort"]["expected_qids"]):
            raise ValueError("Official path artifact is incomplete")
        if any(
            not row["conditions"]["k4R"].get("distractor_token_indices")
            or not row["conditions"]["k1D"].get("distractor_token_indices")
            for row in records
        ):
            raise ValueError("A Cycle 12 recipient-space control source is empty")

        step1_gate_path = Path(config["paths"]["sanity"]) / "step1_gate.json"
        if step1_gate_path.is_file():
            step1_gate = read_json(step1_gate_path)
            step1_status = str(step1_gate.get("status"))
            valid_step1_statuses = {
                "CYCLE12_STEP1_PASS",
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            }
            if step1_status not in valid_step1_statuses:
                raise ValueError(f"Unexpected Cycle 12 Step 1 status {step1_status}")
            if step1_gate.get("config_sha256") != sha256_file(args.config):
                raise PermissionError("Step 1 gate/config hash mismatch")
            report_path = Path(str(step1_gate["step1_report"]))
            if step1_gate.get("step1_report_sha256") != sha256_file(report_path):
                raise PermissionError("Step 1 gate/report hash mismatch")
            report = read_json(report_path)
            if report.get("status") != step1_status:
                raise PermissionError("Step 1 gate/report status mismatch")
            if report.get("config_sha256") != sha256_file(args.config):
                raise PermissionError("Step 1 report/config hash mismatch")
            audit_path = Path(str(report["qid_audit"]))
            if report.get("qid_audit_sha256") != sha256_file(audit_path):
                raise PermissionError("Step 1 report/qid-audit hash mismatch")
            audit = read_jsonl(audit_path)
            prepared_qids = {str(row["qid"]) for row in records}
            audited_qids = {str(row["qid"]) for row in audit}
            if len(audit) != len(audited_qids):
                raise ValueError("Step 1 audit contains duplicate qids")
            if not audited_qids.issubset(prepared_qids):
                raise ValueError("Step 1 audit contains qids outside the frozen cohort")
            if int(report["completed_qids"]) != len(audit):
                raise ValueError("Step 1 report/audit completion mismatch")
            if step1_status == "CYCLE12_STEP1_PASS" and audited_qids != prepared_qids:
                raise ValueError("Passing Step 1 audit does not equal the frozen cohort")

            manifest_paths = sorted(
                (Path(config["paths"]["sanity"]) / "shards").glob(
                    "shard_*_of_*.manifest.json"
                )
            )
            manifest_hashes = [sha256_file(path) for path in manifest_paths]
            if manifest_hashes != list(report["shard_manifest_sha256"]):
                raise PermissionError("Step 1 shard-manifest hashes changed")
            extraction_hash = sha256_file(
                Path("scripts/extract_selective_cycle12_path_contributions.py")
            )
            common_hash = sha256_file(Path("scripts/cycle12_routing_common.py"))
            for shard_manifest_path in manifest_paths:
                shard_manifest = read_json(shard_manifest_path)
                shard_status = str(shard_manifest.get("status"))
                allowed_shard_statuses = {"COMPLETE"}
                if step1_status.startswith("H16_NOT_EVALUATED"):
                    allowed_shard_statuses.add(step1_status)
                if shard_status not in allowed_shard_statuses:
                    raise ValueError("Step 1 includes an unauthenticated shard status")
                if shard_manifest.get("script_sha256") != extraction_hash:
                    raise PermissionError("Step 1 extraction script changed")
                if shard_manifest.get("common_sha256") != common_hash:
                    raise PermissionError("Step 1 common module changed")

            expected_next = (
                "LAYER_LOCALIZATION" if step1_status == "CYCLE12_STEP1_PASS" else None
            )
            if step1_gate.get("next_stage") != expected_next:
                raise PermissionError("Step 1 gate opens an invalid successor")
            if step1_status.startswith("H16_NOT_EVALUATED"):
                downstream_files = {}
                for key in (
                    "localization",
                    "utilization",
                    "oracle",
                    "generations",
                    "judgments",
                    "transfer",
                ):
                    found = files_below(Path(config["paths"][key]))
                    if found:
                        downstream_files[key] = [str(path) for path in found]
                if downstream_files:
                    raise PermissionError(
                        "Failed Step 1 has prohibited downstream artifacts: "
                        f"{downstream_files}"
                    )
            details = {
                "preparation_status": status,
                "step1_status": step1_status,
                "step1_completed_qids": len(audit),
            }
            status = step1_status

    result = {
        "status": "CYCLE12_ROUTING_GUARD_PASS",
        "gate_status": status,
        "config_sha256": sha256_file(args.config),
        "authenticated_sources": len(sources),
        **details,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
