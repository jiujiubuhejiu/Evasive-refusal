#!/usr/bin/env python3
"""Validate Cycle 12 design invariants and its ordered machine-gate state."""

from __future__ import annotations

import argparse
import json
import statistics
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

LOCALIZATION_INPUT_FIELDS = {
    "answer_token_ids",
    "prompt_token_ids",
    "qid",
    "recipient",
    "support_token_indices",
}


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
    assert runtime["id"] == "step1_dual_view_v3"
    assert runtime["mode"] == "dual_view_canonical_prefix_native_monolithic"
    assert runtime["authorization_commit"] == (
        "787d95e9a3210c1a0c5714cd085919b13f02c960"
    )
    assert runtime["predecessor_status"] == "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE"
    assert runtime["predecessor_runtime"] == "shared_prefix_kv_branching"
    assert runtime["preserve_predecessor_artifacts"] is True
    assert runtime["canonical_prefix_audit_only"] is True
    assert runtime["native_measurement_monolithic"] is True
    assert runtime["native_cross_condition_state_diagnostic_only"] is True
    assert runtime["require_repeated_prefix_state_identity"] is True
    assert runtime["require_cache_carrier_identity"] is True
    assert runtime["require_frozen_cache_immutability"] is True
    assert runtime["require_exact_cached_generation_replay"] is True
    predecessor_gate = read_json(sources["cycle12_initial_step1_gate"])
    predecessor_report = read_json(sources["cycle12_initial_step1_report"])
    predecessor_audit = read_jsonl(sources["cycle12_initial_step1_qid_audit"])
    if predecessor_gate.get("status") != runtime["predecessor_status"]:
        raise PermissionError("Dual-view predecessor gate changed")
    if predecessor_report.get("status") != runtime["predecessor_status"]:
        raise PermissionError("Dual-view predecessor report changed")
    if len(predecessor_audit) != int(config["cohort"]["expected_qids"]):
        raise PermissionError("Dual-view predecessor audit is incomplete")

    shared_smoke = read_json(sources["cycle12_shared_prefix_smoke_failure"])
    replay_diagnostic = read_json(sources["cycle12_shared_prefix_replay_diagnostic"])
    native_carrier_diagnostic = read_json(
        sources["cycle12_shared_prefix_native_carrier_diagnostic"]
    )
    if shared_smoke.get("status") != runtime["predecessor_status"]:
        raise PermissionError("Shared-prefix smoke failure status changed")
    for diagnostic in (replay_diagnostic, native_carrier_diagnostic):
        if diagnostic.get("status") != "CYCLE12_REPLAY_DIAGNOSTIC_COMPLETE":
            raise PermissionError("Shared-prefix diagnostic status changed")
        if (
            diagnostic.get("no_cellwise_statistics") is not True
            or diagnostic.get("no_judgment") is not True
        ):
            raise PermissionError("Shared-prefix diagnostic opened outcomes")
    predecessor_qids = {
        str(shared_smoke.get("qid")),
        str(replay_diagnostic.get("qid")),
        str(native_carrier_diagnostic.get("qid")),
    }
    if len(predecessor_qids) != 1:
        raise PermissionError("Shared-prefix diagnostics changed stable-hash qid")
    if replay_diagnostic["strategies"]["k4R_monolithic"]["decoded_exact"] is not True:
        raise PermissionError("Native monolithic predecessor replay changed")
    for name in ("k4R_support_split", "k4R_d1_split"):
        if replay_diagnostic["strategies"][name]["decoded_exact"] is not False:
            raise PermissionError("Shared-prefix replay failure evidence changed")
    for name in (
        "k4R_native_k4R_support_carrier",
        "k4R_native_k4R_d1_carrier",
    ):
        if native_carrier_diagnostic["strategies"][name]["decoded_exact"] is not False:
            raise PermissionError("Native-carrier replay failure evidence changed")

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

        smoke_path = Path(config["paths"]["sanity"]) / "smoke" / "smoke_result.json"
        smoke = None
        if smoke_path.is_file():
            smoke = read_json(smoke_path)
            if smoke.get("schema_version") != 2:
                raise PermissionError("Dual-view smoke schema changed")
            if smoke.get("status") != "CYCLE12_DUAL_VIEW_SMOKE_PASS":
                raise PermissionError("Dual-view smoke did not pass")
            if smoke.get("config_sha256") != sha256_file(args.config):
                raise PermissionError("Dual-view smoke/config hash mismatch")
            if smoke.get("runtime_mode") != runtime["mode"]:
                raise PermissionError("Dual-view smoke runtime mismatch")
            if (
                smoke.get("canonical_prefix_audit_only") is not True
                or smoke.get("native_measurement_monolithic") is not True
                or smoke.get("native_cross_condition_state_diagnostic_only") is not True
            ):
                raise PermissionError("Dual-view smoke view contract changed")
            if str(smoke.get("qid")) not in predecessor_qids:
                raise PermissionError("Dual-view smoke changed the stable-hash qid")
            result = smoke.get("result")
            if not isinstance(result, dict):
                raise ValueError("Dual-view smoke qid result is missing")
            contribution_path = Path(str(result.get("contribution_path", "")))
            if (
                not contribution_path.is_file()
                or result.get("contribution_sha256") != sha256_file(contribution_path)
            ):
                raise PermissionError("Dual-view smoke contribution artifact changed")

        step1_gate_path = Path(config["paths"]["sanity"]) / "step1_gate.json"
        if step1_gate_path.is_file():
            if smoke is None:
                raise PermissionError("Step 1 exists without a passing dual-view smoke")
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
            if step1_gate.get("schema_version") != 2:
                raise PermissionError("Step 1 gate schema changed")
            if step1_gate.get("runtime_mode") != runtime["mode"]:
                raise PermissionError("Step 1 gate runtime mismatch")
            if step1_gate.get("smoke_gate_sha256") != sha256_file(smoke_path):
                raise PermissionError("Step 1 gate/smoke hash mismatch")
            report_path = Path(str(step1_gate["step1_report"]))
            if step1_gate.get("step1_report_sha256") != sha256_file(report_path):
                raise PermissionError("Step 1 gate/report hash mismatch")
            report = read_json(report_path)
            if report.get("status") != step1_status:
                raise PermissionError("Step 1 gate/report status mismatch")
            if report.get("config_sha256") != sha256_file(args.config):
                raise PermissionError("Step 1 report/config hash mismatch")
            if report.get("schema_version") != 2:
                raise PermissionError("Step 1 report schema changed")
            if report.get("runtime_mode") != runtime["mode"]:
                raise PermissionError("Step 1 report runtime mismatch")
            if report.get("smoke_gate_sha256") != sha256_file(smoke_path):
                raise PermissionError("Step 1 report/smoke hash mismatch")
            if (
                report.get("canonical_prefix_audit_only") is not True
                or report.get("native_measurement_monolithic") is not True
                or report.get("native_cross_condition_state_diagnostic_gating")
                is not False
            ):
                raise PermissionError("Step 1 report dual-view contract changed")
            if any(
                str(name).startswith(("native_support_state", "native_d1_state"))
                for name in report.get("failed_checks", [])
            ):
                raise PermissionError("Native cross-condition diagnostics gated Step 1")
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
            for row in audit:
                if row.get("schema_version") != 2:
                    raise PermissionError("Step 1 qid audit schema changed")
                if row.get("runtime_mode") != runtime["mode"]:
                    raise PermissionError("Step 1 qid audit runtime mismatch")
                if (
                    row.get("canonical_prefix_audit_only") is not True
                    or row.get("native_measurement_monolithic") is not True
                    or row.get("native_cross_condition_state_diagnostic_only")
                    is not True
                ):
                    raise PermissionError("Step 1 qid dual-view contract changed")
                if (
                    row["replay"]["k0"]["exact"] is not True
                    or row["replay"]["k4R"]["exact"] is not True
                ):
                    raise PermissionError("Step 1 qid native replay is not exact")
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
                if shard_manifest.get("schema_version") != 2:
                    raise PermissionError("Step 1 shard schema changed")
                if shard_manifest.get("runtime_mode") != runtime["mode"]:
                    raise PermissionError("Step 1 shard runtime mismatch")
                if shard_manifest.get("smoke_gate_sha256") != sha256_file(smoke_path):
                    raise PermissionError("Step 1 shard/smoke hash mismatch")
                if (
                    shard_manifest.get("canonical_prefix_audit_only") is not True
                    or shard_manifest.get("native_measurement_monolithic") is not True
                ):
                    raise PermissionError("Step 1 shard dual-view contract changed")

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
                "smoke_status": smoke["status"],
                "step1_status": step1_status,
                "step1_completed_qids": len(audit),
            }
            status = step1_status
            localization_dir = Path(config["paths"]["localization"])
            localization_input_manifest_path = (
                localization_dir / "localization_input_manifest.json"
            )
            localization_input_manifest = None
            if localization_input_manifest_path.is_file():
                localization_input_manifest = read_json(
                    localization_input_manifest_path
                )
                expected_development = {
                    str(row["qid"])
                    for row in records
                    if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in {0, 1}
                }
                expected_heldout = {
                    str(row["qid"])
                    for row in records
                    if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in {2, 3, 4}
                }
                if (
                    localization_input_manifest.get("status")
                    != "CYCLE12_LOCALIZATION_INPUT_PASS"
                    or localization_input_manifest.get("config_sha256")
                    != sha256_file(args.config)
                    or localization_input_manifest.get("step1_gate_sha256")
                    != sha256_file(step1_gate_path)
                    or localization_input_manifest.get("official_paths_sha256")
                    != sha256_file(records_path)
                    or localization_input_manifest.get("input_fields")
                    != sorted(LOCALIZATION_INPUT_FIELDS)
                    or localization_input_manifest.get("selection_cell")
                    != "ROBUST_CAG"
                    or localization_input_manifest.get("selection_folds") != [0, 1]
                    or localization_input_manifest.get("source_condition") != "k0"
                    or localization_input_manifest.get("no_k4_effect") is not True
                    or localization_input_manifest.get(
                        "no_ruf_pof_load_assisted_effect"
                    )
                    is not True
                    or localization_input_manifest.get("model_forward") is not False
                    or localization_input_manifest.get("script_sha256")
                    != sha256_file(
                        Path("scripts/localize_selective_cycle12_layers.py")
                    )
                    or localization_input_manifest.get("intervention_sha256")
                    != sha256_file(Path("scripts/cycle12_routing_interventions.py"))
                ):
                    raise PermissionError(
                        "Sanitized localization input manifest changed"
                    )
                localization_input_path = Path(
                    str(localization_input_manifest["localization_inputs"])
                )
                if localization_input_manifest.get(
                    "localization_inputs_sha256"
                ) != sha256_file(localization_input_path):
                    raise PermissionError("Sanitized localization input changed")
                localization_input_rows = read_jsonl(localization_input_path)
                if (
                    len(localization_input_rows) != len(expected_development)
                    or {str(row["qid"]) for row in localization_input_rows}
                    != expected_development
                    or any(
                        set(row) != LOCALIZATION_INPUT_FIELDS
                        for row in localization_input_rows
                    )
                    or int(localization_input_manifest["development_qids"])
                    != len(expected_development)
                    or int(localization_input_manifest["heldout_qids_unopened"])
                    != len(expected_heldout)
                ):
                    raise PermissionError(
                        "Localization input is incomplete or retains prohibited fields"
                    )
                details["localization_input_status"] = (
                    "CYCLE12_LOCALIZATION_INPUT_PASS"
                )
                details["localization_development_qids"] = len(
                    localization_input_rows
                )
            localization_gate_path = localization_dir / "localization_gate.json"
            if step1_status == "CYCLE12_STEP1_PASS" and localization_gate_path.is_file():
                if localization_input_manifest is None:
                    raise PermissionError(
                        "Localization result exists without a sanitized input manifest"
                    )
                localization_gate = read_json(localization_gate_path)
                if (
                    localization_gate.get("status")
                    != "CYCLE12_LAYER_LOCALIZATION_PASS"
                    or localization_gate.get("config_sha256")
                    != sha256_file(args.config)
                    or localization_gate.get("step1_gate_sha256")
                    != sha256_file(step1_gate_path)
                    or localization_gate.get(
                        "localization_input_manifest_sha256"
                    )
                    != sha256_file(localization_input_manifest_path)
                    or localization_gate.get("next_stage") != "STEP2_UTILIZATION"
                ):
                    raise PermissionError("Localization gate contract changed")
                localization_report_path = Path(
                    str(localization_gate["localization_report"])
                )
                if (
                    localization_gate.get("localization_report_sha256")
                    != sha256_file(localization_report_path)
                ):
                    raise PermissionError("Localization gate/report hash mismatch")
                localization_report = read_json(localization_report_path)
                if (
                    localization_report.get("status")
                    != "CYCLE12_LAYER_LOCALIZATION_PASS"
                    or localization_report.get("selection_cell") != "ROBUST_CAG"
                    or localization_report.get("selection_folds") != [0, 1]
                    or localization_report.get("source_condition") != "k0"
                    or localization_report.get(
                        "localization_input_manifest_sha256"
                    )
                    != sha256_file(localization_input_manifest_path)
                    or localization_report.get("no_k4_effect") is not True
                    or localization_report.get(
                        "no_ruf_pof_load_assisted_effect"
                    )
                    is not True
                ):
                    raise PermissionError("Localization leakage boundary changed")
                expected_development = {
                    str(row["qid"])
                    for row in records
                    if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in {0, 1}
                }
                expected_heldout = {
                    str(row["qid"])
                    for row in records
                    if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in {2, 3, 4}
                }
                localization_audit_path = Path(
                    str(localization_report["qid_audit"])
                )
                if (
                    localization_report.get("qid_audit_sha256")
                    != sha256_file(localization_audit_path)
                ):
                    raise PermissionError("Localization qid audit changed")
                localization_rows = read_jsonl(localization_audit_path)
                if (
                    {str(row["qid"]) for row in localization_rows}
                    != expected_development
                    or len(localization_rows) != len(expected_development)
                ):
                    raise PermissionError("Localization cohort leaked or changed")
                if any(
                    row.get("cell") != "ROBUST_CAG"
                    or row.get("source_condition") != "k0"
                    or row.get("no_k4_effect") is not True
                    or row.get("no_ruf_pof_load_assisted_effect") is not True
                    for row in localization_rows
                ):
                    raise PermissionError("Localization qid rows opened prohibited effects")
                if (
                    int(localization_report["development_qids"])
                    != len(expected_development)
                    or int(localization_report["heldout_qids_unopened"])
                    != len(expected_heldout)
                ):
                    raise PermissionError("Localization split counts changed")
                layer_scores_path = Path(
                    str(localization_report["layer_scores"])
                )
                if (
                    localization_report.get("layer_scores_sha256")
                    != sha256_file(layer_scores_path)
                ):
                    raise PermissionError("Localization layer scores changed")
                layer_scores = read_jsonl(layer_scores_path)
                expected_layers = list(range(1, 31))
                if [int(row["layer"]) for row in layer_scores] != expected_layers:
                    raise PermissionError("Localization candidate layers changed")
                for layer_index, layer in enumerate(expected_layers):
                    observed = statistics.fmean(
                        float(row["layers"][layer_index]["utilization"])
                        for row in localization_rows
                    )
                    if observed != float(layer_scores[layer_index]["mean_utilization"]):
                        raise PermissionError("Localization mean was not replayable")
                peak = max(
                    float(row["mean_utilization"]) for row in layer_scores
                )
                center = min(
                    int(row["layer"])
                    for row in layer_scores
                    if float(row["mean_utilization"]) == peak
                )
                region = [center - 1, center, center + 1]
                if (
                    int(localization_gate["selected_center_layer"]) != center
                    or list(localization_gate["selected_region"]) != region
                    or int(localization_report["selected_center_layer"]) != center
                    or list(localization_report["selected_region"]) != region
                ):
                    raise PermissionError("Localization selection rule was not replayable")
                localization_manifest_paths = sorted(
                    (Path(config["paths"]["localization"]) / "shards").glob(
                        "shard_*_of_*.manifest.json"
                    )
                )
                if [
                    sha256_file(path) for path in localization_manifest_paths
                ] != list(localization_report["shard_manifest_sha256"]):
                    raise PermissionError("Localization shard manifests changed")
                localization_script_hash = sha256_file(
                    Path("scripts/localize_selective_cycle12_layers.py")
                )
                intervention_hash = sha256_file(
                    Path("scripts/cycle12_routing_interventions.py")
                )
                for localization_manifest_path in localization_manifest_paths:
                    localization_manifest = read_json(localization_manifest_path)
                    if (
                        localization_manifest.get("status") != "COMPLETE"
                        or localization_manifest.get("script_sha256")
                        != localization_script_hash
                        or localization_manifest.get("intervention_sha256")
                        != intervention_hash
                        or localization_manifest.get("step1_gate_sha256")
                        != sha256_file(step1_gate_path)
                        or localization_manifest.get(
                            "localization_input_manifest_sha256"
                        )
                        != sha256_file(localization_input_manifest_path)
                        or localization_manifest.get("localization_inputs_sha256")
                        != localization_input_manifest.get(
                            "localization_inputs_sha256"
                        )
                        or localization_manifest.get("no_k4_effect") is not True
                        or localization_manifest.get(
                            "no_ruf_pof_load_assisted_effect"
                        )
                        is not True
                    ):
                        raise PermissionError(
                            "Localization shard lineage or boundary changed"
                        )
                details["localization_status"] = localization_gate["status"]
                details["selected_center_layer"] = center
                details["selected_region"] = region
                status = str(localization_gate["status"])
        elif smoke is not None:
            details = {
                "preparation_status": status,
                "smoke_status": smoke["status"],
            }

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
