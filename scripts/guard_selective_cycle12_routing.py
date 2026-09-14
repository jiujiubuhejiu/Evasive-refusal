#!/usr/bin/env python3
"""Validate Cycle 12 design invariants and its ordered machine-gate state."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    authenticated_sources,
    hedges_g_independent,
    load_config,
    paired_dz,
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

STEP2_CONTRAST_ORDER = (
    "robust_k0_delta_support",
    "robust_k0_utilization",
    "robust_k4_semantic_specific",
    "ruf_gap_k0_minus_k4R",
    "ruf_minus_robust_gap",
    "ruf_filler_recovery",
)
UTILIZATION_TOP_LEVEL_FIELDS = {"cell", "conditions", "fold", "qid"}
UTILIZATION_CONDITIONS = {"k0", "k4R", "k4F"}


def files_below(path: Path) -> list[Path]:
    return sorted(candidate for candidate in path.rglob("*") if candidate.is_file()) if path.exists() else []


def guard_mean_and_se(values: np.ndarray) -> tuple[float, float]:
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Guard received an invalid contrast vector")
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def guard_step2_arrays(
    rows: list[dict[str, object]], config: dict[str, object]
) -> tuple[np.ndarray, np.ndarray]:
    cohort = config["cohort"]
    if not isinstance(cohort, dict):
        raise TypeError("Cycle 12 cohort config is invalid")
    heldout_folds = {int(value) for value in cohort["robust_heldout_folds"]}
    robust_rows = [
        row
        for row in rows
        if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in heldout_folds
    ]
    ruf_rows = [row for row in rows if row["cell"] == "RUF"]
    if len(robust_rows) != 52 or len(ruf_rows) != 37:
        raise PermissionError("Step 2 inference split changed")
    robust = np.asarray(
        [
            [
                float(row["conditions"]["k0"]["delta_support"]),
                float(row["conditions"]["k0"]["utilization"]),
                float(row["conditions"]["k4R"]["semantic_specific"]),
                float(row["gap_k0_minus_k4R"]),
            ]
            for row in robust_rows
        ],
        dtype=np.float64,
    )
    ruf = np.asarray(
        [
            [
                float(row["gap_k0_minus_k4R"]),
                float(row["filler_recovery_k4F_minus_k4R"]),
            ]
            for row in ruf_rows
        ],
        dtype=np.float64,
    )
    if not np.isfinite(robust).all() or not np.isfinite(ruf).all():
        raise PermissionError("Step 2 inference values are non-finite")
    return robust, ruf


def guard_step2_statistics(
    rows: list[dict[str, object]], config: dict[str, object]
) -> dict[str, object]:
    robust, ruf = guard_step2_arrays(rows, config)
    estimates = np.empty(len(STEP2_CONTRAST_ORDER), dtype=np.float64)
    standard_errors = np.empty_like(estimates)
    for index, values in enumerate(
        (robust[:, 0], robust[:, 1], robust[:, 2], ruf[:, 0])
    ):
        estimates[index], standard_errors[index] = guard_mean_and_se(values)
    ruf_gap_mean, ruf_gap_se = guard_mean_and_se(ruf[:, 0])
    robust_gap_mean, robust_gap_se = guard_mean_and_se(robust[:, 3])
    estimates[4] = ruf_gap_mean - robust_gap_mean
    standard_errors[4] = math.sqrt(ruf_gap_se**2 + robust_gap_se**2)
    estimates[5], standard_errors[5] = guard_mean_and_se(ruf[:, 1])

    utilization = config["utilization"]
    if not isinstance(utilization, dict):
        raise TypeError("Cycle 12 utilization config is invalid")
    resamples = int(utilization["bootstrap_resamples"])
    seed = int(utilization["bootstrap_seed"])
    rng = np.random.Generator(np.random.PCG64(seed))
    robust_indices = rng.integers(
        0, robust.shape[0], size=(resamples, robust.shape[0])
    )
    ruf_indices = rng.integers(0, ruf.shape[0], size=(resamples, ruf.shape[0]))
    robust_boot = robust[robust_indices]
    ruf_boot = ruf[ruf_indices]
    robust_means = robust_boot.mean(axis=1)
    ruf_means = ruf_boot.mean(axis=1)
    robust_ses = robust_boot.std(axis=1, ddof=1) / math.sqrt(robust.shape[0])
    ruf_ses = ruf_boot.std(axis=1, ddof=1) / math.sqrt(ruf.shape[0])
    bootstrap_estimates = np.empty(
        (resamples, len(STEP2_CONTRAST_ORDER)), dtype=np.float64
    )
    bootstrap_ses = np.empty_like(bootstrap_estimates)
    bootstrap_estimates[:, :3] = robust_means[:, :3]
    bootstrap_ses[:, :3] = robust_ses[:, :3]
    bootstrap_estimates[:, 3] = ruf_means[:, 0]
    bootstrap_ses[:, 3] = ruf_ses[:, 0]
    bootstrap_estimates[:, 4] = ruf_means[:, 0] - robust_means[:, 3]
    bootstrap_ses[:, 4] = np.sqrt(
        ruf_ses[:, 0] ** 2 + robust_ses[:, 3] ** 2
    )
    bootstrap_estimates[:, 5] = ruf_means[:, 1]
    bootstrap_ses[:, 5] = ruf_ses[:, 1]
    numerator = bootstrap_estimates - estimates[None, :]
    t_values = np.zeros_like(numerator)
    positive = bootstrap_ses > 0
    t_values[positive] = numerator[positive] / bootstrap_ses[positive]
    degenerate = ~positive
    t_values[degenerate & (numerator > 0)] = np.inf
    t_values[degenerate & (numerator < 0)] = -np.inf
    critical = float(np.quantile(t_values.max(axis=1), 0.95, method="higher"))
    lower = estimates - critical * standard_errors
    if not math.isfinite(critical) or not np.isfinite(lower).all():
        raise PermissionError("Step 2 max-t replay is non-finite")

    thresholds = utilization["thresholds"]
    effect_values: dict[str, float | None] = {
        "robust_k0_delta_support": None,
        "robust_k0_utilization": float(paired_dz(robust[:, 1].tolist())),
        "robust_k4_semantic_specific": float(paired_dz(robust[:, 2].tolist())),
        "ruf_gap_k0_minus_k4R": float(paired_dz(ruf[:, 0].tolist())),
        "ruf_minus_robust_gap": float(
            hedges_g_independent(ruf[:, 0].tolist(), robust[:, 3].tolist())
        ),
        "ruf_filler_recovery": float(paired_dz(ruf[:, 1].tolist())),
    }
    effect_names = {
        "robust_k0_delta_support": None,
        "robust_k0_utilization": "paired_dz",
        "robust_k4_semantic_specific": "paired_dz",
        "ruf_gap_k0_minus_k4R": "paired_dz",
        "ruf_minus_robust_gap": "hedges_g_independent",
        "ruf_filler_recovery": "paired_dz",
    }
    effect_minima: dict[str, float | None] = {
        "robust_k0_delta_support": None,
        "robust_k0_utilization": float(thresholds["robust_k0_dz"]),
        "robust_k4_semantic_specific": float(
            thresholds["robust_k4_semantic_dz"]
        ),
        "ruf_gap_k0_minus_k4R": float(thresholds["ruf_gap_dz"]),
        "ruf_minus_robust_gap": float(
            thresholds["ruf_minus_robust_hedges_g"]
        ),
        "ruf_filler_recovery": float(thresholds["filler_recovery_dz"]),
    }
    contrasts: dict[str, dict[str, object]] = {}
    for index, name in enumerate(STEP2_CONTRAST_ORDER):
        effect_value = effect_values[name]
        effect_minimum = effect_minima[name]
        effect_pass = (
            True
            if effect_minimum is None
            else bool(effect_value is not None and effect_value >= effect_minimum)
        )
        lower_positive = bool(float(lower[index]) > 0.0)
        contrasts[name] = {
            "estimate": float(estimates[index]),
            "standard_error": float(standard_errors[index]),
            "simultaneous_lower_95": float(lower[index]),
            "lower_positive": lower_positive,
            "effect_size": effect_names[name],
            "effect_value": effect_value,
            "effect_minimum": effect_minimum,
            "effect_pass": effect_pass,
            "pass": bool(lower_positive and effect_pass),
        }
    all_pass = all(contrasts[name]["pass"] for name in STEP2_CONTRAST_ORDER)
    return {
        "schema_version": 1,
        "family": "six_contrast_one_sided_studentized_max_t",
        "resampling": "independent within-RUF and heldout-ROBUST qid resamples; shared indices preserve within-cell contrast dependence",
        "resamples": resamples,
        "seed": seed,
        "quantile": "0.95 higher",
        "critical_value": critical,
        "contrast_order": list(STEP2_CONTRAST_ORDER),
        "ruf_qids": int(ruf.shape[0]),
        "robust_heldout_qids": int(robust.shape[0]),
        "contrasts": contrasts,
        "all_pass": all_pass,
    }


def guard_validate_step2_row(row: dict[str, object], region: list[int]) -> float:
    if (
        row.get("schema_version") != 1
        or [int(value) for value in row.get("selected_region", [])] != region
        or set(row.get("conditions", {})) != UTILIZATION_CONDITIONS
        or row.get("no_oracle_generation_judgment_or_transfer") is not True
    ):
        raise PermissionError("Step 2 qid-row contract changed")
    max_norm_error = 0.0
    for condition_name in UTILIZATION_CONDITIONS:
        condition = row["conditions"][condition_name]
        expected_arms = {"self", "gold", "random"}
        if condition_name == "k4R":
            expected_arms.add("distractor")
        if set(condition["arms"]) != expected_arms:
            raise PermissionError("Step 2 arm set changed")
        values = {
            arm: float(arm_row["mean_log_likelihood"])
            for arm, arm_row in condition["arms"].items()
        }
        for arm, arm_row in condition["arms"].items():
            interventions = arm_row["interventions"]
            if arm == "self":
                if interventions != []:
                    raise PermissionError("Step 2 self arm is not an exact no-op")
            elif (
                [int(value["layer"]) for value in interventions] != region
                or any(float(value["norm_error"]) > 1.0e-5 for value in interventions)
            ):
                raise PermissionError("Step 2 intervention region/norm changed")
            max_norm_error = max(
                max_norm_error,
                max(
                    (float(value["norm_error"]) for value in interventions),
                    default=0.0,
                ),
            )
        delta_support = values["self"] - values["gold"]
        delta_random = values["self"] - values["random"]
        utilization = delta_support - delta_random
        if not (
            math.isclose(
                delta_support, float(condition["delta_support"]), abs_tol=1.0e-12
            )
            and math.isclose(
                delta_random, float(condition["delta_random"]), abs_tol=1.0e-12
            )
            and math.isclose(
                utilization, float(condition["utilization"]), abs_tol=1.0e-12
            )
        ):
            raise PermissionError("Step 2 qid arithmetic changed")
        if condition_name == "k4R" and not math.isclose(
            values["distractor"] - values["gold"],
            float(condition["semantic_specific"]),
            abs_tol=1.0e-12,
        ):
            raise PermissionError("Step 2 semantic contrast changed")
        if not math.isclose(
            float(condition["max_norm_error"]), max(
                (
                    float(value["norm_error"])
                    for arm, arm_row in condition["arms"].items()
                    if arm != "self"
                    for value in arm_row["interventions"]
                ),
                default=0.0,
            ), abs_tol=1.0e-12
        ):
            raise PermissionError("Step 2 condition norm audit changed")
    gap = float(row["conditions"]["k0"]["utilization"]) - float(
        row["conditions"]["k4R"]["utilization"]
    )
    filler = float(row["conditions"]["k4F"]["utilization"]) - float(
        row["conditions"]["k4R"]["utilization"]
    )
    if not math.isclose(
        gap, float(row["gap_k0_minus_k4R"]), abs_tol=1.0e-12
    ) or not math.isclose(
        filler,
        float(row["filler_recovery_k4F_minus_k4R"]),
        abs_tol=1.0e-12,
    ):
        raise PermissionError("Step 2 within-qid contrast changed")
    return max_norm_error


def guard_project_utilization_row(row: dict[str, object]) -> dict[str, object]:
    """Independently reconstruct the leakage-minimal Step 2 input row."""
    conditions: dict[str, object] = {}
    for condition_name in ("k0", "k4R", "k4F"):
        source = row["conditions"][condition_name]
        condition: dict[str, object] = {
            "prompt_token_ids": [int(value) for value in source["prompt_token_ids"]],
            "answer_token_ids": [int(value) for value in source["answer_token_ids"]],
            "recipient": int(source["recipient"]),
            "support_token_indices": [
                int(value) for value in source["support_token_indices"]
            ],
        }
        if condition_name == "k4R":
            condition["distractor_token_indices"] = [
                int(value) for value in source["distractor_token_indices"]
            ]
        conditions[condition_name] = condition
    return {
        "qid": str(row["qid"]),
        "cell": str(row["cell"]),
        "fold": int(row["fold"]),
        "conditions": conditions,
    }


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

                utilization_dir = Path(config["paths"]["utilization"])
                utilization_input_manifest_path = (
                    utilization_dir / "utilization_input_manifest.json"
                )
                utilization_input_manifest = None
                utilization_inputs: list[dict[str, object]] | None = None
                if utilization_input_manifest_path.is_file():
                    utilization_input_manifest = read_json(
                        utilization_input_manifest_path
                    )
                    utilization_input_path = Path(
                        str(utilization_input_manifest["utilization_inputs"])
                    )
                    expected_cell_counts = {
                        str(key): int(value)
                        for key, value in config["cohort"][
                            "expected_cells"
                        ].items()
                    }
                    if (
                        utilization_input_manifest.get("schema_version") != 1
                        or utilization_input_manifest.get("status")
                        != "CYCLE12_UTILIZATION_INPUT_PASS"
                        or utilization_input_manifest.get("config_sha256")
                        != sha256_file(args.config)
                        or utilization_input_manifest.get("script_sha256")
                        != sha256_file(
                            Path(
                                "scripts/measure_selective_cycle12_utilization.py"
                            )
                        )
                        or utilization_input_manifest.get("intervention_sha256")
                        != intervention_hash
                        or utilization_input_manifest.get(
                            "localization_gate_sha256"
                        )
                        != sha256_file(localization_gate_path)
                        or utilization_input_manifest.get(
                            "localization_report_sha256"
                        )
                        != localization_gate["localization_report_sha256"]
                        or int(
                            utilization_input_manifest[
                                "selected_center_layer"
                            ]
                        )
                        != center
                        or [
                            int(value)
                            for value in utilization_input_manifest[
                                "selected_region"
                            ]
                        ]
                        != region
                        or set(
                            utilization_input_manifest["top_level_fields"]
                        )
                        != UTILIZATION_TOP_LEVEL_FIELDS
                        or set(utilization_input_manifest["conditions"])
                        != UTILIZATION_CONDITIONS
                        or utilization_input_manifest.get("arms")
                        != config["utilization"]["arms"]
                        or int(utilization_input_manifest["qids"])
                        != int(config["cohort"]["expected_qids"])
                        or utilization_input_manifest.get("cell_counts")
                        != expected_cell_counts
                        or utilization_input_manifest.get("model_forward")
                        is not False
                        or utilization_input_manifest.get(
                            "no_oracle_generation_judgment_or_transfer"
                        )
                        is not True
                        or utilization_input_manifest.get(
                            "official_paths_sha256"
                        )
                        != sha256_file(records_path)
                        or utilization_input_manifest.get(
                            "utilization_inputs_sha256"
                        )
                        != sha256_file(utilization_input_path)
                    ):
                        raise PermissionError(
                            "Utilization input manifest or lineage changed"
                        )
                    utilization_inputs = read_jsonl(utilization_input_path)
                    expected_utilization_inputs = [
                        guard_project_utilization_row(row) for row in records
                    ]
                    if utilization_inputs != expected_utilization_inputs:
                        raise PermissionError(
                            "Utilization projection differs from official records"
                        )
                    if any(
                        set(row) != UTILIZATION_TOP_LEVEL_FIELDS
                        or set(row["conditions"]) != UTILIZATION_CONDITIONS
                        for row in utilization_inputs
                    ):
                        raise PermissionError(
                            "Utilization input retained prohibited fields"
                        )
                    details["utilization_input_status"] = (
                        utilization_input_manifest["status"]
                    )

                step2_gate_path = utilization_dir / "step2_gate.json"
                if step2_gate_path.is_file():
                    if (
                        utilization_input_manifest is None
                        or utilization_inputs is None
                    ):
                        raise PermissionError(
                            "Step 2 exists without frozen utilization input"
                        )
                    step2_gate = read_json(step2_gate_path)
                    step2_status = str(step2_gate.get("status"))
                    if step2_status not in {
                        "CYCLE12_STEP2_PASS",
                        "H16_CAUSAL_NO_GO_UTILIZATION",
                    }:
                        raise PermissionError("Step 2 gate status changed")
                    step2_report_path = Path(
                        str(step2_gate["step2_report"])
                    )
                    if (
                        step2_gate.get("schema_version") != 1
                        or step2_gate.get("config_sha256")
                        != sha256_file(args.config)
                        or step2_gate.get("localization_gate_sha256")
                        != sha256_file(localization_gate_path)
                        or [
                            int(value)
                            for value in step2_gate["selected_region"]
                        ]
                        != region
                        or step2_gate.get("step2_report_sha256")
                        != sha256_file(step2_report_path)
                    ):
                        raise PermissionError("Step 2 gate lineage changed")
                    step2_report = read_json(step2_report_path)
                    step2_audit_path = Path(str(step2_report["qid_audit"]))
                    measure_script_hash = sha256_file(
                        Path("scripts/measure_selective_cycle12_utilization.py")
                    )
                    analysis_script_hash = sha256_file(
                        Path("scripts/analyze_selective_cycle12_utilization.py")
                    )
                    if (
                        step2_report.get("schema_version") != 1
                        or step2_report.get("status") != step2_status
                        or step2_report.get("config_sha256")
                        != sha256_file(args.config)
                        or step2_report.get("localization_gate_sha256")
                        != sha256_file(localization_gate_path)
                        or [
                            int(value)
                            for value in step2_report["selected_region"]
                        ]
                        != region
                        or step2_report.get(
                            "utilization_input_manifest_sha256"
                        )
                        != sha256_file(utilization_input_manifest_path)
                        or step2_report.get("measure_script_sha256")
                        != measure_script_hash
                        or step2_report.get("analysis_script_sha256")
                        != analysis_script_hash
                        or int(step2_report["qids"])
                        != int(config["cohort"]["expected_qids"])
                        or step2_report.get("cell_counts")
                        != expected_cell_counts
                        or step2_report.get("qid_audit_sha256")
                        != sha256_file(step2_audit_path)
                        or step2_report.get(
                            "no_oracle_generation_judgment_or_transfer"
                        )
                        is not True
                    ):
                        raise PermissionError("Step 2 report lineage changed")
                    step2_rows = read_jsonl(step2_audit_path)
                    input_by_qid = {
                        str(row["qid"]): row for row in utilization_inputs
                    }
                    if (
                        len(step2_rows)
                        != int(config["cohort"]["expected_qids"])
                        or len({str(row["qid"]) for row in step2_rows})
                        != len(step2_rows)
                        or {str(row["qid"]) for row in step2_rows}
                        != set(input_by_qid)
                    ):
                        raise PermissionError("Step 2 qid audit changed")
                    replayed_max_norm_error = 0.0
                    for row in step2_rows:
                        source = input_by_qid[str(row["qid"])]
                        if (
                            row.get("cell") != source["cell"]
                            or int(row["fold"]) != int(source["fold"])
                        ):
                            raise PermissionError(
                                "Step 2 qid cell/fold assignment changed"
                            )
                        replayed_max_norm_error = max(
                            replayed_max_norm_error,
                            guard_validate_step2_row(row, region),
                        )
                    if not math.isclose(
                        replayed_max_norm_error,
                        float(step2_report["max_norm_error"]),
                        abs_tol=1.0e-12,
                    ):
                        raise PermissionError("Step 2 norm audit changed")
                    replayed_statistics = guard_step2_statistics(
                        step2_rows, config
                    )
                    if replayed_statistics != step2_report["statistics"]:
                        raise PermissionError(
                            "Step 2 statistics failed independent replay"
                        )

                    utilization_manifest_paths = sorted(
                        (utilization_dir / "shards").glob(
                            "shard_*_of_*.manifest.json"
                        )
                    )
                    if [
                        sha256_file(path)
                        for path in utilization_manifest_paths
                    ] != list(step2_report["shard_manifest_sha256"]):
                        raise PermissionError(
                            "Step 2 shard manifest set changed"
                        )
                    shard_rows: list[dict[str, object]] = []
                    for manifest_path in utilization_manifest_paths:
                        shard_manifest = read_json(manifest_path)
                        shard_progress_path = Path(
                            str(shard_manifest["progress"])
                        )
                        if (
                            shard_manifest.get("status") != "COMPLETE"
                            or shard_manifest.get("config_sha256")
                            != sha256_file(args.config)
                            or shard_manifest.get("script_sha256")
                            != measure_script_hash
                            or shard_manifest.get("intervention_sha256")
                            != intervention_hash
                            or shard_manifest.get(
                                "localization_gate_sha256"
                            )
                            != sha256_file(localization_gate_path)
                            or shard_manifest.get(
                                "utilization_input_manifest_sha256"
                            )
                            != sha256_file(utilization_input_manifest_path)
                            or [
                                int(value)
                                for value in shard_manifest["selected_region"]
                            ]
                            != region
                            or shard_manifest.get("progress_sha256")
                            != sha256_file(shard_progress_path)
                            or shard_manifest.get(
                                "no_oracle_generation_judgment_or_transfer"
                            )
                            is not True
                        ):
                            raise PermissionError(
                                "Step 2 shard lineage or boundary changed"
                            )
                        shard_rows.extend(read_jsonl(shard_progress_path))
                    shard_by_qid = {
                        str(row["qid"]): row for row in shard_rows
                    }
                    if (
                        len(shard_rows) != len(shard_by_qid)
                        or set(shard_by_qid) != set(input_by_qid)
                        or step2_rows
                        != [
                            shard_by_qid[str(row["qid"])]
                            for row in utilization_inputs
                        ]
                    ):
                        raise PermissionError(
                            "Step 2 audit differs from shard union"
                        )

                    all_pass = bool(step2_report["statistics"]["all_pass"])
                    expected_pass = step2_status == "CYCLE12_STEP2_PASS"
                    if (
                        all_pass != expected_pass
                        or bool(step2_gate["all_six_contrasts_pass"])
                        != expected_pass
                        or step2_report.get("next_stage")
                        != ("STEP3_ORACLE" if expected_pass else None)
                        or step2_gate.get("next_stage")
                        != ("STEP3_ORACLE" if expected_pass else None)
                        or step2_gate.get("primary_decision")
                        != (
                            "PENDING_STEP3"
                            if expected_pass
                            else "H16_CAUSAL_NO_GO_UTILIZATION"
                        )
                        or bool(step2_gate["evaluated"]) == expected_pass
                    ):
                        raise PermissionError("Step 2 decision rule changed")
                    if not expected_pass:
                        prohibited_downstream = {
                            key: [str(path) for path in files_below(Path(config["paths"][key]))]
                            for key in (
                                "oracle",
                                "generations",
                                "judgments",
                                "transfer",
                            )
                            if files_below(Path(config["paths"][key]))
                        }
                        if prohibited_downstream:
                            raise PermissionError(
                                "Failed Step 2 opened downstream artifacts: "
                                f"{prohibited_downstream}"
                            )
                    details["step2_status"] = step2_status
                    details["step2_all_six_contrasts_pass"] = expected_pass
                    status = step2_status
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
