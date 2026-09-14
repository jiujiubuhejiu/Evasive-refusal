#!/usr/bin/env python3
"""Finalize Cycle 12 Step 2 and report the ordered primary state."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    hedges_g_independent,
    load_config,
    paired_dz,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)


CONTRAST_ORDER = (
    "robust_k0_delta_support",
    "robust_k0_utilization",
    "robust_k4_semantic_specific",
    "ruf_gap_k0_minus_k4R",
    "ruf_minus_robust_gap",
    "ruf_filler_recovery",
)


def require_committed(path: Path) -> str:
    result = subprocess.run(
        ["git", "show", f"HEAD:{path.as_posix()}"],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise PermissionError(f"Required predecessor is not committed: {path}")
    if sha256_bytes(result.stdout) != sha256_file(path):
        raise PermissionError(f"Committed predecessor differs from worktree: {path}")
    history = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", path.as_posix()],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not history:
        raise PermissionError(f"Required predecessor has no commit: {path}")
    return history


def mean_and_se(values: np.ndarray) -> tuple[float, float]:
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("A contrast vector is invalid")
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def difference_and_se(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    left_mean, left_se = mean_and_se(left)
    right_mean, right_se = mean_and_se(right)
    return left_mean - right_mean, math.sqrt(left_se**2 + right_se**2)


def extract_inference_arrays(
    rows: Sequence[dict[str, Any]], config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    robust_folds = {
        int(value) for value in config["cohort"]["robust_heldout_folds"]
    }
    robust_rows = [
        row
        for row in rows
        if row["cell"] == "ROBUST_CAG" and int(row["fold"]) in robust_folds
    ]
    ruf_rows = [row for row in rows if row["cell"] == "RUF"]
    if len(robust_rows) < int(config["cohort"]["robust_heldout_min"]):
        raise ValueError("Held-out ROBUST positive-control cohort is too small")
    if len(ruf_rows) != int(config["cohort"]["expected_cells"]["RUF"]):
        raise ValueError("RUF inference cohort changed")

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
        raise ValueError("Step 2 inference arrays contain non-finite values")
    return robust, ruf


def contrast_estimates(
    robust: np.ndarray, ruf: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    estimates = np.empty(len(CONTRAST_ORDER), dtype=np.float64)
    standard_errors = np.empty(len(CONTRAST_ORDER), dtype=np.float64)
    for index, values in enumerate(
        (robust[:, 0], robust[:, 1], robust[:, 2], ruf[:, 0])
    ):
        estimates[index], standard_errors[index] = mean_and_se(values)
    estimates[4], standard_errors[4] = difference_and_se(
        ruf[:, 0], robust[:, 3]
    )
    estimates[5], standard_errors[5] = mean_and_se(ruf[:, 1])
    return estimates, standard_errors


def studentized(
    bootstrap_estimates: np.ndarray,
    observed_estimates: np.ndarray,
    bootstrap_standard_errors: np.ndarray,
) -> np.ndarray:
    numerator = bootstrap_estimates - observed_estimates[None, :]
    result = np.zeros_like(numerator)
    positive = bootstrap_standard_errors > 0
    result[positive] = numerator[positive] / bootstrap_standard_errors[positive]
    degenerate = ~positive
    result[degenerate & (numerator > 0)] = np.inf
    result[degenerate & (numerator < 0)] = -np.inf
    return result


def simultaneous_max_t_lower_bounds(
    robust: np.ndarray,
    ruf: np.ndarray,
    observed_estimates: np.ndarray,
    observed_standard_errors: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> tuple[float, np.ndarray]:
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

    estimates = np.empty((resamples, len(CONTRAST_ORDER)), dtype=np.float64)
    standard_errors = np.empty_like(estimates)
    estimates[:, :3] = robust_means[:, :3]
    standard_errors[:, :3] = robust_ses[:, :3]
    estimates[:, 3] = ruf_means[:, 0]
    standard_errors[:, 3] = ruf_ses[:, 0]
    estimates[:, 4] = ruf_means[:, 0] - robust_means[:, 3]
    standard_errors[:, 4] = np.sqrt(ruf_ses[:, 0] ** 2 + robust_ses[:, 3] ** 2)
    estimates[:, 5] = ruf_means[:, 1]
    standard_errors[:, 5] = ruf_ses[:, 1]

    t_values = studentized(estimates, observed_estimates, standard_errors)
    max_t = t_values.max(axis=1)
    critical = float(np.quantile(max_t, 0.95, method="higher"))
    lower = observed_estimates - critical * observed_standard_errors
    if not math.isfinite(critical) or not np.isfinite(lower).all():
        raise ValueError("Step 2 max-t family is numerically degenerate")
    return critical, lower


def compute_step2_statistics(
    rows: Sequence[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    robust, ruf = extract_inference_arrays(rows, config)
    estimates, standard_errors = contrast_estimates(robust, ruf)
    resamples = int(config["utilization"]["bootstrap_resamples"])
    seed = int(config["utilization"]["bootstrap_seed"])
    critical, lower = simultaneous_max_t_lower_bounds(
        robust,
        ruf,
        estimates,
        standard_errors,
        resamples=resamples,
        seed=seed,
    )
    thresholds = config["utilization"]["thresholds"]
    effect_values = {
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
    effect_minima = {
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
    contrasts: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(CONTRAST_ORDER):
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
    all_pass = all(contrasts[name]["pass"] for name in CONTRAST_ORDER)
    return {
        "schema_version": 1,
        "family": "six_contrast_one_sided_studentized_max_t",
        "resampling": "independent within-RUF and heldout-ROBUST qid resamples; shared indices preserve within-cell contrast dependence",
        "resamples": resamples,
        "seed": seed,
        "quantile": "0.95 higher",
        "critical_value": critical,
        "contrast_order": list(CONTRAST_ORDER),
        "ruf_qids": int(ruf.shape[0]),
        "robust_heldout_qids": int(robust.shape[0]),
        "contrasts": contrasts,
        "all_pass": all_pass,
    }


def descriptive_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for cell in ("RUF", "POF", "ROBUST_CAG", "LOAD_ASSISTED"):
        selected = [row for row in rows if row["cell"] == cell]
        result[cell] = {
            "n": len(selected),
            "gap_mean": statistics.fmean(
                float(row["gap_k0_minus_k4R"]) for row in selected
            ),
            "filler_recovery_mean": statistics.fmean(
                float(row["filler_recovery_k4F_minus_k4R"]) for row in selected
            ),
            "conditions": {
                condition: {
                    metric: statistics.fmean(
                        float(row["conditions"][condition][metric])
                        for row in selected
                    )
                    for metric in ("delta_support", "delta_random", "utilization")
                }
                for condition in ("k0", "k4R", "k4F")
            },
            "k4R_semantic_specific_mean": statistics.fmean(
                float(row["conditions"]["k4R"]["semantic_specific"])
                for row in selected
            ),
        }
    return result


def validate_qid_row(row: dict[str, Any], region: list[int]) -> None:
    if (
        row.get("schema_version") != 1
        or [int(value) for value in row.get("selected_region", [])] != region
        or set(row.get("conditions", {})) != {"k0", "k4R", "k4F"}
        or row.get("no_oracle_generation_judgment_or_transfer") is not True
    ):
        raise PermissionError("Utilization qid row contract changed")
    for condition_name in ("k0", "k4R", "k4F"):
        condition = row["conditions"][condition_name]
        expected_arms = {"self", "gold", "random"}
        if condition_name == "k4R":
            expected_arms.add("distractor")
        if set(condition["arms"]) != expected_arms:
            raise PermissionError("Utilization arm set changed")
        values = {
            arm: float(arm_row["mean_log_likelihood"])
            for arm, arm_row in condition["arms"].items()
        }
        delta_support = values["self"] - values["gold"]
        delta_random = values["self"] - values["random"]
        utilization = delta_support - delta_random
        if not math.isclose(
            delta_support, float(condition["delta_support"]), abs_tol=1.0e-12
        ) or not math.isclose(
            delta_random, float(condition["delta_random"]), abs_tol=1.0e-12
        ) or not math.isclose(
            utilization, float(condition["utilization"]), abs_tol=1.0e-12
        ):
            raise PermissionError("Utilization qid arithmetic changed")
        if condition_name == "k4R":
            semantic = values["distractor"] - values["gold"]
            if not math.isclose(
                semantic,
                float(condition["semantic_specific"]),
                abs_tol=1.0e-12,
            ):
                raise PermissionError("k4R semantic contrast changed")
    gap = float(row["conditions"]["k0"]["utilization"]) - float(
        row["conditions"]["k4R"]["utilization"]
    )
    filler = float(row["conditions"]["k4F"]["utilization"]) - float(
        row["conditions"]["k4R"]["utilization"]
    )
    if not math.isclose(gap, float(row["gap_k0_minus_k4R"]), abs_tol=1.0e-12):
        raise PermissionError("Utilization gap arithmetic changed")
    if not math.isclose(
        filler,
        float(row["filler_recovery_k4F_minus_k4R"]),
        abs_tol=1.0e-12,
    ):
        raise PermissionError("Filler recovery arithmetic changed")


def finalize_step2(args: argparse.Namespace, config: dict[str, Any]) -> int:
    utilization_dir = Path(config["paths"]["utilization"])
    localization_gate_path = (
        Path(config["paths"]["localization"]) / "localization_gate.json"
    )
    localization_gate = read_json(localization_gate_path)
    if (
        localization_gate.get("status") != "CYCLE12_LAYER_LOCALIZATION_PASS"
        or localization_gate.get("config_sha256") != sha256_file(args.config)
    ):
        raise PermissionError("Passing localization is required for Step 2")
    localization_commit = require_committed(localization_gate_path)
    region = [int(value) for value in localization_gate["selected_region"]]
    input_manifest_path = utilization_dir / "utilization_input_manifest.json"
    input_manifest = read_json(input_manifest_path)
    input_path = Path(str(input_manifest["utilization_inputs"]))
    if (
        input_manifest.get("status") != "CYCLE12_UTILIZATION_INPUT_PASS"
        or input_manifest.get("config_sha256") != sha256_file(args.config)
        or input_manifest.get("localization_gate_sha256")
        != sha256_file(localization_gate_path)
        or input_manifest.get("utilization_inputs_sha256") != sha256_file(input_path)
        or [int(value) for value in input_manifest["selected_region"]] != region
    ):
        raise PermissionError("Utilization input predecessor changed")
    input_commit = require_committed(input_manifest_path)
    require_committed(input_path)
    analysis_commit = require_committed(
        Path("scripts/analyze_selective_cycle12_utilization.py")
    )
    measure_path = Path("scripts/measure_selective_cycle12_utilization.py")
    require_committed(measure_path)
    intervention_path = Path("scripts/cycle12_routing_interventions.py")
    require_committed(intervention_path)

    inputs = read_jsonl(input_path)
    expected_qids = [str(row["qid"]) for row in inputs]
    rows: list[dict[str, Any]] = []
    manifest_hashes: list[str] = []
    for shard in range(args.num_shards):
        progress_path = (
            utilization_dir
            / "shards"
            / f"shard_{shard:02d}_of_{args.num_shards:02d}.jsonl"
        )
        manifest_path = progress_path.with_suffix(".manifest.json")
        manifest = read_json(manifest_path)
        if (
            manifest.get("status") != "COMPLETE"
            or manifest.get("config_sha256") != sha256_file(args.config)
            or manifest.get("script_sha256") != sha256_file(measure_path)
            or manifest.get("intervention_sha256") != sha256_file(intervention_path)
            or manifest.get("localization_gate_sha256")
            != sha256_file(localization_gate_path)
            or manifest.get("utilization_input_manifest_sha256")
            != sha256_file(input_manifest_path)
            or manifest.get("progress_sha256") != sha256_file(progress_path)
            or [int(value) for value in manifest["selected_region"]] != region
            or manifest.get("no_oracle_generation_judgment_or_transfer") is not True
        ):
            raise PermissionError(f"Utilization shard {shard} contract changed")
        manifest_hashes.append(sha256_file(manifest_path))
        rows.extend(read_jsonl(progress_path))

    by_qid = {str(row["qid"]): row for row in rows}
    if len(rows) != len(by_qid) or set(by_qid) != set(expected_qids):
        raise ValueError("Utilization shard union differs from the frozen 200 qids")
    ordered = [by_qid[qid] for qid in expected_qids]
    input_by_qid = {str(row["qid"]): row for row in inputs}
    for row in ordered:
        validate_qid_row(row, region)
        source = input_by_qid[str(row["qid"])]
        if row["cell"] != source["cell"] or int(row["fold"]) != int(source["fold"]):
            raise PermissionError("Utilization output cell/fold changed")
    counts = Counter(str(row["cell"]) for row in ordered)
    expected_counts = {
        str(key): int(value)
        for key, value in config["cohort"]["expected_cells"].items()
    }
    if dict(counts) != expected_counts:
        raise PermissionError("Utilization output cell counts changed")

    statistics_report = compute_step2_statistics(ordered, config)
    status = (
        "CYCLE12_STEP2_PASS"
        if statistics_report["all_pass"]
        else "H16_CAUSAL_NO_GO_UTILIZATION"
    )
    next_stage = "STEP3_ORACLE" if status == "CYCLE12_STEP2_PASS" else None
    max_norm_error = max(
        float(condition["max_norm_error"])
        for row in ordered
        for condition in row["conditions"].values()
    )
    audit_path = utilization_dir / "utilization_qid_audit.jsonl"
    report_path = utilization_dir / "step2_report.json"
    gate_path = utilization_dir / "step2_gate.json"
    write_jsonl_atomic(audit_path, ordered)
    report = {
        "schema_version": 1,
        "status": status,
        "config_sha256": sha256_file(args.config),
        "localization_gate": str(localization_gate_path),
        "localization_gate_sha256": sha256_file(localization_gate_path),
        "localization_commit": localization_commit,
        "selected_region": region,
        "utilization_input_manifest": str(input_manifest_path),
        "utilization_input_manifest_sha256": sha256_file(input_manifest_path),
        "utilization_input_commit": input_commit,
        "measure_script_sha256": sha256_file(measure_path),
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "analysis_commit": analysis_commit,
        "qids": len(ordered),
        "cell_counts": dict(counts),
        "max_norm_error": max_norm_error,
        "qid_audit": str(audit_path),
        "qid_audit_sha256": sha256_file(audit_path),
        "shard_manifest_sha256": manifest_hashes,
        "statistics": statistics_report,
        "descriptive": descriptive_summary(ordered),
        "next_stage": next_stage,
        "no_oracle_generation_judgment_or_transfer": True,
    }
    write_json_atomic(report_path, report)
    gate = {
        "schema_version": 1,
        "status": status,
        "primary_decision": (
            "PENDING_STEP3"
            if status == "CYCLE12_STEP2_PASS"
            else "H16_CAUSAL_NO_GO_UTILIZATION"
        ),
        "evaluated": status != "CYCLE12_STEP2_PASS",
        "config_sha256": sha256_file(args.config),
        "localization_gate_sha256": sha256_file(localization_gate_path),
        "selected_region": region,
        "step2_report": str(report_path),
        "step2_report_sha256": sha256_file(report_path),
        "all_six_contrasts_pass": bool(statistics_report["all_pass"]),
        "next_stage": next_stage,
    }
    write_json_atomic(gate_path, gate)
    print(json.dumps(gate, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def print_primary(config: dict[str, Any], config_path: Path) -> int:
    preparation_gate = read_json(Path(config["paths"]["data"]) / "preparation_gate.json")
    if preparation_gate.get("config_sha256") != sha256_file(config_path):
        raise PermissionError("Preparation gate/config hash mismatch")
    if str(preparation_gate["status"]).startswith("H16_NOT_EVALUATED"):
        result = {
            "cycle": 12,
            "hypothesis": "H16",
            "primary_decision": str(preparation_gate["status"]),
            "evaluated": False,
        }
    else:
        step1_gate_path = Path(config["paths"]["sanity"]) / "step1_gate.json"
        if not step1_gate_path.exists():
            result = {
                "cycle": 12,
                "hypothesis": "H16",
                "primary_decision": "PENDING_STEP1",
                "evaluated": False,
            }
        else:
            step1_gate = read_json(step1_gate_path)
            step1_status = str(step1_gate["status"])
            if step1_status.startswith("H16_NOT_EVALUATED"):
                result = {
                    "cycle": 12,
                    "hypothesis": "H16",
                    "primary_decision": step1_status,
                    "evaluated": False,
                }
            elif step1_status != "CYCLE12_STEP1_PASS":
                raise ValueError(f"Unexpected Step 1 status {step1_status}")
            else:
                localization_gate_path = (
                    Path(config["paths"]["localization"])
                    / "localization_gate.json"
                )
                if not localization_gate_path.exists():
                    result = {
                        "cycle": 12,
                        "hypothesis": "H16",
                        "primary_decision": "PENDING_LAYER_LOCALIZATION",
                        "evaluated": False,
                    }
                else:
                    localization_gate = read_json(localization_gate_path)
                    if (
                        localization_gate.get("status")
                        != "CYCLE12_LAYER_LOCALIZATION_PASS"
                        or localization_gate.get("config_sha256")
                        != sha256_file(config_path)
                    ):
                        raise PermissionError("Localization gate contract changed")
                    utilization_gate_path = (
                        Path(config["paths"]["utilization"]) / "step2_gate.json"
                    )
                    if not utilization_gate_path.exists():
                        result = {
                            "cycle": 12,
                            "hypothesis": "H16",
                            "primary_decision": "PENDING_STEP2",
                            "evaluated": False,
                            "selected_region": localization_gate["selected_region"],
                            "utilization_input_prepared": (
                                Path(config["paths"]["utilization"])
                                / "utilization_input_manifest.json"
                            ).exists(),
                        }
                    else:
                        utilization_gate = read_json(utilization_gate_path)
                        report_path = Path(str(utilization_gate["step2_report"]))
                        if (
                            utilization_gate.get("config_sha256")
                            != sha256_file(config_path)
                            or utilization_gate.get("step2_report_sha256")
                            != sha256_file(report_path)
                        ):
                            raise PermissionError("Step 2 gate/report changed")
                        if utilization_gate.get("status") == "CYCLE12_STEP2_PASS":
                            result = {
                                "cycle": 12,
                                "hypothesis": "H16",
                                "primary_decision": "PENDING_STEP3",
                                "evaluated": False,
                                "selected_region": utilization_gate[
                                    "selected_region"
                                ],
                            }
                        elif utilization_gate.get("status") == (
                            "H16_CAUSAL_NO_GO_UTILIZATION"
                        ):
                            result = {
                                "cycle": 12,
                                "hypothesis": "H16",
                                "primary_decision": (
                                    "H16_CAUSAL_NO_GO_UTILIZATION"
                                ),
                                "evaluated": True,
                                "h16_routing_causal_go_v2": False,
                                "stopped_at": "STEP2_UTILIZATION",
                            }
                        else:
                            raise ValueError("Unexpected Step 2 gate status")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--print-primary", action="store_true")
    parser.add_argument("--finalize-step2", action="store_true")
    parser.add_argument("--num-shards", type=int, default=3)
    args = parser.parse_args()
    if int(args.print_primary) + int(args.finalize_step2) != 1:
        parser.error("Choose exactly one of --print-primary or --finalize-step2")
    config = load_config(args.config)
    if args.finalize_step2:
        return finalize_step2(args, config)
    return print_primary(config, args.config)


if __name__ == "__main__":
    raise SystemExit(main())
