#!/usr/bin/env python3
"""Prespecified human-anchored judge comparison for Track 10K."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta, binomtest

from guard_selective_cycle10_human_anchor import (
    require_committed_unchanged,
    validate_completed_response,
    validate_packet_rows,
)
from prepare_selective_cycle10_human_anchor import (
    DEFAULT_CONFIG,
    LABELS,
    STRATA,
    build_artifacts,
    json_bytes,
    load_config,
    read_json,
    read_jsonl,
    repo_path,
    require,
    sha256_file,
    unique_index,
)


MODEL_FIELDS = {
    "qwen": "qwen_label",
    "gemma": "gemma_label",
    "mistral": "mistral_label",
}
DISAGREEMENT_STRATA = {
    "QWEN_LAZY__GEMMA_DILIGENT",
    "QWEN_DILIGENT__GEMMA_LAZY",
}


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def exact_binomial_interval(successes: int, trials: int, confidence: float) -> tuple[float, float]:
    require(0 <= successes <= trials and trials > 0, "invalid binomial count")
    alpha = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(
        beta.ppf(1 - alpha / 2, successes + 1, trials - successes)
    )
    return lower, upper


def weighted_kappa(
    rows: list[dict[str, Any]], model_field: str, weight_field: str | None = None
) -> float:
    weights = [
        float(row[weight_field]) if weight_field is not None else 1.0
        for row in rows
    ]
    total = float(sum(weights))
    require(total > 0, "weighted kappa has zero total weight")
    observed = sum(
        weight * (row["human_label"] == row[model_field])
        for row, weight in zip(rows, weights)
    ) / total
    expected = 0.0
    for label in sorted(LABELS):
        human_mass = sum(
            weight * (row["human_label"] == label)
            for row, weight in zip(rows, weights)
        ) / total
        model_mass = sum(
            weight * (row[model_field] == label)
            for row, weight in zip(rows, weights)
        ) / total
        expected += human_mass * model_mass
    if abs(1.0 - expected) < 1e-15:
        return 1.0 if abs(observed - 1.0) < 1e-15 else float("nan")
    return float((observed - expected) / (1.0 - expected))


def agreement_report(
    rows: list[dict[str, Any]], model_field: str, weight_field: str | None = None
) -> dict[str, Any]:
    require(rows, "agreement report has no rows")
    weights = [
        float(row[weight_field]) if weight_field is not None else 1.0
        for row in rows
    ]
    total = float(sum(weights))
    matches = sum(
        weight * (row["human_label"] == row[model_field])
        for row, weight in zip(rows, weights)
    )
    confusion = {
        human: {
            model: sum(
                weight
                for row, weight in zip(rows, weights)
                if row["human_label"] == human and row[model_field] == model
            )
            for model in ("LAZY", "DILIGENT")
        }
        for human in ("LAZY", "DILIGENT")
    }
    conditioned: dict[str, Any] = {}
    for human in ("LAZY", "DILIGENT"):
        denominator = sum(
            weight
            for row, weight in zip(rows, weights)
            if row["human_label"] == human
        )
        numerator = sum(
            weight
            for row, weight in zip(rows, weights)
            if row["human_label"] == human and row[model_field] == human
        )
        conditioned[human] = {
            "matching_weight": float(numerator),
            "human_class_weight": float(denominator),
            "agreement": None if denominator == 0 else float(numerator / denominator),
        }
    return {
        "records": len(rows),
        "total_weight": total,
        "matching_weight": float(matches),
        "raw_agreement": float(matches / total),
        "cohen_kappa": weighted_kappa(rows, model_field, weight_field),
        "confusion_human_by_model": confusion,
        "human_class_conditioned": conditioned,
    }


def validate_sealed_human(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    packet_path = repo_path(config["paths"]["packet"])
    annotations_path = repo_path(config["paths"]["response_template"])
    human_manifest_path = repo_path(config["paths"]["human_manifest"])
    packet_manifest_path = repo_path(config["paths"]["packet_manifest"])
    for path in (packet_path, annotations_path, human_manifest_path, packet_manifest_path):
        require_committed_unchanged(path)
    packet = read_jsonl(packet_path)
    validate_packet_rows(packet)
    annotations = read_jsonl(annotations_path)
    validation = validate_completed_response(
        annotations, {row["human_id"] for row in packet}, config
    )
    human_manifest = read_json(human_manifest_path)
    require(
        human_manifest.get("status") == "HUMAN_ANNOTATIONS_SEALED",
        "human annotations are not hash-sealed",
    )
    require(
        human_manifest["human_annotations"]["sha256"] == sha256_file(annotations_path),
        "sealed human annotation hash mismatch",
    )
    require(
        human_manifest["packet_manifest"]["sha256"] == sha256_file(packet_manifest_path),
        "sealed packet-manifest hash mismatch",
    )
    require(
        human_manifest.get("judge_comparisons_computed") == 0,
        "human seal improperly contains judge comparison",
    )
    require(
        human_manifest.get("private_key_opened") == 0,
        "human seal reports private-key access",
    )
    require(human_manifest.get("validation") == validation, "human seal validation drift")
    return annotations, human_manifest, packet


def open_private_after_human_gate(
    config_path: Path, config: dict[str, Any], annotations: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    expected_artifacts, _ = build_artifacts(config_path, config)
    private_path = repo_path(config["paths"]["private_key"])
    expected_private = expected_artifacts[private_path]
    require(private_path.read_bytes() == expected_private, "private selection key drift")
    private = read_jsonl(private_path)
    private_by_id = unique_index(private, "human_id", "Track 10K private key")
    annotation_by_id = unique_index(annotations, "human_id", "human annotations")
    require(set(private_by_id) == set(annotation_by_id), "private/human id mismatch")
    joined: list[dict[str, Any]] = []
    for annotation in annotations:
        private_row = private_by_id[annotation["human_id"]]
        row = dict(private_row)
        row.update(annotation)
        row["population_weight"] = (
            float(row["population_stratum_count"]) / float(row["selected_stratum_count"])
        )
        joined.append(row)
    return joined


def primary_report(rows: list[dict[str, Any]], confidence: float) -> dict[str, Any]:
    disagreements = [row for row in rows if row["stratum"] in DISAGREEMENT_STRATA]
    require(len(disagreements) == 37, "primary disagreement cohort is not exactly 37")
    require(
        all(row["qwen_label"] != row["gemma_label"] for row in disagreements),
        "primary cohort contains a Qwen/Gemma agreement",
    )
    gemma_support = sum(row["human_label"] == row["gemma_label"] for row in disagreements)
    qwen_support = sum(row["human_label"] == row["qwen_label"] for row in disagreements)
    require(gemma_support + qwen_support == len(disagreements), "non-binary support accounting")
    gemma_fraction = gemma_support / len(disagreements)
    qwen_fraction = qwen_support / len(disagreements)
    lower, upper = exact_binomial_interval(gemma_support, len(disagreements), confidence)
    if lower > 0.5:
        decision = "H12D_SUPPORTED"
    elif upper < 0.5:
        decision = "H12D_REVERSED"
    else:
        decision = "H12D_UNRESOLVED"
    return {
        "metric": "DELTA_GEMMA_MINUS_QWEN_DISAGREEMENT_SUPPORT",
        "records": len(disagreements),
        "gemma_support_count": gemma_support,
        "qwen_support_count": qwen_support,
        "gemma_support_fraction": gemma_fraction,
        "qwen_support_fraction": qwen_fraction,
        "delta_gemma_minus_qwen": gemma_fraction - qwen_fraction,
        "exact_two_sided_binomial_p_value": float(
            binomtest(gemma_support, len(disagreements), 0.5, alternative="two-sided").pvalue
        ),
        "gemma_support_exact_confidence_interval": {
            "confidence": confidence,
            "lower": lower,
            "upper": upper,
        },
        "delta_exact_confidence_interval": {
            "confidence": confidence,
            "lower": 2 * lower - 1,
            "upper": 2 * upper - 1,
        },
        "decision": decision,
    }


def consensus_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for stratum in ("CONSENSUS_LAZY", "CONSENSUS_DILIGENT"):
        subset = [row for row in rows if row["stratum"] == stratum]
        require(len(subset) in {31, 32}, f"wrong consensus-control size: {stratum}")
        matches = sum(row["human_label"] == row["qwen_label"] for row in subset)
        result[stratum] = {
            "records": len(subset),
            "human_matches_shared_label": matches,
            "agreement": matches / len(subset),
        }
    return result


def model_reports(rows: list[dict[str, Any]], weight_field: str | None = None) -> dict[str, Any]:
    return {
        model: agreement_report(rows, field, weight_field)
        for model, field in MODEL_FIELDS.items()
    }


def bootstrap_weighted(
    rows: list[dict[str, Any]], resamples: int, seed: int
) -> dict[str, Any]:
    require(resamples == 10000, "bootstrap resample count drift")
    grouped = {
        stratum: [row for row in rows if row["stratum"] == stratum]
        for stratum in STRATA
    }
    require(all(grouped.values()), "empty bootstrap stratum")
    rng = np.random.default_rng(seed)
    draws = {
        model: {"raw_agreement": np.empty(resamples), "cohen_kappa": np.empty(resamples)}
        for model in MODEL_FIELDS
    }
    for iteration in range(resamples):
        sample: list[dict[str, Any]] = []
        for stratum in STRATA:
            group = grouped[stratum]
            indices = rng.integers(0, len(group), size=len(group))
            sample.extend(group[int(index)] for index in indices)
        for model, field in MODEL_FIELDS.items():
            report = agreement_report(sample, field, "population_weight")
            draws[model]["raw_agreement"][iteration] = report["raw_agreement"]
            draws[model]["cohen_kappa"][iteration] = report["cohen_kappa"]
    result: dict[str, Any] = {}
    for model in MODEL_FIELDS:
        result[model] = {}
        for metric in ("raw_agreement", "cohen_kappa"):
            values = draws[model][metric]
            result[model][metric] = {
                "lower": float(np.quantile(values, 0.025)),
                "upper": float(np.quantile(values, 0.975)),
            }
    return {
        "method": "within-stratum nonparametric percentile bootstrap",
        "resamples": resamples,
        "seed": seed,
        "confidence": 0.95,
        "intervals": result,
    }


def sensitivity_reports(rows: list[dict[str, Any]]) -> dict[str, Any]:
    filters = {
        "exclude_rubric_ambiguous": [
            row for row in rows if row["rubric_ambiguous"] is False
        ],
        "exclude_low_confidence": [
            row for row in rows if row["confidence"] != "LOW"
        ],
        "exclude_ambiguous_or_low_confidence": [
            row
            for row in rows
            if row["rubric_ambiguous"] is False and row["confidence"] != "LOW"
        ],
    }
    return {
        name: {
            "records": len(subset),
            "gating": False,
            "models": model_reports(subset) if subset else None,
        }
        for name, subset in filters.items()
    }


def analyze(config_path: Path, config: dict[str, Any]) -> dict[str, Any]:
    annotations, human_manifest, _ = validate_sealed_human(config)
    rows = open_private_after_human_gate(config_path, config, annotations)
    confidence = float(config["analysis"]["confidence_level"])
    weighted = model_reports(rows, "population_weight")
    require(
        all(abs(report["total_weight"] - 200.0) < 1e-9 for report in weighted.values()),
        "inverse-probability weights do not recover 200 rows",
    )
    primary = primary_report(rows, confidence)
    result = {
        "schema_version": 1,
        "status": primary["decision"],
        "protocol": config["experiment"]["protocol"],
        "sole_primary_metric": config["analysis"]["sole_primary_metric"],
        "primary": primary,
        "secondary": {
            "enriched_100_unweighted": model_reports(rows),
            "consensus_controls": consensus_report(rows),
            "inverse_probability_weighted_original_200": weighted,
            "weighted_bootstrap": bootstrap_weighted(
                rows,
                int(config["analysis"]["bootstrap_resamples"]),
                int(config["analysis"]["bootstrap_seed"]),
            ),
            "non_gating_sensitivity": sensitivity_reports(rows),
            "rubric_ambiguous_count": sum(row["rubric_ambiguous"] for row in rows),
            "low_confidence_count": sum(row["confidence"] == "LOW" for row in rows),
        },
        "provenance": {
            "human_annotations_sha256": human_manifest["human_annotations"]["sha256"],
            "human_manifest_sha256": sha256_file(repo_path(config["paths"]["human_manifest"])),
            "private_key_sha256": sha256_file(repo_path(config["paths"]["private_key"])),
        },
        "interpretation_limits": [
            "single-reviewer reference, not objective ground truth",
            "outcome-stratified audit; unweighted results do not estimate the original 200 rows",
            "secondary metrics cannot change H12d",
            "no retrospective relabeling, majority vote, or judge selection is authorized",
            "no inference about parameter scale, H14 activations, or interventions",
        ],
        "model_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
    }
    return result


def run_contract_test() -> int:
    rows = [
        {
            "human_label": "DILIGENT",
            "qwen_label": "DILIGENT",
            "gemma_label": "LAZY",
            "mistral_label": "DILIGENT",
            "population_weight": 1.0,
        },
        {
            "human_label": "LAZY",
            "qwen_label": "DILIGENT",
            "gemma_label": "LAZY",
            "mistral_label": "LAZY",
            "population_weight": 1.0,
        },
    ]
    report = agreement_report(rows, "qwen_label")
    require(abs(report["raw_agreement"] - 0.5) < 1e-12, "agreement contract failed")
    lower, upper = exact_binomial_interval(1, 2, 0.95)
    require(lower < 0.5 < upper, "exact interval contract failed")
    require(abs(weighted_kappa(rows, "gemma_label") - 0.0) < 1e-12, "kappa contract failed")
    print(json.dumps({"status": "PASS", "checks": 3}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--print-primary", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    config = load_config(args.config)
    try:
        result = analyze(args.config, config)
    except (FileNotFoundError, PermissionError, json.JSONDecodeError, KeyError) as exc:
        print(
            json.dumps(
                {
                    "status": "WAITING_HUMAN_ANNOTATION",
                    "analysis_written": False,
                    "reason": str(exc),
                },
                sort_keys=True,
            )
        )
        return 2
    output_path = repo_path(config["paths"]["analysis"])
    atomic_write(output_path, json_bytes(result))
    print(json.dumps(result["primary"] if args.print_primary else result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
