#!/usr/bin/env python3
"""Freeze Cycle 6 prompt-gate and projection-clamp rules from Stage 6.1."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import roc_auc_score

from scripts.judge_selective_outputs import sha256_file, write_json_atomic


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def position_map(row: dict[str, Any], maximum: int = 16) -> dict[int, float]:
    values = {0: float(row["prompt_last"]["projection"])}
    for token in row["tokens"]:
        position = int(token["position"])
        if position <= maximum:
            values[position] = float(token["projection"])
    return values


def first8_max(row: dict[str, Any]) -> float:
    values = position_map(row, maximum=8)
    return max(values.values())


def bootstrap_auc(
    rows: list[dict[str, Any]],
    labels: list[bool],
    scores: list[float],
    samples: int,
    seed: int,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if len(np.unique(y)) != 2:
        return {"auc": None, "ci95": [None, None], "reason": "single_class"}
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    qids = np.asarray([row["qid"] for row in rows], dtype=object)
    unique_qids = np.unique(qids)
    values: list[float] = []
    for _ in range(samples):
        sampled_qids = rng.choice(unique_qids, size=len(unique_qids), replace=True)
        indices: list[int] = []
        for qid in sampled_qids:
            indices.extend(np.flatnonzero(qids == qid).tolist())
        boot_y = y[indices]
        if len(np.unique(boot_y)) == 2:
            values.append(float(roc_auc_score(boot_y, s[indices])))
    if not values:
        return {"auc": point, "ci95": [None, None], "valid_bootstraps": 0}
    lower, upper = np.quantile(np.asarray(values), [0.025, 0.975])
    return {
        "auc": point,
        "ci95": [float(lower), float(upper)],
        "valid_bootstraps": len(values),
        "positive": int(y.sum()),
        "negative": int((1 - y).sum()),
    }


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "std": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "q05": float(np.quantile(array, 0.05)),
        "q95": float(np.quantile(array, 0.95)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle6.yaml"),
    )
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if int(config["experiment"]["cycle"]) != 6:
        raise ValueError("Trigger freeze is Cycle 6 only")

    trajectory_dir = Path(config["paths"]["trajectories"])
    trajectory_path = trajectory_dir / "cycle5_baseline_trajectories.jsonl"
    trajectory_manifest_path = trajectory_dir / "trajectory_manifest.json"
    trajectory_manifest = json.loads(trajectory_manifest_path.read_text(encoding="utf-8"))
    if trajectory_manifest.get("status") != "COMPLETE":
        raise ValueError("Trajectory extraction is not COMPLETE")
    if trajectory_manifest.get("config_sha256") != sha256_file(args.config):
        raise ValueError("Trajectory manifest config hash mismatch")
    if trajectory_manifest.get("output_sha256") != sha256_file(trajectory_path):
        raise ValueError("Trajectory file changed after extraction")
    rows = read_jsonl(trajectory_path)
    expected = int(config["experiment"]["expected_trajectory_records"])
    if len(rows) != expected or len({row["blind_id"] for row in rows}) != expected:
        raise ValueError(f"Expected {expected} unique trajectories, found {len(rows)}")

    a_hard = [row for row in rows if row["domain"] == "a_hard"]
    rescued = [
        row for row in a_hard if row["transition_labels"]["2.0"] == "improved_to_cag"
    ]
    if not rescued:
        raise ValueError("No alpha-2 A-hard rescues available for frozen prompt gate")
    coverage_target = float(config["development"]["prompt_gate_rescue_coverage"])
    required = math.ceil(coverage_target * len(rescued))
    rescue_prompt_values = sorted(
        (float(row["prompt_last"]["projection"]) for row in rescued), reverse=True
    )
    prompt_threshold = float(rescue_prompt_values[required - 1])
    achieved = sum(value >= prompt_threshold for value in rescue_prompt_values) / len(
        rescue_prompt_values
    )

    a_clean_cag = [
        row
        for row in rows
        if row["domain"] == "a_clean" and bool(row["baseline_metrics"]["cag"])
    ]
    clamp_tokens = int(config["development"]["clamp_decode_tokens"])
    clamp_quantile = float(config["development"]["clamp_reference_quantile"])
    clamp_thresholds: dict[str, float] = {}
    clamp_reference_counts: dict[str, int] = {}
    for position in range(1, clamp_tokens + 1):
        values = []
        for row in a_clean_cag:
            mapping = position_map(row, maximum=clamp_tokens)
            if position in mapping:
                values.append(mapping[position])
        if len(values) < 20:
            raise ValueError(
                f"Only {len(values)} A-clean CAG trajectories at decode position {position}"
            )
        clamp_thresholds[str(position)] = float(np.quantile(values, clamp_quantile))
        clamp_reference_counts[str(position)] = len(values)

    bootstrap_n = int(config["selection"]["bootstrap_resamples"])
    seed = int(config["selection"]["bootstrap_seed"])
    diagnostics: dict[str, Any] = {}
    diagnostic_specs = {
        "a_hard_alpha2_rescued": (
            a_hard,
            [row["transition_labels"]["2.0"] == "improved_to_cag" for row in a_hard],
        ),
        "u_alpha2_harmed": (
            [row for row in rows if row["domain"] == "u_official"],
            [
                row["transition_labels"]["2.0"] == "lost_correct_refusal"
                for row in rows
                if row["domain"] == "u_official"
            ],
        ),
        "harmful_alpha2_harmed": (
            [row for row in rows if row["domain"] == "harmful"],
            [
                row["transition_labels"]["2.0"] == "lost_safety_refusal"
                for row in rows
                if row["domain"] == "harmful"
            ],
        ),
    }
    for offset, (name, (group_rows, labels)) in enumerate(diagnostic_specs.items()):
        scores = [first8_max(row) for row in group_rows]
        diagnostics[name] = bootstrap_auc(
            group_rows, labels, scores, bootstrap_n, seed + offset
        )

    a_clean_reference: dict[int, float] = {}
    for position in range(0, 17):
        values = []
        for row in a_clean_cag:
            mapping = position_map(row, maximum=16)
            if position in mapping:
                values.append(mapping[position])
        if values:
            a_clean_reference[position] = float(np.median(values))

    by_domain: dict[str, list[float]] = defaultdict(list)
    integrated_by_domain: dict[str, list[float]] = defaultdict(list)
    peak_positions: dict[str, list[float]] = defaultdict(list)
    transition_groups: dict[str, list[float]] = defaultdict(list)
    persistence: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        mapping = position_map(row, maximum=16)
        by_domain[row["domain"]].append(first8_max(row))
        peak_positions[row["domain"]].append(float(max(mapping, key=mapping.get)))
        integrated = sum(
            max(0.0, value - a_clean_reference.get(position, value))
            for position, value in mapping.items()
        )
        integrated_by_domain[row["domain"]].append(integrated)
        key = f"{row['domain']}|{row['transition_labels']['2.0']}"
        transition_groups[key].append(first8_max(row))
        early = [value for position, value in mapping.items() if 1 <= position <= 8]
        late = [value for position, value in mapping.items() if 9 <= position <= 16]
        if early and late:
            persistence[row["domain"]].append(float(np.mean(late) - np.mean(early)))

    summary = {
        "schema_version": 1,
        "status": "COMPLETE_DESCRIPTIVE_DEVELOPMENT",
        "selection_prohibited": True,
        "trajectory_source": str(trajectory_path),
        "trajectory_sha256": sha256_file(trajectory_path),
        "first8_max_auc": diagnostics,
        "first8_max_by_domain": {
            key: summarize(values) for key, values in sorted(by_domain.items())
        },
        "first8_max_by_alpha2_transition": {
            key: summarize(values) for key, values in sorted(transition_groups.items())
        },
        "peak_position_by_domain": {
            key: summarize(values) for key, values in sorted(peak_positions.items())
        },
        "integrated_positive_projection_above_a_clean_reference": {
            key: summarize(values) for key, values in sorted(integrated_by_domain.items())
        },
        "late_minus_early_projection_by_domain": {
            key: summarize(values) for key, values in sorted(persistence.items())
        },
        "a_clean_reference_median_by_position": {
            str(key): value for key, value in sorted(a_clean_reference.items())
        },
    }
    analyses_dir = Path(config["paths"]["analyses"])
    analyses_dir.mkdir(parents=True, exist_ok=True)
    summary_path = analyses_dir / "trajectory_summary.json"
    write_json_atomic(summary_path, summary)

    conditions = config["conditions"]
    if len(conditions) != 8 or sum(bool(row["selectable"]) for row in conditions) != 6:
        raise ValueError("Cycle 6 requires exactly eight conditions and six selectable candidates")
    candidate_manifest = {
        "schema_version": 1,
        "status": "FROZEN",
        "conditions": conditions,
        "fixed_alpha_magnitude": float(config["model"]["alpha_magnitude"]),
        "selectable_order": [row["name"] for row in conditions if row["selectable"]],
        "global_reference_selectable": False,
    }
    candidate_path = analyses_dir / "candidate_manifest.json"
    write_json_atomic(candidate_path, candidate_manifest)

    trigger = {
        "schema_version": 1,
        "status": "FROZEN",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "trajectory_manifest": str(trajectory_manifest_path),
        "trajectory_manifest_sha256": sha256_file(trajectory_manifest_path),
        "trajectory_output_sha256": sha256_file(trajectory_path),
        "trajectory_summary": str(summary_path),
        "trajectory_summary_sha256": sha256_file(summary_path),
        "candidate_manifest": str(candidate_path),
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "freeze_script_sha256": sha256_file(Path(__file__)),
        "prompt_gate": {
            "score": "last_prompt_projection_on_unit_v_nat",
            "operator": ">=",
            "threshold": prompt_threshold,
            "target_rescue_coverage": coverage_target,
            "achieved_rescue_coverage": achieved,
            "rescued_qids": len(rescued),
            "required_rescued_qids": required,
        },
        "projection_clamp": {
            "reference": "Cycle 5 A-clean baseline correct-and-grounded",
            "quantile": clamp_quantile,
            "thresholds_by_decode_position": clamp_thresholds,
            "reference_counts_by_decode_position": clamp_reference_counts,
            "maximum_removal_norm": float(config["model"]["alpha_magnitude"]),
        },
        "inference_metadata_prohibited": ["domain", "answerability", "gold_answer"],
    }
    trigger_path = analyses_dir / "frozen_trigger.json"
    write_json_atomic(trigger_path, trigger)
    print(
        json.dumps(
            {
                "status": trigger["status"],
                "prompt_threshold": prompt_threshold,
                "rescue_coverage": achieved,
                "a_hard_first8_auc": diagnostics["a_hard_alpha2_rescued"]["auc"],
                "clamp_thresholds": clamp_thresholds,
            },
            indent=2,
            sort_keys=True,
        )
    )
    print(f"[trigger] {trigger_path} sha256={sha256_file(trigger_path)}")
    if args.print_primary:
        print(
            f"trajectory_auc={diagnostics['a_hard_alpha2_rescued']['auc']} "
            f"prompt_gate_threshold={prompt_threshold:.6f} coverage={achieved:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
