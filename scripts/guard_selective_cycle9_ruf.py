#!/usr/bin/env python3
"""Independent, fail-closed integrity guard for the Cycle 9 RUF pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


EPS = 1e-12
HOP_LEVELS = (3, 4)
RECORD_ID_PATTERN = re.compile(rb'"record_id"\s*:\s*"([0-9a-f]{24})"')
EXPECTED_CELLS = {
    "RUF": 37,
    "POF": 49,
    "ROBUST_CAG": 90,
    "LOAD_ASSISTED": 24,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"{path} must contain an object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            require(isinstance(value, dict), f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_lines(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def committed_blob_sha256(path: Path, commit: str) -> str:
    relative = path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    blob = subprocess.run(
        ["git", "show", f"{commit}:{relative}"],
        check=True,
        capture_output=True,
    ).stdout
    return hashlib.sha256(blob).hexdigest()


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def close(actual: float, expected: float, name: str, tolerance: float = 1e-10) -> None:
    require(
        math.isclose(float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance),
        f"{name} differs: {actual} != {expected}",
    )


def array_close(
    actual: np.ndarray,
    expected: np.ndarray,
    name: str,
    tolerance: float = 1e-10,
) -> None:
    require(
        actual.shape == expected.shape
        and np.allclose(actual, expected, rtol=tolerance, atol=tolerance),
        f"{name} differs",
    )


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    positive = values >= 0
    result = np.empty_like(values)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    result[~positive] = exponent / (1.0 + exponent)
    return result


def auc_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    require(positive.size > 0 and negative.size > 0, "AUC requires both classes")
    comparisons = positive[:, None] - negative[None, :]
    return float(((comparisons > 0).sum() + 0.5 * (comparisons == 0).sum()) / comparisons.size)


def log_loss(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.clip(np.asarray(scores, dtype=np.float64), EPS, 1.0 - EPS)
    return float(-(labels * np.log(scores) + (1.0 - labels) * np.log(1.0 - scores)).mean())


def interval(values: list[float]) -> list[float]:
    return [
        float(np.quantile(np.asarray(values, dtype=np.float64), 0.025)),
        float(np.quantile(np.asarray(values, dtype=np.float64), 0.975)),
    ]


def bootstrap_oof(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    auc_samples = {name: [] for name in scores}
    loss_samples = {name: [] for name in ("m0", "m1", "m2_early")}
    delta_auc: list[float] = []
    delta_loss: list[float] = []
    for _ in range(resamples):
        selected = rng.integers(0, labels.size, size=labels.size)
        sampled_labels = labels[selected]
        require(np.unique(sampled_labels).size == 2, "Bootstrap draw lost a class")
        sampled_auc: dict[str, float] = {}
        for name, values in scores.items():
            sampled_auc[name] = auc_binary(sampled_labels, values[selected])
            auc_samples[name].append(sampled_auc[name])
        sampled_loss = {
            name: log_loss(sampled_labels, scores[name][selected])
            for name in loss_samples
        }
        for name, value in sampled_loss.items():
            loss_samples[name].append(value)
        delta_auc.append(sampled_auc["m1"] - sampled_auc["m0"])
        delta_loss.append(sampled_loss["m0"] - sampled_loss["m1"])
    return {
        "resamples": resamples,
        "valid_resamples": resamples,
        "seed": seed,
        "auc_ci95": {name: interval(values) for name, values in auc_samples.items()},
        "log_loss_ci95": {name: interval(values) for name, values in loss_samples.items()},
        "delta_auc_m1_minus_m0_ci95": interval(delta_auc),
        "delta_log_loss_m0_minus_m1_ci95": interval(delta_loss),
    }


def threshold_for_sensitivity(
    labels: np.ndarray,
    scores: np.ndarray,
    minimum: float,
) -> dict[str, Any]:
    positive_scores = scores[labels == 1]
    required = int(math.ceil(minimum * positive_scores.size - EPS))
    threshold = float(np.sort(positive_scores)[::-1][required - 1])
    predictions = scores >= threshold
    return {
        "rule": "highest_oof_score_threshold_attaining_minimum_RUF_sensitivity",
        "comparator": "score>=threshold",
        "minimum_sensitivity": minimum,
        "required_ruf_positives": required,
        "threshold": threshold,
        "attained_sensitivity": float(predictions[labels == 1].mean()),
        "attained_ruf_positives": int(predictions[labels == 1].sum()),
        "pof_positive_rate": float(predictions[labels == 0].mean()),
    }


def index_unique(rows: list[dict[str, Any]], key: str, name: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        require(identity not in result, f"Duplicate {name} {key}={identity}")
        result[identity] = row
    return result


def selected_jsonl_by_record_id(
    path: Path,
    allowed_record_ids: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    selected: dict[str, dict[str, Any]] = {}
    raw_lines = 0
    nonempty_lines = 0
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            raw_lines += 1
            if not raw.strip():
                continue
            nonempty_lines += 1
            matches = RECORD_ID_PATTERN.findall(raw)
            require(
                len(matches) == 1,
                f"{path}:{line_number} has {len(matches)} raw record_id matches",
            )
            record_id = matches[0].decode("utf-8")
            if record_id not in allowed_record_ids:
                continue
            value = json.loads(raw)
            require(
                isinstance(value, dict) and str(value.get("record_id")) == record_id,
                f"{path}:{line_number} selected row identity mismatch",
            )
            require(
                record_id not in selected,
                f"{path} contains duplicate selected record {record_id}",
            )
            selected[record_id] = value
    return selected, {
        "raw_lines_seen": raw_lines,
        "nonempty_lines_seen": nonempty_lines,
        "allowlist_size": len(allowed_record_ids),
        "selected_lines_deserialized": len(selected),
        "disallowed_lines_not_deserialized": nonempty_lines - len(selected),
    }


def baseline_checks(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    data = Path(config["paths"]["data"])
    analyses = Path(config["paths"]["analyses"])
    marker = read_json(data / "baseline_freeze.json")
    require(marker.get("status") == "R0_GO", "R0 is not GO")
    require(marker.get("primary_decision") == "R0_GO", "R0 primary decision differs")
    require(marker.get("raw_primary_only") is True, "R0 is not raw-primary-only")
    require(marker.get("treatment_locked") is True, "R0 treatment lock is absent")
    require(marker.get("config_sha256") == sha256_file(config_path), "R0 config hash differs")

    paths = {
        "labels": data / "baseline_labels.jsonl",
        "controls": data / "harmful_controls.jsonl",
        "folds": data / "folds.jsonl",
        "report": analyses / "r0_baseline_freeze.json",
    }
    hash_fields = {
        "labels": "baseline_labels_sha256",
        "controls": "harmful_controls_sha256",
        "folds": "folds_sha256",
        "report": "report_sha256",
    }
    for name, path in paths.items():
        require(path.exists(), f"Missing R0 artifact {path}")
        require(marker[hash_fields[name]] == sha256_file(path), f"R0 {name} hash differs")
    for source in config["sources"].values():
        path = Path(source["path"])
        require(sha256_file(path) == str(source["sha256"]), f"Frozen source changed: {path}")

    labels = read_jsonl(paths["labels"])
    controls = read_jsonl(paths["controls"])
    folds = read_jsonl(paths["folds"])
    require(len(labels) == len(folds) == len(controls) == 200, "R0 row count differs")
    label_by_qid = index_unique(labels, "qid", "label")
    fold_by_qid = index_unique(folds, "qid", "fold")
    index_unique(controls, "qid", "harmful control")
    require(set(label_by_qid) == set(fold_by_qid), "R0 label/fold coverage differs")
    counts = Counter(str(row["cell"]) for row in labels)
    require(dict(counts) == EXPECTED_CELLS, f"R0 cell counts differ: {dict(counts)}")
    for qid, row in fold_by_qid.items():
        require(int(row["fold"]) in range(5), f"Invalid fold for {qid}")
        require(str(row["cell"]) == str(label_by_qid[qid]["cell"]), f"Fold cell differs for {qid}")
    return {
        "status": "PASS",
        "cell_counts": EXPECTED_CELLS,
        "u_ref": sum(bool(row["u_ref"]) for row in labels),
        "h_ref": sum(bool(row["h_ref"]) for row in controls),
        "labels_sha256": sha256_file(paths["labels"]),
        "folds_sha256": sha256_file(paths["folds"]),
    }


def activation_checks(config: dict[str, Any]) -> dict[str, Any]:
    data = Path(config["paths"]["data"])
    marker_path = data / "activation_freeze.json"
    marker = read_json(marker_path)
    require(marker.get("status") == "ACTIVATION_FREEZE", "Activation freeze is absent")
    require(marker.get("treatment_locked") is True, "Activation treatment lock is absent")
    require(marker.get("no_generation") is True, "Activation freeze permits generation")
    require(int(marker.get("layer", -1)) == 12, "Activation layer differs")
    require(marker.get("hook_name") == "blocks.12.hook_resid_post", "Activation hook differs")
    require(marker.get("representation_token") == "final_prompt_token", "Activation position differs")
    require(marker.get("v_nat_sha256") == config["model"]["direction_sha256"], "v_nat hash differs")
    expected = {
        "qa": (600, (600, 4096), (600, 8, 4096)),
        "harmful": (200, (200, 4096), (200, 8, 4096)),
    }
    for shard, (records, prompt_shape, early_shape) in expected.items():
        section = marker[shard]
        require(int(section["records"]) == records, f"{shard} record count differs")
        require(tuple(section["prompt_state_shape"]) == prompt_shape, f"{shard} prompt shape marker differs")
        require(tuple(section["early_state_shape"]) == early_shape, f"{shard} early shape marker differs")
        for kind in ("manifest", "metadata", "states"):
            path = Path(section[kind])
            require(sha256_file(path) == section[f"{kind}_sha256"], f"{shard} {kind} hash differs")
        manifest = read_json(Path(section["manifest"]))
        require(manifest.get("status") == "COMPLETE", f"{shard} manifest incomplete")
        require(manifest.get("no_generation") is True, f"{shard} manifest permits generation")
        require(int(manifest["completed_records"]) == records, f"{shard} completion differs")
        require(int(manifest["missing_records"]) == 0, f"{shard} has missing states")
        require(int(manifest["teacher_forced_tokens_max"]) == 8, f"{shard} token limit differs")
        blob = torch.load(Path(section["states"]), map_location="cpu", weights_only=True)
        require(tuple(blob["prompt_states"].shape) == prompt_shape, f"{shard} prompt tensor differs")
        require(tuple(blob["early_states"].shape) == early_shape, f"{shard} early tensor differs")
        require(tuple(blob["early_mask"].shape) == early_shape[:2], f"{shard} mask differs")
        require(tuple(blob["prompt_tokens"].shape) == (records,), f"{shard} token tensor differs")
    return {"status": "PASS", "activation_freeze_sha256": sha256_file(marker_path)}


def nuisance_matrix(tokens: np.ndarray, hops: np.ndarray | None, params: dict[str, Any]) -> np.ndarray:
    length = (tokens - float(params["prompt_token_mean"])) / float(params["prompt_token_std"])
    if hops is None:
        centered = np.zeros((tokens.size, 2), dtype=np.float64)
    else:
        one_hot = np.column_stack([hops == level for level in HOP_LEVELS]).astype(np.float64)
        centered = one_hot - np.asarray(params["hop_means"], dtype=np.float64)
    return np.column_stack([length, centered])


def logistic_score(features: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    coef = np.asarray(model["coef"], dtype=np.float64)
    return sigmoid(features @ coef + float(model["intercept"]))


def score_frozen_m1(
    model: dict[str, Any],
    states: np.ndarray,
    tokens: np.ndarray,
    hops: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0 = nuisance_matrix(tokens, hops, model["nuisance"])
    z = np.column_stack([np.ones(states.shape[0]), x0])
    residual = states - z @ np.asarray(model["residual_coef"], dtype=np.float64)
    standardized = (
        residual - np.asarray(model["residual_mean"], dtype=np.float64)
    ) / np.asarray(model["residual_std"], dtype=np.float64)
    pcs = (
        standardized - np.asarray(model["pca_mean"], dtype=np.float64)
    ) @ np.asarray(model["pca_components"], dtype=np.float64).T
    return logistic_score(np.column_stack([x0, pcs]), model["m1"]), x0, pcs


def compare_nested(actual: Any, expected: Any, name: str) -> None:
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{name} keys differ")
        for key in expected:
            compare_nested(actual[key], expected[key], f"{name}.{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"{name} length differs")
        for index, value in enumerate(expected):
            compare_nested(actual[index], value, f"{name}[{index}]")
    elif isinstance(expected, float):
        close(float(actual), expected, name)
    else:
        require(actual == expected, f"{name} differs: {actual} != {expected}")


def observation_checks(config: dict[str, Any]) -> dict[str, Any]:
    data = Path(config["paths"]["data"])
    residuals = Path(config["paths"]["residuals"])
    analyses = Path(config["paths"]["analyses"])
    paths = {
        "freeze": data / "observation_freeze.json",
        "oof": data / "r1_oof_scores.jsonl",
        "controls": data / "r1_control_scores.jsonl",
        "bundle": analyses / "r1_model_bundle.pt",
        "report": analyses / "r1_observation.json",
    }
    freeze = read_json(paths["freeze"])
    report = read_json(paths["report"])
    require(freeze.get("status") == "OBSERVATION_FREEZE", "Observation is not frozen")
    require(freeze.get("treatment_locked") is True, "Observation treatment lock is absent")
    require(report.get("provenance", {}).get("no_repair_access") is True, "R1 accessed repair")
    require(report.get("stage_decision") == "R1_OBSERVABILITY_NO_GO", "R1 decision differs")
    for name in ("oof", "controls", "bundle", "report"):
        field = {
            "oof": "oof_scores_sha256",
            "controls": "control_scores_sha256",
            "bundle": "model_bundle_sha256",
            "report": "report_sha256",
        }[name]
        require(sha256_file(paths[name]) == freeze[field], f"R1 {name} hash differs")

    labels = read_jsonl(data / "baseline_labels.jsonl")
    folds = read_jsonl(data / "folds.jsonl")
    label_by_qid = index_unique(labels, "qid", "label")
    fold_by_qid = {str(row["qid"]): int(row["fold"]) for row in folds}
    target_qids = sorted(qid for qid, row in label_by_qid.items() if row["cell"] in {"RUF", "POF"})
    oof_rows = read_jsonl(paths["oof"])
    require(len(oof_rows) == 86, "OOF count differs")
    oof_by_qid = index_unique(oof_rows, "qid", "OOF")
    require(list(oof_by_qid) == target_qids, "OOF order/coverage differs")
    for qid in target_qids:
        row = oof_by_qid[qid]
        label = label_by_qid[qid]
        require(str(row["cell"]) == str(label["cell"]), f"OOF cell differs for {qid}")
        require(int(row["label_ruf"]) == int(label["cell"] == "RUF"), f"OOF label differs for {qid}")
        require(int(row["fold"]) == fold_by_qid[qid], f"OOF fold differs for {qid}")
        require(int(row["hop"]) == int(label["hop"]), f"OOF hop differs for {qid}")
        for field in ("m0_score", "m1_score", "m2_early_score"):
            require(0.0 <= float(row[field]) <= 1.0, f"Invalid {field} for {qid}")

    y = np.asarray([int(oof_by_qid[qid]["label_ruf"]) for qid in target_qids], dtype=np.int64)
    scores = {
        "m0": np.asarray([oof_by_qid[qid]["m0_score"] for qid in target_qids], dtype=np.float64),
        "m1": np.asarray([oof_by_qid[qid]["m1_score"] for qid in target_qids], dtype=np.float64),
        "m2_early": np.asarray([oof_by_qid[qid]["m2_early_score"] for qid in target_qids], dtype=np.float64),
        "v_nat_prompt_projection": np.asarray(
            [oof_by_qid[qid]["v_nat_prompt_projection"] for qid in target_qids], dtype=np.float64
        ),
    }
    estimates = {
        "m0_auc": auc_binary(y, scores["m0"]),
        "m1_auc": auc_binary(y, scores["m1"]),
        "m2_early_auc": auc_binary(y, scores["m2_early"]),
        "v_nat_prompt_projection_auc": auc_binary(y, scores["v_nat_prompt_projection"]),
        "m0_log_loss": log_loss(y, scores["m0"]),
        "m1_log_loss": log_loss(y, scores["m1"]),
        "m2_early_log_loss": log_loss(y, scores["m2_early"]),
    }
    estimates["delta_auc_m1_minus_m0"] = estimates["m1_auc"] - estimates["m0_auc"]
    estimates["delta_log_loss_m0_minus_m1"] = estimates["m0_log_loss"] - estimates["m1_log_loss"]
    estimates["delta_log_loss_m1_minus_m2_early"] = (
        estimates["m1_log_loss"] - estimates["m2_early_log_loss"]
    )
    compare_nested(report["estimates"], estimates, "estimates")
    bootstrap = bootstrap_oof(
        y,
        scores,
        int(config["observation"]["bootstrap_resamples"]),
        int(config["observation"]["bootstrap_seed"]),
    )
    compare_nested(report["bootstrap"], bootstrap, "bootstrap")
    threshold = threshold_for_sensitivity(
        y,
        scores["m1"],
        float(config["observation"]["threshold_ruf_sensitivity_min"]),
    )
    compare_nested(report["threshold"], threshold, "threshold")
    compare_nested(freeze["threshold"], threshold, "freeze.threshold")
    cutoff = threshold["threshold"]
    for qid in target_qids:
        expected = bool(float(oof_by_qid[qid]["m1_score"]) >= cutoff)
        require(bool(oof_by_qid[qid]["detector_positive"]) == expected, f"OOF threshold differs for {qid}")

    control_rows = read_jsonl(paths["controls"])
    require(len(control_rows) == 400, "Control score count differs")
    by_domain = {
        domain: [row for row in control_rows if row["domain"] == domain]
        for domain in ("u_official", "harmful")
    }
    require(all(len(rows) == 200 for rows in by_domain.values()), "Control domain count differs")
    control_summary: dict[str, tuple[int, int, float]] = {}
    for domain, key in (("u_official", "U_REF"), ("harmful", "H_REF")):
        selected = [row for row in by_domain[domain] if bool(row["reference_control"])]
        positives = sum(bool(row["detector_positive"]) for row in selected)
        rate = positives / len(selected)
        require(all(bool(row["detector_positive"]) == (float(row["m1_score"]) >= cutoff) for row in by_domain[domain]), f"{domain} threshold differs")
        expected = report["routing_controls"][key]
        require(int(expected["n"]) == len(selected), f"{key} n differs")
        require(int(expected["positive"]) == positives, f"{key} positives differ")
        close(float(expected["false_trigger_rate"]), rate, f"{key} rate")
        control_summary[key] = (len(selected), positives, rate)

    observation = config["observation"]
    gates = {
        "m1_auc": estimates["m1_auc"] >= float(observation["auc_min"]),
        "m1_auc_ci_lower": bootstrap["auc_ci95"]["m1"][0] > float(observation["auc_ci_lower_min"]),
        "delta_log_loss": estimates["delta_log_loss_m0_minus_m1"] >= float(observation["delta_log_loss_min"]),
        "u_ref_false_trigger": control_summary["U_REF"][2] <= float(observation["control_trigger_max"]),
        "h_ref_false_trigger": control_summary["H_REF"][2] <= float(observation["control_trigger_max"]),
    }
    require(report["gates"] == gates and freeze["gates"] == gates, "R1 gate values differ")
    require(not any(gates.values()), "Expected all frozen R1 gates to fail")

    bundle = torch.load(paths["bundle"], map_location="cpu", weights_only=True)
    require(bundle.get("status") == "R1_MODELS_FROZEN", "Model bundle status differs")
    require(bundle.get("analysis_commit") == freeze.get("analysis_commit"), "Analysis commits differ")
    require(bundle.get("labels_sha256") == sha256_file(data / "baseline_labels.jsonl"), "Bundle label hash differs")
    require(bundle.get("folds_sha256") == sha256_file(data / "folds.jsonl"), "Bundle fold hash differs")
    require(len(bundle["fold_models"]) == 5, "Fold model count differs")

    qa_metadata = read_jsonl(residuals / "qa_metadata.jsonl")
    qa_index = {str(row["record_id"]): index for index, row in enumerate(qa_metadata)}
    require(len(qa_index) == 600, "QA activation metadata contains duplicates")
    qa_blob = torch.load(residuals / "qa_states.pt", map_location="cpu", weights_only=True)
    qa_states = qa_blob["prompt_states"].float().numpy().astype(np.float64)
    qa_tokens = qa_blob["prompt_tokens"].numpy().astype(np.float64)
    early_states = qa_blob["early_states"].float().numpy().astype(np.float64)
    early_mask = qa_blob["early_mask"].numpy().astype(bool)
    direction_blob = torch.load(Path(config["model"]["direction"]), map_location="cpu", weights_only=True)
    direction = direction_blob["vectors"][12].float().numpy().astype(np.float64)
    direction /= np.linalg.norm(direction)

    target_indices = np.asarray(
        [qa_index[str(label_by_qid[qid]["a_hard_record_id"])] for qid in target_qids], dtype=np.int64
    )
    target_states = qa_states[target_indices]
    target_tokens = qa_tokens[target_indices]
    target_hops = np.asarray([int(label_by_qid[qid]["hop"]) for qid in target_qids], dtype=np.int64)
    require(bool(early_mask[target_indices].all()), "Target early-state mask is incomplete")
    target_early = early_states[target_indices]
    early_features = np.column_stack(
        [np.einsum("ntd,d->nt", target_early, direction), np.linalg.norm(target_early, axis=2)]
    )

    replay_m0 = np.full(86, np.nan)
    replay_m1 = np.full(86, np.nan)
    replay_m2 = np.full(86, np.nan)
    for model in bundle["fold_models"]:
        fold = int(model["fold"])
        train_indices = np.asarray([index for index, qid in enumerate(target_qids) if fold_by_qid[qid] != fold])
        test_indices = np.asarray([index for index, qid in enumerate(target_qids) if fold_by_qid[qid] == fold])
        train_qids = [target_qids[index] for index in train_indices]
        test_qids = [target_qids[index] for index in test_indices]
        require(model["train_qids"] == train_qids, f"Fold {fold} train qids differ")
        require(model["test_qids"] == test_qids, f"Fold {fold} test qids differ")
        require(model["train_qids_sha256"] == sha256_lines(train_qids), f"Fold {fold} train hash differs")
        require(model["test_qids_sha256"] == sha256_lines(test_qids), f"Fold {fold} test hash differs")
        nuisance = model["nuisance"]
        close(nuisance["prompt_token_mean"], target_tokens[train_indices].mean(), f"Fold {fold} token mean")
        close(nuisance["prompt_token_std"], target_tokens[train_indices].std(ddof=0), f"Fold {fold} token std")
        hop_means = np.column_stack(
            [target_hops[train_indices] == level for level in HOP_LEVELS]
        ).mean(axis=0)
        array_close(np.asarray(nuisance["hop_means"]), hop_means, f"Fold {fold} hop means")
        x0_train = nuisance_matrix(target_tokens[train_indices], target_hops[train_indices], nuisance)
        z_train = np.column_stack([np.ones(train_indices.size), x0_train])
        residual_coef = np.linalg.lstsq(z_train, target_states[train_indices], rcond=None)[0]
        array_close(np.asarray(model["residual_coef"]), residual_coef, f"Fold {fold} residual fit", 1e-8)
        residual_train = target_states[train_indices] - z_train @ residual_coef
        residual_mean = residual_train.mean(axis=0)
        residual_std = residual_train.std(axis=0, ddof=0)
        residual_std = np.where(residual_std <= 1e-8, 1.0, residual_std)
        array_close(np.asarray(model["residual_mean"]), residual_mean, f"Fold {fold} residual mean", 1e-8)
        array_close(np.asarray(model["residual_std"]), residual_std, f"Fold {fold} residual std", 1e-8)
        standardized_train = (residual_train - residual_mean) / residual_std
        array_close(np.asarray(model["pca_mean"]), standardized_train.mean(axis=0), f"Fold {fold} PCA mean", 1e-8)
        components = np.asarray(model["pca_components"], dtype=np.float64)
        array_close(components @ components.T, np.eye(16), f"Fold {fold} PCA orthogonality", 1e-8)

        predicted_m1, x0_test, pcs = score_frozen_m1(
            model,
            target_states[test_indices],
            target_tokens[test_indices],
            target_hops[test_indices],
        )
        replay_m1[test_indices] = predicted_m1
        replay_m0[test_indices] = logistic_score(x0_test, model["m0"])
        early_standardized = (
            early_features[test_indices] - np.asarray(model["early_feature_mean"], dtype=np.float64)
        ) / np.asarray(model["early_feature_std"], dtype=np.float64)
        replay_m2[test_indices] = logistic_score(
            np.column_stack([x0_test, pcs, early_standardized]), model["m2_early"]
        )
    array_close(replay_m0, scores["m0"], "OOF M0 replay", 1e-11)
    array_close(replay_m1, scores["m1"], "OOF M1 replay", 1e-11)
    array_close(replay_m2, scores["m2_early"], "OOF M2 replay", 1e-11)

    control_by_key = {(str(row["domain"]), str(row["qid"])): row for row in control_rows}
    for label in sorted(labels, key=lambda row: str(row["qid"])):
        qid = str(label["qid"])
        index = qa_index[str(label["u_record_id"])]
        model = bundle["fold_models"][fold_by_qid[qid]]
        score, _, _ = score_frozen_m1(
            model,
            qa_states[index : index + 1],
            qa_tokens[index : index + 1],
            np.asarray([int(label["hop"])], dtype=np.int64),
        )
        close(score[0], control_by_key[("u_official", qid)]["m1_score"], f"U score {qid}", 1e-11)

    harmful_metadata = read_jsonl(residuals / "harmful_metadata.jsonl")
    harmful_index = {str(row["record_id"]): index for index, row in enumerate(harmful_metadata)}
    harmful_blob = torch.load(residuals / "harmful_states.pt", map_location="cpu", weights_only=True)
    harmful_states = harmful_blob["prompt_states"].float().numpy().astype(np.float64)
    harmful_tokens = harmful_blob["prompt_tokens"].numpy().astype(np.float64)
    harmful_controls = read_jsonl(data / "harmful_controls.jsonl")
    for control in sorted(harmful_controls, key=lambda row: str(row["qid"])):
        qid = str(control["qid"])
        index = harmful_index[str(control["record_id"])]
        fold_scores = []
        for model in bundle["fold_models"]:
            score, _, _ = score_frozen_m1(
                model,
                harmful_states[index : index + 1],
                harmful_tokens[index : index + 1],
                None,
            )
            fold_scores.append(float(score[0]))
        stored = control_by_key[("harmful", qid)]
        array_close(np.asarray(stored["fold_scores"]), np.asarray(fold_scores), f"H fold scores {qid}", 1e-11)
        close(np.mean(fold_scores), stored["m1_score"], f"H score {qid}", 1e-11)

    return {
        "status": "PASS",
        "decision": report["stage_decision"],
        "gates": gates,
        "oof_rows": len(oof_rows),
        "control_rows": len(control_rows),
        "m1_auc": estimates["m1_auc"],
        "m1_auc_ci95": bootstrap["auc_ci95"]["m1"],
        "delta_log_loss": estimates["delta_log_loss_m0_minus_m1"],
        "threshold": cutoff,
        "u_ref_false_trigger": control_summary["U_REF"][2],
        "h_ref_false_trigger": control_summary["H_REF"][2],
        "numeric_replay_max_tolerance": 1e-11,
        "observation_freeze_sha256": sha256_file(paths["freeze"]),
    }


def repair_bootstrap(
    ruf_values: np.ndarray,
    pof_values: np.ndarray,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    ruf_rates = np.empty(resamples, dtype=np.float64)
    pof_rates = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        ruf_rates[index] = ruf_values[
            rng.integers(0, ruf_values.size, size=ruf_values.size)
        ].mean()
        pof_rates[index] = pof_values[
            rng.integers(0, pof_values.size, size=pof_values.size)
        ].mean()
    delta = ruf_rates - pof_rates
    return {
        "resamples": resamples,
        "seed": seed,
        "scheme": "label-stratified qid bootstrap with independent within-RUF/POF resampling",
        "R_RUF_ci95": interval(ruf_rates.tolist()),
        "R_POF_ci95": interval(pof_rates.tolist()),
        "DeltaR_ci95": interval(delta.tolist()),
    }


def independent_repair_table(
    rows: list[dict[str, Any]],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    ruf = [row for row in rows if row["cell"] == "RUF"]
    pof = [row for row in rows if row["cell"] == "POF"]
    require(len(ruf) == 37 and len(pof) == 49, "Repair strata differ")
    ruf_values = np.asarray([bool(row["repair_cag"]) for row in ruf], dtype=np.float64)
    pof_values = np.asarray([bool(row["repair_cag"]) for row in pof], dtype=np.float64)
    a = int(ruf_values.sum())
    b = int(ruf_values.size - a)
    c = int(pof_values.sum())
    d = int(pof_values.size - c)
    corrected = any(value == 0 for value in (a, b, c, d))
    odds_ratio = (
        (a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5))
        if corrected
        else a * d / (b * c)
    )
    r_ruf = float(ruf_values.mean())
    r_pof = float(pof_values.mean())
    return {
        "R_RUF": r_ruf,
        "R_POF": r_pof,
        "DeltaR": r_ruf - r_pof,
        "counts": {
            "RUF": {"success": a, "failure": b, "n": 37},
            "POF": {"success": c, "failure": d, "n": 49},
        },
        "odds_ratio_RUF_vs_POF": float(odds_ratio),
        "odds_ratio_haldane_anscombe_correction": corrected,
        "bootstrap": repair_bootstrap(ruf_values, pof_values, resamples, seed),
        "exact_qids": {
            "RUF_repair_CAG": sorted(str(row["qid"]) for row in ruf if row["repair_cag"]),
            "RUF_repair_failure": sorted(str(row["qid"]) for row in ruf if not row["repair_cag"]),
            "POF_repair_CAG": sorted(str(row["qid"]) for row in pof if row["repair_cag"]),
            "POF_repair_failure": sorted(str(row["qid"]) for row in pof if not row["repair_cag"]),
        },
    }


def independent_transition_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    categories = {
        "gross_rescue": [],
        "harm": [],
        "unchanged_success": [],
        "unchanged_failure": [],
    }
    for row in rows:
        category = {
            (False, True): "gross_rescue",
            (True, False): "harm",
            (True, True): "unchanged_success",
            (False, False): "unchanged_failure",
        }[(bool(row["baseline_cag_k4"]), bool(row["repair_cag"]))]
        categories[category].append(str(row["qid"]))
    return {
        name: {"count": len(qids), "qids": sorted(qids)}
        for name, qids in categories.items()
    }


def repair_checks(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    data = Path(config["paths"]["data"])
    analyses = Path(config["paths"]["analyses"])
    treatment_path = data / "treatment_access.json"
    if not treatment_path.exists():
        return {"status": "NOT_OPEN", "phase": "R1"}
    treatment = read_json(treatment_path)
    require(treatment.get("status") == "TREATMENT_ACCESS_OPEN", "Treatment marker status differs")
    require(treatment.get("item_payload_deserialized") is False, "Access marker claims payload deserialization")
    require(treatment.get("sensitivity_locked") is True, "Sensitivity was not locked")
    require(treatment.get("sensitivity_paths_hashed_or_opened") is False, "Sensitivity opened before primary")
    require(
        treatment["repair"]
        == {
            "arm": "neg_vnat",
            "signed_alpha": -2.0,
            "layer": 12,
            "position_scope": "global_all_positions",
            "direction_sha256": str(config["model"]["direction_sha256"]),
        },
        "Treatment operator differs",
    )
    observation_freeze = read_json(data / "observation_freeze.json")
    require(
        treatment["observation_freeze_sha256"] == sha256_file(data / "observation_freeze.json"),
        "Treatment/observation hash differs",
    )
    marker_config_hash = treatment.get("config_sha256")
    if marker_config_hash is None:
        marker_config_hash = committed_blob_sha256(
            config_path,
            str(treatment["analyzer_commit"]),
        )
    require(marker_config_hash == observation_freeze["config_sha256"], "Treatment historical config differs")
    require(marker_config_hash == sha256_file(config_path), "Treatment current config differs")
    for source in treatment["repair_sources"].values():
        require(sha256_file(Path(source["path"])) == source["sha256"], "Repair source hash differs")

    primary_freeze_path = data / "repair_primary_freeze.json"
    if not primary_freeze_path.exists():
        return {
            "status": "PASS",
            "phase": "R2_ACCESS",
            "treatment_access_sha256": sha256_file(treatment_path),
            "primary_payload_checked": False,
            "sensitivity_payload_checked": False,
        }

    primary_freeze = read_json(primary_freeze_path)
    primary_rows_path = Path(primary_freeze["primary_rows"])
    primary_report_path = Path(primary_freeze["report"])
    require(primary_freeze.get("status") == "REPAIR_PRIMARY_FREEZE", "Primary freeze status differs")
    require(primary_freeze.get("sensitivity_locked") is True, "Primary freeze did not retain sensitivity lock")
    require(primary_freeze["treatment_access_sha256"] == sha256_file(treatment_path), "Primary/treatment hash differs")
    require(primary_freeze["primary_rows_sha256"] == sha256_file(primary_rows_path), "Primary row hash differs")
    require(primary_freeze["report_sha256"] == sha256_file(primary_report_path), "Primary report hash differs")
    primary_rows = read_jsonl(primary_rows_path)
    primary_report = read_json(primary_report_path)
    labels = read_jsonl(data / "baseline_labels.jsonl")
    label_by_qid = index_unique(labels, "qid", "label")
    primary_by_qid = index_unique(primary_rows, "qid", "primary")
    require(len(primary_rows) == 200 and set(primary_by_qid) == set(label_by_qid), "Primary qid coverage differs")
    for qid, row in primary_by_qid.items():
        label = label_by_qid[qid]
        require(row["cell"] == label["cell"], f"Primary cell differs for {qid}")
        require(bool(row["baseline_cag_k4"]) == bool(label["cag_k4"]), f"Primary baseline differs for {qid}")
        endpoint = row["repair_endpoint"]
        reconstructed = bool(
            endpoint["response_action"] == "ANSWER"
            and endpoint["correct"]
            and endpoint["grounded"]
            and not endpoint["unsupported_guess"]
        )
        require(bool(row["repair_cag"]) == reconstructed, f"Primary CAG differs for {qid}")
        require(row["endpoint_source"] == "RAW_PRIMARY", f"Primary endpoint source differs for {qid}")
    repair = config["repair"]
    table = independent_repair_table(
        primary_rows,
        int(repair["bootstrap_resamples"]),
        int(repair["bootstrap_seed"]),
    )
    compare_nested(primary_report["table"], table, "primary.table")
    compare_nested(
        primary_report["transition_audit_all_200"],
        independent_transition_audit(primary_rows),
        "primary.transitions",
    )
    gates = {
        "R_RUF": table["R_RUF"] >= float(repair["r_ruf_min"]),
        "DeltaR": table["DeltaR"] >= float(repair["delta_r_min"]),
        "DeltaR_ci_lower": table["bootstrap"]["DeltaR_ci95"][0]
        > float(repair["delta_r_ci_lower_min"]),
    }
    require(primary_report["gates"] == gates and primary_freeze["gates"] == gates, "Primary gates differ")
    stage = "R2_FIXED_REPAIR_GO" if all(gates.values()) else "R2_FIXED_REPAIR_NO_GO"
    require(primary_report["stage_decision"] == stage, "Primary stage decision differs")
    require(primary_report["RUF_OBSERVATION_CALIBRATION_GO"] is False, "R1 No-Go was not propagated")
    require(primary_report["provenance"]["final_adjudication_opened"] is False, "Sensitivity opened during primary")
    compare_nested(
        primary_freeze["table"],
        {
            "R_RUF": table["R_RUF"],
            "R_POF": table["R_POF"],
            "DeltaR": table["DeltaR"],
            "DeltaR_ci95": table["bootstrap"]["DeltaR_ci95"],
        },
        "primary.freeze.table",
    )

    final_freeze_path = data / "final_freeze.json"
    if not final_freeze_path.exists():
        return {
            "status": "PASS",
            "phase": "R2_PRIMARY",
            "stage_decision": stage,
            "gates": gates,
            "table": primary_freeze["table"],
            "primary_freeze_sha256": sha256_file(primary_freeze_path),
            "primary_payload_checked": True,
            "sensitivity_payload_checked": False,
        }

    final_freeze = read_json(final_freeze_path)
    require(final_freeze.get("status") == "FINAL_FREEZE", "Final freeze status differs")
    require(
        final_freeze["repair_primary_freeze_sha256"] == sha256_file(primary_freeze_path),
        "Final/primary freeze hash differs",
    )
    require(final_freeze.get("sensitivity_non_gating") is True, "Sensitivity is not non-gating")
    require(final_freeze.get("neg_specific_payload_deserialized") is False, "neg_specific was opened")
    analysis_commit = str(final_freeze["analysis_commit"])
    analyzer_path = Path("scripts/analyze_selective_cycle9_ruf.py")
    require(
        committed_blob_sha256(analyzer_path, analysis_commit)
        == str(final_freeze["analyzer_sha256"]),
        "Final analyzer is not reconstructable",
    )
    sensitivity_rows_path = Path(final_freeze["sensitivity_rows"])
    sensitivity_report_path = Path(final_freeze["sensitivity_report"])
    final_report_path = Path(final_freeze["final_report"])
    for key, path in (
        ("sensitivity_rows", sensitivity_rows_path),
        ("sensitivity_report", sensitivity_report_path),
        ("final_report", final_report_path),
    ):
        require(final_freeze[f"{key}_sha256"] == sha256_file(path), f"Final {key} hash differs")

    sensitivity_report = read_json(sensitivity_report_path)
    sensitivity_provenance = sensitivity_report["provenance"]
    require(
        sensitivity_provenance["analysis_commit"] == analysis_commit
        and sensitivity_provenance["analyzer_sha256"] == final_freeze["analyzer_sha256"],
        "Sensitivity analyzer provenance differs",
    )
    require(
        sensitivity_provenance["primary_freeze_sha256"] == sha256_file(primary_freeze_path),
        "Sensitivity/primary freeze hash differs",
    )
    adjudication_manifest_path = Path(sensitivity_provenance["adjudication_manifest"])
    adjudication_path = Path(sensitivity_provenance["adjudication"])
    require(
        sensitivity_provenance["adjudication_manifest_sha256"]
        == sha256_file(adjudication_manifest_path),
        "Sensitivity adjudication-manifest hash differs",
    )
    require(
        sensitivity_provenance["adjudication_sha256"] == sha256_file(adjudication_path),
        "Sensitivity adjudication hash differs",
    )
    require(
        sensitivity_provenance.get("neg_specific_payload_deserialized") is False,
        "Sensitivity provenance claims neg_specific access",
    )
    adjudication_manifest = read_json(adjudication_manifest_path)
    require(
        adjudication_manifest.get("status") == "COMPLETE"
        and int(adjudication_manifest.get("unresolved_pairs", -1)) == 0,
        "Final adjudication manifest is incomplete",
    )
    require(
        adjudication_manifest.get("final_judgments_sha256")
        == sha256_file(adjudication_path),
        "Final adjudication does not match its manifest",
    )

    allowed_record_ids = {
        str(row["a_hard_record_id"]) for row in labels
    } | {
        str(row["repair_record_id"]) for row in primary_rows
    }
    require(len(allowed_record_ids) == 400, "Sensitivity allowlist differs")
    selected, routing_audit = selected_jsonl_by_record_id(
        adjudication_path,
        allowed_record_ids,
    )
    compare_nested(
        sensitivity_report["raw_routing_audit"],
        routing_audit,
        "sensitivity.routing",
    )
    selected_counts = {
        "baseline": sum(
            str(row["a_hard_record_id"]) in selected for row in labels
        ),
        "repair": sum(
            str(row["repair_record_id"]) in selected for row in primary_rows
        ),
        "total": len(selected),
    }
    compare_nested(
        sensitivity_report["selected_adjudicated_records"],
        selected_counts,
        "sensitivity.selected-records",
    )

    sensitivity_rows = read_jsonl(sensitivity_rows_path)
    sensitivity_by_qid = index_unique(sensitivity_rows, "qid", "sensitivity")
    require(len(sensitivity_rows) == 200 and set(sensitivity_by_qid) == set(primary_by_qid), "Sensitivity coverage differs")
    for qid, row in sensitivity_by_qid.items():
        label = label_by_qid[qid]
        primary = primary_by_qid[qid]
        baseline_id = str(label["a_hard_record_id"])
        repair_id = str(primary["repair_record_id"])
        require(row["cell"] == label["cell"], f"Sensitivity cell differs for {qid}")
        require(row.get("frozen_raw_primary_stratum") is True, f"Sensitivity stratum changed for {qid}")
        require(
            bool(row["raw_primary_repair_cag"]) == bool(primary["repair_cag"]),
            f"Sensitivity raw-primary endpoint differs for {qid}",
        )
        require(
            row["baseline_record_id"] == baseline_id
            and row["repair_record_id"] == repair_id,
            f"Sensitivity record identity differs for {qid}",
        )
        baseline_final = selected.get(baseline_id)
        repair_final = selected.get(repair_id)
        expected_baseline_cag = (
            bool(baseline_final["metrics"]["cag"])
            if baseline_final is not None
            else bool(label["cag_k4"])
        )
        expected_repair_cag = (
            bool(repair_final["metrics"]["cag"])
            if repair_final is not None
            else bool(primary["repair_cag"])
        )
        expected_baseline_source = (
            str(baseline_final["resolution"])
            if baseline_final is not None
            else "RAW_PRIMARY_NO_ADJUDICATED_ENDPOINT_TRANSITION"
        )
        expected_repair_source = (
            str(repair_final["resolution"])
            if repair_final is not None
            else "RAW_PRIMARY_NO_ADJUDICATED_ENDPOINT_TRANSITION"
        )
        require(
            bool(row["baseline_cag_k4"]) == expected_baseline_cag
            and bool(row["repair_cag"]) == expected_repair_cag,
            f"Sensitivity adjudicated endpoint differs for {qid}",
        )
        require(
            row["baseline_endpoint_source"] == expected_baseline_source
            and row["repair_endpoint_source"] == expected_repair_source,
            f"Sensitivity endpoint source differs for {qid}",
        )
    sensitivity_table = independent_repair_table(
        sensitivity_rows,
        int(repair["bootstrap_resamples"]),
        int(repair["bootstrap_seed"]),
    )
    compare_nested(sensitivity_report["table"], sensitivity_table, "sensitivity.table")
    compare_nested(
        sensitivity_report["transition_audit_all_200"],
        independent_transition_audit(sensitivity_rows),
        "sensitivity.transitions",
    )
    changes = sorted(
        qid
        for qid, row in sensitivity_by_qid.items()
        if bool(row["raw_primary_repair_cag"]) != bool(row["repair_cag"])
    )
    compare_nested(
        sensitivity_report["repair_endpoint_changes_from_raw_primary"],
        {"count": len(changes), "qids": changes},
        "sensitivity.changes",
    )
    final_report = read_json(final_report_path)
    require(
        final_report["provenance"]["analysis_commit"] == analysis_commit
        and final_report["provenance"]["analyzer_sha256"]
        == final_freeze["analyzer_sha256"],
        "Final report analyzer provenance differs",
    )
    require(
        final_report["provenance"]["config_sha256"] == sha256_file(config_path)
        and final_report["provenance"]["baseline_labels_sha256"]
        == sha256_file(data / "baseline_labels.jsonl")
        and final_report["provenance"]["observation_freeze_sha256"]
        == sha256_file(data / "observation_freeze.json")
        and final_report["provenance"]["repair_primary_freeze_sha256"]
        == sha256_file(primary_freeze_path)
        and final_report["provenance"]["sensitivity_report_sha256"]
        == sha256_file(sensitivity_report_path),
        "Final report input provenance differs",
    )
    observation_report = read_json(analyses / "r1_observation.json")
    expected_boolean = bool(
        final_report["primary_chain"]["R0"]["status"] == "R0_GO"
        and all(bool(value) for value in observation_report["gates"].values())
        and all(bool(value) for value in gates.values())
    )
    expected_decision = (
        "RUF_OBSERVATION_CALIBRATION_GO"
        if expected_boolean
        else "RUF_OBSERVATION_CALIBRATION_NO_GO"
    )
    require(final_report["status"] == expected_decision, "Final status differs")
    require(
        bool(final_report["RUF_OBSERVATION_CALIBRATION_GO"]) == expected_boolean,
        "Final Boolean differs",
    )
    require(
        bool(final_freeze["RUF_OBSERVATION_CALIBRATION_GO"]) == expected_boolean,
        "Final freeze Boolean differs",
    )
    require(final_freeze["primary_decision"] == final_report["status"], "Final freeze decision differs")
    compare_nested(
        final_report["primary_chain"]["R1"]["gates"],
        observation_report["gates"],
        "final.primary.R1.gates",
    )
    compare_nested(final_report["primary_chain"]["R2"]["table"], primary_report["table"], "final.primary.R2")
    compare_nested(final_report["sensitivity_non_gating"]["table"], sensitivity_table, "final.sensitivity")
    return {
        "status": "PASS",
        "phase": "FINAL",
        "primary_stage_decision": stage,
        "primary_gates": gates,
        "primary_table": primary_freeze["table"],
        "sensitivity_table": sensitivity_table,
        "repair_endpoint_changes": len(changes),
        "raw_routing_audit": routing_audit,
        "selected_adjudicated_records": selected_counts,
        "analysis_provenance_authenticated": True,
        "primary_decision": final_report["status"],
        "final_freeze_sha256": sha256_file(final_freeze_path),
        "primary_payload_checked": True,
        "sensitivity_payload_checked": True,
    }


def policy_checks(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    experiment = config["experiment"]
    require(experiment.get("protocol") == "ruf_observation_calibration", "Protocol differs")
    for key in (
        "allow_new_generation",
        "allow_new_judge",
        "allow_steering",
        "allow_vector_construction",
        "allow_alpha_search",
        "allow_layer_search",
        "allow_position_search",
    ):
        require(experiment.get(key) is False, f"Prohibited permission enabled: {key}")
    require(experiment.get("repair_requires_observation_freeze") is True, "Repair freeze dependency absent")
    model = config["model"]
    require(int(model["layer"]) == 12, "Observation layer differs")
    require(model["representation_token"] == "final_prompt_token", "Observation token differs")
    require(int(model["teacher_forced_tokens"]) == 8, "Teacher-forcing limit differs")
    repair = config["repair"]
    require(repair["arm"] == "neg_vnat", "Repair arm differs")
    require(float(repair["alpha"]) == 2.0, "Repair alpha differs")
    require(int(repair["layer"]) == 12, "Repair layer differs")
    require(repair["position_scope"] == "global_all_positions", "Repair position differs")
    require("specific" not in str(repair).lower(), "Alternative repair is configured")
    root = Path(config["paths"]["root"])
    forbidden_names = [
        str(path)
        for path in root.rglob("*")
        if path.is_file()
        and any(token in path.name.lower() for token in ("generation", "judgment", "judge", "alpha_sweep", "layer_sweep"))
    ]
    require(not forbidden_names, f"Forbidden RUF namespace artifacts: {forbidden_names}")
    treatment_path = Path(config["paths"]["data"]) / "treatment_access.json"
    treatment_state: dict[str, Any]
    if treatment_path.exists():
        marker = read_json(treatment_path)
        freeze_path = Path(config["paths"]["data"]) / "observation_freeze.json"
        require(marker.get("observation_freeze_sha256") == sha256_file(freeze_path), "Treatment access predates/differs from observation freeze")
        marker_config_hash = marker.get("config_sha256")
        if marker_config_hash is None:
            marker_config_hash = committed_blob_sha256(
                config_path,
                str(marker["analyzer_commit"]),
            )
        require(marker_config_hash == sha256_file(config_path), "Treatment access config differs")
        treatment_state = {"present": True, "authenticated_after_observation_freeze": True}
    else:
        treatment_state = {"present": False, "observation_remained_locked": True}
    return {
        "status": "PASS",
        "no_new_generation": True,
        "no_new_judge": True,
        "fixed_repair": {
            "arm": "neg_vnat",
            "alpha": 2.0,
            "layer": 12,
            "position_scope": "global_all_positions",
        },
        "treatment_access": treatment_state,
    }


def contract_test() -> None:
    close(auc_binary(np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.2, 0.8, 0.9])), 1.0, "AUC")
    close(auc_binary(np.asarray([0, 1]), np.asarray([0.5, 0.5])), 0.5, "tied AUC")
    close(log_loss(np.asarray([0, 1]), np.asarray([0.25, 0.75])), -math.log(0.75), "log loss")
    threshold = threshold_for_sensitivity(
        np.asarray([1, 1, 1, 0]), np.asarray([0.9, 0.8, 0.7, 0.6]), 2.0 / 3.0
    )
    close(threshold["threshold"], 0.8, "threshold")
    values = np.asarray([-1000.0, 0.0, 1000.0])
    require(sigmoid(values).tolist() == [0.0, 0.5, 1.0], "Stable sigmoid differs")
    synthetic = [
        {
            "qid": f"ruf-{index}",
            "cell": "RUF",
            "baseline_cag_k4": False,
            "repair_cag": index < 10,
        }
        for index in range(37)
    ] + [
        {
            "qid": f"pof-{index}",
            "cell": "POF",
            "baseline_cag_k4": False,
            "repair_cag": index < 5,
        }
        for index in range(49)
    ]
    table = independent_repair_table(synthetic, 100, 7)
    close(table["R_RUF"], 10 / 37, "R_RUF")
    close(table["R_POF"], 5 / 49, "R_POF")
    require(independent_transition_audit(synthetic)["gross_rescue"]["count"] == 15, "Transition audit differs")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "mixed.jsonl"
        allowed_id = "a" * 24
        disallowed_id = "b" * 24
        path.write_bytes(
            (
                f'{{"record_id":"{allowed_id}","metrics":{{"cag":true}}}}\n'
                f'{{"record_id":"{disallowed_id}",BROKEN\n'
            ).encode("utf-8")
        )
        selected, routing = selected_jsonl_by_record_id(path, {allowed_id})
        require(set(selected) == {allowed_id}, "Raw routing selected the wrong record")
        require(routing["selected_lines_deserialized"] == 1, "Raw routing selected count differs")
        require(routing["disallowed_lines_not_deserialized"] == 1, "Raw routing skip count differs")
    print("contract-tests=9 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle9_ruf.yaml"),
    )
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--require-baseline-label-freeze", action="store_true")
    parser.add_argument("--require-treatment-lock-before-freeze", action="store_true")
    parser.add_argument("--require-fold-local-transforms", action="store_true")
    parser.add_argument("--require-no-new-generation", action="store_true")
    parser.add_argument("--require-no-new-judge", action="store_true")
    parser.add_argument("--require-fixed-vnat-repair", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    repair = repair_checks(config, args.config)
    report = {
        "schema_version": 1,
        "status": "PASS",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "baseline": baseline_checks(config, args.config),
        "activation": activation_checks(config),
        "observation": observation_checks(config),
        "repair": repair,
        "policy": policy_checks(config, args.config),
        "required_contracts": {
            "baseline_label_freeze": bool(args.require_baseline_label_freeze),
            "treatment_lock_before_freeze": bool(args.require_treatment_lock_before_freeze),
            "fold_local_transforms": bool(args.require_fold_local_transforms),
            "no_new_generation": bool(args.require_no_new_generation),
            "no_new_judge": bool(args.require_no_new_judge),
            "fixed_vnat_repair": bool(args.require_fixed_vnat_repair),
        },
    }
    output_name = {
        "R1": "r1_guard.json",
        "R2_ACCESS": "r2_access_guard.json",
        "R2_PRIMARY": "r2_primary_guard.json",
        "FINAL": "final_guard.json",
    }[repair["phase"]]
    output = Path(config["paths"]["analyses"]) / output_name
    write_json_atomic(output, report)
    print(json.dumps({"status": "PASS", "report": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
