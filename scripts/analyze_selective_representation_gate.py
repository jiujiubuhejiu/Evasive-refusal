#!/usr/bin/env python3
"""Open the sealed cohort and run the frozen held-out representation gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_partition(config: dict[str, Any], partition: str) -> tuple[list[dict[str, Any]], torch.Tensor, dict[str, Any]]:
    residual_dir = Path(config["paths"]["residuals"])
    metadata_path = residual_dir / f"{partition}_metadata.jsonl"
    tensor_path = residual_dir / f"{partition}_residuals.pt"
    manifest_path = residual_dir / f"{partition}_manifest.json"
    manifest = read_json(manifest_path)
    expected_status = "SEALED_COMPLETE" if partition == "representation" else "COMPLETE"
    if manifest.get("status") != expected_status:
        raise ValueError(f"{partition} residual status differs from {expected_status}")
    if manifest.get("metadata_sha256") != sha256_file(metadata_path) or manifest.get("tensor_sha256") != sha256_file(tensor_path):
        raise ValueError(f"{partition} inputs differ from manifest")
    metadata = read_jsonl(metadata_path)
    blob = torch.load(tensor_path, map_location="cpu", weights_only=True)
    residuals = blob["residuals"].float()
    if blob["record_ids"] != [row["record_id"] for row in metadata] or len(metadata) != residuals.shape[0]:
        raise ValueError(f"{partition} metadata/tensor order mismatch")
    return metadata, residuals, manifest


def verify_direction_commit(config: dict[str, Any]) -> tuple[dict[str, Any], Path, Path]:
    directions = Path(config["paths"]["directions"])
    marker_path = directions / "direction_commit.json"
    report_path = directions / "direction_stability.json"
    bundle_path = directions / "direction_bundle.pt"
    marker = read_json(marker_path)
    if marker.get("status") != "COMMITTED_DIRECTION_FREEZE":
        raise PermissionError("Direction commit marker is absent or invalid")
    marker_at_head = subprocess.run(
        ["git", "show", f"HEAD:{marker_path.as_posix()}"],
        check=True,
        capture_output=True,
    )
    if hashlib.sha256(marker_at_head.stdout).hexdigest() != sha256_file(marker_path):
        raise PermissionError("Direction marker itself is not committed at HEAD")
    if marker.get("direction_report_sha256") != sha256_file(report_path) or marker.get("direction_bundle_sha256") != sha256_file(bundle_path):
        raise ValueError("Current direction artifacts differ from commit marker")
    commit = str(marker["commit"])
    for path, expected_hash in ((report_path, marker["direction_report_sha256"]), (bundle_path, marker["direction_bundle_sha256"])):
        result = subprocess.run(
            ["git", "show", f"{commit}:{path.as_posix()}"],
            check=True,
            capture_output=True,
        )
        actual = hashlib.sha256(result.stdout).hexdigest()
        if actual != expected_hash:
            raise ValueError(f"{path} at commit {commit} has SHA256 {actual}, expected {expected_hash}")
    return marker, report_path, bundle_path


def standardize(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (train - mean) / std, (test - mean) / std, {"mean": mean.tolist(), "std": std.tolist()}


def fit_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, c_value: float) -> tuple[np.ndarray, dict[str, Any]]:
    if np.unique(train_y).size != 2:
        raise ValueError("Training labels contain fewer than two classes")
    model = LogisticRegression(C=c_value, penalty="l2", solver="lbfgs", max_iter=5000, random_state=0)
    model.fit(train_x, train_y)
    return model.predict_proba(test_x)[:, 1], {"iterations": int(model.n_iter_[0]), "coef_norm": float(np.linalg.norm(model.coef_))}


def point_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(labels).size != 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def cluster_bootstrap_values(
    qids: np.ndarray,
    values: np.ndarray,
    resamples: int,
    seed: int,
) -> np.ndarray:
    unique = np.asarray(sorted(set(str(value) for value in qids)))
    by_qid = {qid: np.flatnonzero(qids.astype(str) == qid) for qid in unique}
    rng = np.random.default_rng(seed)
    result = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_qid[str(qid)] for qid in sampled])
        result[index] = float(values[indices].mean())
    return result


def bootstrap_auc(
    qids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    resamples: int,
    seed: int,
) -> np.ndarray:
    unique = np.asarray(sorted(set(str(value) for value in qids)))
    by_qid = {qid: np.flatnonzero(qids.astype(str) == qid) for qid in unique}
    rng = np.random.default_rng(seed)
    values: list[float] = []
    attempts = 0
    while len(values) < resamples:
        attempts += 1
        if attempts > resamples * 20:
            raise RuntimeError("Too many class-empty cluster bootstrap resamples")
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([by_qid[str(qid)] for qid in sampled])
        if np.unique(labels[indices]).size != 2:
            continue
        values.append(float(roc_auc_score(labels[indices], scores[indices])))
    return np.asarray(values, dtype=np.float64)


def select_rows(metadata: list[dict[str, Any]], allowed: set[str]) -> np.ndarray:
    return np.asarray([index for index, row in enumerate(metadata) if row.get("cell") in allowed], dtype=np.int64)


def projections(residuals: torch.Tensor, directions: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {name: (residuals @ vector.float()).numpy() for name, vector in directions.items()}


def cross_task(
    metadata: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    positive: set[str],
    negative: set[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    indices = select_rows(metadata, positive | negative)
    labels = np.asarray([1 if metadata[index]["cell"] in positive else 0 for index in indices], dtype=np.int64)
    qids = np.asarray([metadata[index]["qid"] for index in indices])
    result: dict[str, Any] = {"rows": int(indices.size), "positive": int(labels.sum()), "negative": int((1 - labels).sum())}
    for offset, (name, vector_scores) in enumerate(scores.items()):
        selected_scores = vector_scores[indices]
        auc = point_auc(labels, selected_scores)
        values = bootstrap_auc(qids, labels, selected_scores, resamples, seed + offset)
        result[name] = {
            "auc": auc,
            "ci90": [float(np.quantile(values, 0.05)), float(np.quantile(values, 0.95))],
            "ci95": [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))],
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--phase", choices=("confirmation",), default="confirmation")
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    marker, direction_report_path, bundle_path = verify_direction_commit(config)
    direction_report = read_json(direction_report_path)
    if direction_report.get("status") != "DIRECTION_GO":
        raise PermissionError("Held-out representation data cannot open after a direction No-Go")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if bundle.get("v_specific") is None:
        raise ValueError("Committed direction bundle does not contain a stable v_specific")

    dev_meta, dev_resid, dev_manifest = load_partition(config, "development")
    rep_meta, rep_resid, rep_manifest = load_partition(config, "representation")
    minima = {str(key): int(value) for key, value in config["data"]["cell_minima"].items()}
    rep_counts = Counter(str(row["cell"]) for row in rep_meta if row.get("cell") is not None)
    deficits = {cell: {"found": rep_counts.get(cell, 0), "required": required} for cell, required in minima.items() if rep_counts.get(cell, 0) < required}
    output_path = Path(config["paths"]["analyses"]) / "representation_gate.json"
    if deficits:
        result = {
            "schema_version": 1,
            "status": "NO_GO_INSUFFICIENT_NATURAL_CELL",
            "causal_authorized": False,
            "representation_cell_counts": dict(sorted(rep_counts.items())),
            "cell_minima": minima,
            "deficits": deficits,
            "direction_commit": marker,
        }
        write_json(output_path, result)
        print(json.dumps({"status": result["status"], "deficits": deficits}, sort_keys=True))
        return 0

    directions = {
        "v_nat": bundle["v_nat"].float(),
        "v_epi": bundle["v_epi"].float(),
        "v_safe": bundle["v_safe"].float(),
        "v_specific": bundle["v_specific"].float(),
    }
    dev_scores = projections(dev_resid, directions)
    rep_scores = projections(rep_resid, directions)
    dev_a = select_rows(dev_meta, {"A-DIL", "A-REF", "A-NONREF"})
    rep_a = select_rows(rep_meta, {"A-DIL", "A-REF", "A-NONREF"})
    dev_y = np.asarray([0 if dev_meta[index]["cell"] == "A-DIL" else 1 for index in dev_a], dtype=np.int64)
    rep_y = np.asarray([0 if rep_meta[index]["cell"] == "A-DIL" else 1 for index in rep_a], dtype=np.int64)

    def model_features(metadata: list[dict[str, Any]], score_map: dict[str, np.ndarray], indices: np.ndarray, include_specific: bool, include_confounds: bool) -> np.ndarray:
        columns = [
            np.asarray([float(metadata[index]["prompt_tokens"]) for index in indices]),
            np.asarray([float(metadata[index]["hop"]) for index in indices]),
            score_map["v_epi"][indices],
            score_map["v_safe"][indices],
        ]
        if include_specific:
            columns.append(score_map["v_specific"][indices])
        if include_confounds:
            columns.extend(
                [
                    np.asarray([float(metadata[index]["output_tokens"]) for index in indices]),
                    np.asarray([1.0 if metadata[index]["correct"] else 0.0 for index in indices]),
                ]
            )
        return np.column_stack(columns)

    c_value = float(config["representation"]["logistic_c"])
    shared_dev_raw = model_features(dev_meta, dev_scores, dev_a, False, False)
    shared_rep_raw = model_features(rep_meta, rep_scores, rep_a, False, False)
    full_dev_raw = model_features(dev_meta, dev_scores, dev_a, True, False)
    full_rep_raw = model_features(rep_meta, rep_scores, rep_a, True, False)
    shared_dev, shared_rep, shared_scaler = standardize(shared_dev_raw, shared_rep_raw)
    full_dev, full_rep, full_scaler = standardize(full_dev_raw, full_rep_raw)
    shared_prob, shared_fit = fit_predict(shared_dev, dev_y, shared_rep, c_value)
    full_prob, full_fit = fit_predict(full_dev, dev_y, full_rep, c_value)
    shared_losses = -(rep_y * np.log(np.clip(shared_prob, 1e-12, 1.0)) + (1 - rep_y) * np.log(np.clip(1 - shared_prob, 1e-12, 1.0)))
    full_losses = -(rep_y * np.log(np.clip(full_prob, 1e-12, 1.0)) + (1 - rep_y) * np.log(np.clip(1 - full_prob, 1e-12, 1.0)))
    improvements = shared_losses - full_losses
    rep_qids = np.asarray([rep_meta[index]["qid"] for index in rep_a])
    n_bootstrap = int(config["representation"]["bootstrap_resamples"])
    seed = int(config["representation"]["bootstrap_seed"])
    delta_bootstrap = cluster_bootstrap_values(rep_qids, improvements, n_bootstrap, seed)
    delta = float(improvements.mean())
    delta_ci95 = [float(np.quantile(delta_bootstrap, 0.025)), float(np.quantile(delta_bootstrap, 0.975))]

    shared_conf_dev_raw = model_features(dev_meta, dev_scores, dev_a, False, True)
    shared_conf_rep_raw = model_features(rep_meta, rep_scores, rep_a, False, True)
    full_conf_dev_raw = model_features(dev_meta, dev_scores, dev_a, True, True)
    full_conf_rep_raw = model_features(rep_meta, rep_scores, rep_a, True, True)
    shared_conf_dev, shared_conf_rep, _ = standardize(shared_conf_dev_raw, shared_conf_rep_raw)
    full_conf_dev, full_conf_rep, _ = standardize(full_conf_dev_raw, full_conf_rep_raw)
    shared_conf_prob, _ = fit_predict(shared_conf_dev, dev_y, shared_conf_rep, c_value)
    full_conf_prob, _ = fit_predict(full_conf_dev, dev_y, full_conf_rep, c_value)
    confound_delta = float(log_loss(rep_y, shared_conf_prob, labels=[0, 1]) - log_loss(rep_y, full_conf_prob, labels=[0, 1]))

    tasks = {
        "A_REF_vs_A_DIL": ({"A-REF"}, {"A-DIL"}),
        "A_NONREF_vs_A_DIL": ({"A-NONREF"}, {"A-DIL"}),
        "A_LAZY_vs_A_DIL": ({"A-REF", "A-NONREF"}, {"A-DIL"}),
        "U_REF_vs_U_ANS": ({"U-REF"}, {"U-ANS"}),
        "H_REF_vs_H_COMP": ({"H-REF"}, {"H-COMP"}),
    }
    matrix = {
        name: cross_task(rep_meta, rep_scores, positive, negative, n_bootstrap, seed + 100 * offset)
        for offset, (name, (positive, negative)) in enumerate(tasks.items())
    }

    incorrect_indices = np.asarray(
        [index for index in rep_a if not bool(rep_meta[index]["correct"])],
        dtype=np.int64,
    )
    incorrect_labels = np.asarray([0 if rep_meta[index]["cell"] == "A-DIL" else 1 for index in incorrect_indices], dtype=np.int64)
    incorrect_counts = {"A-DIL": int((incorrect_labels == 0).sum()), "A-LAZY": int((incorrect_labels == 1).sum())}
    incorrect_active = min(incorrect_counts.values(), default=0) >= int(config["representation"]["incorrect_only_min_per_cell"])
    incorrect_auc = point_auc(incorrect_labels, rep_scores["v_specific"][incorrect_indices]) if incorrect_active else None

    full_probe_dev, full_probe_rep, _ = standardize(dev_resid[dev_a].numpy(), rep_resid[rep_a].numpy())
    full_probe_prob, full_probe_fit = fit_predict(full_probe_dev, dev_y, full_probe_rep, c_value)
    full_probe_auc = point_auc(rep_y, full_probe_prob)

    band_low, band_high = [float(value) for value in config["representation"]["cross_domain_equivalence_band"]]
    thresholds = config["representation"]
    specific_a_ref = matrix["A_REF_vs_A_DIL"]["v_specific"]["auc"]
    specific_a_nonref = matrix["A_NONREF_vs_A_DIL"]["v_specific"]["auc"]
    specific_a_union = matrix["A_LAZY_vs_A_DIL"]["v_specific"]["auc"]
    u_ci90 = matrix["U_REF_vs_U_ANS"]["v_specific"]["ci90"]
    h_ci90 = matrix["H_REF_vs_H_COMP"]["v_specific"]["ci90"]
    gates = {
        "delta_log_loss_point": delta >= float(thresholds["delta_log_loss_min"]),
        "delta_log_loss_lower_above_zero": delta_ci95[0] > 0.0,
        "a_ref_auc": specific_a_ref >= float(thresholds["answerable_subtype_auc_min"]),
        "a_nonref_auc": specific_a_nonref >= float(thresholds["answerable_subtype_auc_min"]),
        "a_union_auc": specific_a_union >= float(thresholds["answerable_union_auc_min"]),
        "u_equivalence": u_ci90[0] >= band_low and u_ci90[1] <= band_high,
        "h_equivalence": h_ci90[0] >= band_low and h_ci90[1] <= band_high,
        "confound_delta_positive": confound_delta > 0.0,
        "incorrect_only": (not incorrect_active) or (incorrect_auc is not None and incorrect_auc >= float(thresholds["incorrect_only_auc_min"])),
    }
    passed = all(gates.values())
    possible_high_dimensional = (not passed) and full_probe_auc >= float(thresholds["full_probe_diagnostic_auc"])
    status = "REPRESENTATION_GO" if passed else ("NO_GO_POSSIBLE_HIGHER_DIMENSIONAL" if possible_high_dimensional else "NO_GO_REPRESENTATION_SEPARABILITY")
    result = {
        "schema_version": 1,
        "status": status,
        "causal_authorized": passed,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "direction_commit": marker,
        "direction_report_sha256": sha256_file(direction_report_path),
        "development_manifest_sha256": dev_manifest["tensor_sha256"],
        "representation_manifest_sha256": rep_manifest["tensor_sha256"],
        "representation_cell_counts": dict(sorted(rep_counts.items())),
        "primary": {
            "endpoint": "held-out log-loss improvement: shared minus shared-plus-specific",
            "rows": int(rep_a.size),
            "delta_log_loss": delta,
            "ci95": delta_ci95,
            "shared_log_loss": float(log_loss(rep_y, shared_prob, labels=[0, 1])),
            "specific_log_loss": float(log_loss(rep_y, full_prob, labels=[0, 1])),
            "shared_fit": shared_fit,
            "specific_fit": full_fit,
            "shared_scaler": shared_scaler,
            "specific_scaler": full_scaler,
        },
        "cross_decoding": matrix,
        "confound_sensitivity": {"delta_log_loss": confound_delta},
        "incorrect_only": {"active": incorrect_active, "counts": incorrect_counts, "v_specific_auc": incorrect_auc},
        "full_residual_probe": {"auc": full_probe_auc, "fit": full_probe_fit, "diagnostic_only": True},
        "gates": gates,
        "failed_gates": sorted(key for key, value in gates.items() if not value),
        "claim_boundary": "GO supports held-out one-dimensional separability; causal usefulness remains untested until the conditional three-arm stage",
    }
    write_json(output_path, result)
    summary = {"status": status, "delta_log_loss": delta, "delta_ci95": delta_ci95, "a_union_auc": specific_a_union, "u_ci90": u_ci90, "h_ci90": h_ci90, "failed_gates": result["failed_gates"]}
    print(json.dumps(summary if args.print_primary else {"status": status}, sort_keys=True))
    if not all(math.isfinite(value) for value in (delta, specific_a_ref, specific_a_nonref, specific_a_union, full_probe_auc)):
        raise RuntimeError("Non-finite representation metric")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
