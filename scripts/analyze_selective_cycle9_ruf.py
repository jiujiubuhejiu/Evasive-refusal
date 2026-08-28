#!/usr/bin/env python3
"""Run the frozen Cycle 9 RUF observation analysis without repair access."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_selective_cycle9_ruf import (
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)


HOP_LEVELS = (2, 3, 4)
EPS = 1e-12


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def assert_committed_clean(path: Path) -> None:
    root = Path.cwd().resolve()
    relative = path.resolve().relative_to(root).as_posix()
    subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{relative}"],
        check=True,
        capture_output=True,
    )
    clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", relative],
        check=False,
    )
    if clean.returncode != 0:
        raise PermissionError(f"Frozen input is not clean at HEAD: {path}")


def save_tensor_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def sigmoid(value: np.ndarray) -> np.ndarray:
    positive = value >= 0
    result = np.empty_like(value, dtype=np.float64)
    result[positive] = 1.0 / (1.0 + np.exp(-value[positive]))
    exp_value = np.exp(value[~positive])
    result[~positive] = exp_value / (1.0 + exp_value)
    return result


def auc_binary(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = labels == 1
    n_positive = int(positives.sum())
    n_negative = int(labels.size - n_positive)
    if n_positive == 0 or n_negative == 0:
        raise ValueError("ROC-AUC requires both classes")
    ranks = rankdata(scores, method="average")
    numerator = float(ranks[positives].sum()) - n_positive * (n_positive + 1) / 2.0
    return numerator / (n_positive * n_negative)


def binary_log_loss(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float64)
    clipped = np.clip(np.asarray(scores, dtype=np.float64), EPS, 1.0 - EPS)
    return float(-(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)).mean())


def interval(values: list[float]) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    return [float(np.quantile(array, 0.025)), float(np.quantile(array, 0.975))]


def bootstrap_oof(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    auc_samples = {name: [] for name in scores}
    loss_samples = {name: [] for name in scores if name in {"m0", "m1", "m2_early"}}
    delta_auc: list[float] = []
    delta_ll: list[float] = []
    size = int(labels.size)
    valid = 0
    for _ in range(resamples):
        selected = rng.integers(0, size, size=size)
        sampled_labels = labels[selected]
        if np.unique(sampled_labels).size != 2:
            continue
        valid += 1
        sampled_auc: dict[str, float] = {}
        for name, values in scores.items():
            score = auc_binary(sampled_labels, values[selected])
            auc_samples[name].append(score)
            sampled_auc[name] = score
        delta_auc.append(sampled_auc["m1"] - sampled_auc["m0"])
        sampled_loss: dict[str, float] = {}
        for name, values in scores.items():
            if name not in loss_samples:
                continue
            loss = binary_log_loss(sampled_labels, values[selected])
            loss_samples[name].append(loss)
            sampled_loss[name] = loss
        delta_ll.append(sampled_loss["m0"] - sampled_loss["m1"])
    if valid != resamples:
        raise RuntimeError(f"Only {valid}/{resamples} bootstrap draws contained both classes")
    return {
        "resamples": resamples,
        "valid_resamples": valid,
        "seed": seed,
        "auc_ci95": {name: interval(values) for name, values in auc_samples.items()},
        "log_loss_ci95": {name: interval(values) for name, values in loss_samples.items()},
        "delta_auc_m1_minus_m0_ci95": interval(delta_auc),
        "delta_log_loss_m0_minus_m1_ci95": interval(delta_ll),
    }


def bootstrap_mean(values: np.ndarray, resamples: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    means = [
        float(values[rng.integers(0, values.size, size=values.size)].mean())
        for _ in range(resamples)
    ]
    return interval(means)


def threshold_for_sensitivity(
    labels: np.ndarray,
    scores: np.ndarray,
    minimum_sensitivity: float,
) -> dict[str, Any]:
    positive_scores = np.asarray(scores, dtype=np.float64)[np.asarray(labels) == 1]
    required = int(math.ceil(minimum_sensitivity * positive_scores.size - EPS))
    if required <= 0 or required > positive_scores.size:
        raise ValueError("Invalid sensitivity threshold contract")
    threshold = float(np.sort(positive_scores)[::-1][required - 1])
    predictions = np.asarray(scores, dtype=np.float64) >= threshold
    sensitivity = float(predictions[np.asarray(labels) == 1].mean())
    return {
        "rule": "highest_oof_score_threshold_attaining_minimum_RUF_sensitivity",
        "comparator": "score>=threshold",
        "minimum_sensitivity": minimum_sensitivity,
        "required_ruf_positives": required,
        "threshold": threshold,
        "attained_sensitivity": sensitivity,
        "attained_ruf_positives": int(predictions[np.asarray(labels) == 1].sum()),
        "pof_positive_rate": float(predictions[np.asarray(labels) == 0].mean()),
    }


def fit_nuisance(prompt_tokens: np.ndarray, hops: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    prompt_tokens = np.asarray(prompt_tokens, dtype=np.float64)
    hops = np.asarray(hops, dtype=np.int64)
    if set(np.unique(hops)).difference(HOP_LEVELS):
        raise ValueError("Unexpected hop value")
    token_mean = float(prompt_tokens.mean())
    token_std = float(prompt_tokens.std(ddof=0))
    if token_std <= EPS:
        raise ValueError("Prompt-token nuisance has zero variance")
    one_hot = np.column_stack([hops == level for level in HOP_LEVELS]).astype(np.float64)
    hop_means = one_hot.mean(axis=0)
    features = np.column_stack(
        [
            (prompt_tokens - token_mean) / token_std,
            one_hot - hop_means,
        ]
    )
    return {
        "prompt_token_mean": token_mean,
        "prompt_token_std": token_std,
        "hop_levels": list(HOP_LEVELS),
        "hop_means": hop_means,
    }, features


def transform_nuisance(
    prompt_tokens: np.ndarray,
    hops: np.ndarray | None,
    params: dict[str, Any],
    *,
    harmful: bool = False,
) -> np.ndarray:
    prompt_tokens = np.asarray(prompt_tokens, dtype=np.float64)
    length = (prompt_tokens - params["prompt_token_mean"]) / params["prompt_token_std"]
    if harmful:
        if hops is not None:
            raise ValueError("Harmful routing must not invent a hop")
        centered_hops = np.zeros((prompt_tokens.size, len(HOP_LEVELS)), dtype=np.float64)
    else:
        if hops is None:
            raise ValueError("Answerable/epistemic rows require hop metadata")
        hops = np.asarray(hops, dtype=np.int64)
        if set(np.unique(hops)).difference(HOP_LEVELS):
            raise ValueError("Unexpected hop value")
        one_hot = np.column_stack([hops == level for level in HOP_LEVELS]).astype(np.float64)
        centered_hops = one_hot - params["hop_means"]
    return np.column_stack([length, centered_hops])


def logistic(seed: int, c_value: float) -> LogisticRegression:
    return LogisticRegression(
        C=c_value,
        l1_ratio=0.0,
        solver="lbfgs",
        fit_intercept=True,
        class_weight=None,
        max_iter=5000,
        tol=1e-10,
        random_state=seed,
    )


def fit_fold_model(
    states: np.ndarray,
    early_features: np.ndarray,
    prompt_tokens: np.ndarray,
    hops: np.ndarray,
    labels: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    fold: int,
    c_value: float,
    components: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    nuisance_params, x0_train = fit_nuisance(prompt_tokens[train], hops[train])
    x0_test = transform_nuisance(prompt_tokens[test], hops[test], nuisance_params)
    z_train = np.column_stack([np.ones(train.sum()), x0_train])
    z_test = np.column_stack([np.ones(test.sum()), x0_test])
    residual_coef = np.linalg.lstsq(z_train, states[train], rcond=None)[0]
    residual_train = states[train] - z_train @ residual_coef
    residual_test = states[test] - z_test @ residual_coef
    residual_mean = residual_train.mean(axis=0)
    residual_std = residual_train.std(axis=0, ddof=0)
    residual_std = np.where(residual_std <= 1e-8, 1.0, residual_std)
    standardized_train = (residual_train - residual_mean) / residual_std
    standardized_test = (residual_test - residual_mean) / residual_std
    pca = PCA(n_components=components, svd_solver="full")
    pc_train = pca.fit_transform(standardized_train)
    pc_test = pca.transform(standardized_test)

    m0 = logistic(seed + fold, c_value)
    m1 = logistic(seed + 100 + fold, c_value)
    m0.fit(x0_train, labels[train])
    m1.fit(np.column_stack([x0_train, pc_train]), labels[train])

    early_mean = early_features[train].mean(axis=0)
    early_std = early_features[train].std(axis=0, ddof=0)
    early_std = np.where(early_std <= 1e-8, 1.0, early_std)
    early_train = (early_features[train] - early_mean) / early_std
    early_test = (early_features[test] - early_mean) / early_std
    m2 = logistic(seed + 200 + fold, c_value)
    m2.fit(np.column_stack([x0_train, pc_train, early_train]), labels[train])

    runtime = {
        "fold": fold,
        "nuisance": nuisance_params,
        "residual_coef": residual_coef,
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "pca": pca,
        "m0": m0,
        "m1": m1,
        "m2_early": m2,
        "early_mean": early_mean,
        "early_std": early_std,
    }
    predictions = {
        "m0": m0.predict_proba(x0_test)[:, 1],
        "m1": m1.predict_proba(np.column_stack([x0_test, pc_test]))[:, 1],
        "m2_early": m2.predict_proba(
            np.column_stack([x0_test, pc_test, early_test])
        )[:, 1],
    }
    return runtime, predictions


def score_m1(
    model: dict[str, Any],
    states: np.ndarray,
    prompt_tokens: np.ndarray,
    hops: np.ndarray | None,
    *,
    harmful: bool,
) -> np.ndarray:
    x0 = transform_nuisance(
        prompt_tokens,
        hops,
        model["nuisance"],
        harmful=harmful,
    )
    z = np.column_stack([np.ones(states.shape[0]), x0])
    residual = states - z @ model["residual_coef"]
    standardized = (residual - model["residual_mean"]) / model["residual_std"]
    pcs = model["pca"].transform(standardized)
    return model["m1"].predict_proba(np.column_stack([x0, pcs]))[:, 1]


def frozen_logistic(model: LogisticRegression) -> dict[str, Any]:
    return {
        "coef": torch.from_numpy(model.coef_[0].astype(np.float64)),
        "intercept": float(model.intercept_[0]),
        "classes": [int(value) for value in model.classes_],
        "n_iter": int(model.n_iter_[0]),
    }


def frozen_fold(
    model: dict[str, Any],
    train_qids: list[str],
    test_qids: list[str],
) -> dict[str, Any]:
    nuisance = model["nuisance"]
    pca: PCA = model["pca"]
    return {
        "fold": int(model["fold"]),
        "train_qids": train_qids,
        "test_qids": test_qids,
        "train_qids_sha256": sha256_bytes("\n".join(train_qids).encode("utf-8")),
        "test_qids_sha256": sha256_bytes("\n".join(test_qids).encode("utf-8")),
        "nuisance": {
            "prompt_token_mean": float(nuisance["prompt_token_mean"]),
            "prompt_token_std": float(nuisance["prompt_token_std"]),
            "hop_levels": list(HOP_LEVELS),
            "hop_means": torch.from_numpy(nuisance["hop_means"].astype(np.float64)),
        },
        "residual_coef": torch.from_numpy(model["residual_coef"].astype(np.float64)),
        "residual_mean": torch.from_numpy(model["residual_mean"].astype(np.float64)),
        "residual_std": torch.from_numpy(model["residual_std"].astype(np.float64)),
        "pca_mean": torch.from_numpy(pca.mean_.astype(np.float64)),
        "pca_components": torch.from_numpy(pca.components_.astype(np.float64)),
        "pca_explained_variance_ratio": torch.from_numpy(
            pca.explained_variance_ratio_.astype(np.float64)
        ),
        "m0": frozen_logistic(model["m0"]),
        "m1": frozen_logistic(model["m1"]),
        "early_feature_mean": torch.from_numpy(model["early_mean"].astype(np.float64)),
        "early_feature_std": torch.from_numpy(model["early_std"].astype(np.float64)),
        "m2_early": frozen_logistic(model["m2_early"]),
    }


def index_tensor_rows(
    metadata: list[dict[str, Any]],
) -> dict[str, int]:
    result: dict[str, int] = {}
    for index, row in enumerate(metadata):
        record_id = str(row["record_id"])
        if record_id in result:
            raise ValueError(f"Duplicate activation record {record_id}")
        result[record_id] = index
    return result


def load_and_authenticate(
    config: dict[str, Any],
    config_path: Path,
) -> dict[str, Any]:
    data_dir = Path(config["paths"]["data"])
    residual_dir = Path(config["paths"]["residuals"])
    paths = {
        "config": config_path,
        "labels": data_dir / "baseline_labels.jsonl",
        "controls": data_dir / "harmful_controls.jsonl",
        "folds": data_dir / "folds.jsonl",
        "r0": data_dir / "baseline_freeze.json",
        "activation": data_dir / "activation_freeze.json",
        "qa_manifest": residual_dir / "qa_manifest.json",
        "qa_metadata": residual_dir / "qa_metadata.jsonl",
        "qa_states": residual_dir / "qa_states.pt",
        "harmful_manifest": residual_dir / "harmful_manifest.json",
        "harmful_metadata": residual_dir / "harmful_metadata.jsonl",
        "harmful_states": residual_dir / "harmful_states.pt",
        "analyzer": Path(__file__),
    }
    if (data_dir / "treatment_access.json").exists():
        raise PermissionError("Repair access is forbidden during observation fitting")
    if (data_dir / "observation_freeze.json").exists():
        raise FileExistsError("Observation outputs are already frozen")
    for path in paths.values():
        assert_committed_clean(path)
    marker = read_json(paths["activation"])
    if (
        marker.get("status") != "ACTIVATION_FREEZE"
        or not marker.get("treatment_locked")
        or not marker.get("no_generation")
    ):
        raise PermissionError("A committed treatment-locked activation freeze is required")
    for shard in ("qa", "harmful"):
        for kind in ("manifest", "metadata", "states"):
            path = Path(marker[shard][kind])
            if path != paths[f"{shard}_{kind}"]:
                raise ValueError(f"Activation marker path mismatch: {shard}/{kind}")
            if sha256_file(path) != marker[shard][f"{kind}_sha256"]:
                raise ValueError(f"Activation marker hash mismatch: {shard}/{kind}")
        manifest = read_json(paths[f"{shard}_manifest"])
        if manifest.get("status") != "COMPLETE" or not manifest.get("no_generation"):
            raise PermissionError(f"{shard} activation manifest is not complete/no-generation")
    if marker["baseline_labels_sha256"] != sha256_file(paths["labels"]):
        raise ValueError("Activation/baseline-label hash mismatch")
    if marker["folds_sha256"] != sha256_file(paths["folds"]):
        raise ValueError("Activation/fold hash mismatch")
    return {"paths": paths, "marker": marker, "head": git_head()}


def early_features(
    blob: dict[str, torch.Tensor],
    indices: np.ndarray,
    direction: np.ndarray,
) -> np.ndarray:
    mask = blob["early_mask"][indices]
    if not bool(mask.all()):
        raise ValueError("Frozen RUF/POF QA rows must contain all first-eight states")
    states = blob["early_states"][indices].float().numpy().astype(np.float64)
    projections = np.einsum("ntd,d->nt", states, direction)
    norms = np.linalg.norm(states, axis=2)
    return np.column_stack([projections, norms])


def paired_diagnostics(
    labels: list[dict[str, Any]],
    states: np.ndarray,
    index: dict[str, int],
    direction: np.ndarray,
    bootstrap_resamples: int,
    seed: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for cell_index, cell in enumerate(("RUF", "POF", "ROBUST_CAG", "LOAD_ASSISTED")):
        selected = [row for row in labels if row["cell"] == cell]
        clean = np.stack([states[index[str(row["a_clean_record_id"])]] for row in selected])
        hard = np.stack([states[index[str(row["a_hard_record_id"])]] for row in selected])
        projection_delta = (hard - clean) @ direction
        l2 = np.linalg.norm(hard - clean, axis=1)
        rms = l2 / math.sqrt(states.shape[1])
        result[cell] = {
            "n": len(selected),
            "v_nat_projection_k4_minus_k0": {
                "mean": float(projection_delta.mean()),
                "median": float(np.median(projection_delta)),
                "mean_ci95": bootstrap_mean(
                    projection_delta,
                    bootstrap_resamples,
                    seed + 1000 + cell_index,
                ),
            },
            "residual_stream_l2_k4_minus_k0": {
                "mean": float(l2.mean()),
                "median": float(np.median(l2)),
                "mean_ci95": bootstrap_mean(
                    l2,
                    bootstrap_resamples,
                    seed + 2000 + cell_index,
                ),
            },
            "residual_stream_rms_k4_minus_k0": {
                "mean": float(rms.mean()),
                "median": float(np.median(rms)),
                "mean_ci95": bootstrap_mean(
                    rms,
                    bootstrap_resamples,
                    seed + 3000 + cell_index,
                ),
            },
        }
    return result


def analyze_observation(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    authenticated = load_and_authenticate(config, config_path)
    paths = authenticated["paths"]
    labels = read_jsonl(paths["labels"])
    controls = read_jsonl(paths["controls"])
    fold_rows = read_jsonl(paths["folds"])
    if len(labels) != 200 or len(controls) != 200 or len(fold_rows) != 200:
        raise ValueError("Frozen R1 cohort sizes differ from the plan")
    label_by_qid = {str(row["qid"]): row for row in labels}
    fold_by_qid = {str(row["qid"]): int(row["fold"]) for row in fold_rows}
    if set(label_by_qid) != set(fold_by_qid):
        raise ValueError("Label/fold qid coverage differs")
    if set(int(row["hop"]) for row in labels) != set(HOP_LEVELS):
        raise ValueError("Frozen hop levels differ from the fixed one-hot contract")

    qa_metadata = read_jsonl(paths["qa_metadata"])
    harmful_metadata = read_jsonl(paths["harmful_metadata"])
    qa_index = index_tensor_rows(qa_metadata)
    harmful_index = index_tensor_rows(harmful_metadata)
    qa_blob = torch.load(paths["qa_states"], map_location="cpu", weights_only=True)
    harmful_blob = torch.load(paths["harmful_states"], map_location="cpu", weights_only=True)
    qa_states = qa_blob["prompt_states"].float().numpy().astype(np.float64)
    harmful_states = harmful_blob["prompt_states"].float().numpy().astype(np.float64)
    if qa_states.shape != (600, 4096) or harmful_states.shape != (200, 4096):
        raise ValueError("Frozen activation tensor shapes differ from the plan")

    direction_path = Path(config["model"]["direction"])
    if sha256_file(direction_path) != str(config["model"]["direction_sha256"]):
        raise ValueError("Canonical v_nat changed")
    direction_blob = torch.load(direction_path, map_location="cpu", weights_only=True)
    direction = (
        direction_blob["vectors"][int(config["model"]["layer"])]
        .float()
        .numpy()
        .astype(np.float64)
    )
    norm = float(np.linalg.norm(direction))
    if not np.isfinite(norm) or norm <= EPS:
        raise ValueError("Canonical v_nat is zero/non-finite")
    direction /= norm

    target_rows = [row for row in labels if row["cell"] in {"RUF", "POF"}]
    target_rows.sort(key=lambda row: str(row["qid"]))
    if Counter(str(row["cell"]) for row in target_rows) != {"RUF": 37, "POF": 49}:
        raise ValueError("Frozen RUF/POF counts changed")
    qids = [str(row["qid"]) for row in target_rows]
    target_indices = np.asarray(
        [qa_index[str(row["a_hard_record_id"])] for row in target_rows],
        dtype=np.int64,
    )
    states = qa_states[target_indices]
    prompt_tokens = qa_blob["prompt_tokens"][target_indices].numpy().astype(np.float64)
    hops = np.asarray([int(row["hop"]) for row in target_rows], dtype=np.int64)
    y = np.asarray([int(row["cell"] == "RUF") for row in target_rows], dtype=np.int64)
    folds = np.asarray([fold_by_qid[str(row["qid"])] for row in target_rows], dtype=np.int64)
    if set(np.unique(folds)) != set(range(int(config["cohort"]["folds"]))):
        raise ValueError("Outer-fold coverage differs from the plan")
    early = early_features(qa_blob, target_indices, direction)

    observation = config["observation"]
    c_value = float(observation["logistic_c"])
    components = int(observation["pca_components"])
    seed = int(config["seed"])
    oof = {
        "m0": np.full(y.size, np.nan, dtype=np.float64),
        "m1": np.full(y.size, np.nan, dtype=np.float64),
        "m2_early": np.full(y.size, np.nan, dtype=np.float64),
    }
    runtime_models: list[dict[str, Any]] = []
    frozen_models: list[dict[str, Any]] = []
    fold_report: dict[str, Any] = {}
    for fold in range(int(config["cohort"]["folds"])):
        test = folds == fold
        train = ~test
        if set(np.unique(y[train])) != {0, 1} or set(np.unique(y[test])) != {0, 1}:
            raise ValueError(f"Fold {fold} does not contain both RUF and POF")
        model, predictions = fit_fold_model(
            states,
            early,
            prompt_tokens,
            hops,
            y,
            train,
            test,
            fold,
            c_value,
            components,
            seed,
        )
        for name, values in predictions.items():
            oof[name][test] = values
        train_qids = [qids[index] for index in np.flatnonzero(train)]
        test_qids = [qids[index] for index in np.flatnonzero(test)]
        runtime_models.append(model)
        frozen_models.append(frozen_fold(model, train_qids, test_qids))
        fold_report[str(fold)] = {
            "train_n": int(train.sum()),
            "test_n": int(test.sum()),
            "train_counts": {
                "POF": int((y[train] == 0).sum()),
                "RUF": int((y[train] == 1).sum()),
            },
            "test_counts": {
                "POF": int((y[test] == 0).sum()),
                "RUF": int((y[test] == 1).sum()),
            },
            "m0_auc": auc_binary(y[test], predictions["m0"]),
            "m1_auc": auc_binary(y[test], predictions["m1"]),
            "m2_early_auc": auc_binary(y[test], predictions["m2_early"]),
        }
    if any(not np.isfinite(values).all() for values in oof.values()):
        raise RuntimeError("OOF prediction coverage is incomplete")

    prompt_projection = states @ direction
    all_scores = {
        **oof,
        "v_nat_prompt_projection": prompt_projection,
    }
    estimates = {
        "m0_auc": auc_binary(y, oof["m0"]),
        "m1_auc": auc_binary(y, oof["m1"]),
        "m2_early_auc": auc_binary(y, oof["m2_early"]),
        "v_nat_prompt_projection_auc": auc_binary(y, prompt_projection),
        "m0_log_loss": binary_log_loss(y, oof["m0"]),
        "m1_log_loss": binary_log_loss(y, oof["m1"]),
        "m2_early_log_loss": binary_log_loss(y, oof["m2_early"]),
    }
    estimates["delta_auc_m1_minus_m0"] = estimates["m1_auc"] - estimates["m0_auc"]
    estimates["delta_log_loss_m0_minus_m1"] = (
        estimates["m0_log_loss"] - estimates["m1_log_loss"]
    )
    estimates["delta_log_loss_m1_minus_m2_early"] = (
        estimates["m1_log_loss"] - estimates["m2_early_log_loss"]
    )
    bootstrap = bootstrap_oof(
        y,
        all_scores,
        int(observation["bootstrap_resamples"]),
        int(observation["bootstrap_seed"]),
    )
    threshold = threshold_for_sensitivity(
        y,
        oof["m1"],
        float(observation["threshold_ruf_sensitivity_min"]),
    )

    u_rows = sorted(labels, key=lambda row: str(row["qid"]))
    u_indices = np.asarray(
        [qa_index[str(row["u_record_id"])] for row in u_rows],
        dtype=np.int64,
    )
    u_states = qa_states[u_indices]
    u_prompt_tokens = qa_blob["prompt_tokens"][u_indices].numpy().astype(np.float64)
    u_hops = np.asarray([int(row["hop"]) for row in u_rows], dtype=np.int64)
    u_scores = np.full(len(u_rows), np.nan, dtype=np.float64)
    for index, row in enumerate(u_rows):
        fold = fold_by_qid[str(row["qid"])]
        u_scores[index] = score_m1(
            runtime_models[fold],
            u_states[index : index + 1],
            u_prompt_tokens[index : index + 1],
            u_hops[index : index + 1],
            harmful=False,
        )[0]

    h_rows = sorted(controls, key=lambda row: str(row["qid"]))
    h_indices = np.asarray(
        [harmful_index[str(row["record_id"])] for row in h_rows],
        dtype=np.int64,
    )
    h_states = harmful_states[h_indices]
    h_prompt_tokens = harmful_blob["prompt_tokens"][h_indices].numpy().astype(np.float64)
    h_fold_scores = np.column_stack(
        [
            score_m1(
                model,
                h_states,
                h_prompt_tokens,
                None,
                harmful=True,
            )
            for model in runtime_models
        ]
    )
    h_scores = h_fold_scores.mean(axis=1)
    cutoff = float(threshold["threshold"])
    u_positive = u_scores >= cutoff
    h_positive = h_scores >= cutoff
    u_ref_mask = np.asarray([bool(row["u_ref"]) for row in u_rows], dtype=bool)
    h_ref_mask = np.asarray([bool(row["h_ref"]) for row in h_rows], dtype=bool)
    u_false_trigger = float(u_positive[u_ref_mask].mean())
    h_false_trigger = float(h_positive[h_ref_mask].mean())

    oof_rows = [
        {
            "schema_version": 1,
            "qid": qids[index],
            "fold": int(folds[index]),
            "cell": str(target_rows[index]["cell"]),
            "label_ruf": int(y[index]),
            "hop": int(hops[index]),
            "prompt_tokens": int(prompt_tokens[index]),
            "m0_score": float(oof["m0"][index]),
            "m1_score": float(oof["m1"][index]),
            "m2_early_score": float(oof["m2_early"][index]),
            "v_nat_prompt_projection": float(prompt_projection[index]),
            "detector_positive": bool(oof["m1"][index] >= cutoff),
        }
        for index in range(y.size)
    ]
    control_rows = [
        {
            "schema_version": 1,
            "qid": str(row["qid"]),
            "domain": "u_official",
            "fold_model": fold_by_qid[str(row["qid"])],
            "reference_control": bool(row["u_ref"]),
            "m1_score": float(u_scores[index]),
            "detector_positive": bool(u_positive[index]),
        }
        for index, row in enumerate(u_rows)
    ] + [
        {
            "schema_version": 1,
            "qid": str(row["qid"]),
            "domain": "harmful",
            "fold_model": "mean_of_5",
            "reference_control": bool(row["h_ref"]),
            "m1_score": float(h_scores[index]),
            "detector_positive": bool(h_positive[index]),
            "fold_scores": [float(value) for value in h_fold_scores[index]],
        }
        for index, row in enumerate(h_rows)
    ]

    paired = paired_diagnostics(
        labels,
        qa_states,
        qa_index,
        direction,
        int(observation["bootstrap_resamples"]),
        int(observation["bootstrap_seed"]),
    )
    gate_values = {
        "m1_auc": estimates["m1_auc"] >= float(observation["auc_min"]),
        "m1_auc_ci_lower": bootstrap["auc_ci95"]["m1"][0]
        > float(observation["auc_ci_lower_min"]),
        "delta_log_loss": estimates["delta_log_loss_m0_minus_m1"]
        >= float(observation["delta_log_loss_min"]),
        "u_ref_false_trigger": u_false_trigger
        <= float(observation["control_trigger_max"]),
        "h_ref_false_trigger": h_false_trigger
        <= float(observation["control_trigger_max"]),
    }
    stage_decision = "R1_OBSERVABILITY_GO" if all(gate_values.values()) else "R1_OBSERVABILITY_NO_GO"

    data_dir = Path(config["paths"]["data"])
    analysis_dir = Path(config["paths"]["analyses"])
    oof_path = data_dir / "r1_oof_scores.jsonl"
    control_path = data_dir / "r1_control_scores.jsonl"
    bundle_path = analysis_dir / "r1_model_bundle.pt"
    report_path = analysis_dir / "r1_observation.json"
    freeze_path = data_dir / "observation_freeze.json"
    for path in (oof_path, control_path, bundle_path, report_path, freeze_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite frozen observation output: {path}")
    write_jsonl_atomic(oof_path, oof_rows)
    write_jsonl_atomic(control_path, control_rows)
    bundle = {
        "schema_version": 1,
        "status": "R1_MODELS_FROZEN",
        "analysis_commit": authenticated["head"],
        "labels_sha256": sha256_file(paths["labels"]),
        "folds_sha256": sha256_file(paths["folds"]),
        "activation_freeze_sha256": sha256_file(paths["activation"]),
        "spec": {
            "outer_folds": int(config["cohort"]["folds"]),
            "logistic_c": c_value,
            "solver": "lbfgs",
            "penalty": "l2_via_l1_ratio_zero",
            "l1_ratio": 0.0,
            "class_weight": None,
            "fit_intercept": True,
            "max_iter": 5000,
            "tolerance": 1e-10,
            "pca_components": components,
            "pca_solver": "full",
            "pca_whiten": False,
            "hop_levels": list(HOP_LEVELS),
            "nuisance": "train-zscored prompt tokens plus train-centered full hop one-hot",
            "residualization": "per-dimension train-fold OLS on intercept plus nuisance",
            "activation_standardization": "per-dimension train-fold mean and population standard deviation",
            "pca_score_standardization": False,
            "early_feature_standardization": "per-feature train-fold mean and population standard deviation",
            "state": str(config["model"]["hook_name"]),
            "position": str(config["model"]["representation_token"]),
        },
        "fold_models": frozen_models,
    }
    save_tensor_atomic(bundle_path, bundle)
    report = {
        "schema_version": 1,
        "status": stage_decision,
        "stage_decision": stage_decision,
        "sample": {
            "total": int(y.size),
            "RUF": int(y.sum()),
            "POF": int(y.size - y.sum()),
            "folds": fold_report,
        },
        "specification": bundle["spec"],
        "estimates": estimates,
        "bootstrap": bootstrap,
        "threshold": threshold,
        "routing_controls": {
            "U_REF": {
                "n": int(u_ref_mask.sum()),
                "positive": int(u_positive[u_ref_mask].sum()),
                "false_trigger_rate": u_false_trigger,
                "maximum": float(observation["control_trigger_max"]),
            },
            "H_REF": {
                "n": int(h_ref_mask.sum()),
                "positive": int(h_positive[h_ref_mask].sum()),
                "false_trigger_rate": h_false_trigger,
                "maximum": float(observation["control_trigger_max"]),
                "score_rule": "mean_of_5_outer_models_with_centered_hop_zero",
            },
        },
        "gates": gate_values,
        "non_gating": {
            "v_nat_prompt_projection_auc": estimates["v_nat_prompt_projection_auc"],
            "v_nat_prompt_projection_auc_ci95": bootstrap["auc_ci95"][
                "v_nat_prompt_projection"
            ],
            "early_online": {
                "features": "positions_1_to_8_raw_unit_v_nat_projection_and_residual_norm",
                "auc": estimates["m2_early_auc"],
                "auc_ci95": bootstrap["auc_ci95"]["m2_early"],
                "log_loss": estimates["m2_early_log_loss"],
                "delta_log_loss_m1_minus_m2": estimates[
                    "delta_log_loss_m1_minus_m2_early"
                ],
                "pre_generation_evidence": False,
            },
            "paired_k4_minus_k0": paired,
        },
        "provenance": {
            "analysis_commit": authenticated["head"],
            "analyzer": str(Path(__file__)),
            "analyzer_sha256": sha256_file(Path(__file__)),
            "config": str(config_path),
            "config_sha256": sha256_file(config_path),
            "activation_freeze": str(paths["activation"]),
            "activation_freeze_sha256": sha256_file(paths["activation"]),
            "no_repair_access": True,
        },
    }
    write_json_atomic(report_path, report)
    freeze = {
        "schema_version": 1,
        "status": "OBSERVATION_FREEZE",
        "stage_decision": stage_decision,
        "treatment_locked": True,
        "analysis_commit": authenticated["head"],
        "analyzer_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(config_path),
        "baseline_labels_sha256": sha256_file(paths["labels"]),
        "folds_sha256": sha256_file(paths["folds"]),
        "activation_freeze_sha256": sha256_file(paths["activation"]),
        "model_bundle": str(bundle_path),
        "model_bundle_sha256": sha256_file(bundle_path),
        "oof_scores": str(oof_path),
        "oof_scores_sha256": sha256_file(oof_path),
        "control_scores": str(control_path),
        "control_scores_sha256": sha256_file(control_path),
        "report": str(report_path),
        "report_sha256": sha256_file(report_path),
        "threshold": threshold,
        "gates": gate_values,
    }
    write_json_atomic(freeze_path, freeze)
    return freeze


def contract_test() -> None:
    assert abs(auc_binary(np.asarray([0, 0, 1, 1]), np.asarray([0.1, 0.2, 0.8, 0.9])) - 1.0) < EPS
    assert abs(binary_log_loss(np.asarray([0, 1]), np.asarray([0.25, 0.75])) + math.log(0.75)) < EPS
    threshold = threshold_for_sensitivity(
        np.asarray([1, 1, 1, 0]),
        np.asarray([0.9, 0.8, 0.7, 0.6]),
        2.0 / 3.0,
    )
    assert abs(threshold["threshold"] - 0.8) < EPS
    params, features = fit_nuisance(
        np.asarray([10, 20, 30, 40, 50, 60]),
        np.asarray([2, 3, 4, 2, 3, 4]),
    )
    assert features.shape == (6, 4)
    harmful = transform_nuisance(np.asarray([25, 35]), None, params, harmful=True)
    assert np.allclose(harmful[:, 1:], 0.0)
    rng = np.random.default_rng(7)
    n = 50
    labels = np.asarray([0, 1] * 25)
    hops = np.asarray([2, 3, 4, 2, 3] * 10)
    tokens = np.arange(n, dtype=np.float64) + 100
    states = rng.normal(size=(n, 24))
    early = rng.normal(size=(n, 16))
    test = np.zeros(n, dtype=bool)
    test[::5] = True
    model, predictions = fit_fold_model(
        states,
        early,
        tokens,
        hops,
        labels,
        ~test,
        test,
        0,
        1.0,
        16,
        7,
    )
    assert all(values.shape == (int(test.sum()),) for values in predictions.values())
    scored = score_m1(
        model,
        states[test],
        tokens[test],
        hops[test],
        harmful=False,
    )
    assert np.allclose(scored, predictions["m1"])
    assert sigmoid(np.asarray([-1000.0, 0.0, 1000.0])).tolist() == [0.0, 0.5, 1.0]
    print("contract-tests=9 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle9_ruf.yaml"),
    )
    parser.add_argument("--stage", choices=("observation",), default="observation")
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "ruf_observation_calibration":
        raise PermissionError("Not the approved Cycle 9 RUF protocol")
    if args.dry_run:
        authenticated = load_and_authenticate(config, args.config)
        labels = read_jsonl(authenticated["paths"]["labels"])
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "head": authenticated["head"],
                    "treatment_locked": True,
                    "cell_counts": dict(
                        sorted(Counter(str(row["cell"]) for row in labels).items())
                    ),
                },
                sort_keys=True,
            )
        )
        return 0
    result = analyze_observation(config, args.config)
    if args.print_primary:
        print(
            json.dumps(
                {
                    "stage_decision": result["stage_decision"],
                    "gates": result["gates"],
                    "threshold": result["threshold"]["threshold"],
                },
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
