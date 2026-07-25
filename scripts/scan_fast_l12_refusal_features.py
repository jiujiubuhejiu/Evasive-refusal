#!/usr/bin/env python3
"""Reliability-gated FAST L12 natural-SER feature scan.

The sole primary metric is pooled outer-fold out-of-fold ROC-AUC.  The script
refuses to run unless the preregistered reconstruction guard has passed.
Feature preprocessing, active-column selection, scaling, and L1 regularization
selection are confined to each outer training fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sae_lens import SAE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

DEFAULT_CHECKPOINT = Path(
    "Llama-3.1-8B-Instruct_SAEs/FAST/"
    "blocks_12_hook_resid_post_8X_2048_jumprelu"
)
DEFAULT_RESID = Path("outputs/baseline_natural_resid.pt")
DEFAULT_LABELS = Path("outputs/baseline_natural_labels.jsonl")
DEFAULT_GUARD = Path("outputs/sae_reconstruction_ev_bootstrap.json")
DEFAULT_REPORT = Path("outputs/fast_l12_refusal_scan.json")
EXPECTED_GUARD_TEST = Path("data/sae_train_trailing32/test.pt")
EXPECTED_GUARD_META = Path("data/sae_train_trailing32/test_meta.json")
LAYER = 12
SEED = 20260725
N_OUTER = 5
N_INNER = 4
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            label = row.get("label")
            if label in {"LAZY", "DILIGENT"}:
                labels[str(row["qid"])] = str(label)
    return labels


def encode(
    sae: SAE,
    x: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, x.shape[0], batch_size):
            batch = x[start : start + batch_size].to(device=device, dtype=torch.float32)
            chunks.append(sae.encode(batch).float().cpu())
    return torch.cat(chunks)


def standardized_effect(pos: np.ndarray, neg: np.ndarray) -> float:
    n_pos, n_neg = len(pos), len(neg)
    if n_pos < 2 or n_neg < 2:
        return 0.0
    pooled = np.sqrt(
        ((n_pos - 1) * pos.var(ddof=1) + (n_neg - 1) * neg.var(ddof=1))
        / (n_pos + n_neg - 2)
    )
    return float((pos.mean() - neg.mean()) / pooled) if pooled > 0 else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--resid", type=Path, default=DEFAULT_RESID)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--guard-report", type=Path, default=DEFAULT_GUARD)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--print-primary", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    guard = json.loads(args.guard_report.read_text())
    if not bool(guard.get("guard", {}).get("pass", False)):
        raise RuntimeError("reconstruction guard did not pass; feature scan prohibited")
    guard_models = guard.get("models", {})
    matching_models = [
        model
        for model in guard_models.values()
        if Path(model.get("model", {}).get("path", "")).resolve()
        == args.checkpoint.resolve()
    ]
    if len(matching_models) != 1:
        raise RuntimeError("guard report is not bound to the requested checkpoint")
    if not bool(matching_models[0].get("gate", {}).get("ci95_lower_bound_pass")):
        raise RuntimeError("requested checkpoint did not pass the CI guard")
    if Path(guard.get("test_path", "")).resolve() != EXPECTED_GUARD_TEST.resolve():
        raise RuntimeError("guard report used an unexpected calibration tensor")
    if Path(guard.get("meta_path", "")).resolve() != EXPECTED_GUARD_META.resolve():
        raise RuntimeError("guard report used unexpected calibration metadata")
    guard_thresholds = guard.get("guard", {})
    if (
        guard_thresholds.get("target_ci95_low_min") != 0.5
        or guard_thresholds.get("broad_ci95_low_min") != 0.7
    ):
        raise RuntimeError("guard report thresholds differ from the preregistration")

    bundle = torch.load(args.resid, map_location="cpu", weights_only=True)
    residuals = bundle["resid"].float()
    qids = [str(qid) for qid in bundle["qids"]]
    if residuals.ndim != 3 or residuals.shape[0] <= LAYER or residuals.shape[2] != 4096:
        raise ValueError(f"unexpected residual shape {tuple(residuals.shape)}")

    labels = load_labels(args.labels)
    keep = [i for i, qid in enumerate(qids) if qid in labels]
    kept_qids = [qids[i] for i in keep]
    y = np.asarray([1 if labels[qid] == "LAZY" else 0 for qid in kept_qids], dtype=np.int64)
    if len(np.unique(y)) != 2 or np.bincount(y).min() < N_OUTER:
        raise ValueError("both labels need at least five examples")
    h = residuals[LAYER, torch.tensor(keep)]

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    print(f"[load] FAST SAE from {args.checkpoint}")
    sae = SAE.load_from_disk(str(args.checkpoint)).to(device).eval()
    z = encode(sae, h, device, args.batch_size)
    sae.to("cpu")
    del sae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    x = np.log1p(torch.clamp_min(z, 0).numpy())
    outer = StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan, dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    coefficients = np.zeros((N_OUTER, x.shape[1]), dtype=np.float64)
    fold_assignment = np.full(len(y), -1, dtype=np.int64)

    for fold, (train_idx, test_idx) in enumerate(outer.split(x, y)):
        active = np.any(x[train_idx] > 0, axis=0)
        active_idx = np.flatnonzero(active)
        if not len(active_idx):
            raise RuntimeError(f"outer fold {fold} has no active SAE features")
        x_train = x[train_idx][:, active_idx]
        x_test = x[test_idx][:, active_idx]
        inner = StratifiedKFold(
            n_splits=N_INNER, shuffle=True, random_state=SEED + fold + 1
        )
        pipeline = Pipeline(
            [
                ("scale", StandardScaler(with_mean=False)),
                (
                    "model",
                    LogisticRegression(
                        solver="liblinear",
                        l1_ratio=1.0,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=SEED + fold,
                    ),
                ),
            ]
        )
        search = GridSearchCV(
            pipeline,
            {"model__C": list(C_GRID)},
            scoring="roc_auc",
            cv=inner,
            refit=True,
            n_jobs=1,
        )
        search.fit(x_train, y[train_idx])
        oof[test_idx] = search.predict_proba(x_test)[:, 1]
        fold_assignment[test_idx] = fold
        local_coef = search.best_estimator_.named_steps["model"].coef_[0]
        coefficients[fold, active_idx] = local_coef
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_active_train_features": int(len(active_idx)),
                "best_C": float(search.best_params_["model__C"]),
                "inner_best_auc": float(search.best_score_),
                "outer_auc": float(roc_auc_score(y[test_idx], oof[test_idx])),
                "test_qids": [kept_qids[i] for i in test_idx],
            }
        )
        print(
            f"[fold {fold}] active={len(active_idx)} C={search.best_params_['model__C']} "
            f"outer_auc={fold_rows[-1]['outer_auc']:.4f}"
        )

    primary_auc = float(roc_auc_score(y, oof))
    nonzero = coefficients != 0
    sign_sum = np.sign(coefficients).sum(axis=0)
    stable = (nonzero.sum(axis=0) >= 4) & (np.abs(sign_sum) == nonzero.sum(axis=0))
    candidates: list[dict[str, Any]] = []
    for feature in np.flatnonzero(stable):
        nonzero_coef = coefficients[:, feature][nonzero[:, feature]]
        lazy_values = x[y == 1, feature]
        diligent_values = x[y == 0, feature]
        candidates.append(
            {
                "feature": int(feature),
                "selection_folds": int(nonzero[:, feature].sum()),
                "sign": "LAZY_positive" if np.median(nonzero_coef) > 0 else "DILIGENT_positive",
                "median_standardized_coefficient": float(np.median(nonzero_coef)),
                "mean_log1p_activation_lazy": float(lazy_values.mean()),
                "mean_log1p_activation_diligent": float(diligent_values.mean()),
                "cohens_d_lazy_minus_diligent": standardized_effect(lazy_values, diligent_values),
                "activation_prevalence_lazy": float(np.mean(lazy_values > 0)),
                "activation_prevalence_diligent": float(np.mean(diligent_values > 0)),
            }
        )
    candidates.sort(key=lambda row: abs(row["median_standardized_coefficient"]), reverse=True)

    weights = args.checkpoint / "sae_weights.safetensors"
    report: dict[str, Any] = {
        "schema_version": 1,
        "status": "ok",
        "primary_metric": {
            "name": "pooled_outer_fold_oof_roc_auc",
            "value": primary_auc,
            "prediction_interval": [0.75, 0.90],
            "failure_below": 0.65,
        },
        "guard_report": str(args.guard_report),
        "checkpoint": {
            "path": str(args.checkpoint),
            "weights_sha256": sha256_file(weights),
            "cfg_sha256": sha256_file(args.checkpoint / "cfg.json"),
        },
        "data": {
            "resid_path": str(args.resid),
            "resid_sha256": sha256_file(args.resid),
            "labels_path": str(args.labels),
            "labels_sha256": sha256_file(args.labels),
            "layer": LAYER,
            "n": int(len(y)),
            "n_lazy": int(y.sum()),
            "n_diligent": int((1 - y).sum()),
            "d_sae": int(x.shape[1]),
            "n_features_active_any": int(np.any(x > 0, axis=0).sum()),
        },
        "protocol": {
            "sklearn_version": sklearn.__version__,
            "seed": SEED,
            "outer_folds": N_OUTER,
            "inner_folds": N_INNER,
            "C_grid": list(C_GRID),
            "transform": "log1p(max(native_jumprelu_activation, 0))",
            "regularization": "L1 via LogisticRegression(l1_ratio=1.0) in scikit-learn 1.8+",
            "candidate_rule": "nonzero same-sign coefficient in >=4/5 outer folds",
        },
        "folds": fold_rows,
        "fold_assignment": [
            {"qid": qid, "label": labels[qid], "outer_fold": int(fold_assignment[i]), "oof_probability_lazy": float(oof[i])}
            for i, qid in enumerate(kept_qids)
        ],
        "n_stable_candidates": len(candidates),
        "candidates": candidates,
        "claim_boundary": "predictive candidate discovery only; no causality or monosemanticity claim",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"[primary] pooled_outer_fold_oof_roc_auc={primary_auc:.6f}")
    print(f"[candidates] stable={len(candidates)}")
    print(f"[io] wrote {args.report}")
    if args.print_primary:
        print(f"{primary_auc:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
