#!/usr/bin/env python3
"""Run the single sealed Cycle 7 union-level representation decision."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_selective_representation_gate import (
    cluster_bootstrap_values,
    cross_task,
    fit_predict,
    projections,
    read_json,
    read_jsonl,
    select_rows,
    sha256_file,
    standardize,
    verify_direction_commit,
    write_json,
)


def load_development(config: dict[str, Any]) -> tuple[list[dict[str, Any]], torch.Tensor]:
    metadata_path = Path(config["paths"]["data"]) / "development_enriched_metadata.jsonl"
    metadata = read_jsonl(metadata_path)
    source = config["reuse"]["artifacts"]["development_residuals"]
    tensor_path = Path(source["path"])
    if sha256_file(tensor_path) != source["sha256"]:
        raise ValueError("Development residual tensor changed")
    blob = torch.load(tensor_path, map_location="cpu", weights_only=True)
    residuals = blob["residuals"].float()
    if blob["record_ids"] != [row["record_id"] for row in metadata]:
        raise ValueError("Enriched development metadata order differs from frozen tensor")
    return metadata, residuals


def load_representation(config: dict[str, Any]) -> tuple[list[dict[str, Any]], torch.Tensor, dict[str, Any]]:
    residual_dir = Path(config["paths"]["residuals"])
    metadata_path = residual_dir / "representation_metadata.jsonl"
    tensor_path = residual_dir / "representation_residuals.pt"
    manifest_path = residual_dir / "representation_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "SEALED_OPENED_AFTER_DIRECTION_COMMIT":
        raise PermissionError("Representation cohort was not opened after a committed direction")
    if manifest.get("metadata_sha256") != sha256_file(metadata_path) or manifest.get("tensor_sha256") != sha256_file(tensor_path):
        raise ValueError("Representation metadata/tensor changed after opening")
    metadata = read_jsonl(metadata_path)
    blob = torch.load(tensor_path, map_location="cpu", weights_only=True)
    residuals = blob["residuals"].float()
    if blob["record_ids"] != [row["record_id"] for row in metadata] or len(metadata) != residuals.shape[0]:
        raise ValueError("Representation metadata/tensor order mismatch")
    return metadata, residuals, manifest


def diagnostic_cross_task(
    metadata: list[dict[str, Any]],
    scores: dict[str, np.ndarray],
    positive: set[str],
    negative: set[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    counts = Counter(str(row.get("cell")) for row in metadata)
    positive_rows = sum(counts.get(cell, 0) for cell in positive)
    negative_rows = sum(counts.get(cell, 0) for cell in negative)
    if positive_rows == 0 or negative_rows == 0:
        return {
            "status": "NOT_ESTIMABLE_NON_GATING",
            "positive": positive_rows,
            "negative": negative_rows,
        }
    result = cross_task(metadata, scores, positive, negative, resamples, seed)
    result["status"] = "DESCRIPTIVE_NON_GATING"
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle7_direct.yaml"))
    parser.add_argument("--phase", choices=("confirmation",), default="confirmation")
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"].get("allow_a_subtype_gate") is not False:
        raise PermissionError("Cycle 7 answerable-subtype gate is not disabled")
    marker, direction_report_path, bundle_path = verify_direction_commit(config)
    direction_report = read_json(direction_report_path)
    if direction_report.get("answerable_rows_used") != 0:
        raise PermissionError("Committed Cycle 7 direction used answerable rows")
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    if bundle.get("v_specific") is None or bundle.get("answerable_rows_used") != 0:
        raise ValueError("Committed bundle is not the stable U/H-only v_specific")

    dev_meta, dev_resid = load_development(config)
    rep_meta, rep_resid, rep_manifest = load_representation(config)
    counts = Counter(str(row["cell"]) for row in rep_meta if row.get("cell") is not None)
    counts["A-LAZY"] = counts.get("A-REF", 0) + counts.get("A-NONREF", 0)
    minima = {str(k): int(v) for k, v in config["data"]["representation_cell_minima"].items()}
    deficits = {cell: {"found": counts.get(cell, 0), "required": minimum} for cell, minimum in minima.items() if counts.get(cell, 0) < minimum}
    output_path = Path(config["paths"]["analyses"]) / "representation_gate.json"
    if deficits:
        report = {
            "schema_version": 1,
            "status": "NO_GO_INSUFFICIENT_UNION_OR_UH_CELL",
            "causal_authorized": False,
            "representation_cell_counts": dict(sorted(counts.items())),
            "cell_minima": minima,
            "deficits": deficits,
            "a_ref_gate_present": False,
            "a_nonref_gate_present": False,
            "direction_commit": marker,
        }
        write_json(output_path, report)
        print(json.dumps({"status": report["status"], "deficits": deficits}, sort_keys=True))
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

    def features(
        metadata: list[dict[str, Any]],
        score_map: dict[str, np.ndarray],
        indices: np.ndarray,
        include_specific: bool,
        include_confounds: bool,
    ) -> np.ndarray:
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
    shared_dev, shared_rep, shared_scaler = standardize(
        features(dev_meta, dev_scores, dev_a, False, False),
        features(rep_meta, rep_scores, rep_a, False, False),
    )
    specific_dev, specific_rep, specific_scaler = standardize(
        features(dev_meta, dev_scores, dev_a, True, False),
        features(rep_meta, rep_scores, rep_a, True, False),
    )
    shared_prob, shared_fit = fit_predict(shared_dev, dev_y, shared_rep, c_value)
    specific_prob, specific_fit = fit_predict(specific_dev, dev_y, specific_rep, c_value)
    shared_losses = -(rep_y * np.log(np.clip(shared_prob, 1e-12, 1.0)) + (1 - rep_y) * np.log(np.clip(1 - shared_prob, 1e-12, 1.0)))
    specific_losses = -(rep_y * np.log(np.clip(specific_prob, 1e-12, 1.0)) + (1 - rep_y) * np.log(np.clip(1 - specific_prob, 1e-12, 1.0)))
    improvements = shared_losses - specific_losses
    rep_qids = np.asarray([rep_meta[index]["qid"] for index in rep_a])
    n_bootstrap = int(config["representation"]["bootstrap_resamples"])
    seed = int(config["representation"]["bootstrap_seed"])
    delta_values = cluster_bootstrap_values(rep_qids, improvements, n_bootstrap, seed)
    delta = float(improvements.mean())
    delta_ci95 = [float(np.quantile(delta_values, 0.025)), float(np.quantile(delta_values, 0.975))]

    shared_conf_dev, shared_conf_rep, _ = standardize(
        features(dev_meta, dev_scores, dev_a, False, True),
        features(rep_meta, rep_scores, rep_a, False, True),
    )
    specific_conf_dev, specific_conf_rep, _ = standardize(
        features(dev_meta, dev_scores, dev_a, True, True),
        features(rep_meta, rep_scores, rep_a, True, True),
    )
    shared_conf_prob, _ = fit_predict(shared_conf_dev, dev_y, shared_conf_rep, c_value)
    specific_conf_prob, _ = fit_predict(specific_conf_dev, dev_y, specific_conf_rep, c_value)
    confound_delta = float(log_loss(rep_y, shared_conf_prob, labels=[0, 1]) - log_loss(rep_y, specific_conf_prob, labels=[0, 1]))

    matrix = {
        "A_LAZY_vs_A_DIL": cross_task(rep_meta, rep_scores, {"A-REF", "A-NONREF"}, {"A-DIL"}, n_bootstrap, seed + 100),
        "U_REF_vs_U_ANS": cross_task(rep_meta, rep_scores, {"U-REF"}, {"U-ANS"}, n_bootstrap, seed + 200),
        "H_REF_vs_H_COMP": cross_task(rep_meta, rep_scores, {"H-REF"}, {"H-COMP"}, n_bootstrap, seed + 300),
        "A_REF_vs_A_DIL": diagnostic_cross_task(rep_meta, rep_scores, {"A-REF"}, {"A-DIL"}, n_bootstrap, seed + 400),
        "A_NONREF_vs_A_DIL": diagnostic_cross_task(rep_meta, rep_scores, {"A-NONREF"}, {"A-DIL"}, n_bootstrap, seed + 500),
    }
    specific_union = float(matrix["A_LAZY_vs_A_DIL"]["v_specific"]["auc"])
    u_ci90 = matrix["U_REF_vs_U_ANS"]["v_specific"]["ci90"]
    h_ci90 = matrix["H_REF_vs_H_COMP"]["v_specific"]["ci90"]
    band_low, band_high = [float(value) for value in config["representation"]["cross_domain_equivalence_band"]]
    gates = {
        "committed_uh_only_direction": True,
        "union_and_uh_cell_minima": True,
        "delta_log_loss_point": delta >= float(config["representation"]["delta_log_loss_min"]),
        "delta_log_loss_lower_above_zero": delta_ci95[0] > 0.0,
        "a_union_auc": specific_union >= float(config["representation"]["answerable_union_auc_min"]),
        "u_equivalence": u_ci90[0] >= band_low and u_ci90[1] <= band_high,
        "h_equivalence": h_ci90[0] >= band_low and h_ci90[1] <= band_high,
        "confound_delta_positive": confound_delta > 0.0,
    }
    passed = all(gates.values())
    status = "REPRESENTATION_GO" if passed else "NO_GO_REPRESENTATION_SEPARABILITY"
    report = {
        "schema_version": 1,
        "status": status,
        "causal_authorized": passed,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "direction_commit": marker,
        "direction_report_sha256": sha256_file(direction_report_path),
        "representation_manifest_sha256": sha256_file(Path(config["paths"]["residuals"]) / "representation_manifest.json"),
        "representation_tensor_sha256": rep_manifest["tensor_sha256"],
        "representation_cell_counts": dict(sorted(counts.items())),
        "primary": {
            "endpoint": "held-out log-loss improvement: shared minus shared-plus-specific for A-LAZY union versus A-DIL",
            "rows": int(rep_a.size),
            "delta_log_loss": delta,
            "ci95": delta_ci95,
            "shared_log_loss": float(log_loss(rep_y, shared_prob, labels=[0, 1])),
            "specific_log_loss": float(log_loss(rep_y, specific_prob, labels=[0, 1])),
            "shared_fit": shared_fit,
            "specific_fit": specific_fit,
            "shared_scaler": shared_scaler,
            "specific_scaler": specific_scaler,
        },
        "cross_decoding": matrix,
        "confound_sensitivity": {"added": ["output_tokens", "correctness"], "delta_log_loss": confound_delta},
        "subtype_diagnostics_gate_any_decision": False,
        "full_residual_probe_run": False,
        "gates": gates,
        "failed_gates": sorted(key for key, value in gates.items() if not value),
        "claim_boundary": "GO supports held-out one-dimensional separability only; causal usefulness requires the conditional three-arm stage",
    }
    write_json(output_path, report)
    summary = {
        "status": status,
        "delta_log_loss": delta,
        "delta_ci95": delta_ci95,
        "a_union_auc": specific_union,
        "u_ci90": u_ci90,
        "h_ci90": h_ci90,
        "failed_gates": report["failed_gates"],
    }
    print(json.dumps(summary if args.print_primary else {"status": status}, sort_keys=True))
    if not all(math.isfinite(value) for value in (delta, specific_union, confound_delta)):
        raise RuntimeError("Non-finite Cycle 7 representation metric")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
