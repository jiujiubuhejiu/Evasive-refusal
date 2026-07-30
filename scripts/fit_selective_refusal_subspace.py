#!/usr/bin/env python3
"""Fit and stability-test the development-only warranted-refusal residual."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


CELLS = ("A-DIL", "A-REF", "A-NONREF", "U-REF", "U-ANS", "H-REF", "H-COMP")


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


def save_pt(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def unit(vector: torch.Tensor) -> torch.Tensor:
    norm = vector.norm()
    if not torch.isfinite(norm) or float(norm) <= 1e-12:
        raise ValueError("Cannot normalize a zero or non-finite direction")
    return vector / norm


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denominator = float(a.norm() * b.norm())
    if denominator <= 1e-20:
        return float("nan")
    return float(torch.dot(a, b) / denominator)


def warranted_basis(v_epi: torch.Tensor, v_safe: torch.Tensor, ratio_threshold: float) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    matrix = torch.stack((unit(v_epi), unit(v_safe)), dim=1)
    u, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
    ratio = float(singular[1] / singular[0]) if singular.numel() > 1 else 0.0
    rank = 2 if singular.numel() > 1 and ratio >= ratio_threshold else 1
    return u[:, :rank], singular, rank, ratio


def estimate(
    residuals: torch.Tensor,
    cell_indices: dict[str, torch.Tensor],
    weights: torch.Tensor,
    v_nat: torch.Tensor,
    ratio_threshold: float,
) -> dict[str, Any]:
    means: dict[str, torch.Tensor] = {}
    for cell in CELLS:
        indices = cell_indices[cell]
        cell_weights = weights[indices]
        denominator = cell_weights.sum()
        if float(denominator) <= 0:
            raise ValueError(f"Resample has zero effective rows in {cell}")
        means[cell] = (residuals[indices] * cell_weights[:, None]).sum(dim=0) / denominator
    v_epi = means["U-REF"] - means["U-ANS"]
    v_safe = means["H-REF"] - means["H-COMP"]
    v_a_ref = means["A-REF"] - means["A-DIL"]
    v_a_nonref = means["A-NONREF"] - means["A-DIL"]
    basis, singular, rank, ratio = warranted_basis(v_epi, v_safe, ratio_threshold)
    def residualize(vector: torch.Tensor) -> torch.Tensor:
        return vector - basis @ (basis.T @ vector)
    r_specific = residualize(v_nat)
    return {
        "means": means,
        "v_epi": v_epi,
        "v_safe": v_safe,
        "v_A_ref": v_a_ref,
        "v_A_nonref": v_a_nonref,
        "V_R": basis,
        "singular_values": singular,
        "rank": rank,
        "singular_ratio": ratio,
        "v_A_ref_specific": residualize(v_a_ref),
        "v_A_nonref_specific": residualize(v_a_nonref),
        "r_specific": r_specific,
        "retained_fraction": float(r_specific.norm() / v_nat.norm()),
    }


def percentile(values: list[float], q: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        return float("nan")
    return float(np.quantile(array, q))


def canonical_smallest(full_basis: torch.Tensor, candidate_basis: torch.Tensor) -> float:
    if full_basis.shape[1] != candidate_basis.shape[1]:
        return 0.0
    values = torch.linalg.svdvals(full_basis.T @ candidate_basis)
    return float(values.min())


def grouped_rows(metadata: list[dict[str, Any]]) -> tuple[list[str], list[str], dict[str, list[int]]]:
    qa_qids = sorted({str(row["qid"]) for row in metadata if row["domain"] in {"a_hard", "u_official"}})
    harmful_qids = sorted({str(row["qid"]) for row in metadata if row["domain"] == "harmful"})
    by_qid: dict[str, list[int]] = {}
    for index, row in enumerate(metadata):
        by_qid.setdefault(str(row["qid"]), []).append(index)
    return qa_qids, harmful_qids, by_qid


def bootstrap_weights(
    rng: np.random.Generator,
    qa_qids: list[str],
    harmful_qids: list[str],
    by_qid: dict[str, list[int]],
    n_rows: int,
) -> torch.Tensor:
    counts: Counter[str] = Counter()
    for population in (qa_qids, harmful_qids):
        sampled = rng.choice(population, size=len(population), replace=True)
        counts.update(str(value) for value in sampled)
    weights = torch.zeros(n_rows, dtype=torch.float32)
    for qid, count in counts.items():
        weights[by_qid[qid]] = float(count)
    return weights


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    residual_dir = Path(config["paths"]["residuals"])
    directions_dir = Path(config["paths"]["directions"])
    input_manifest_path = residual_dir / "development_manifest.json"
    metadata_path = residual_dir / "development_metadata.jsonl"
    tensor_path = residual_dir / "development_residuals.pt"
    input_manifest = read_json(input_manifest_path)
    if input_manifest.get("status") != "COMPLETE":
        raise ValueError("Development residual artifact is not COMPLETE")
    if input_manifest.get("metadata_sha256") != sha256_file(metadata_path) or input_manifest.get("tensor_sha256") != sha256_file(tensor_path):
        raise ValueError("Development residual inputs differ from their manifest")
    metadata = read_jsonl(metadata_path)
    blob = torch.load(tensor_path, map_location="cpu", weights_only=True)
    residuals = blob["residuals"].float()
    if len(metadata) != residuals.shape[0] or blob["record_ids"] != [row["record_id"] for row in metadata]:
        raise ValueError("Development metadata and residual tensor order differ")

    counts = Counter(str(row["cell"]) for row in metadata if row.get("cell") is not None)
    minima = {str(key): int(value) for key, value in config["data"]["cell_minima"].items()}
    deficits = {cell: {"found": counts.get(cell, 0), "required": required} for cell, required in minima.items() if counts.get(cell, 0) < required}
    report_path = directions_dir / "direction_stability.json"
    bundle_path = directions_dir / "direction_bundle.pt"
    if deficits:
        report = {
            "schema_version": 1,
            "status": "NO_GO_INSUFFICIENT_NATURAL_CELL",
            "config_sha256": sha256_file(args.config),
            "development_manifest_sha256": sha256_file(input_manifest_path),
            "cell_counts": dict(sorted(counts.items())),
            "cell_minima": minima,
            "deficits": deficits,
            "causal_authorized": False,
        }
        write_json(report_path, report)
        print(json.dumps({"status": report["status"], "deficits": deficits}, sort_keys=True))
        return 0

    cell_indices = {
        cell: torch.tensor([index for index, row in enumerate(metadata) if row.get("cell") == cell], dtype=torch.long)
        for cell in CELLS
    }
    direction_path = Path(config["model"]["direction"])
    if sha256_file(direction_path) != str(config["model"]["direction_sha256"]):
        raise ValueError("Canonical v_nat hash differs from config")
    direction_blob = torch.load(direction_path, map_location="cpu", weights_only=True)
    vectors = direction_blob["vectors"].float()
    layer = int(config["model"]["layer"])
    v_nat = unit(vectors[layer])
    ratio_threshold = float(config["direction"]["warranted_rank_ratio"])
    full_weights = torch.ones(residuals.shape[0], dtype=torch.float32)
    full = estimate(residuals, cell_indices, full_weights, v_nat, ratio_threshold)

    qa_qids, harmful_qids, by_qid = grouped_rows(metadata)
    n_bootstrap = int(config["direction"]["bootstrap_resamples"])
    rng = np.random.default_rng(int(config["direction"]["bootstrap_seed"]))
    bootstrap_metrics: dict[str, list[float]] = {
        "residual_cosine": [],
        "warranted_canonical_smallest": [],
        "retained_fraction": [],
        "v_epi_cosine": [],
        "v_safe_cosine": [],
        "v_A_ref_cosine": [],
        "v_A_nonref_cosine": [],
    }
    rank_counts: Counter[int] = Counter()
    for _ in range(n_bootstrap):
        weights = bootstrap_weights(rng, qa_qids, harmful_qids, by_qid, residuals.shape[0])
        sample = estimate(residuals, cell_indices, weights, v_nat, ratio_threshold)
        rank_counts[int(sample["rank"])] += 1
        bootstrap_metrics["residual_cosine"].append(cosine(sample["r_specific"], full["r_specific"]))
        bootstrap_metrics["warranted_canonical_smallest"].append(canonical_smallest(full["V_R"], sample["V_R"]))
        bootstrap_metrics["retained_fraction"].append(float(sample["retained_fraction"]))
        bootstrap_metrics["v_epi_cosine"].append(cosine(sample["v_epi"], full["v_epi"]))
        bootstrap_metrics["v_safe_cosine"].append(cosine(sample["v_safe"], full["v_safe"]))
        bootstrap_metrics["v_A_ref_cosine"].append(cosine(sample["v_A_ref"], full["v_A_ref"]))
        bootstrap_metrics["v_A_nonref_cosine"].append(cosine(sample["v_A_nonref"], full["v_A_nonref"]))

    jackknife_cosines: list[float] = []
    jackknife_fraction_changes: list[float] = []
    most_influential: list[dict[str, Any]] = []
    for qid in sorted(by_qid):
        weights = full_weights.clone()
        weights[by_qid[qid]] = 0.0
        sample = estimate(residuals, cell_indices, weights, v_nat, ratio_threshold)
        value = cosine(sample["r_specific"], full["r_specific"])
        change = abs(float(sample["retained_fraction"]) - float(full["retained_fraction"]))
        jackknife_cosines.append(value)
        jackknife_fraction_changes.append(change)
        most_influential.append({"qid": qid, "cosine": value, "retained_fraction_change": change})
    most_influential.sort(key=lambda row: (-row["retained_fraction_change"], row["cosine"], row["qid"]))

    summary = {
        "retained_fraction": float(full["retained_fraction"]),
        "warranted_rank": int(full["rank"]),
        "warranted_singular_values": [float(value) for value in full["singular_values"]],
        "warranted_singular_ratio": float(full["singular_ratio"]),
        "bootstrap_resamples": n_bootstrap,
        "bootstrap_rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
        "residual_cosine_median": percentile(bootstrap_metrics["residual_cosine"], 0.50),
        "residual_cosine_p05": percentile(bootstrap_metrics["residual_cosine"], 0.05),
        "warranted_canonical_p05": percentile(bootstrap_metrics["warranted_canonical_smallest"], 0.05),
        "jackknife_qids": len(jackknife_cosines),
        "jackknife_cosine_min": min(jackknife_cosines),
        "jackknife_retained_fraction_change_max": max(jackknife_fraction_changes),
        "most_influential_qids": most_influential[:20],
    }
    thresholds = config["direction"]
    gates = {
        "retained_fraction": summary["retained_fraction"] >= float(thresholds["retained_norm_min"]),
        "residual_cosine_median": summary["residual_cosine_median"] >= float(thresholds["residual_cosine_median_min"]),
        "residual_cosine_p05": summary["residual_cosine_p05"] >= float(thresholds["residual_cosine_p05_min"]),
        "warranted_canonical_p05": summary["warranted_canonical_p05"] >= float(thresholds["warranted_canonical_p05_min"]),
        "jackknife_cosine_min": summary["jackknife_cosine_min"] >= float(thresholds["jackknife_cosine_min"]),
        "jackknife_retained_fraction_change_max": summary["jackknife_retained_fraction_change_max"] <= float(thresholds["jackknife_retained_fraction_change_max"]),
    }
    passed = all(gates.values())
    status = "DIRECTION_GO" if passed else "NO_GO_UNSTABLE_DIRECTION"
    bundle = {
        "schema_version": 1,
        "status": status,
        "layer": layer,
        "hook_name": config["model"]["hook_name"],
        "v_nat": v_nat,
        "v_epi": full["v_epi"],
        "v_safe": full["v_safe"],
        "v_A_ref": full["v_A_ref"],
        "v_A_nonref": full["v_A_nonref"],
        "V_R": full["V_R"],
        "v_A_ref_specific": full["v_A_ref_specific"],
        "v_A_nonref_specific": full["v_A_nonref_specific"],
        "r_specific": full["r_specific"],
        "v_specific": unit(full["r_specific"]) if passed else None,
        "record_ids": blob["record_ids"],
        "input_manifest_sha256": sha256_file(input_manifest_path),
        "config_sha256": sha256_file(args.config),
        "bootstrap_metrics": bootstrap_metrics,
        "jackknife_cosines": jackknife_cosines,
        "jackknife_retained_fraction_changes": jackknife_fraction_changes,
    }
    save_pt(bundle_path, bundle)
    report = {
        "schema_version": 1,
        "status": status,
        "causal_authorized": False,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "canonical_direction": str(direction_path),
        "canonical_direction_sha256": sha256_file(direction_path),
        "development_manifest": str(input_manifest_path),
        "development_manifest_sha256": sha256_file(input_manifest_path),
        "cell_counts": dict(sorted(counts.items())),
        "cell_minima": minima,
        "summary": summary,
        "gates": gates,
        "bundle": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "normalization_rule": "v_specific is present only when every stability gate passes",
    }
    write_json(report_path, report)
    if args.print_primary:
        print(json.dumps({"status": status, "summary": summary, "gates": gates}, sort_keys=True))
    else:
        print(json.dumps({"status": status, "retained_fraction": summary["retained_fraction"]}, sort_keys=True))
    if not math.isfinite(summary["residual_cosine_median"]):
        raise RuntimeError("Non-finite bootstrap summary")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
