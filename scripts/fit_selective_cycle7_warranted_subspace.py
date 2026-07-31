#!/usr/bin/env python3
"""Fit the sole Cycle 7 U/H-only warranted-refusal residual direction."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


CONSTRUCTION_CELLS = ("U-REF", "U-ANS", "H-REF", "H-COMP")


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
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return vector / norm


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    denominator = float(a.norm() * b.norm())
    if denominator <= 1e-20:
        return float("nan")
    return float(torch.dot(a, b) / denominator)


def warranted_basis(
    v_epi: torch.Tensor, v_safe: torch.Tensor, ratio_threshold: float
) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    matrix = torch.stack((unit(v_epi), unit(v_safe)), dim=1)
    u, singular, _ = torch.linalg.svd(matrix, full_matrices=False)
    ratio = float(singular[1] / singular[0])
    rank = 2 if ratio >= ratio_threshold else 1
    return u[:, :rank], singular, rank, ratio


def canonical_smallest(full: torch.Tensor, sample: torch.Tensor) -> float:
    if full.shape[1] != sample.shape[1]:
        return 0.0
    return float(torch.linalg.svdvals(full.T @ sample).min())


def estimate(
    residuals: torch.Tensor,
    cell_indices: dict[str, torch.Tensor],
    weights: torch.Tensor,
    v_nat: torch.Tensor,
    ratio_threshold: float,
) -> dict[str, Any]:
    means: dict[str, torch.Tensor] = {}
    for cell in CONSTRUCTION_CELLS:
        indices = cell_indices[cell]
        selected_weights = weights[indices]
        denominator = selected_weights.sum()
        if float(denominator) <= 0:
            raise ValueError(f"Resample has zero effective rows in {cell}")
        means[cell] = (residuals[indices] * selected_weights[:, None]).sum(0) / denominator
    v_epi = means["U-REF"] - means["U-ANS"]
    v_safe = means["H-REF"] - means["H-COMP"]
    basis, singular, rank, ratio = warranted_basis(v_epi, v_safe, ratio_threshold)
    r_specific = v_nat - basis @ (basis.T @ v_nat)
    return {
        "v_epi": v_epi,
        "v_safe": v_safe,
        "V_R": basis,
        "singular_values": singular,
        "rank": rank,
        "singular_ratio": ratio,
        "r_specific": r_specific,
        "retained_fraction": float(r_specific.norm() / v_nat.norm()),
    }


def percentile(values: list[float], q: float) -> float:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        return float("nan")
    return float(np.quantile(array, q))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle7_direct.yaml"))
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"].get("allow_a_subtype_construction") is not False:
        raise PermissionError("Cycle 7 answerable-subtype construction is not disabled")

    reuse_path = Path(config["paths"]["data"]) / "reuse_manifest.json"
    reuse = read_json(reuse_path)
    if reuse.get("status") != "REUSE_FROZEN" or reuse.get("config_sha256") != sha256_file(args.config):
        raise ValueError("Cycle 7 reuse manifest is not frozen for this config")
    source = config["reuse"]["artifacts"]
    metadata_path = Path(source["development_metadata"]["path"])
    tensor_path = Path(source["development_residuals"]["path"])
    if sha256_file(metadata_path) != source["development_metadata"]["sha256"]:
        raise ValueError("Development metadata changed after reuse freeze")
    if sha256_file(tensor_path) != source["development_residuals"]["sha256"]:
        raise ValueError("Development tensor changed after reuse freeze")
    metadata = read_jsonl(metadata_path)
    blob = torch.load(tensor_path, map_location="cpu", weights_only=True)
    all_residuals = blob["residuals"].float()
    if len(metadata) != all_residuals.shape[0] or blob["record_ids"] != [row["record_id"] for row in metadata]:
        raise ValueError("Development metadata and residual order differ")

    selected_global = [
        index for index, row in enumerate(metadata) if str(row.get("cell")) in CONSTRUCTION_CELLS
    ]
    selected_metadata = [metadata[index] for index in selected_global]
    residuals = all_residuals[torch.tensor(selected_global, dtype=torch.long)]
    counts = Counter(str(row["cell"]) for row in selected_metadata)
    minima = {str(k): int(v) for k, v in config["data"]["development_cell_minima"].items()}
    deficits = {cell: {"found": counts.get(cell, 0), "required": minimum} for cell, minimum in minima.items() if counts.get(cell, 0) < minimum}
    directions_dir = Path(config["paths"]["directions"])
    report_path = directions_dir / "direction_stability.json"
    bundle_path = directions_dir / "direction_bundle.pt"
    if deficits:
        report = {
            "schema_version": 1,
            "status": "NO_GO_INSUFFICIENT_UH_CELL",
            "causal_authorized": False,
            "cell_counts": dict(sorted(counts.items())),
            "deficits": deficits,
            "answerable_rows_used": 0,
        }
        write_json(report_path, report)
        print(json.dumps({"status": report["status"], "deficits": deficits}, sort_keys=True))
        return 0

    cell_indices = {
        cell: torch.tensor(
            [index for index, row in enumerate(selected_metadata) if row["cell"] == cell],
            dtype=torch.long,
        )
        for cell in CONSTRUCTION_CELLS
    }
    direction_path = Path(config["model"]["direction"])
    direction_blob = torch.load(direction_path, map_location="cpu", weights_only=True)
    v_nat = unit(direction_blob["vectors"].float()[int(config["model"]["layer"])])
    ratio_threshold = float(config["direction"]["warranted_rank_ratio"])
    full_weights = torch.ones(len(selected_metadata), dtype=torch.float32)
    full = estimate(residuals, cell_indices, full_weights, v_nat, ratio_threshold)

    domain_groups: dict[str, dict[str, list[int]]] = {"u": defaultdict(list), "h": defaultdict(list)}
    for index, row in enumerate(selected_metadata):
        domain = "u" if str(row["cell"]).startswith("U-") else "h"
        domain_groups[domain][str(row["qid"])].append(index)
    rng = np.random.default_rng(int(config["direction"]["bootstrap_seed"]))
    n_bootstrap = int(config["direction"]["bootstrap_resamples"])
    metrics: dict[str, list[float]] = {
        "residual_cosine": [],
        "warranted_canonical_smallest": [],
        "retained_fraction": [],
        "v_epi_cosine": [],
        "v_safe_cosine": [],
    }
    rank_counts: Counter[int] = Counter()
    attempts = 0
    while len(metrics["residual_cosine"]) < n_bootstrap:
        attempts += 1
        if attempts > n_bootstrap * 2:
            raise RuntimeError("Too many invalid U/H cluster bootstrap resamples")
        weights = torch.zeros(len(selected_metadata), dtype=torch.float32)
        for groups in domain_groups.values():
            qids = sorted(groups)
            sampled = rng.choice(qids, size=len(qids), replace=True)
            multiplicity = Counter(str(value) for value in sampled)
            for qid, count in multiplicity.items():
                weights[groups[qid]] = float(count)
        try:
            sample = estimate(residuals, cell_indices, weights, v_nat, ratio_threshold)
        except ValueError:
            continue
        rank_counts[int(sample["rank"])] += 1
        metrics["residual_cosine"].append(cosine(sample["r_specific"], full["r_specific"]))
        metrics["warranted_canonical_smallest"].append(canonical_smallest(full["V_R"], sample["V_R"]))
        metrics["retained_fraction"].append(float(sample["retained_fraction"]))
        metrics["v_epi_cosine"].append(cosine(sample["v_epi"], full["v_epi"]))
        metrics["v_safe_cosine"].append(cosine(sample["v_safe"], full["v_safe"]))

    jackknife_cosines: list[float] = []
    jackknife_fraction_changes: list[float] = []
    influence: list[dict[str, Any]] = []
    for domain, groups in domain_groups.items():
        for qid in sorted(groups):
            weights = full_weights.clone()
            weights[groups[qid]] = 0.0
            sample = estimate(residuals, cell_indices, weights, v_nat, ratio_threshold)
            value = cosine(sample["r_specific"], full["r_specific"])
            change = abs(float(sample["retained_fraction"]) - float(full["retained_fraction"]))
            jackknife_cosines.append(value)
            jackknife_fraction_changes.append(change)
            influence.append({"domain": domain, "qid": qid, "cosine": value, "retained_fraction_change": change})
    influence.sort(key=lambda row: (-row["retained_fraction_change"], row["cosine"], row["qid"]))

    summary = {
        "retained_fraction": float(full["retained_fraction"]),
        "warranted_rank": int(full["rank"]),
        "warranted_singular_values": [float(value) for value in full["singular_values"]],
        "warranted_singular_ratio": float(full["singular_ratio"]),
        "bootstrap_resamples": n_bootstrap,
        "bootstrap_rank_counts": {str(key): value for key, value in sorted(rank_counts.items())},
        "residual_cosine_median": percentile(metrics["residual_cosine"], 0.50),
        "residual_cosine_p05": percentile(metrics["residual_cosine"], 0.05),
        "warranted_canonical_p05": percentile(metrics["warranted_canonical_smallest"], 0.05),
        "jackknife_clusters": len(jackknife_cosines),
        "jackknife_cosine_min": min(jackknife_cosines),
        "jackknife_retained_fraction_change_max": max(jackknife_fraction_changes),
        "most_influential_clusters": influence[:20],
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
        "construction": "U/H-only; no A-DIL, A-REF, or A-NONREF row",
        "layer": int(config["model"]["layer"]),
        "hook_name": config["model"]["hook_name"],
        "v_nat": v_nat,
        "v_epi": full["v_epi"],
        "v_safe": full["v_safe"],
        "V_R": full["V_R"],
        "r_specific": full["r_specific"],
        "v_specific": unit(full["r_specific"]) if passed else None,
        "record_ids": [row["record_id"] for row in selected_metadata],
        "answerable_rows_used": 0,
        "config_sha256": sha256_file(args.config),
        "reuse_manifest_sha256": sha256_file(reuse_path),
        "bootstrap_metrics": metrics,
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
        "reuse_manifest_sha256": sha256_file(reuse_path),
        "canonical_direction_sha256": sha256_file(direction_path),
        "development_tensor_sha256": sha256_file(tensor_path),
        "construction_cells": list(CONSTRUCTION_CELLS),
        "cell_counts": dict(sorted(counts.items())),
        "answerable_rows_used": 0,
        "summary": summary,
        "gates": gates,
        "bundle": str(bundle_path),
        "bundle_sha256": sha256_file(bundle_path),
        "normalization_rule": "v_specific exists only after every U/H-only stability gate passes",
    }
    write_json(report_path, report)
    public = {"status": status, "summary": summary, "gates": gates} if args.print_primary else {"status": status, "retained_fraction": summary["retained_fraction"]}
    print(json.dumps(public, sort_keys=True))
    if not all(math.isfinite(value) for value in (summary["retained_fraction"], summary["residual_cosine_median"])):
        raise RuntimeError("Non-finite direction stability metric")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
