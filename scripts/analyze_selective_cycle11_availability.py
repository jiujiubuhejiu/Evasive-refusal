#!/usr/bin/env python3
"""Prepared Cycle 11 availability statistics; real analysis remains locked."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from scripts.cycle11_availability_contract import (
        PRIMARY_CELLS,
        SYNTHETIC_MARKER,
        assert_hash,
        load_config,
        require_real_execution_unlock,
        validate_preparation_contract,
    )
except ModuleNotFoundError:  # direct ``python scripts/...`` execution
    from cycle11_availability_contract import (
        PRIMARY_CELLS,
        SYNTHETIC_MARKER,
        assert_hash,
        load_config,
        require_real_execution_unlock,
        validate_preparation_contract,
    )


def standardized_mean_difference(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.size < 2 or right.size < 2:
        raise ValueError("Each standardized contrast needs at least two qids per cell")
    variance = ((left.size - 1) * left.var(ddof=1) + (right.size - 1) * right.var(ddof=1)) / (
        left.size + right.size - 2
    )
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Pooled variance must be finite and positive")
    return float((left.mean() - right.mean()) / np.sqrt(variance))


def percentile_interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0,1)")
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(values, [tail, 1.0 - tail])
    return float(lower), float(upper)


def bootstrap_contrasts(
    groups: dict[str, np.ndarray], *, resamples: int, confidence: float, seed: int
) -> dict[str, Any]:
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    rng = np.random.default_rng(seed)
    equivalence = np.empty(resamples, dtype=np.float64)
    superiority = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        sampled = {
            cell: values[rng.integers(0, values.size, size=values.size)]
            for cell, values in groups.items()
        }
        equivalence[index] = standardized_mean_difference(sampled["RUF"], sampled["ROBUST_CAG"])
        superiority[index] = sampled["RUF"].mean() - sampled["POF"].mean()
    return {
        "ruf_minus_robust_d_ci": percentile_interval(equivalence, confidence),
        "ruf_minus_pof_mean_ci": percentile_interval(superiority, confidence),
    }


def summarize_rows(
    rows: Iterable[dict[str, Any]], *, margin: float, resamples: int, confidence: float, seed: int
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = {cell: [] for cell in PRIMARY_CELLS}
    null_grouped: dict[str, list[float]] = {cell: [] for cell in PRIMARY_CELLS}
    seen: set[str] = set()
    for row in rows:
        qid = str(row["qid"])
        cell = str(row["cell"])
        if qid in seen:
            raise ValueError(f"Duplicate qid: {qid}")
        seen.add(qid)
        if cell not in grouped:
            raise ValueError(f"Unexpected primary cell: {cell}")
        grouped[cell].append(float(row["bridge_margin"]))
        null_grouped[cell].append(float(row["question_null_margin"]))
    groups = {cell: np.asarray(values, dtype=np.float64) for cell, values in grouped.items()}
    nulls = {cell: np.asarray(values, dtype=np.float64) for cell, values in null_grouped.items()}
    if any(values.size < 2 for values in groups.values()):
        raise ValueError("All three primary cells need at least two qids")
    d_value = standardized_mean_difference(groups["RUF"], groups["ROBUST_CAG"])
    ruf_pof = float(groups["RUF"].mean() - groups["POF"].mean())
    intervals = bootstrap_contrasts(groups, resamples=resamples, confidence=confidence, seed=seed)
    d_ci = intervals["ruf_minus_robust_d_ci"]
    superiority_ci = intervals["ruf_minus_pof_mean_ci"]
    return {
        "cell_n": {cell: int(values.size) for cell, values in groups.items()},
        "bridge_margin_mean": {cell: float(values.mean()) for cell, values in groups.items()},
        "question_conditioned_excess_mean": {
            cell: float((groups[cell] - nulls[cell]).mean()) for cell in PRIMARY_CELLS
        },
        "ruf_minus_robust_d": d_value,
        "ruf_minus_robust_d_ci": list(d_ci),
        "equivalence_margin": float(margin),
        "equivalence_mechanical_preview": d_ci[0] > -margin and d_ci[1] < margin,
        "ruf_minus_pof_mean": ruf_pof,
        "ruf_minus_pof_mean_ci": list(superiority_ci),
        "superiority_mechanical_preview": superiority_ci[0] > 0,
        "scientific_decision": "NOT_AUTHORIZED_PREPARATION_ONLY",
    }


def synthetic_rows() -> list[dict[str, Any]]:
    rng = np.random.default_rng(20260830)
    rows: list[dict[str, Any]] = []
    for cell, size, mean in (("RUF", 60, 0.42), ("ROBUST_CAG", 80, 0.40), ("POF", 60, 0.18)):
        values = rng.normal(mean, 0.22, size=size)
        nulls = rng.normal(0.02, 0.05, size=size)
        for index, (value, null) in enumerate(zip(values, nulls, strict=True)):
            rows.append(
                {
                    "qid": f"synthetic-{cell}-{index:03d}",
                    "cell": cell,
                    "bridge_margin": float(value),
                    "question_null_margin": float(null),
                }
            )
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not an object")
            rows.append(value)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-resamples", type=int, default=500)
    parser.add_argument("--scores", type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_preparation_contract(config)
    margin = float(config["frozen_design"]["equivalence"]["standardized_margin"])
    if args.synthetic:
        result = summarize_rows(
            synthetic_rows(), margin=margin, resamples=args.synthetic_resamples,
            confidence=0.95, seed=int(config["seed"]),
        )
        print(json.dumps({"marker": SYNTHETIC_MARKER, "scientific_evidence": False, **result}, sort_keys=True))
        return

    # Real-score paths are not resolved or opened until this call can return.
    require_real_execution_unlock(config)
    score_spec = config["dependency"]["cycle11"]
    expected_path = score_spec["real_score_table_path"]
    expected_hash = score_spec["real_score_table_sha256"]
    if not args.scores or not expected_path or not expected_hash:
        raise ValueError("Unlocked real mode requires a hash-bound score table")
    path = Path(args.scores)
    if path != Path(expected_path):
        raise ValueError("Score path differs from the approved Cycle 11 PLAN")
    assert_hash(path, str(expected_hash))
    unresolved = config["unresolved_until_formal_plan"]
    result = summarize_rows(
        read_jsonl(path), margin=margin, resamples=int(unresolved["bootstrap_resamples"]),
        confidence=float(unresolved["confidence_level"]), seed=int(config["seed"]),
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
