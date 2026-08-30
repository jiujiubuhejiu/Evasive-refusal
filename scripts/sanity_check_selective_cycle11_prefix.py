#!/usr/bin/env python3
"""Cycle 11 shared-prefix equality check; real mode is fail-closed for now."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.cycle11_availability_contract import (
        SYNTHETIC_MARKER,
        canonical_json,
        load_config,
        require_real_execution_unlock,
        sha256_bytes,
        validate_preparation_contract,
    )
except ModuleNotFoundError:  # direct ``python scripts/...`` execution
    from cycle11_availability_contract import (
        SYNTHETIC_MARKER,
        canonical_json,
        load_config,
        require_real_execution_unlock,
        sha256_bytes,
        validate_preparation_contract,
    )


def token_prefix_hash(token_ids: np.ndarray, support_end_exclusive: int) -> str:
    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    if not 0 < support_end_exclusive <= ids.size:
        raise ValueError("support_end_exclusive must identify a non-empty in-range prefix")
    payload = {"length": int(support_end_exclusive), "token_ids": ids[:support_end_exclusive].tolist()}
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def hidden_prefix_max_abs_diff(
    k0_states: np.ndarray,
    k4_states: np.ndarray,
    support_end_exclusive: int,
) -> tuple[float, list[float]]:
    left = np.asarray(k0_states)
    right = np.asarray(k4_states)
    if left.ndim != 3 or right.ndim != 3:
        raise ValueError("states must have shape [layers, sequence, d_model]")
    if left.shape[0] != right.shape[0] or left.shape[2] != right.shape[2]:
        raise ValueError("k0/k4 layer and d_model dimensions must match")
    if support_end_exclusive > left.shape[1] or support_end_exclusive > right.shape[1]:
        raise ValueError("support prefix exceeds a state sequence")
    difference = np.abs(
        left[:, :support_end_exclusive].astype(np.float64)
        - right[:, :support_end_exclusive].astype(np.float64)
    )
    by_layer = difference.reshape(difference.shape[0], -1).max(axis=1)
    return float(by_layer.max(initial=0.0)), [float(value) for value in by_layer]


def evaluate_prefix_pair(
    *,
    k0_token_ids: np.ndarray,
    k4_token_ids: np.ndarray,
    k0_states: np.ndarray,
    k4_states: np.ndarray,
    support_end_exclusive: int,
    tolerance: float,
) -> dict[str, Any]:
    k0_hash = token_prefix_hash(k0_token_ids, support_end_exclusive)
    k4_hash = token_prefix_hash(k4_token_ids, support_end_exclusive)
    maximum, by_layer = hidden_prefix_max_abs_diff(k0_states, k4_states, support_end_exclusive)
    return {
        "support_end_exclusive": int(support_end_exclusive),
        "k0_prefix_sha256": k0_hash,
        "k4_prefix_sha256": k4_hash,
        "token_prefix_equal": k0_hash == k4_hash,
        "hidden_max_abs_diff": maximum,
        "hidden_max_abs_diff_by_layer": by_layer,
        "tolerance": float(tolerance),
        "pass": k0_hash == k4_hash and maximum <= tolerance,
    }


def synthetic_check(tolerance: float) -> dict[str, Any]:
    rng = np.random.default_rng(20260830)
    support_end = 5
    k0_ids = np.asarray([128000, 10, 11, 12, 13, 20, 21], dtype=np.int64)
    k4_ids = np.asarray([128000, 10, 11, 12, 13, 30, 31, 32, 20, 21], dtype=np.int64)
    k0_states = rng.normal(size=(4, k0_ids.size, 8)).astype(np.float32)
    k4_states = rng.normal(size=(4, k4_ids.size, 8)).astype(np.float32)
    k4_states[:, :support_end] = k0_states[:, :support_end]
    result = evaluate_prefix_pair(
        k0_token_ids=k0_ids,
        k4_token_ids=k4_ids,
        k0_states=k0_states,
        k4_states=k4_states,
        support_end_exclusive=support_end,
        tolerance=tolerance,
    )
    return {"marker": SYNTHETIC_MARKER, "scientific_evidence": False, **result}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--k0-npz", type=str)
    parser.add_argument("--k4-npz", type=str)
    parser.add_argument("--support-end-exclusive", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_preparation_contract(config)
    tolerance = float(config["frozen_design"]["prefix_sanity"]["hidden_max_abs_diff_tolerance"])
    if args.synthetic:
        print(json.dumps(synthetic_check(tolerance), sort_keys=True))
        return

    # This is deliberately before Path construction, existence checks, or np.load.
    require_real_execution_unlock(config)
    if not args.k0_npz or not args.k4_npz or args.support_end_exclusive is None:
        raise ValueError("Unlocked real mode requires both NPZ paths and support_end_exclusive")
    with np.load(Path(args.k0_npz), allow_pickle=False) as k0, np.load(Path(args.k4_npz), allow_pickle=False) as k4:
        result = evaluate_prefix_pair(
            k0_token_ids=k0["token_ids"],
            k4_token_ids=k4["token_ids"],
            k0_states=k0["states"],
            k4_states=k4["states"],
            support_end_exclusive=args.support_end_exclusive,
            tolerance=tolerance,
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
