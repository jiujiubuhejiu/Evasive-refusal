#!/usr/bin/env python3
"""Fail-closed contract shared by the preparation-only Cycle 11 scaffold.

This module contains no subject-model or project-data imports.  While the
configuration is marked ``preparation_only``, real-data entry points must call
``require_real_execution_unlock`` before resolving or opening an input path.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


SYNTHETIC_MARKER = "CYCLE11_SYNTHETIC_ONLY_NOT_SCIENTIFIC_EVIDENCE"
PROTOCOL = "question_conditioned_bridge_availability"
PRIMARY_CELLS = ("RUF", "ROBUST_CAG", "POF")
FORBIDDEN_FLAGS = (
    "allow_real_qid_access",
    "allow_cycle10_result_access",
    "allow_cycle9_cell_access",
    "allow_model_loading",
    "allow_model_forward",
    "allow_hidden_extraction",
    "allow_probe_or_lens_fit",
    "allow_layer_or_region_selection",
    "allow_real_bootstrap_or_tost",
    "allow_generation",
    "allow_judging",
    "allow_intervention",
)
UNRESOLVED_FIELDS = (
    "development_and_heldout_qid_manifest",
    "layer_localization_rule",
    "frozen_contiguous_layer_region",
    "bridge_multi_token_aggregation",
    "question_null_acceptance_margin",
    "simultaneous_inference_family",
    "bootstrap_resamples",
    "confidence_level",
    "h15_boolean_definition",
)


class PreparationOnlyError(PermissionError):
    """Raised before any real artifact can be opened."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return value


def validate_preparation_contract(config: dict[str, Any]) -> None:
    authorization = config.get("authorization", {})
    experiment = config.get("experiment", {})
    frozen = config.get("frozen_design", {})
    unresolved = config.get("unresolved_until_formal_plan", {})
    preparation = config.get("preparation", {})

    if int(experiment.get("cycle", -1)) != 11:
        raise ValueError("Cycle 11 scaffold must declare experiment.cycle=11")
    if experiment.get("protocol") != PROTOCOL:
        raise ValueError(f"Unexpected protocol: {experiment.get('protocol')!r}")
    if int(experiment.get("active_scientific_cycle", -1)) != 10:
        raise ValueError("Cycle 10 must remain the sole active scientific cycle")
    if authorization.get("mode") != "preparation_only" or authorization.get("preparation_only") is not True:
        raise ValueError("Scaffold must remain preparation_only")
    if authorization.get("real_execution_authorized") is not False:
        raise ValueError("Preparation scaffold cannot authorize real execution")
    if authorization.get("cycle11_plan_approved") is not False:
        raise ValueError("No Cycle 11 PLAN approval may be asserted during preparation")
    if authorization.get("cycle10_interpret_human_accepted") is not False:
        raise ValueError("Cycle 10 interpretation is not yet accepted")
    enabled = [name for name in FORBIDDEN_FLAGS if experiment.get(name) is not False]
    if enabled:
        raise ValueError(f"Forbidden preparation flags are not exactly false: {enabled}")
    if experiment.get("target_family") != "bridge" or frozen.get("target_family") != "bridge":
        raise ValueError("Cycle 11 preparation freezes bridge as the sole primary target family")
    if experiment.get("primary_recipient") != "final_question_content_token":
        raise ValueError("Primary recipient must be final_question_content_token")
    if frozen.get("primary_recipient") != "final_question_content_token":
        raise ValueError("Frozen design recipient mismatch")
    if frozen.get("same_context_question_null") is not True:
        raise ValueError("Same-context mismatched-question null is mandatory")
    if tuple(frozen.get("primary_cells", ())) != PRIMARY_CELLS:
        raise ValueError(f"Primary cells must be {PRIMARY_CELLS}")
    margin = frozen.get("equivalence", {}).get("standardized_margin")
    if float(margin) != 0.25:
        raise ValueError("The preparation-only standardized equivalence margin is fixed at 0.25")
    non_null = [name for name in UNRESOLVED_FIELDS if unresolved.get(name) is not None]
    if non_null:
        raise ValueError(f"Formal-PLAN-only fields were selected prematurely: {non_null}")
    if preparation.get("forbidden_real_outputs") is not True:
        raise ValueError("Real outputs must remain forbidden")
    if preparation.get("synthetic_marker") != SYNTHETIC_MARKER:
        raise ValueError("Synthetic marker mismatch")


def require_real_execution_unlock(config: dict[str, Any]) -> None:
    """Fail before callers resolve an input path or import model code."""
    validate_preparation_contract(config)
    raise PreparationOnlyError(
        "Cycle 11 real execution is not authorized: complete and accept Cycle 10 INTERPRET, "
        "then commit and approve a formal Cycle 11 PLAN before changing this contract."
    )


def assert_hash(path: Path, expected: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"Frozen artifact changed: {path}: {observed} != {expected}")
