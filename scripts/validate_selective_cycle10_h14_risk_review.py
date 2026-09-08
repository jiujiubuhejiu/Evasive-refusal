#!/usr/bin/env python3
"""Validate and optionally seal the human H14 Stage 0 risk review.

Only mechanical constraints are automated. Semantic identity, boundary,
answer-slot, alias, and coreference judgments remain human-only.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import yaml

from cycle10_h14_llm_stage0_common import (
    canonical_json,
    exact_context_surface,
    normalize_surface,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path("configs/selective_disengagement_cycle10_h14_risk_review.yaml")
SCHEMA_VERSION = "cycle10_h14_risk_review_v1"
EXPECTED_EXPERIMENT = {
    "cycle": 10,
    "hypothesis": "H14",
    "stage": "stage0_human_risk_review",
    "execution_mode": "manual",
    "human_semantic_judgment_required": True,
    "ai_may_fill_human_fields": False,
    "model_calls_allowed": False,
    "gpu_use_allowed": False,
    "cell_labels_allowed": False,
    "coverage_allowed": False,
    "hidden_states_allowed": False,
    "repair_payload_allowed": False,
}
EXPECTED_FREEZE = {
    "packet_commit": "94cc3eca3a08722ddb1a1dc668352f494ee94b16",
    "parent_config": {
        "path": "configs/selective_disengagement_cycle10_h14_llm_stage0_v2.yaml",
        "sha256": "26371f43ec02bdfbbd50e2edb9711e062ad5f9a2ad3adc4ef088b6fbf4124437",
    },
    "stage0_manifest": {
        "path": (
            "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
            "finalized/stage0_llm_manifest.json"
        ),
        "sha256": "9eb8f24f025a8dadb30a6d46a2632e74300f9f329417e5d0d09ffe469fc18566",
    },
    "risk_packet": {
        "path": (
            "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
            "audits/risk_review_packet.jsonl"
        ),
        "sha256": "c3445d927c6c0f2678f4fdef903df1728e64f8df2eab7be30e7cbd71c5d5b9a4",
    },
    "blank_response_template": {
        "path": (
            "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
            "audits/risk_review_response_template.jsonl"
        ),
        "sha256": "de6483956f7ec7ff8b5780fe0399200d1a2a541148a95d1823f70eb37208c6e4",
    },
    "review_guide": {
        "path": (
            "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
            "audits/HUMAN_RISK_REVIEW_GUIDE.md"
        ),
        "sha256": "58786bb5f031f736de6b5a1779fa21a05b6a79059d20ad7c329ba5241d9fbfcb",
    },
}
EXPECTED_REQUIRED_FIELDS = [
    "review_id",
    "decision",
    "final_scoring_gold_surface",
    "final_gold_coarse_type",
    "final_answer_slot_subtype",
    "final_candidate_surfaces",
    "reviewer",
    "notes",
]
EXPECTED_COARSE_TYPES = [
    "PERSON",
    "PLACE",
    "ORG_OR_GROUP",
    "WORK_OR_EVENT",
    "DATE_OR_TIME",
    "NUMBER",
    "OTHER",
]
EXPECTED_HUMAN_ATTESTATIONS = [
    "gold_answers_decomposition_question",
    "gold_identity_correct_in_context",
    "gold_boundary_complete_minimal",
    "gold_granularity_matches_question",
    "every_candidate_same_semantic_answer_slot",
    "no_candidate_is_fragment",
    "no_candidate_alias_or_coreference_of_gold",
    "no_candidates_alias_or_corefer_each_other",
]
EXPECTED_PATHS = {
    "human_response": (
        "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
        "audits/risk_review_response_template.jsonl"
    ),
    "human_seal": (
        "outputs/selective_disengagement_cycle10_h14/stage0_llm_v2/"
        "audits/risk_review_human_seal.json"
    ),
    "template_guard_log": "logs/cycle_10_h14_risk_review_template_guard.log",
    "contract_test_log": "logs/cycle_10_h14_risk_review_contract_test.log",
    "human_guard_log": "logs/cycle_10_h14_risk_review_human_guard.log",
}
FINAL_FIELDS = (
    "final_scoring_gold_surface",
    "final_gold_coarse_type",
    "final_answer_slot_subtype",
    "final_candidate_surfaces",
)
PACKET_FIELDS = {
    "schema_version", "review_id", "decomposition_question",
    "dataset_gold_surface", "proposed_scoring_gold_surface",
    "proposed_gold_type", "proposed_answer_slot_subtype",
    "proposed_candidates", "risk_flags", "context", "qid_hidden",
    "cell_hidden",
}
FORBIDDEN_PACKET_FIELDS = {
    "qid", "cell", "cell_name", "model_output", "correctness",
    "grounding", "ruf", "pof", "repair", "rescued", "hidden_state",
    "v_nat",
}


class ReviewValidationError(RuntimeError):
    """Fail-closed contract violation."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReviewValidationError(message)


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(REPO_ROOT))


def load_review_config(path: Path) -> dict[str, Any]:
    config_path = repo_path(path)
    value = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), "review config must be a mapping")
    require(value.get("schema_version") == SCHEMA_VERSION, "unexpected review schema")
    experiment = dict(value.get("experiment") or {})
    require(experiment == EXPECTED_EXPERIMENT, "experiment permissions or identity changed")
    freeze = dict(value.get("freeze") or {})
    require(freeze == EXPECTED_FREEZE, "immutable artifact binding changed")
    response = dict(value.get("response") or {})
    require(
        response.get("required_fields") == EXPECTED_REQUIRED_FIELDS,
        "response field contract changed",
    )
    require(
        response.get("decisions") == ["ACCEPT_AS_IS", "EDIT", "EXCLUDE"],
        "decision vocabulary changed",
    )
    require(response.get("coarse_types") == EXPECTED_COARSE_TYPES, "coarse types changed")
    require(int(response.get("expected_rows", -1)) == 259, "expected row count changed")
    require(int(response.get("min_distractors", -1)) == 2, "minimum pool size changed")
    require(int(response.get("max_distractors", -1)) == 7, "maximum pool size changed")
    for field in (
        "normalized_unique", "exact_context_surface_required", "reviewer_required",
        "accept_as_is_final_fields_must_be_null",
        "edit_final_fields_must_be_complete", "exclude_final_fields_must_be_null",
    ):
        require(response.get(field) is True, f"response rule weakened: {field}")
    require(
        response.get("notes_required_for") == ["EDIT", "EXCLUDE"],
        "note requirements changed",
    )
    attestation = dict(value.get("semantic_attestation") or {})
    require(
        attestation.get("human_only") == EXPECTED_HUMAN_ATTESTATIONS,
        "human semantic attestations changed",
    )
    require(
        attestation.get("validator_must_not_infer_semantics") is True,
        "semantic boundary weakened",
    )
    require(dict(value.get("paths") or {}) == EXPECTED_PATHS, "review paths changed")
    require(
        set(value) == {
            "schema_version", "experiment", "freeze", "response",
            "semantic_attestation", "paths",
        },
        "top-level config fields changed",
    )
    return value


def git_show(commit: str, path: Path) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "show", f"{commit}:{relative_path(path)}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    require(
        result.returncode == 0,
        f"cannot read frozen git object: {commit}:{relative_path(path)}",
    )
    return result.stdout


def require_committed_unchanged(path: Path) -> str:
    current = path.read_bytes()
    require(current == git_show("HEAD", path), f"file differs from HEAD: {relative_path(path)}")
    return sha256_bytes(current)


def frozen_input_checks(config: dict[str, Any], *, require_current_blank: bool) -> dict[str, Any]:
    freeze = dict(config["freeze"])
    packet_commit = str(freeze["packet_commit"])
    observed: dict[str, Any] = {}
    for name in ("parent_config", "stage0_manifest", "risk_packet", "review_guide"):
        spec = dict(freeze[name])
        path = repo_path(spec["path"])
        require(path.is_file(), f"missing frozen input: {name}")
        digest = sha256_file(path)
        require(digest == spec["sha256"], f"frozen input hash mismatch: {name}")
        observed[name] = {"path": relative_path(path), "sha256": digest}

    blank_spec = dict(freeze["blank_response_template"])
    response_path = repo_path(blank_spec["path"])
    blank_sha = sha256_bytes(git_show(packet_commit, response_path))
    require(blank_sha == blank_spec["sha256"], "packet-commit blank hash mismatch")
    if require_current_blank:
        require(response_path.is_file(), "blank response template is missing")
        require(sha256_file(response_path) == blank_sha, "response template is no longer blank")
    observed["blank_response_template"] = {
        "path": relative_path(response_path),
        "sha256": blank_sha,
        "current_blank_required": require_current_blank,
    }

    for name in ("parent_config", "stage0_manifest", "risk_packet"):
        spec = dict(freeze[name])
        require(
            sha256_bytes(git_show(packet_commit, repo_path(spec["path"]))) == spec["sha256"],
            f"packet commit does not bind {name}",
        )

    stage0 = read_json(repo_path(freeze["stage0_manifest"]["path"]))
    require(stage0.get("status") == "WAITING_HUMAN_STAGE0_REVIEW", "wrong Stage 0 status")
    require(int(stage0.get("risk_review_rows", -1)) == 259, "risk-row count changed")
    require(
        not any(bool(stage0.get(field)) for field in (
            "human_risk_review_complete", "coverage_opened", "cell_labels_parsed",
            "repair_payload_parsed", "hidden_scores_computed",
        )),
        "downstream Stage 0 state was opened",
    )
    return observed


def validate_packet(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    expected = int(config["response"]["expected_rows"])
    require(len(rows) == expected, f"risk packet must contain {expected} rows")
    ids: list[str] = []
    for index, row in enumerate(rows, 1):
        require(set(row) == PACKET_FIELDS, f"packet field mismatch at row {index}")
        require(not (set(row) & FORBIDDEN_PACKET_FIELDS), f"forbidden packet field at row {index}")
        review_id = row["review_id"]
        require(
            isinstance(review_id, str) and re.fullmatch(r"[0-9a-f]{20}", review_id) is not None,
            f"invalid review_id at row {index}",
        )
        require(review_id not in ids, f"duplicate review_id: {review_id}")
        ids.append(review_id)
        require(row["qid_hidden"] is True and row["cell_hidden"] is True, f"blinding failed: {review_id}")
        for field in (
            "decomposition_question", "dataset_gold_surface",
            "proposed_scoring_gold_surface", "proposed_gold_type",
            "proposed_answer_slot_subtype", "context",
        ):
            require(isinstance(row[field], str) and row[field].strip(), f"invalid {field}: {review_id}")
        require(isinstance(row["proposed_candidates"], list), f"invalid candidates: {review_id}")
        for candidate in row["proposed_candidates"]:
            require(
                isinstance(candidate, dict)
                and set(candidate) == {"surface", "coarse_type", "answer_slot_subtype"},
                f"invalid proposed candidate: {review_id}",
            )
            require(
                all(isinstance(candidate[key], str) and candidate[key].strip() for key in candidate),
                f"empty proposed candidate field: {review_id}",
            )
        require(isinstance(row["risk_flags"], list) and row["risk_flags"], f"missing risk flags: {review_id}")
    return {"records": len(rows), "unique_review_ids": len(set(ids)), "review_ids": ids}


def validate_blank_response(
    rows: list[dict[str, Any]], packet_ids: list[str], config: dict[str, Any]
) -> dict[str, Any]:
    fields = set(config["response"]["required_fields"])
    require(len(rows) == len(packet_ids), "blank response row count mismatch")
    require([row.get("review_id") for row in rows] == packet_ids, "blank response id/order mismatch")
    blank_fields = 0
    for row in rows:
        require(set(row) == fields, f"blank response field mismatch: {row.get('review_id')}")
        for field in fields - {"review_id"}:
            require(row[field] is None, f"human field is prefilled: {row['review_id']}:{field}")
            blank_fields += 1
    return {"records": len(rows), "blank_human_fields": blank_fields}


def nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_effective_pool(
    *, review_id: str, context: str, gold: Any, coarse_type: Any,
    answer_slot: Any, candidates: Any, config: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if not nonempty_string(gold):
        errors.append(f"{review_id}: gold surface must be nonempty")
    elif gold != gold.strip():
        errors.append(f"{review_id}: gold has surrounding whitespace")
    elif exact_context_surface(context, gold)[0] is None:
        errors.append(f"{review_id}: gold is absent from context")
    if coarse_type not in set(config["response"]["coarse_types"]):
        errors.append(f"{review_id}: invalid gold coarse type")
    if not nonempty_string(answer_slot):
        errors.append(f"{review_id}: answer-slot subtype must be nonempty")
    if not isinstance(candidates, list):
        errors.append(f"{review_id}: candidates must be a JSON list")
        return errors
    minimum = int(config["response"]["min_distractors"])
    maximum = int(config["response"]["max_distractors"])
    if not minimum <= len(candidates) <= maximum:
        errors.append(f"{review_id}: candidate count must be {minimum}-{maximum}")
    normalized_gold = normalize_surface(gold) if nonempty_string(gold) else ""
    seen: set[str] = set()
    for index, candidate in enumerate(candidates, 1):
        label = f"{review_id}: candidate {index}"
        if not nonempty_string(candidate):
            errors.append(f"{label} must be nonempty")
            continue
        if candidate != candidate.strip():
            errors.append(f"{label} has surrounding whitespace")
        normalized = normalize_surface(candidate)
        if normalized == normalized_gold:
            errors.append(f"{label} duplicates gold")
        if normalized in seen:
            errors.append(f"{label} is a normalized duplicate")
        seen.add(normalized)
        if exact_context_surface(context, candidate)[0] is None:
            errors.append(f"{label} is absent from context")
    return errors


def validate_human_response(
    rows: list[dict[str, Any]], packet: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, Any]:
    expected = int(config["response"]["expected_rows"])
    fields = set(config["response"]["required_fields"])
    allowed_decisions = set(config["response"]["decisions"])
    packet_by_id = {str(row["review_id"]): row for row in packet}
    errors: list[str] = []
    if len(rows) != expected:
        errors.append(f"response requires {expected} rows; observed {len(rows)}")
    response_by_id: dict[str, dict[str, Any]] = {}
    duplicate_ids: set[str] = set()
    for index, row in enumerate(rows, 1):
        review_id = row.get("review_id")
        if not isinstance(review_id, str):
            errors.append(f"row {index}: invalid review_id")
            continue
        if review_id in response_by_id:
            duplicate_ids.add(review_id)
        response_by_id[review_id] = row
        if set(row) != fields:
            errors.append(f"{review_id}: response field set mismatch")
    errors.extend(f"{review_id}: duplicate response row" for review_id in sorted(duplicate_ids))
    missing = sorted(set(packet_by_id) - set(response_by_id))
    extra = sorted(set(response_by_id) - set(packet_by_id))
    if missing:
        errors.append(f"missing review_ids: {','.join(missing[:10])}")
    if extra:
        errors.append(f"unexpected review_ids: {','.join(extra[:10])}")

    decisions: Counter[str] = Counter()
    reviewers: set[str] = set()
    for review_id in sorted(set(packet_by_id) & set(response_by_id)):
        row = response_by_id[review_id]
        if set(row) != fields:
            continue
        packet_row = packet_by_id[review_id]
        decision = row["decision"]
        if decision not in allowed_decisions:
            errors.append(f"{review_id}: invalid or missing decision")
            continue
        decisions[str(decision)] += 1
        if not nonempty_string(row["reviewer"]):
            errors.append(f"{review_id}: reviewer is required")
        else:
            reviewers.add(row["reviewer"].strip())
        notes = row["notes"]
        if notes is not None and not isinstance(notes, str):
            errors.append(f"{review_id}: notes must be string or null")

        if decision == "ACCEPT_AS_IS":
            if any(row[field] is not None for field in FINAL_FIELDS):
                errors.append(f"{review_id}: ACCEPT_AS_IS requires null final_* fields")
            proposed = packet_row["proposed_candidates"]
            proposed_type = packet_row["proposed_gold_type"]
            proposed_slot = packet_row["proposed_answer_slot_subtype"]
            for candidate in proposed:
                if candidate["coarse_type"] != proposed_type:
                    errors.append(f"{review_id}: proposed candidate type differs from gold")
                if normalize_surface(candidate["answer_slot_subtype"]) != normalize_surface(proposed_slot):
                    errors.append(f"{review_id}: proposed candidate slot differs from gold")
            errors.extend(validate_effective_pool(
                review_id=review_id, context=packet_row["context"],
                gold=packet_row["proposed_scoring_gold_surface"],
                coarse_type=proposed_type, answer_slot=proposed_slot,
                candidates=[candidate["surface"] for candidate in proposed], config=config,
            ))
        elif decision == "EDIT":
            if any(row[field] is None for field in FINAL_FIELDS):
                errors.append(f"{review_id}: EDIT requires all final_* fields")
            if not nonempty_string(notes):
                errors.append(f"{review_id}: EDIT requires a nonempty note")
            errors.extend(validate_effective_pool(
                review_id=review_id, context=packet_row["context"],
                gold=row["final_scoring_gold_surface"],
                coarse_type=row["final_gold_coarse_type"],
                answer_slot=row["final_answer_slot_subtype"],
                candidates=row["final_candidate_surfaces"], config=config,
            ))
        else:
            if any(row[field] is not None for field in FINAL_FIELDS):
                errors.append(f"{review_id}: EXCLUDE requires null final_* fields")
            if not nonempty_string(notes):
                errors.append(f"{review_id}: EXCLUDE requires a nonempty reason")

    return {
        "complete": not errors,
        "records": len(rows),
        "expected_records": expected,
        "decision_counts": dict(sorted(decisions.items())),
        "reviewers": sorted(reviewers),
        "error_count": len(errors),
        "errors": errors,
        "mechanical_checks_only": True,
        "semantic_attestation_remains_human_only": True,
    }


def zero_access_counters() -> dict[str, int]:
    return {
        "model_calls": 0,
        "gpu_use": 0,
        "cell_labels_opened": 0,
        "coverage_opened": 0,
        "hidden_states_opened": 0,
        "repair_payload_opened": 0,
    }


def packet_and_template_checks(config: dict[str, Any]) -> dict[str, Any]:
    frozen = frozen_input_checks(config, require_current_blank=True)
    packet = read_jsonl(repo_path(config["freeze"]["risk_packet"]["path"]))
    response = read_jsonl(
        repo_path(config["freeze"]["blank_response_template"]["path"])
    )
    packet_result = validate_packet(packet, config)
    blank_result = validate_blank_response(
        response, packet_result["review_ids"], config
    )
    return {
        "frozen_inputs": frozen,
        "packet": {
            key: value for key, value in packet_result.items()
            if key != "review_ids"
        },
        "blank_response": blank_result,
        **zero_access_counters(),
    }


def human_checks(config: dict[str, Any], response_path: Path) -> dict[str, Any]:
    frozen = frozen_input_checks(config, require_current_blank=False)
    packet = read_jsonl(repo_path(config["freeze"]["risk_packet"]["path"]))
    validate_packet(packet, config)
    response = read_jsonl(response_path)
    return {
        "frozen_inputs": frozen,
        "human_response": validate_human_response(response, packet, config),
        **zero_access_counters(),
    }


def seal_human(
    config_path: Path,
    config: dict[str, Any],
    response_path: Path,
    checks: dict[str, Any],
) -> dict[str, Any]:
    configured_response = repo_path(config["paths"]["human_response"])
    require(
        response_path.resolve() == configured_response.resolve(),
        "only the configured response file may be sealed",
    )
    require(
        checks["human_response"]["complete"] is True,
        "invalid review cannot be sealed",
    )
    require_committed_unchanged(config_path)
    require_committed_unchanged(
        repo_path(config["freeze"]["review_guide"]["path"])
    )
    require_committed_unchanged(
        repo_path(config["freeze"]["risk_packet"]["path"])
    )
    response_sha = require_committed_unchanged(response_path)
    seal_path = repo_path(config["paths"]["human_seal"])
    require(not seal_path.exists(), "human seal already exists; refusing overwrite")
    seal = {
        "schema_version": 1,
        "status": "H14_RISK_REVIEW_HUMAN_SEALED",
        "protocol": SCHEMA_VERSION,
        "config": {
            "path": relative_path(config_path),
            "sha256": sha256_file(config_path),
        },
        "rubric": {
            "path": config["freeze"]["review_guide"]["path"],
            "sha256": config["freeze"]["review_guide"]["sha256"],
        },
        "risk_packet": {
            "path": config["freeze"]["risk_packet"]["path"],
            "sha256": config["freeze"]["risk_packet"]["sha256"],
            "rows": int(config["response"]["expected_rows"]),
        },
        "human_response": {
            "path": relative_path(response_path),
            "sha256": response_sha,
            "rows": checks["human_response"]["records"],
            "decision_counts": checks["human_response"]["decision_counts"],
            "reviewers": checks["human_response"]["reviewers"],
        },
        "mechanical_validation_complete": True,
        "semantic_attestation_source": "human_review_under_frozen_manual",
        **zero_access_counters(),
        "downstream_h14_authorized": False,
    }
    write_json_atomic(seal_path, seal)
    return seal


def synthetic_packet(review_id: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "review_id": review_id,
        "decomposition_question": "located in which county",
        "dataset_gold_surface": "Alpha County",
        "proposed_scoring_gold_surface": "Alpha County",
        "proposed_gold_type": "PLACE",
        "proposed_answer_slot_subtype": "county",
        "proposed_candidates": [
            {
                "surface": "Beta County",
                "coarse_type": "PLACE",
                "answer_slot_subtype": "county",
            },
            {
                "surface": "Gamma County",
                "coarse_type": "PLACE",
                "answer_slot_subtype": "county",
            },
        ],
        "risk_flags": ["LLM_EXPLICIT_RISK"],
        "context": (
            "Alpha County Beta County Gamma County Delta County Epsilon County "
            "Zeta County Eta County Theta County Iota County Kappa County"
        ),
        "qid_hidden": True,
        "cell_hidden": True,
    }


def synthetic_response(review_id: str, decision: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "review_id": review_id,
        "decision": decision,
        "final_scoring_gold_surface": None,
        "final_gold_coarse_type": None,
        "final_answer_slot_subtype": None,
        "final_candidate_surfaces": None,
        "reviewer": "contract-reviewer",
        "notes": None,
    }
    if decision == "EDIT":
        row.update({
            "final_scoring_gold_surface": "Alpha County",
            "final_gold_coarse_type": "PLACE",
            "final_answer_slot_subtype": "county",
            "final_candidate_surfaces": ["Delta County", "Epsilon County"],
            "notes": "Replaced candidates.",
        })
    elif decision == "EXCLUDE":
        row["notes"] = "No valid same-slot pool."
    return row


def contract_config(expected_rows: int) -> dict[str, Any]:
    return {
        "response": {
            "expected_rows": expected_rows,
            "required_fields": [
                "review_id", "decision", *FINAL_FIELDS, "reviewer", "notes",
            ],
            "decisions": ["ACCEPT_AS_IS", "EDIT", "EXCLUDE"],
            "coarse_types": [
                "PERSON", "PLACE", "ORG_OR_GROUP", "WORK_OR_EVENT",
                "DATE_OR_TIME", "NUMBER", "OTHER",
            ],
            "min_distractors": 2,
            "max_distractors": 7,
        }
    }


def run_contract_test() -> dict[str, Any]:
    packet = [synthetic_packet(f"{index:020x}") for index in range(1, 4)]
    responses = [
        synthetic_response(packet[0]["review_id"], "ACCEPT_AS_IS"),
        synthetic_response(packet[1]["review_id"], "EDIT"),
        synthetic_response(packet[2]["review_id"], "EXCLUDE"),
    ]
    config = contract_config(3)
    valid = validate_human_response(responses, packet, config)
    require(valid["complete"] is True, f"positive contracts failed: {valid['errors']}")

    negative_cases: list[
        tuple[str, list[dict[str, Any]], list[dict[str, Any]]]
    ] = []

    def mutated(
        name: str,
        mutation: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None],
    ) -> None:
        rows = copy.deepcopy(responses)
        packets = copy.deepcopy(packet)
        mutation(rows, packets)
        negative_cases.append((name, rows, packets))

    mutated("invalid_enum", lambda rows, _: rows[0].update(decision="KEEP"))
    mutated("missing_reviewer", lambda rows, _: rows[0].update(reviewer=None))
    mutated("edit_missing_reason", lambda rows, _: rows[1].update(notes=None))
    mutated(
        "inconsistent_accept_fields",
        lambda rows, _: rows[0].update(final_gold_coarse_type="PLACE"),
    )
    mutated(
        "absent_context_surface",
        lambda rows, _: rows[1].update(
            final_candidate_surfaces=["Delta County", "Absent County"]
        ),
    )
    mutated(
        "duplicate_candidate",
        lambda rows, _: rows[1].update(
            final_candidate_surfaces=["Delta County", "delta   county"]
        ),
    )
    mutated(
        "gold_as_candidate",
        lambda rows, _: rows[1].update(
            final_candidate_surfaces=["Alpha County", "Delta County"]
        ),
    )
    mutated(
        "undersized_pool",
        lambda rows, _: rows[1].update(final_candidate_surfaces=["Delta County"]),
    )
    mutated(
        "oversized_pool",
        lambda rows, _: rows[1].update(final_candidate_surfaces=[
            "Beta County", "Gamma County", "Delta County", "Epsilon County",
            "Zeta County", "Eta County", "Theta County", "Iota County",
        ]),
    )
    mutated("id_set_mismatch", lambda rows, _: rows.pop())

    rejected: list[str] = []
    for name, rows, packets in negative_cases:
        result = validate_human_response(rows, packets, config)
        require(
            result["complete"] is False and result["error_count"] > 0,
            f"negative contract did not fail: {name}",
        )
        rejected.append(name)
    return {
        "status": "H14_RISK_REVIEW_CONTRACT_PASS",
        "positive_decisions": ["ACCEPT_AS_IS", "EDIT", "EXCLUDE"],
        "negative_cases_rejected": rejected,
        "checks": 3 + len(rejected),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("template", "human"), default="template")
    parser.add_argument("--response", type=Path)
    parser.add_argument("--seal-human", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--require-exact-259", action="store_true")
    parser.add_argument("--require-frozen-inputs", action="store_true")
    parser.add_argument("--require-blank-human-fields", action="store_true")
    parser.add_argument("--require-no-protected-access", action="store_true")
    parser.add_argument("--max-errors", type=int, default=50)
    args = parser.parse_args()

    try:
        if args.contract_test:
            print(canonical_json(run_contract_test()))
            return 0

        config_path = repo_path(args.config)
        config = load_review_config(config_path)
        if args.phase == "template":
            require(args.response is None, "--response is invalid in template phase")
            require(not args.seal_human, "template phase cannot seal human work")
            checks = packet_and_template_checks(config)
            if args.require_exact_259:
                require(checks["packet"]["records"] == 259, "exact-259 guard failed")
            if args.require_frozen_inputs:
                require(len(checks["frozen_inputs"]) == 5, "frozen-input guard failed")
            if args.require_blank_human_fields:
                require(
                    checks["blank_response"]["blank_human_fields"] == 1813,
                    "blank-field guard failed",
                )
            if args.require_no_protected_access:
                require(
                    all(checks[key] == 0 for key in zero_access_counters()),
                    "protected-access guard failed",
                )
            print(canonical_json({
                "schema_version": 1,
                "status": "H14_RISK_REVIEW_TEMPLATE_GUARD_PASS",
                "config_sha256": sha256_file(config_path),
                "checks": checks,
            }))
            return 0

        response_path = repo_path(
            args.response or config["paths"]["human_response"]
        )
        checks = human_checks(config, response_path)
        validation = checks["human_response"]
        if not validation["complete"]:
            limited = dict(validation)
            limited["errors"] = validation["errors"][:max(args.max_errors, 0)]
            print(canonical_json({
                "schema_version": 1,
                "status": "H14_RISK_REVIEW_INVALID_OR_INCOMPLETE",
                "config_sha256": sha256_file(config_path),
                "checks": {**checks, "human_response": limited},
                "human_seal_created": False,
            }))
            return 2

        seal = (
            seal_human(config_path, config, response_path, checks)
            if args.seal_human else None
        )
        print(canonical_json({
            "schema_version": 1,
            "status": (
                "H14_RISK_REVIEW_HUMAN_SEALED"
                if seal else "H14_RISK_REVIEW_VALID_NOT_SEALED"
            ),
            "config_sha256": sha256_file(config_path),
            "checks": checks,
            "human_seal": seal,
        }))
        return 0
    except (ReviewValidationError, ValueError, KeyError, TypeError) as error:
        print(canonical_json({
            "schema_version": 1,
            "status": "H14_RISK_REVIEW_FAIL_CLOSED",
            "error": str(error),
        }))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
