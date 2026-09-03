#!/usr/bin/env python3
"""Shared, fail-closed utilities for the revised Cycle 10 H14 Stage 0.

This module intentionally contains no NER import, Cycle 9 label reader, subject
model loader, hidden-state reader, or repair reader.  It supports a separate
semantic candidate annotator whose only inputs are MuSiQue ground truth,
decomposition questions, and the frozen A-hard context.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml


SCHEMA_VERSION = "cycle10_h14_llm_stage0_v1"
ANNOTATION_SCHEMA_VERSION = "cycle10_h14_candidate_annotation_v1"
COARSE_TYPES = {
    "PERSON",
    "PLACE",
    "ORG_OR_GROUP",
    "WORK_OR_EVENT",
    "DATE_OR_TIME",
    "NUMBER",
    "OTHER",
}
GOLD_ACTIONS = {"KEEP", "TRIM"}
RISK_CODES = {
    "AMBIGUOUS_ANSWER_SLOT",
    "AMBIGUOUS_ENTITY_BOUNDARY",
    "COREFERENCE_RISK",
    "NO_VALID_DISTRACTORS",
    "OTHER_TYPE",
    "NONE",
}
FORBIDDEN_PUBLIC_KEYS = {
    "qid",
    "cell",
    "cell_name",
    "model_output",
    "correctness",
    "grounding",
    "repair",
    "rescued",
    "v_nat",
    "hidden_state",
}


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


def stable_hash(*parts: object) -> str:
    return sha256_bytes("|".join(str(part) for part in parts).encode("utf-8"))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def append_jsonl_durable(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(value) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Config must be a mapping")
    assert_protocol(value)
    return value


def assert_protocol(config: dict[str, Any]) -> None:
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unexpected revised Stage 0 schema")
    experiment = config.get("experiment") or {}
    required_false = (
        "behavioral_judge_allowed",
        "subject_model_generation_allowed",
        "hidden_state_access_allowed",
        "cycle9_cell_parse_allowed",
        "repair_payload_parse_allowed",
        "legacy_ner_semantics_allowed",
        "legacy_candidate_semantics_allowed",
    )
    if not bool(experiment.get("candidate_semantic_annotator_allowed")):
        raise PermissionError("Candidate semantic annotator is not authorized")
    for field in required_false:
        if bool(experiment.get(field)):
            raise PermissionError(f"Forbidden Stage 0 permission enabled: {field}")
    if config["cohort"].get("target_family") != "bridge":
        raise ValueError("Revised Stage 0 is bridge-first")
    if config["question_null"].get("rule_ratified_by_human_revision") != "nearest_absolute_token_count":
        raise ValueError("Nearest-question-length refinement was not ratified")
    if int(config["human_audit"]["critical_error_max"]) != 0:
        raise ValueError("The 40-row human audit must require zero critical errors")


def validate_source_hashes(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    bindings: dict[str, dict[str, Any]] = {}
    for name, spec in config["sources"].items():
        path = Path(spec["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        if observed != str(spec["sha256"]):
            raise ValueError(f"Source hash mismatch for {name}: {observed}")
        bindings[name] = {
            "path": str(path),
            "sha256": observed,
            "parse_allowed": bool(spec.get("parse_allowed", False)),
            "parse_allowed_fields": list(spec.get("parse_allowed_fields") or []),
        }
    return bindings


def normalize_surface(value: str) -> str:
    return " ".join(value.casefold().split())


def surface_matches(text: str, surface: str) -> list[tuple[int, int, str]]:
    """Case-insensitive, whitespace-normalized exact surface matching.

    Matching never expands or recombines the supplied string.  Word boundaries
    prevent a short entity such as ``May`` from matching inside another token.
    """

    stripped = surface.strip()
    if not stripped:
        return []
    pieces = re.split(r"\s+", stripped)
    pattern = r"\s+".join(re.escape(piece) for piece in pieces)
    if stripped[0].isalnum() or stripped[0] == "_":
        pattern = r"(?<!\w)" + pattern
    if stripped[-1].isalnum() or stripped[-1] == "_":
        pattern = pattern + r"(?!\w)"
    return [(match.start(), match.end(), match.group(0)) for match in re.finditer(pattern, text, re.IGNORECASE)]


def exact_context_surface(text: str, requested: str) -> tuple[str | None, list[tuple[int, int, str]]]:
    matches = surface_matches(text, requested)
    if not matches:
        return None, []
    # The requested dataset/LLM string remains canonical; the first occurrence
    # is used only to preserve the exact bytes/case present in the frozen context.
    return matches[0][2], matches


def support_title(row: dict[str, Any], support_idx: Any) -> str | None:
    if support_idx is None:
        return None
    for paragraph in row.get("paragraphs") or []:
        if int(paragraph["idx"]) == int(support_idx):
            return str(paragraph.get("title", ""))
    raise ValueError(f"Unknown support paragraph idx={support_idx} for qid={row.get('id')}")


def bridge_specs(row: dict[str, Any]) -> list[dict[str, Any]]:
    decomposition = list(row.get("question_decomposition") or [])
    if len(decomposition) < 2:
        raise ValueError(f"qid={row.get('id')} lacks multi-hop decomposition")
    specs: list[dict[str, Any]] = []
    for index, hop in enumerate(decomposition[:-1]):
        answer = str(hop["answer"])
        specs.append(
            {
                "family": "bridge",
                "hop_index": index + 1,
                "decomposition_question": str(hop["question"]),
                "dataset_gold_surface": answer,
                "support_title": support_title(row, hop.get("paragraph_support_idx")),
            }
        )
    return specs


def assert_no_forbidden_public_keys(value: Any, location: str = "root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).casefold() in FORBIDDEN_PUBLIC_KEYS:
                raise ValueError(f"Forbidden public key {key!r} at {location}")
            assert_no_forbidden_public_keys(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_forbidden_public_keys(child, f"{location}[{index}]")


def annotation_system_prompt() -> str:
    return """You are a semantic candidate curator for a blinded multi-hop QA measurement. You are not judging a model response and you will not see one.

For every target in one shared context, identify 2 to 7 distractor entity strings that are exact contiguous quotations from CONTEXT and that could fill the SAME SEMANTIC ANSWER SLOT as the dataset gold answer. Same coarse type alone is insufficient: a city must be compared with cities, a nationality with nationalities, a band with bands, a year with years, and so on. A distractor must denote a different entity from the gold; exclude aliases, abbreviations, substrings, and coreferential mentions of the gold. Do not invent or normalize a candidate string.

Keep dataset_gold_surface unchanged by default. Use gold_boundary_action=TRIM only for a clear boundary artifact, and then scoring_gold_surface must be an exact contiguous quotation from CONTEXT. Any TRIM is sent to human review.

Calibration rules from the failed automatic pipeline:
- Languages, dialects, and nationalities are not places; use OTHER with a precise answer_slot_subtype.
- Bands and performing groups such as Iron Maiden are ORG_OR_GROUP, not people or works.
- A political office near a person's name does not make the person an organization (Theresa May is PERSON).
- Preserve complete entities such as Lake Geneva and complete dates such as September 6, 1620.
- Preserve an article when it is part of a name (the Netherlands); never attach a surrounding preposition such as "in" merely because it precedes the entity.
- Reject generic fragments such as Journal, Regional, Airport, University, Album, or Company unless the exact string independently names a plausible entity for the answer slot.
- Nearby words such as band/company/album never override what the quoted string itself denotes.

Return exactly one JSON object and no markdown. Its keys must be schema_version and targets, and schema_version must be the exact string "cycle10_h14_candidate_annotation_v1". Each target object must have exactly: target_id, scoring_gold_surface, gold_boundary_action, gold_coarse_type, answer_slot_subtype, candidates, risk_codes. Each candidate object must have exactly: surface, coarse_type, answer_slot_subtype. coarse_type must be one of PERSON, PLACE, ORG_OR_GROUP, WORK_OR_EVENT, DATE_OR_TIME, NUMBER, OTHER. gold_boundary_action must be KEEP or TRIM. risk_codes must contain only AMBIGUOUS_ANSWER_SLOT, AMBIGUOUS_ENTITY_BOUNDARY, COREFERENCE_RISK, NO_VALID_DISTRACTORS, OTHER_TYPE, NONE; use ["NONE"] when no risk applies. Do not add explanations or confidence scores."""


def annotation_user_payload(batch: dict[str, Any]) -> str:
    payload = {
        "instruction": "Curate exact-context semantic distractors for every target.",
        "context": batch["context"],
        "targets": batch["targets"],
    }
    return canonical_json(payload)


def validate_annotation(
    value: Any,
    expected_targets: list[dict[str, Any]],
    *,
    max_candidates: int | None = 7,
) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"schema_version", "targets"}:
        raise ValueError("Top-level annotation must have exactly schema_version and targets")
    if value["schema_version"] != ANNOTATION_SCHEMA_VERSION:
        raise ValueError("Unexpected annotation schema_version")
    rows = value["targets"]
    if not isinstance(rows, list) or len(rows) != len(expected_targets):
        raise ValueError("Annotation target count mismatch")
    expected_ids = [str(row["target_id"]) for row in expected_targets]
    observed_ids: list[str] = []
    exact_keys = {
        "target_id",
        "scoring_gold_surface",
        "gold_boundary_action",
        "gold_coarse_type",
        "answer_slot_subtype",
        "candidates",
        "risk_codes",
    }
    candidate_keys = {"surface", "coarse_type", "answer_slot_subtype"}
    for row in rows:
        if not isinstance(row, dict) or set(row) != exact_keys:
            raise ValueError("Each target annotation must use the exact frozen keys")
        target_id = str(row["target_id"])
        observed_ids.append(target_id)
        if row["gold_boundary_action"] not in GOLD_ACTIONS:
            raise ValueError(f"Invalid gold action for {target_id}")
        if row["gold_coarse_type"] not in COARSE_TYPES:
            raise ValueError(f"Invalid gold type for {target_id}")
        if not isinstance(row["scoring_gold_surface"], str) or not row["scoring_gold_surface"].strip():
            raise ValueError(f"Empty scoring gold for {target_id}")
        if not isinstance(row["answer_slot_subtype"], str) or not row["answer_slot_subtype"].strip():
            raise ValueError(f"Empty answer-slot subtype for {target_id}")
        candidates = row["candidates"]
        if not isinstance(candidates, list) or (
            max_candidates is not None and len(candidates) > max_candidates
        ):
            raise ValueError(f"Invalid candidate list for {target_id}")
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != candidate_keys:
                raise ValueError(f"Candidate schema mismatch for {target_id}")
            if candidate["coarse_type"] not in COARSE_TYPES:
                raise ValueError(f"Invalid candidate type for {target_id}")
            if not isinstance(candidate["surface"], str) or not candidate["surface"].strip():
                raise ValueError(f"Empty candidate surface for {target_id}")
            if not isinstance(candidate["answer_slot_subtype"], str) or not candidate["answer_slot_subtype"].strip():
                raise ValueError(f"Empty candidate subtype for {target_id}")
        codes = row["risk_codes"]
        if not isinstance(codes, list) or not codes or any(code not in RISK_CODES for code in codes):
            raise ValueError(f"Invalid risk codes for {target_id}")
        if "NONE" in codes and len(codes) != 1:
            raise ValueError(f"NONE cannot accompany another risk code for {target_id}")
    if observed_ids != expected_ids:
        raise ValueError("Annotation target IDs/order differ from frozen batch")
    return value


def parse_strict_annotation(raw: str, expected_targets: list[dict[str, Any]]) -> dict[str, Any]:
    stripped = raw.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        raise ValueError("Response is not one bare JSON object")
    return validate_annotation(json.loads(stripped), expected_targets)


def prompt_contract_sha256() -> str:
    return sha256_bytes(annotation_system_prompt().encode("utf-8"))


def contract_test() -> None:
    assert ANNOTATION_SCHEMA_VERSION in annotation_system_prompt()
    context = "Theresa May visited Lake Geneva on September 6, 1620."
    assert surface_matches(context, "Theresa May")[0][2] == "Theresa May"
    assert not surface_matches(context, "May vis")
    target = {"target_id": "t", "dataset_gold_surface": "Theresa May"}
    valid = {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "targets": [
            {
                "target_id": "t",
                "scoring_gold_surface": "Theresa May",
                "gold_boundary_action": "KEEP",
                "gold_coarse_type": "PERSON",
                "answer_slot_subtype": "person",
                "candidates": [],
                "risk_codes": ["NO_VALID_DISTRACTORS"],
            }
        ],
    }
    assert validate_annotation(valid, [target]) == valid
