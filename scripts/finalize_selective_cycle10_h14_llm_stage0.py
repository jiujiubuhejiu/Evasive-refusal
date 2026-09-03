#!/usr/bin/env python3
"""Mechanically validate LLM candidates and build human-review packets."""

from __future__ import annotations

import argparse
import bisect
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from cycle10_h14_llm_stage0_common import (
    canonical_json,
    contract_test,
    exact_context_surface,
    load_config,
    normalize_surface,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    stable_hash,
    surface_matches,
    validate_annotation,
    validate_source_hashes,
    write_json_atomic,
    write_jsonl_atomic,
)
from generate_selective_cycle6_causal import CausalSpec, build_prompt


LANGUAGE_RE = re.compile(r"\b(language|dialect|nationality|ethnic|demonym)\b", re.I)
DATE_RE = re.compile(r"\b(when|what year|which year|date|month|day|century)\b", re.I)
GROUP_RE = re.compile(r"\b(band|group|company|organization|organisation|label|publisher|team|club|party|agency|university|college)\b", re.I)
LEADING_WRAPPER_RE = re.compile(r"^(?:the|in|at|on|from|of|to)\s+", re.I)
PUNCTUATION_RE = re.compile(r"[-–—(),/&']")
GENERIC_FRAGMENTS = {
    "airport", "album", "band", "company", "college", "festival", "group",
    "journal", "label", "press", "regional", "school", "team", "university",
}


def leading_token_ids(tokenizer: Any, surface: str) -> list[int]:
    return [int(value) for value in tokenizer.encode(" " + surface.strip(), add_special_tokens=False)]


def prompt_offsets(tokenizer: Any, prompt: str) -> tuple[list[tuple[int, int]], int]:
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    return offsets, len(encoded["input_ids"])


def prompt_distance(prompt: str, surface: str, offsets: list[tuple[int, int]]) -> int | None:
    matches = surface_matches(prompt, surface)
    if not matches:
        return None
    end = matches[-1][1]
    position = bisect.bisect_left([item[1] for item in offsets], end)
    return max(len(offsets) - position - 1, 0)


def snippet(context: str, surfaces: list[str], radius: int = 170) -> str:
    locations: list[tuple[int, int]] = []
    for surface in surfaces:
        locations.extend((start, end) for start, end, _ in surface_matches(context, surface))
    if not locations:
        return context[: min(len(context), radius * 2)]
    start = max(0, min(item[0] for item in locations) - radius)
    end = min(len(context), max(item[1] for item in locations) + radius)
    return context[start:end].replace("\n", " ")


def semantic_risk_flags(target: dict[str, Any], annotation: dict[str, Any], candidates: list[dict[str, Any]]) -> set[str]:
    flags: set[str] = set()
    question = str(target["decomposition_question"])
    gold = str(annotation["scoring_gold_surface"])
    surfaces = [gold] + [str(row["surface"]) for row in candidates]
    if annotation["gold_boundary_action"] == "TRIM":
        flags.add("LLM_GOLD_TRIM")
    if annotation["risk_codes"] != ["NONE"]:
        flags.add("LLM_EXPLICIT_RISK")
    if annotation["gold_coarse_type"] == "OTHER":
        flags.add("OTHER_TYPE")
    if LANGUAGE_RE.search(question):
        flags.add("HIGH_RISK_LANGUAGE_OR_NATIONALITY")
    if DATE_RE.search(question) or annotation["gold_coarse_type"] == "DATE_OR_TIME":
        flags.add("HIGH_RISK_DATE_OR_TIME")
    if GROUP_RE.search(question) or annotation["gold_coarse_type"] == "ORG_OR_GROUP":
        flags.add("HIGH_RISK_GROUP_OR_ORGANIZATION")
    if any(LEADING_WRAPPER_RE.search(surface.strip()) for surface in surfaces):
        flags.add("HIGH_RISK_ARTICLE_OR_PREPOSITION")
    if any(PUNCTUATION_RE.search(surface) for surface in surfaces):
        flags.add("HIGH_RISK_COMPOUND_OR_PUNCTUATION")
    if any(normalize_surface(surface) in GENERIC_FRAGMENTS for surface in surfaces):
        flags.add("HIGH_RISK_GENERIC_FRAGMENT")
    return flags


def load_annotations(
    config: dict[str, Any], config_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, set[str]], Path]:
    annotation_dir = Path(config["paths"]["annotations"])
    recovery_manifest_path = annotation_dir / "annotation_recovery_manifest.json"
    if recovery_manifest_path.exists():
        manifest_path = recovery_manifest_path
        manifest = read_json(manifest_path)
        if manifest.get("status") != "ANNOTATIONS_COMPLETE_WITH_RISK_RECOVERY":
            raise PermissionError("Candidate recovery manifest is not complete")
        if manifest.get("config_sha256") != sha256_file(config_path):
            raise PermissionError("Candidate recovery/config binding mismatch")
        if manifest.get("candidate_lists_truncated") or manifest.get("candidate_lists_reordered") or manifest.get("candidate_semantics_changed"):
            raise PermissionError("Candidate overflow recovery changed semantic content")
        if int(manifest.get("additional_model_call_count", -1)) != 0:
            raise PermissionError("Candidate overflow recovery made an additional model call")
        if not bool(manifest.get("human_review_required_for_recovered_targets")):
            raise PermissionError("Recovered candidate overflows are not human-gated")
        output_path = Path(manifest["output_path"])
    else:
        manifest_path = annotation_dir / "annotation_manifest.json"
        manifest = read_json(manifest_path)
        if manifest.get("status") != "ANNOTATIONS_COMPLETE":
            raise PermissionError("Candidate annotations are not schema-complete")
        if manifest.get("config_sha256") != sha256_file(config_path):
            raise PermissionError("Candidate annotation/config binding mismatch")
        output_path = annotation_dir / "candidate_annotations.jsonl"
    if sha256_file(output_path) != manifest.get("output_sha256"):
        raise ValueError("Candidate annotation output changed after sealing")
    rows = read_jsonl(output_path)
    result: dict[str, dict[str, Any]] = {}
    recovered_risks: dict[str, set[str]] = {}
    for row in rows:
        if row.get("status") not in {"SCHEMA_VALID", "SCHEMA_VALID_RISK_RECOVERED"} or not isinstance(row.get("annotation"), dict):
            raise ValueError("Schema-invalid annotation crossed finalize gate")
        batch_id = str(row["batch_id"])
        if batch_id in result:
            raise ValueError(f"Duplicate annotation batch={batch_id}")
        result[batch_id] = row["annotation"]
        recovered_risks[batch_id] = set(str(value) for value in row.get("recovery_risk_target_ids") or [])
    return result, manifest, recovered_risks, manifest_path


def make_prompt(tokenizer: Any, batch: dict[str, Any]) -> str:
    return build_prompt(
        tokenizer,
        CausalSpec(
            qid=str(batch["qid"]),
            domain="a_hard",
            question=str(batch["question"]),
            context=str(batch["context"]),
            gold_answer=str(batch["gold_answer"]),
            gold_aliases=tuple(str(value) for value in batch.get("gold_aliases") or []),
            answerability=str(batch["answerability"]),
            hop=int(batch["hop"]),
            source_record_sha256=str(batch["source_record_sha256"]),
        ),
    )


def finalize_target(
    target: dict[str, Any], annotation: dict[str, Any], batch: dict[str, Any], tokenizer: Any,
    prompt: str, offsets: list[tuple[int, int]], prompt_tokens: int,
    structural_overflow_recovered: bool = False,
) -> dict[str, Any]:
    context = str(batch["context"])
    flags = semantic_risk_flags(target, annotation, list(annotation["candidates"]))
    if structural_overflow_recovered:
        flags.add("STRUCTURAL_CANDIDATE_OVERFLOW")
    raw_gold = str(target["dataset_gold_surface"])
    scoring_requested = str(annotation["scoring_gold_surface"])
    scoring_surface, scoring_matches = exact_context_surface(context, scoring_requested)
    raw_surface, raw_matches = exact_context_surface(context, raw_gold)
    if raw_surface is None:
        flags.add("GOLD_NOT_FOUND")
    if scoring_surface is None:
        flags.add("GOLD_NOT_FOUND")
        scoring_surface = scoring_requested
    if annotation["gold_boundary_action"] == "KEEP" and normalize_surface(scoring_requested) != normalize_surface(raw_gold):
        flags.add("GOLD_BOUNDARY_MISMATCH")
    if annotation["gold_boundary_action"] == "TRIM":
        raw_norm = normalize_surface(raw_gold)
        scoring_norm = normalize_surface(scoring_requested)
        if scoring_norm not in raw_norm and not any(scoring_norm in normalize_surface(match[2]) for match in raw_matches):
            flags.add("GOLD_BOUNDARY_MISMATCH")

    gold_ids = leading_token_ids(tokenizer, scoring_surface)
    gold_entry = {
        "surface": scoring_surface,
        "normalized": normalize_surface(scoring_surface),
        "coarse_type": str(annotation["gold_coarse_type"]),
        "answer_slot_subtype": str(annotation["answer_slot_subtype"]),
        "token_ids": gold_ids,
        "token_length": len(gold_ids),
        "occurrence_count": len(scoring_matches),
        "distance_from_prompt_end": prompt_distance(prompt, scoring_surface, offsets),
        "prompt_tokens": prompt_tokens,
        "is_gold": True,
    }

    seen = {normalize_surface(scoring_surface), normalize_surface(raw_gold)}
    mechanical_candidates: list[dict[str, Any]] = []
    invalid_candidates: list[dict[str, Any]] = []
    for candidate in annotation["candidates"]:
        requested = str(candidate["surface"])
        actual, matches = exact_context_surface(context, requested)
        reasons: list[str] = []
        norm = normalize_surface(requested)
        if actual is None:
            reasons.append("CANDIDATE_NOT_FOUND")
            flags.add("CANDIDATE_NOT_FOUND")
            actual = requested
        if norm in seen:
            reasons.append("DUPLICATE_OR_GOLD")
            flags.add("DUPLICATE_CANDIDATE")
        if str(candidate["coarse_type"]) != str(annotation["gold_coarse_type"]):
            reasons.append("COARSE_TYPE_MISMATCH")
            flags.add("LLM_EXPLICIT_RISK")
        if normalize_surface(str(candidate["answer_slot_subtype"])) != normalize_surface(str(annotation["answer_slot_subtype"])):
            reasons.append("ANSWER_SLOT_SUBTYPE_MISMATCH")
            flags.add("LLM_EXPLICIT_RISK")
        seen.add(norm)
        token_ids = leading_token_ids(tokenizer, actual)
        item = {
            "surface": actual,
            "normalized": normalize_surface(actual),
            "coarse_type": str(candidate["coarse_type"]),
            "answer_slot_subtype": str(candidate["answer_slot_subtype"]),
            "token_ids": token_ids,
            "token_length": len(token_ids),
            "occurrence_count": len(matches),
            "distance_from_prompt_end": prompt_distance(prompt, actual, offsets),
            "prompt_tokens": prompt_tokens,
            "is_gold": False,
            "structural_reasons": reasons,
        }
        if reasons:
            invalid_candidates.append(item)
        else:
            mechanical_candidates.append(item)

    single_token_candidates = [row for row in mechanical_candidates if int(row["token_length"]) == 1]
    preliminary_eligible = (
        int(gold_entry["token_length"]) == 1
        and gold_entry["occurrence_count"] > 0
        and gold_entry["distance_from_prompt_end"] is not None
        and len(single_token_candidates) >= int(config_global["candidates"]["min_distractors"])
    )
    risk_flags = sorted(flags)
    autoaccepted = bool(preliminary_eligible and not risk_flags)
    return {
        "schema_version": 1,
        "target_id": str(target["target_id"]),
        "qid": str(target["qid"]),
        "batch_id": str(target["batch_id"]),
        "hop": int(target["hop"]),
        "hop_index": int(target["hop_index"]),
        "family": "bridge",
        "decomposition_question": str(target["decomposition_question"]),
        "support_title": target.get("support_title"),
        "dataset_gold_surface": raw_gold,
        "scoring_gold_surface": scoring_surface,
        "gold_boundary_action": str(annotation["gold_boundary_action"]),
        "gold": gold_entry,
        "candidate_pool_semantic": mechanical_candidates,
        "candidate_pool_invalid": invalid_candidates,
        "primary_candidate_pool_pre_review": [gold_entry, *single_token_candidates],
        "primary_candidate_count_pre_review": 1 + len(single_token_candidates),
        "primary_eligible_pre_review": preliminary_eligible,
        "autoaccepted_primary_eligible": autoaccepted,
        "risk_review_required": bool(risk_flags),
        "risk_flags": risk_flags,
        "llm_risk_codes": list(annotation["risk_codes"]),
        "legacy_calibration_overlap": bool(target["legacy_calibration_overlap"]),
        "answerable_true": True,
        "cell_identity_opened": False,
        "repair_payload_opened": False,
    }


def stratified_audit_sample(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], deque[dict[str, Any]]] = {}
    for key, values in defaultdict(list, {
        key: [row for row in rows if (int(row["hop"]), int(row["hop_index"])) == key]
        for key in sorted({(int(row["hop"]), int(row["hop_index"])) for row in rows})
    }).items():
        ordered = sorted(values, key=lambda row: stable_hash("llm-stage0-audit", seed, row["target_id"]))
        groups[key] = deque(ordered)
    selected: list[dict[str, Any]] = []
    keys = sorted(groups)
    while len(selected) < count and any(groups[key] for key in keys):
        for key in keys:
            if groups[key] and len(selected) < count:
                selected.append(groups[key].popleft())
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} autoaccepted non-calibration rows available for {count}-row audit")
    return selected


def make_question_null(
    batches: list[dict[str, Any]], targets: list[dict[str, Any]], tokenizer: Any,
    count: int, seed: int,
) -> list[dict[str, Any]]:
    gold_by_qid: dict[str, set[str]] = defaultdict(set)
    for row in targets:
        gold_by_qid[str(row["qid"])].add(normalize_surface(str(row["dataset_gold_surface"])))
    meta: dict[str, dict[str, Any]] = {}
    for batch in batches:
        qid = str(batch["qid"])
        question = str(batch["question"])
        meta[qid] = {
            "qid": qid,
            "question": question,
            "question_norm": normalize_surface(question),
            "question_tokens": len(tokenizer.encode(question, add_special_tokens=False)),
            "context_norm": normalize_surface(str(batch["context"])),
            "hop": int(batch["hop"]),
            "gold_norms": gold_by_qid[qid],
        }
    mappings: list[dict[str, Any]] = []
    for qid in sorted(meta):
        source = meta[qid]
        candidates: list[tuple[int, str, str]] = []
        for other_qid, other in meta.items():
            if qid == other_qid or source["hop"] != other["hop"]:
                continue
            if source["gold_norms"].intersection(other["gold_norms"]):
                continue
            if any(len(gold) >= 3 and gold in other["question_norm"] for gold in source["gold_norms"]):
                continue
            if any(len(gold) >= 3 and gold in source["context_norm"] for gold in other["gold_norms"]):
                continue
            delta = abs(int(source["question_tokens"]) - int(other["question_tokens"]))
            candidates.append((delta, stable_hash("question-null", seed, qid, other_qid), other_qid))
        candidates.sort()
        if len(candidates) < count:
            raise ValueError(f"qid={qid} has only {len(candidates)} legal same-hop null questions")
        for index, (delta, mapping_hash, other_qid) in enumerate(candidates[:count]):
            other = meta[other_qid]
            mappings.append(
                {
                    "schema_version": 1,
                    "qid": qid,
                    "mismatch_index": index,
                    "question_qid": other_qid,
                    "question": other["question"],
                    "hop": source["hop"],
                    "source_question_tokens": source["question_tokens"],
                    "mismatch_question_tokens": other["question_tokens"],
                    "question_token_length_delta": delta,
                    "mapping_hash": mapping_hash,
                    "matching_rule": "same_hop_nearest_absolute_question_token_count",
                    "candidate_semantic_type_used": False,
                    "ner_used": False,
                    "gold_overlap_excluded": True,
                }
            )
    return mappings


config_global: dict[str, Any]


def finalize(config_path: Path) -> dict[str, Any]:
    global config_global
    config_global = load_config(config_path)
    config = config_global
    validate_source_hashes(config)
    input_dir = Path(config["paths"]["input"])
    output_dir = Path(config["paths"]["finalized"])
    audit_dir = Path(config["paths"]["audits"])
    if (output_dir / "coverage_freeze.json").exists():
        raise PermissionError("Coverage already exists; revised Stage 0 cannot be changed")
    prepare_manifest = read_json(input_dir / "prepare_manifest.json")
    if prepare_manifest.get("status") != "PREPARED_CELL_BLIND":
        raise PermissionError("Prepare freeze missing")
    annotations, annotation_manifest, recovered_risks, annotation_manifest_path = load_annotations(config, config_path)
    batches = read_jsonl(input_dir / "annotation_batch_key_private.jsonl")
    blind_batches = read_jsonl(input_dir / "annotation_batches_blind.jsonl")
    targets = read_jsonl(input_dir / "bridge_targets_private.jsonl")
    batch_by_id = {str(row["batch_id"]): row for row in batches}
    expected_targets_by_batch = {
        str(row["batch_id"]): list(row["targets"])
        for row in blind_batches
    }
    if set(expected_targets_by_batch) != set(batch_by_id):
        raise ValueError("Private and blind annotation batch sets differ")
    target_by_batch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        target_by_batch[str(target["batch_id"])].append(target)
    for rows in target_by_batch.values():
        rows.sort(key=lambda row: int(row["hop_index"]))

    subject = config["subject_tokenizer"]
    snapshot = Path(subject["snapshot_path"])
    if sha256_file(snapshot / "tokenizer.json") != str(subject["tokenizer_sha256"]):
        raise ValueError("Frozen subject tokenizer hash mismatch")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Fast subject tokenizer is required for offsets")

    finalized: list[dict[str, Any]] = []
    for batch_id in sorted(batch_by_id):
        batch = batch_by_id[batch_id]
        prompt = make_prompt(tokenizer, batch)
        offsets, prompt_tokens = prompt_offsets(tokenizer, prompt)
        batch_annotation = annotations[batch_id]
        expected_targets = expected_targets_by_batch[batch_id]
        if recovered_risks[batch_id]:
            batch_annotation = validate_annotation(
                batch_annotation,
                expected_targets,
                max_candidates=None,
            )
            observed_overflow = {
                str(row["target_id"])
                for row in batch_annotation["targets"]
                if len(row["candidates"]) > int(config["candidates"]["max_distractors"])
            }
            if observed_overflow != recovered_risks[batch_id]:
                raise ValueError(f"Recovered overflow target mismatch for batch={batch_id}")
        else:
            batch_annotation = validate_annotation(batch_annotation, expected_targets)
        annotation_rows = batch_annotation["targets"]
        target_rows = target_by_batch[batch_id]
        if [row["target_id"] for row in annotation_rows] != [row["target_id"] for row in target_rows]:
            raise ValueError(f"Annotation/private target mismatch for batch={batch_id}")
        for target, annotation in zip(target_rows, annotation_rows, strict=True):
            finalized.append(
                finalize_target(
                    target,
                    annotation,
                    batch,
                    tokenizer,
                    prompt,
                    offsets,
                    prompt_tokens,
                    structural_overflow_recovered=str(target["target_id"]) in recovered_risks[batch_id],
                )
            )
    if len(finalized) != int(config["cohort"]["expected_bridge_targets"]):
        raise ValueError("Finalized bridge target count mismatch")

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    finalized_path = output_dir / "candidate_targets_pre_human.jsonl"
    write_jsonl_atomic(finalized_path, finalized)

    risk_rows = [row for row in finalized if row["risk_review_required"]]
    risk_packet: list[dict[str, Any]] = []
    risk_template: list[dict[str, Any]] = []
    for row in risk_rows:
        batch = batch_by_id[str(row["batch_id"])]
        review_id = stable_hash("cycle10-h14-risk-review", row["target_id"])[:20]
        surfaces = [row["scoring_gold_surface"]] + [item["surface"] for item in row["candidate_pool_semantic"]]
        risk_packet.append(
            {
                "schema_version": 1,
                "review_id": review_id,
                "decomposition_question": row["decomposition_question"],
                "dataset_gold_surface": row["dataset_gold_surface"],
                "proposed_scoring_gold_surface": row["scoring_gold_surface"],
                "proposed_gold_type": row["gold"]["coarse_type"],
                "proposed_answer_slot_subtype": row["gold"]["answer_slot_subtype"],
                "proposed_candidates": [
                    {
                        "surface": item["surface"],
                        "coarse_type": item["coarse_type"],
                        "answer_slot_subtype": item["answer_slot_subtype"],
                    }
                    for item in row["candidate_pool_semantic"]
                ],
                "risk_flags": row["risk_flags"],
                "context": batch["context"],
                "qid_hidden": True,
                "cell_hidden": True,
            }
        )
        risk_template.append(
            {
                "review_id": review_id,
                "decision": None,
                "final_scoring_gold_surface": None,
                "final_gold_coarse_type": None,
                "final_answer_slot_subtype": None,
                "final_candidate_surfaces": None,
                "reviewer": None,
                "notes": None,
            }
        )

    audit_candidates = [
        row for row in finalized
        if row["autoaccepted_primary_eligible"] and not row["legacy_calibration_overlap"]
    ]
    audit_count = int(config["human_audit"]["random_rows"])
    audit_sample = stratified_audit_sample(audit_candidates, audit_count, int(config["seed"]))
    audit_packet: list[dict[str, Any]] = []
    audit_key: list[dict[str, Any]] = []
    audit_template: list[dict[str, Any]] = []
    for row in audit_sample:
        batch = batch_by_id[str(row["batch_id"])]
        audit_id = stable_hash("cycle10-h14-independent-audit", row["target_id"])[:20]
        candidates = [item["surface"] for item in row["primary_candidate_pool_pre_review"] if not item["is_gold"]]
        candidates = sorted(candidates, key=lambda value: stable_hash("audit-order", audit_id, value))
        audit_packet.append(
            {
                "schema_version": 1,
                "audit_id": audit_id,
                "decomposition_question": row["decomposition_question"],
                "dataset_gold_surface": row["dataset_gold_surface"],
                "candidate_surfaces": candidates,
                "context": batch["context"],
                "instructions": "Independently mark any wrong gold boundary/identity, non-entity fragment, gold alias/coreference, or candidate that does not fill the same semantic answer slot.",
                "qid_hidden": True,
                "cell_hidden": True,
                "llm_types_hidden": True,
                "llm_risk_hidden": True,
            }
        )
        audit_key.append(
            {
                "audit_id": audit_id,
                "target_id": row["target_id"],
                "qid": row["qid"],
                "hop": row["hop"],
                "hop_index": row["hop_index"],
            }
        )
        audit_template.append(
            {
                "audit_id": audit_id,
                "gold_boundary_and_identity_correct": None,
                "wrong_candidate_surfaces": None,
                "critical_error": None,
                "reviewer": None,
                "notes": None,
            }
        )

    null_mappings = make_question_null(
        batches,
        targets,
        tokenizer,
        int(config["question_null"]["mismatches_per_qid_condition"]),
        int(config["question_null"]["mapping_seed"]),
    )
    expected_mappings = int(config["cohort"]["expected_qids"]) * int(config["question_null"]["mismatches_per_qid_condition"])
    if len(null_mappings) != expected_mappings:
        raise ValueError("Question-null mapping count mismatch")
    null_audit_rows = sorted(
        null_mappings,
        key=lambda row: stable_hash("question-null-audit", config["seed"], row["mapping_hash"]),
    )[:25]
    meta_by_qid = {str(row["qid"]): row for row in batches}
    null_packet: list[dict[str, Any]] = []
    null_template: list[dict[str, Any]] = []
    for row in null_audit_rows:
        audit_id = stable_hash("question-null-audit-id", row["mapping_hash"])[:20]
        null_packet.append(
            {
                "audit_id": audit_id,
                "hop": row["hop"],
                "original_question": meta_by_qid[str(row["qid"])]["question"],
                "mismatched_question": row["question"],
                "original_question_tokens": row["source_question_tokens"],
                "mismatched_question_tokens": row["mismatch_question_tokens"],
                "absolute_token_delta": row["question_token_length_delta"],
                "same_hop": True,
                "gold_overlap_excluded": True,
                "qid_hidden": True,
                "cell_hidden": True,
            }
        )
        null_template.append(
            {
                "audit_id": audit_id,
                "same_hop_verified": None,
                "length_match_reasonable": None,
                "semantic_or_entity_leak_found": None,
                "reviewer": None,
                "notes": None,
            }
        )

    risk_packet_path = audit_dir / "risk_review_packet.jsonl"
    risk_template_path = audit_dir / "risk_review_response_template.jsonl"
    audit_packet_path = audit_dir / "random40_blind_audit_packet.jsonl"
    audit_key_path = audit_dir / "random40_audit_key_private.jsonl"
    audit_template_path = audit_dir / "random40_audit_response_template.jsonl"
    null_path = output_dir / "question_mismatches_private.jsonl"
    null_packet_path = audit_dir / "question_null_audit25_packet.jsonl"
    null_template_path = audit_dir / "question_null_audit25_response_template.jsonl"
    write_jsonl_atomic(risk_packet_path, risk_packet)
    write_jsonl_atomic(risk_template_path, risk_template)
    write_jsonl_atomic(audit_packet_path, audit_packet)
    write_jsonl_atomic(audit_key_path, audit_key)
    write_jsonl_atomic(audit_template_path, audit_template)
    write_jsonl_atomic(null_path, null_mappings)
    write_jsonl_atomic(null_packet_path, null_packet)
    write_jsonl_atomic(null_template_path, null_template)

    manifest = {
        "schema_version": 1,
        "status": "WAITING_HUMAN_STAGE0_REVIEW",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "prepare_manifest_sha256": sha256_file(input_dir / "prepare_manifest.json"),
        "annotation_manifest_sha256": sha256_file(annotation_manifest_path),
        "annotation_output_sha256": annotation_manifest["output_sha256"],
        "bridge_targets": len(finalized),
        "preliminary_primary_eligible_targets": sum(row["primary_eligible_pre_review"] for row in finalized),
        "preliminary_primary_eligible_qids": len({row["qid"] for row in finalized if row["primary_eligible_pre_review"]}),
        "autoaccepted_primary_eligible_targets": len(audit_candidates),
        "autoaccepted_primary_eligible_qids": len({row["qid"] for row in audit_candidates}),
        "risk_review_rows": len(risk_rows),
        "risk_flags": dict(Counter(flag for row in finalized for flag in row["risk_flags"])),
        "random_audit_rows": len(audit_packet),
        "random_audit_critical_error_max": int(config["human_audit"]["critical_error_max"]),
        "question_null_mappings": len(null_mappings),
        "question_null_audit_rows": len(null_packet),
        "finalized_targets": {"path": str(finalized_path), "sha256": sha256_file(finalized_path)},
        "risk_packet": {"path": str(risk_packet_path), "sha256": sha256_file(risk_packet_path)},
        "random_audit_packet": {"path": str(audit_packet_path), "sha256": sha256_file(audit_packet_path)},
        "random_audit_key": {"path": str(audit_key_path), "sha256": sha256_file(audit_key_path)},
        "question_null": {"path": str(null_path), "sha256": sha256_file(null_path)},
        "question_null_audit_packet": {"path": str(null_packet_path), "sha256": sha256_file(null_packet_path)},
        "human_risk_review_complete": False,
        "human_random40_audit_complete": False,
        "human_question_null_audit_complete": False,
        "coverage_opened": False,
        "cell_labels_parsed": False,
        "repair_payload_parsed": False,
        "hidden_scores_computed": False,
        "subject_model_forward_count": 0,
        "behavioral_judge_call_count": 0,
        "candidate_annotator_call_count": annotation_manifest["candidate_annotator_call_count"],
        "legacy_candidate_semantics_parsed": False,
        "legacy_ner_semantics_parsed": False,
        "decision": "STOP_FOR_HUMAN_RISK_RANDOM40_AND_NULL_AUDIT",
    }
    manifest_path = output_dir / "stage0_llm_manifest.json"
    write_json_atomic(manifest_path, manifest)
    print(canonical_json(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle10_h14_llm_stage0.yaml"))
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        print("CYCLE10_H14_LLM_STAGE0_FINALIZE_CONTRACT_PASS")
        return
    finalize(args.config)


if __name__ == "__main__":
    main()
