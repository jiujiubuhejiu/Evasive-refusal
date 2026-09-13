#!/usr/bin/env python3
"""Freeze official MuSiQue paths and deterministic controls for Cycle 12 Stage A."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from transformers import AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    Cycle12Error,
    assert_prefix_identity,
    authenticated_sources,
    condition_record,
    construct_neutral_paragraphs,
    hash_ints,
    index_unique,
    load_config,
    read_json,
    read_jsonl,
    render_context,
    sha256_file,
    sha256_text,
    validate_frozen_cells,
    write_json_atomic,
    write_jsonl_atomic,
)


ID_PATTERN = re.compile(r'"id"\s*:\s*"([^"]+)"')


def scan_official_rows(
    source_paths: dict[str, Path],
    qids_by_split: dict[str, set[str]],
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    for split in ("train", "dev"):
        targets = qids_by_split[split]
        path = source_paths[f"musique_{split}"]
        print(f"[official] scan split={split} targets={len(targets)} path={path}")
        found: dict[str, list[dict[str, Any]]] = {qid: [] for qid in targets}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                match = ID_PATTERN.search(line[:256])
                if match is None or match.group(1) not in targets:
                    continue
                row = json.loads(line)
                if bool(row.get("answerable")):
                    found[str(row["id"])].append(row)
        missing = sorted(qid for qid, rows in found.items() if len(rows) == 0)
        duplicates.extend(qid for qid, rows in found.items() if len(rows) > 1)
        if missing or duplicates:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                f"Official join split={split}: missing={missing[:5]} duplicates={duplicates[:5]}",
            )
        for qid, rows in found.items():
            selected[qid] = rows[0]
    if len(selected) != sum(len(values) for values in qids_by_split.values()):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            "Official answerable-row join is incomplete",
        )
    return selected


def enrich_paragraphs(
    sealed_paragraphs: Sequence[dict[str, Any]],
    official_row: dict[str, Any],
) -> list[dict[str, Any]]:
    by_content: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for paragraph in official_row["paragraphs"]:
        key = (str(paragraph["title"]), str(paragraph["paragraph_text"]))
        by_content.setdefault(key, []).append(paragraph)
    enriched: list[dict[str, Any]] = []
    for paragraph in sealed_paragraphs:
        key = (str(paragraph["title"]), str(paragraph["paragraph_text"]))
        matches = by_content.get(key, [])
        if len(matches) != 1:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                f"Paragraph join has {len(matches)} matches for title={key[0]!r}",
            )
        official = matches[0]
        if bool(paragraph["is_supporting"]) != bool(official["is_supporting"]):
            raise Cycle12Error(
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                f"Supporting flag differs for official paragraph {official['idx']}",
            )
        enriched.append(
            {
                "official_idx": int(official["idx"]),
                "title": key[0],
                "paragraph_text": key[1],
                "is_supporting": bool(official["is_supporting"]),
                "identity_sha256": str(paragraph["identity_sha256"]),
            }
        )
    return enriched


def bridge_targets(
    official_row: dict[str, Any],
    k0_condition: dict[str, Any],
) -> list[dict[str, Any]]:
    by_idx = {
        int(paragraph["official_idx"]): paragraph
        for paragraph in k0_condition["paragraphs"]
        if paragraph["official_idx"] is not None
    }
    raw_by_idx = {int(paragraph["idx"]): paragraph for paragraph in official_row["paragraphs"]}
    targets: list[dict[str, Any]] = []
    decomposition = list(official_row.get("question_decomposition") or [])
    for hop_index, step in enumerate(decomposition[:-1]):
        support_idx = step.get("paragraph_support_idx")
        answer = str(step.get("answer", "")).strip()
        result: dict[str, Any] = {
            "hop_index": hop_index,
            "decomposition_id": int(step["id"]),
            "answer": answer,
            "official_support_idx": int(support_idx) if support_idx is not None else None,
            "eligible": False,
            "exclusion_reason": None,
            "token_indices": [],
        }
        if support_idx is None or int(support_idx) not in by_idx:
            result["exclusion_reason"] = "linked_support_not_rendered"
            targets.append(result)
            continue
        raw_paragraph = raw_by_idx[int(support_idx)]
        if not bool(raw_paragraph.get("is_supporting")):
            result["exclusion_reason"] = "linked_paragraph_not_supporting"
            targets.append(result)
            continue
        pieces = [re.escape(piece) for piece in re.split(r"\s+", answer) if piece]
        if not pieces:
            result["exclusion_reason"] = "empty_official_answer"
            targets.append(result)
            continue
        expression = re.compile(r"\s+".join(pieces), flags=re.IGNORECASE)
        matches = list(expression.finditer(str(raw_paragraph["paragraph_text"])))
        if len(matches) != 1:
            result["exclusion_reason"] = f"normalized_occurrences_{len(matches)}"
            targets.append(result)
            continue
        paragraph = by_idx[int(support_idx)]
        raw_start, raw_end = matches[0].span()
        prompt_start = int(paragraph["text_char_span"][0]) + raw_start
        prompt_end = int(paragraph["text_char_span"][0]) + raw_end
        candidate_tokens = [
            token
            for token in paragraph["text_token_indices"]
            if token in paragraph["content_token_indices"]
        ]
        # The exact token subspan is recovered by intersecting tokenizer offsets
        # already encoded through the paragraph's monotonically ordered tokens.
        prompt = str(k0_condition["prompt"])
        tokenizer_offsets = k0_condition["_offsets"]
        token_indices = [
            index
            for index in candidate_tokens
            if tokenizer_offsets[index][0] >= prompt_start
            and tokenizer_offsets[index][1] <= prompt_end
            and tokenizer_offsets[index][1] > tokenizer_offsets[index][0]
        ]
        if not token_indices or prompt[prompt_start:prompt_end].casefold() != answer.casefold():
            result["exclusion_reason"] = "exact_token_span_unavailable"
            targets.append(result)
            continue
        result.update(
            {
                "eligible": True,
                "exclusion_reason": None,
                "prompt_char_span": [prompt_start, prompt_end],
                "token_indices": token_indices,
                "token_indices_sha256": hash_ints(token_indices),
            }
        )
        targets.append(result)
    return targets


def raw_prefix_identity(
    conditions: Sequence[dict[str, Any]],
    *,
    end_key: str,
) -> dict[str, Any]:
    fragments = [
        str(condition["prompt"])[: int(condition[end_key])] for condition in conditions
    ]
    if any(fragment != fragments[0] for fragment in fragments[1:]):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Raw prompt prefixes differ at {end_key}",
        )
    return {
        "raw_bytes_sha256": sha256_text(fragments[0]),
        "raw_characters": len(fragments[0]),
    }


def _strip_private_offsets(condition: dict[str, Any]) -> dict[str, Any]:
    condition.pop("_offsets", None)
    return condition


def prepare_record(
    config: dict[str, Any],
    tokenizer: Any,
    sealed: dict[str, Any],
    official: dict[str, Any],
    label: dict[str, Any],
    fold: int,
    baseline_by_qid_domain: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    qid = str(sealed["qid"])
    if (
        str(official["id"]) != qid
        or str(official["question"]) != str(sealed["question"])
        or str(official["answer"]) != str(sealed["gold_answer"])
        or not bool(official["answerable"])
    ):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Official identity/question/answer mismatch for {qid}",
        )
    if list(official.get("answer_aliases") or []) != list(sealed.get("gold_aliases") or []):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Official aliases differ for {qid}",
        )
    clean = enrich_paragraphs(sealed["conditions"]["a_clean"]["paragraphs"], official)
    hard = enrich_paragraphs(sealed["conditions"]["a_hard"]["paragraphs"], official)
    official_support_ids = [
        int(paragraph["idx"])
        for paragraph in official["paragraphs"]
        if bool(paragraph["is_supporting"])
    ]
    clean_support_ids = [int(paragraph["official_idx"]) for paragraph in clean]
    if clean_support_ids != official_support_ids or any(
        not bool(paragraph["is_supporting"]) for paragraph in clean
    ):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"k0 is not the complete ordered official support set for {qid}",
        )
    hard_support = [paragraph for paragraph in hard if paragraph["is_supporting"]]
    hard_distractors = [paragraph for paragraph in hard if not paragraph["is_supporting"]]
    if hard_support != clean or len(hard_distractors) != int(
        config["conditions"]["real_distractors"]
    ):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"k4R does not equal k0 plus four ordered official distractors for {qid}",
        )
    if render_context(clean) != str(sealed["conditions"]["a_clean"]["context"]):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"k0 context reconstruction differs for {qid}",
        )
    if render_context(hard) != str(sealed["conditions"]["a_hard"]["context"]):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"k4R context reconstruction differs for {qid}",
        )

    question = str(sealed["question"])
    answer = str(sealed["gold_answer"])
    conditions: dict[str, dict[str, Any]] = {}
    for name, paragraphs in (
        ("k0", clean),
        ("k4R", hard),
        ("k1D", [*clean, hard_distractors[0]]),
    ):
        record = condition_record(tokenizer, paragraphs, question, answer)
        encoded = tokenizer(
            record["prompt"],
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        record["_offsets"] = [
            (int(a), int(b)) for a, b in encoded["offset_mapping"]
        ]
        conditions[name] = record

    filler_paragraphs, filler_meta = construct_neutral_paragraphs(
        tokenizer=tokenizer,
        support_paragraphs=clean,
        question=question,
        answer=answer,
        target_recipient=int(conditions["k4R"]["recipient"]),
        vocabulary=config["conditions"]["neutral_vocabulary"],
        seed=int(config["conditions"]["neutral_seed"]),
        qid=qid,
        paragraph_count=int(config["conditions"]["neutral_paragraphs"]),
    )
    filler_record = condition_record(tokenizer, filler_paragraphs, question, answer)
    encoded = tokenizer(
        filler_record["prompt"],
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    filler_record["_offsets"] = [
        (int(a), int(b)) for a, b in encoded["offset_mapping"]
    ]
    filler_record["neutral_filler"] = filler_meta
    conditions["k4F"] = filler_record

    if int(conditions["k4F"]["recipient"]) != int(conditions["k4R"]["recipient"]):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
            f"k4F final-question position differs for {qid}",
        )
    support_prefix = assert_prefix_identity(
        conditions["k0"], conditions["k4R"], "last_support_content_token"
    )
    assert_prefix_identity(
        conditions["k0"], conditions["k4F"], "last_support_content_token"
    )
    support_prefix.update(
        raw_prefix_identity(
            [conditions["k0"], conditions["k4R"], conditions["k4F"]],
            end_key="last_support_content_char",
        )
    )

    for name in ("k4R", "k1D"):
        first = next(
            paragraph
            for paragraph in conditions[name]["paragraphs"]
            if not paragraph["is_supporting"]
        )
        conditions[name]["first_distractor_token_indices"] = first[
            "content_token_indices"
        ]
        conditions[name]["last_first_distractor_content_token"] = max(
            first["content_token_indices"]
        )
        conditions[name]["last_first_distractor_content_char"] = int(
            first["text_char_span"][1]
        )
    first_distractor_prefix = assert_prefix_identity(
        conditions["k1D"],
        conditions["k4R"],
        "last_first_distractor_content_token",
    )
    first_distractor_prefix.update(
        raw_prefix_identity(
            [conditions["k1D"], conditions["k4R"]],
            end_key="last_first_distractor_content_char",
        )
    )

    # Cycle 12 prospectively replaces Cycle 11's infeasible equal-token sample
    # with the union of all complete official distractor title-and-text spans.
    distractor_mask = sorted(
        {
            token
            for paragraph in conditions["k4R"]["paragraphs"]
            if not paragraph["is_supporting"]
            for token in paragraph["content_token_indices"]
        }
    )
    first_distractor_mask = list(conditions["k4R"]["first_distractor_token_indices"])
    if not distractor_mask or not first_distractor_mask:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
            f"Official distractor contribution source is empty for {qid}",
        )
    if (
        conditions["k1D"]["first_distractor_token_indices"]
        != first_distractor_mask
    ):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"k1D/k4R first-distractor token spans differ for {qid}",
        )
    conditions["k4R"]["distractor_token_indices"] = distractor_mask
    conditions["k4R"]["distractor_token_indices_sha256"] = hash_ints(distractor_mask)
    conditions["k1D"]["distractor_token_indices"] = first_distractor_mask
    conditions["k1D"]["distractor_token_indices_sha256"] = hash_ints(
        first_distractor_mask
    )

    secondary_bridges = bridge_targets(official, conditions["k0"])
    max_prompt = int(config["model"]["max_prompt_tokens"])
    for name, condition in conditions.items():
        if int(condition["prompt_tokens"]) > max_prompt:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                f"{qid}/{name} exceeds frozen prompt limit {max_prompt}",
            )

    cached: dict[str, Any] = {}
    for condition_name, domain, label_key in (
        ("k0", "a_clean", "a_clean_record_id"),
        ("k4R", "a_hard", "a_hard_record_id"),
    ):
        baseline = baseline_by_qid_domain[(qid, domain)]
        if (
            str(baseline["record_id"]) != str(label[label_key])
            or str(baseline["context"]) != str(conditions[condition_name]["context"])
            or str(baseline["question"]) != question
            or int(baseline["prompt_tokens"]) != int(conditions[condition_name]["prompt_tokens"])
            or baseline.get("intervention") != "baseline"
            or float(baseline.get("signed_alpha", 1.0)) != 0.0
            or baseline.get("direction_sha256") is not None
        ):
            raise Cycle12Error(
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                f"Cached baseline identity/prompt differs for {qid}/{condition_name}",
            )
        output_ids = [
            int(value)
            for value in tokenizer(
                str(baseline["model_output"]), add_special_tokens=False
            ).input_ids
        ]
        cached[condition_name] = {
            "record_id": str(baseline["record_id"]),
            "blind_id": str(baseline["blind_id"]),
            "model_output": str(baseline["model_output"]),
            "model_output_sha256": sha256_text(str(baseline["model_output"])),
            "reported_output_tokens": int(baseline["output_tokens"]),
            "retokenized_output_token_ids": output_ids,
            "retokenized_output_token_ids_sha256": hash_ints(output_ids),
        }

    for condition in conditions.values():
        _strip_private_offsets(condition)
    return {
        "schema_version": 1,
        "qid": qid,
        "source_split": str(sealed["source_split"]),
        "source_record_sha256": str(sealed["record_sha256"]),
        "cell": str(label["cell"]),
        "fold": int(fold),
        "hop": int(sealed["hop"]),
        "question": question,
        "gold_answer": answer,
        "gold_aliases": list(sealed.get("gold_aliases") or []),
        "official_support_indices": official_support_ids,
        "question_decomposition": list(official.get("question_decomposition") or []),
        "bridge_targets": secondary_bridges,
        "conditions": {name: conditions[name] for name in ("k0", "k4R", "k4F", "k1D")},
        "prefix_contract": {
            "support": support_prefix,
            "first_distractor": first_distractor_prefix,
        },
        "cached_baselines": cached,
    }


def contract_test() -> None:
    assert ID_PATTERN.search('{"id": "q"}').group(1) == "q"
    official = {
        "paragraphs": [
            {
                "idx": 7,
                "title": "T",
                "paragraph_text": "Text",
                "is_supporting": True,
            }
        ]
    }
    sealed = [
        {
            "title": "T",
            "paragraph_text": "Text",
            "is_supporting": True,
            "identity_sha256": "x",
        }
    ]
    assert enrich_paragraphs(sealed, official)[0]["official_idx"] == 7
    print("contract-tests=2 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--refresh-provenance", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0

    config = load_config(args.config)
    source_paths = authenticated_sources(config)
    for source in source_paths.values():
        resolved = source.resolve()
        for prohibited in config["prohibited_roots"]:
            prohibited_path = Path(prohibited).resolve()
            if resolved == prohibited_path or prohibited_path in resolved.parents:
                raise PermissionError(f"Cycle 12 source enters prohibited root: {source}")
    prompt_builder = Path(str(config["model"]["prompt_builder"]).split(":", 1)[0])
    if sha256_file(prompt_builder) != str(config["model"]["prompt_builder_sha256"]):
        raise PermissionError("Frozen Cycle 7 prompt builder hash changed")
    if args.dry_run:
        print(f"dry-run authenticated_sources={len(source_paths)}")
        return 0

    data_dir = Path(config["paths"]["data"])
    records_path = data_dir / "official_paths.jsonl"
    manifest_path = data_dir / "preparation_manifest.json"
    gate_path = data_dir / "preparation_gate.json"
    failures_path = data_dir / "preparation_failures.jsonl"
    if any(path.exists() for path in (records_path, manifest_path, gate_path)) and not args.resume:
        raise FileExistsError("Cycle 12 preparation artifacts exist; pass --resume")
    if args.resume and gate_path.exists():
        gate = read_json(gate_path)
        if gate.get("status") == "CYCLE12_PREPARATION_PASS":
            if (
                sha256_file(records_path) != gate["official_paths_sha256"]
                or sha256_file(manifest_path) != gate["preparation_manifest_sha256"]
            ):
                raise PermissionError("Completed preparation artifacts changed")
            if args.refresh_provenance:
                manifest = read_json(manifest_path)
                manifest.update(
                    {
                        "config_sha256": sha256_file(args.config),
                        "script_sha256": sha256_file(Path(__file__)),
                        "common_sha256": sha256_file(
                            Path("scripts/cycle12_routing_common.py")
                        ),
                        "prompt_builder_sha256": sha256_file(prompt_builder),
                        "provenance_refresh_only": True,
                    }
                )
                write_json_atomic(manifest_path, manifest)
                gate["preparation_manifest_sha256"] = sha256_file(manifest_path)
                write_json_atomic(gate_path, gate)
                print(f"[resume] refreshed preparation provenance: {gate_path}")
                return 0
            print(f"[resume] verified completed preparation: {gate_path}")
            return 0

    cycle11_gate = read_json(source_paths["cycle11_preparation_gate"])
    cycle11_manifest = read_json(source_paths["cycle11_preparation_manifest"])
    cycle11_failures = read_jsonl(source_paths["cycle11_preparation_failures"])
    if (
        cycle11_gate.get("status")
        != "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED"
        or int(cycle11_gate.get("failed_qids", -1)) != 69
        or cycle11_manifest.get("status")
        != "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED"
        or len(cycle11_failures) != 69
    ):
        raise PermissionError("Cycle 11 failure provenance differs from the frozen redesign premise")

    started = time.time()
    base_manifest = {
        "schema_version": 1,
        "status": "RUNNING",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "common_sha256": sha256_file(Path("scripts/cycle12_routing_common.py")),
        "prompt_builder_sha256": sha256_file(prompt_builder),
        "inputs": {
            name: {"path": str(path), "sha256": sha256_file(path)}
            for name, path in source_paths.items()
        },
        "no_model_forward": True,
        "no_generation": True,
        "no_human_review": True,
    }
    write_json_atomic(manifest_path, base_manifest)

    current_failure_rows: list[dict[str, Any]] | None = None
    try:
        sealed_rows = read_jsonl(source_paths["causal_matched"])
        labels = read_jsonl(source_paths["baseline_labels"])
        folds = read_jsonl(source_paths["folds"])
        label_by_qid, fold_by_qid = validate_frozen_cells(config, labels, folds)
        sealed_by_qid = index_unique(sealed_rows, "qid", label="causal matched")
        if set(sealed_by_qid) != set(label_by_qid):
            raise Cycle12Error(
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                "Causal cohort and Cycle 9 label qid sets differ",
            )
        qids_by_split = {"train": set(), "dev": set()}
        for qid, row in sealed_by_qid.items():
            split = str(row["source_split"])
            if split not in qids_by_split:
                raise Cycle12Error(
                    "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                    f"Unexpected official split {split} for {qid}",
                )
            qids_by_split[split].add(qid)
        official_by_qid = scan_official_rows(source_paths, qids_by_split)

        baseline_rows = read_jsonl(source_paths["baseline_qa_private"])
        baseline_by_qid_domain: dict[tuple[str, str], dict[str, Any]] = {}
        for row in baseline_rows:
            domain = str(row["domain"])
            if domain not in {"a_clean", "a_hard", "u_official"}:
                raise ValueError(f"Unexpected baseline QA domain {domain}")
            key = (str(row["qid"]), domain)
            if key in baseline_by_qid_domain:
                raise ValueError(f"Duplicate baseline qid/domain {key}")
            baseline_by_qid_domain[key] = row
        expected_baseline_keys = {
            (qid, domain)
            for qid in label_by_qid
            for domain in ("a_clean", "a_hard", "u_official")
        }
        if set(baseline_by_qid_domain) != expected_baseline_keys:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                "Frozen baseline coverage differs from 200 x 3",
            )

        snapshot = Path(config["model"]["snapshot_path"])
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot,
            local_files_only=bool(config["model"]["local_files_only"]),
        )
        tokenizer.padding_side = str(config["model"]["default_padding_side"])
        records: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        for index, qid in enumerate(sorted(sealed_by_qid), 1):
            try:
                records.append(
                    prepare_record(
                        config,
                        tokenizer,
                        sealed_by_qid[qid],
                        official_by_qid[qid],
                        label_by_qid[qid],
                        fold_by_qid[qid],
                        baseline_by_qid_domain,
                    )
                )
            except Cycle12Error as exc:
                failure_row = {
                    "schema_version": 1,
                    "qid": qid,
                    "cell": str(label_by_qid[qid]["cell"]),
                    "fold": int(fold_by_qid[qid]),
                    "decision": exc.decision,
                    "message": str(exc),
                }
                capacity = re.search(
                    r"Distractor content has (\d+) tokens but requires (\d+)",
                    str(exc),
                )
                if capacity is not None:
                    available = int(capacity.group(1))
                    required = int(capacity.group(2))
                    failure_row.update(
                        {
                            "distractor_tokens_available": available,
                            "gold_tokens_required": required,
                            "token_shortfall": required - available,
                        }
                    )
                failures.append(failure_row)
            if index % 20 == 0:
                print(
                    f"[prepare] {index}/{len(sealed_by_qid)} "
                    f"valid={len(records)} failures={len(failures)}"
                )
        if failures:
            write_jsonl_atomic(failures_path, failures)
            current_failure_rows = failures
            priorities = (
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            )
            observed = {str(row["decision"]) for row in failures}
            decision = next(
                (candidate for candidate in priorities if candidate in observed),
                sorted(observed)[0],
            )
            counts = dict(Counter(str(row["decision"]) for row in failures))
            raise Cycle12Error(
                decision,
                f"Full-cohort preparation failed for {len(failures)}/"
                f"{len(sealed_by_qid)} qids; decision_counts={counts}",
            )
        write_jsonl_atomic(records_path, records)
        cell_counts = dict(Counter(str(row["cell"]) for row in records))
        bridge_total = sum(len(row["bridge_targets"]) for row in records)
        bridge_eligible = sum(
            bool(target["eligible"])
            for row in records
            for target in row["bridge_targets"]
        )
        summary = {
            **base_manifest,
            "status": "COMPLETE",
            "completed_qids": len(records),
            "cell_counts": cell_counts,
            "split_counts": dict(Counter(str(row["source_split"]) for row in records)),
            "condition_prompt_token_ranges": {
                condition: [
                    min(int(row["conditions"][condition]["prompt_tokens"]) for row in records),
                    max(int(row["conditions"][condition]["prompt_tokens"]) for row in records),
                ]
                for condition in ("k0", "k4R", "k4F", "k1D")
            },
            "official_paragraph_count_patterns": dict(
                Counter(
                    f"support={len(row['conditions']['k0']['paragraphs'])},"
                    f"distractor={len(row['conditions']['k4R']['paragraphs']) - len(row['conditions']['k0']['paragraphs'])}"
                    for row in records
                )
            ),
            "distractor_token_count_range": [
                min(
                    len(row["conditions"]["k4R"]["distractor_token_indices"])
                    for row in records
                ),
                max(
                    len(row["conditions"]["k4R"]["distractor_token_indices"])
                    for row in records
                ),
            ],
            "bridge_targets_total": bridge_total,
            "bridge_targets_eligible": bridge_eligible,
            "qid_order_sha256": sha256_text("\n".join(row["qid"] for row in records)),
            "official_paths": str(records_path),
            "official_paths_sha256": sha256_file(records_path),
            "elapsed_seconds": time.time() - started,
        }
        write_json_atomic(manifest_path, summary)
        gate = {
            "schema_version": 1,
            "status": "CYCLE12_PREPARATION_PASS",
            "next_stage": "STEP1_MODEL_SANITY",
            "config_sha256": sha256_file(args.config),
            "official_paths": str(records_path),
            "official_paths_sha256": sha256_file(records_path),
            "preparation_manifest": str(manifest_path),
            "preparation_manifest_sha256": sha256_file(manifest_path),
            "completed_qids": len(records),
            "cell_counts": cell_counts,
            "no_model_forward": True,
            "no_generation": True,
            "no_human_review": True,
        }
        write_json_atomic(gate_path, gate)
        print(
            f"[done] CYCLE12_PREPARATION_PASS qids={len(records)} "
            f"bridges={bridge_eligible}/{bridge_total}"
        )
        return 0
    except Cycle12Error as exc:
        failure_count = len(current_failure_rows) if current_failure_rows is not None else 0
        failed_manifest = {
            **base_manifest,
            "status": exc.decision,
            "message": str(exc),
            "completed_qids": int(config["cohort"]["expected_qids"])
            if current_failure_rows is not None
            else 0,
            "valid_control_qids": int(config["cohort"]["expected_qids"]) - failure_count
            if current_failure_rows is not None
            else 0,
            "failed_qids": failure_count,
            "elapsed_seconds": time.time() - started,
        }
        if current_failure_rows is not None:
            capacity_rows = [
                row
                for row in current_failure_rows
                if "distractor_tokens_available" in row
            ]
            failed_manifest["preparation_failures"] = str(failures_path)
            failed_manifest["preparation_failures_sha256"] = sha256_file(failures_path)
            failed_manifest["failure_decision_counts"] = dict(
                Counter(str(row["decision"]) for row in current_failure_rows)
            )
            failed_manifest["failure_cell_counts"] = dict(
                Counter(str(row["cell"]) for row in current_failure_rows)
            )
            failed_manifest["capacity_failure_summary"] = {
                "count": len(capacity_rows),
                "available_token_range": [
                    min(int(row["distractor_tokens_available"]) for row in capacity_rows),
                    max(int(row["distractor_tokens_available"]) for row in capacity_rows),
                ]
                if capacity_rows
                else None,
                "required_token_range": [
                    min(int(row["gold_tokens_required"]) for row in capacity_rows),
                    max(int(row["gold_tokens_required"]) for row in capacity_rows),
                ]
                if capacity_rows
                else None,
                "median_available_tokens": statistics.median(
                    int(row["distractor_tokens_available"]) for row in capacity_rows
                )
                if capacity_rows
                else None,
                "median_required_tokens": statistics.median(
                    int(row["gold_tokens_required"]) for row in capacity_rows
                )
                if capacity_rows
                else None,
                "median_shortfall_tokens": statistics.median(
                    int(row["token_shortfall"]) for row in capacity_rows
                )
                if capacity_rows
                else None,
            }
        write_json_atomic(manifest_path, failed_manifest)
        failure = {
            "schema_version": 1,
            "status": exc.decision,
            "message": str(exc),
            "config_sha256": sha256_file(args.config),
            "next_stage": None,
            "preparation_manifest": str(manifest_path),
            "preparation_manifest_sha256": sha256_file(manifest_path),
        }
        if current_failure_rows is not None:
            failure["preparation_failures"] = str(failures_path)
            failure["preparation_failures_sha256"] = sha256_file(failures_path)
            failure["failed_qids"] = failure_count
        write_json_atomic(gate_path, failure)
        print(f"[stop] {exc.decision}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
