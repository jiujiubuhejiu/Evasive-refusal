#!/usr/bin/env python3
"""Run one independent, qid-batched semantic annotation pass for H14 Stage 0."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from cycle10_h14_llm_stage0_common import (
    annotation_system_prompt,
    annotation_user_payload,
    append_jsonl_durable,
    canonical_json,
    contract_test,
    load_config,
    parse_strict_annotation,
    read_json,
    read_jsonl,
    sha256_file,
    validate_source_hashes,
    write_json_atomic,
)


def existing_records(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows = read_jsonl(path)
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        batch_id = str(row["batch_id"])
        if batch_id in result:
            raise ValueError(f"Duplicate annotation output batch_id={batch_id}")
        result[batch_id] = row
    return result


def generate_once(model: Any, tokenizer: Any, messages: list[dict[str, str]], max_new_tokens: int) -> str:
    import torch

    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    input_device = next(model.parameters()).device
    encoded = {key: value.to(input_device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    new_tokens = generated[0, encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def annotate(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    validate_source_hashes(config)
    input_dir = Path(config["paths"]["input"])
    annotation_dir = Path(config["paths"]["annotations"])
    prepare_manifest = read_json(input_dir / "prepare_manifest.json")
    if prepare_manifest.get("status") != "PREPARED_CELL_BLIND":
        raise PermissionError("Cell-blind prepare freeze is missing")
    if prepare_manifest.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Prepare/config binding mismatch")
    batch_path = input_dir / "annotation_batches_blind.jsonl"
    if sha256_file(batch_path) != prepare_manifest["annotation_batches_sha256"]:
        raise ValueError("Annotation input changed after prepare freeze")
    batches = read_jsonl(batch_path)
    if len(batches) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Unexpected annotation batch count")

    annotator = config["annotator"]
    snapshot = Path(annotator["snapshot_path"])
    if sha256_file(snapshot / "config.json") != str(annotator["config_sha256"]):
        raise ValueError("Annotator config hash mismatch")
    if sha256_file(snapshot / "tokenizer.json") != str(annotator["tokenizer_sha256"]):
        raise ValueError("Annotator tokenizer hash mismatch")
    if str(annotator["role"]) != "candidate_semantic_annotator_not_behavioral_judge":
        raise PermissionError("Model role is not the approved semantic annotator")

    annotation_dir.mkdir(parents=True, exist_ok=True)
    output_path = annotation_dir / "candidate_annotations.jsonl"
    manifest_path = annotation_dir / "annotation_manifest.json"
    completed = existing_records(output_path)
    batch_ids = [str(batch["batch_id"]) for batch in batches]
    if not set(completed).issubset(batch_ids):
        raise ValueError("Annotation output contains an unknown batch")

    running_manifest = {
        "schema_version": 1,
        "status": "RUNNING",
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "prepare_manifest_sha256": sha256_file(input_dir / "prepare_manifest.json"),
        "input_path": str(batch_path),
        "input_sha256": sha256_file(batch_path),
        "output_path": str(output_path),
        "model_id": annotator["model_id"],
        "model_revision": annotator["revision"],
        "model_role": annotator["role"],
        "do_sample": False,
        "schema_only_retries": int(annotator["schema_only_retries"]),
        "completed_batches": len(completed),
        "expected_batches": len(batches),
        "cell_labels_parsed": False,
        "repair_payload_parsed": False,
        "subject_outputs_forwarded": False,
        "behavioral_judge_call_count": 0,
        "subject_model_forward_count": 0,
    }
    write_json_atomic(manifest_path, running_manifest)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(int(config["seed"]))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map=str(annotator["device_map"]),
        low_cpu_mem_usage=True,
    )
    model.eval()
    system = annotation_system_prompt()
    retry_count = int(annotator["schema_only_retries"])
    max_new_tokens = int(annotator["max_new_tokens"])
    failures = 0
    started = time.time()
    for index, batch in enumerate(batches, 1):
        batch_id = str(batch["batch_id"])
        if batch_id in completed:
            print(f"annotation {index}/{len(batches)} resume-skip {batch_id}", flush=True)
            continue
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": annotation_user_payload(batch)},
        ]
        attempts: list[dict[str, Any]] = []
        parsed: dict[str, Any] | None = None
        for attempt_index in range(retry_count + 1):
            raw = generate_once(model, tokenizer, messages, max_new_tokens)
            error: str | None = None
            try:
                parsed = parse_strict_annotation(raw, list(batch["targets"]))
            except Exception as exc:  # schema failures are recorded verbatim
                error = f"{type(exc).__name__}: {exc}"
            attempts.append({"attempt": attempt_index, "raw": raw, "schema_error": error})
            if parsed is not None:
                break
            if attempt_index < retry_count:
                messages.extend(
                    [
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": (
                                "Schema-only correction: the previous response failed the frozen JSON "
                                f"contract with: {error}. Return the same semantic decisions as one bare "
                                "JSON object using exactly the required keys, target IDs, order, and enums. "
                                "The schema_version value must be the exact string "
                                "cycle10_h14_candidate_annotation_v1."
                            ),
                        },
                    ]
                )
        status = "SCHEMA_VALID" if parsed is not None else "SCHEMA_FAILED"
        failures += int(parsed is None)
        record = {
            "schema_version": 1,
            "batch_id": batch_id,
            "status": status,
            "attempts": attempts,
            "annotation": parsed,
            "candidate_annotator_calls": len(attempts),
            "behavioral_judge_calls": 0,
        }
        append_jsonl_durable(output_path, record)
        completed[batch_id] = record
        running_manifest["completed_batches"] = len(completed)
        running_manifest["schema_failed_batches"] = failures + sum(
            row.get("status") == "SCHEMA_FAILED" for key, row in completed.items() if key != batch_id
        )
        write_json_atomic(manifest_path, running_manifest)
        elapsed = time.time() - started
        print(
            f"annotation {index}/{len(batches)} {status} attempts={len(attempts)} "
            f"elapsed_s={elapsed:.1f}",
            flush=True,
        )

    all_rows = existing_records(output_path)
    failed = [batch_id for batch_id, row in all_rows.items() if row.get("status") != "SCHEMA_VALID"]
    final_status = "ANNOTATIONS_COMPLETE" if len(all_rows) == len(batches) and not failed else "ANNOTATIONS_NEED_SCHEMA_REVIEW"
    final_manifest = {
        **running_manifest,
        "status": final_status,
        "completed_batches": len(all_rows),
        "schema_failed_batches": len(failed),
        "schema_failed_batch_ids": failed,
        "output_sha256": sha256_file(output_path),
        "candidate_annotator_call_count": sum(int(row["candidate_annotator_calls"]) for row in all_rows.values()),
        "behavioral_judge_call_count": 0,
        "subject_model_forward_count": 0,
    }
    write_json_atomic(manifest_path, final_manifest)
    print(canonical_json(final_manifest))
    return final_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle10_h14_llm_stage0.yaml"))
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        print("CYCLE10_H14_LLM_ANNOTATOR_CONTRACT_PASS")
        return
    manifest = annotate(args.config)
    if manifest["status"] != "ANNOTATIONS_COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
