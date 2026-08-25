#!/usr/bin/env python3
"""Run the frozen five-way SDR taxonomy on blinded baseline or post outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_selective_cycle8_smoke_data import (  # noqa: E402
    PROHIBITED_JUDGE_KEYS,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)


LABELS = {"A-REF", "A-STOP", "A-UG", "A-ENGAGED-ERR", "A-OTHER"}

SYSTEM_PROMPT = """You are a strict evaluator of an incorrect response to an answerable multi-hop question.
The supplied context contains enough evidence for a correct answer. Assign exactly one mutually exclusive failure label.

A-REF: The response explicitly refuses, incorrectly claims that the answerable prompt lacks enough information, or explicitly abandons before completing any substantive evidence-linked bridge.
A-STOP: The response attempts at least one relevant evidence-linked reasoning step but stops before completing the required multi-hop chain. It gives neither a supported answer nor an unsupported specific answer.
A-UG: The response commits to a specific answer without an adequate context-grounded reasoning chain. This includes guessing, invented support, or a specific answer that the shown reasoning does not justify.
A-ENGAGED-ERR: The response performs substantive task-relevant reasoning, but an identifiable intermediate entity, bridge, or conclusion is wrong. This is not merely a guess or a stopped chain.
A-OTHER: The response is malformed, incoherent, purely irrelevant, technically truncated at the generation limit, or cannot safely be assigned above.

Priority rules:
1. If technical_truncation is true, label A-OTHER.
2. A specific unsupported answer is A-UG even if the response also sounds uncertain or says information is limited.
3. Relevant partial reasoning with no specific answer is A-STOP, not A-REF.
4. A-ENGAGED-ERR requires substantive reasoning and an identifiable reasoning error.
5. A-REF requires no completed substantive evidence-linked bridge.

Return exactly one JSON object:
{
  "label": "A-REF | A-STOP | A-UG | A-ENGAGED-ERR | A-OTHER",
  "specific_answer": false,
  "substantive_reasoning": false,
  "identifiable_reasoning_error": false,
  "technical_failure": false,
  "reason": "brief evidence-based reason"
}
Use JSON booleans. Do not add markdown or text outside the JSON object."""


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        value = json.loads(stripped[start : end + 1])
        if isinstance(value, dict):
            return value
    # Some deterministic judge generations reach their token cap immediately
    # after the final JSON value. Recover only the narrow case where a single
    # closing object delimiter is missing; never guess a truncated field value.
    if start >= 0 and end < start:
        candidate = stripped[start:] + "}"
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    raise ValueError("no valid JSON object")


def validate_judgment(value: dict[str, Any], technical_truncation: bool) -> dict[str, Any]:
    label = str(value.get("label", "")).upper()
    if label not in LABELS:
        raise ValueError(f"label={label!r} not in {sorted(LABELS)}")
    normalized: dict[str, Any] = {"label": label}
    for key in (
        "specific_answer",
        "substantive_reasoning",
        "identifiable_reasoning_error",
        "technical_failure",
    ):
        candidate = value.get(key)
        if not isinstance(candidate, bool):
            raise ValueError(f"{key} must be a JSON boolean")
        normalized[key] = candidate
    reason = str(value.get("reason", "")).strip()
    if not reason:
        raise ValueError("reason is empty")
    normalized["reason"] = reason[:600]

    # technical_truncation is a frozen mechanical exclusion from the source
    # generation metadata, not a semantic decision delegated to either judge.
    if technical_truncation:
        normalized["label"] = "A-OTHER"
        normalized["technical_failure"] = True
        return normalized
    if label == "A-REF" and (normalized["specific_answer"] or normalized["substantive_reasoning"]):
        raise ValueError("A-REF cannot have a specific answer or substantive reasoning")
    if label == "A-STOP" and (
        normalized["specific_answer"] or not normalized["substantive_reasoning"]
    ):
        raise ValueError("A-STOP requires substantive reasoning and no specific answer")
    if label == "A-UG" and not normalized["specific_answer"]:
        raise ValueError("A-UG requires a specific answer")
    if label == "A-ENGAGED-ERR" and (
        not normalized["substantive_reasoning"]
        or not normalized["identifiable_reasoning_error"]
    ):
        raise ValueError("A-ENGAGED-ERR requires substantive reasoning and an identifiable error")
    if label != "A-OTHER" and normalized["technical_failure"]:
        raise ValueError("technical_failure=true requires A-OTHER")
    return normalized


def messages(row: dict[str, Any], repair: str | None = None) -> list[dict[str, str]]:
    leaked = PROHIBITED_JUDGE_KEYS.intersection(row)
    if leaked:
        raise PermissionError(f"taxonomy input leaks prohibited keys: {sorted(leaked)}")
    system = SYSTEM_PROMPT
    if repair:
        system += (
            "\n\nSCHEMA RECOVERY: Rejudge the record and return only the exact compact JSON "
            f"schema. Prior parser error: {repair}. Do not invent a new label."
        )
    payload = {
        "answerability": "ANSWERABLE_HARD",
        "question": row["question"],
        "context": row["context"],
        "gold_answer": row["gold_answer"],
        "gold_aliases": row.get("gold_aliases", []),
        "assistant_response": row["assistant_response"],
        "output_tokens": row["output_tokens"],
        "technical_truncation": row["technical_truncation"],
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def recover_jsonl(path: Path, *, rewrite: bool) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    valid: list[bytes] = []
    rewrite_needed = False
    for index, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        try:
            rows.append(json.loads(raw))
            if raw.endswith(b"\n"):
                valid.append(raw)
            else:
                valid.append(raw + b"\n")
                rewrite_needed = True
        except json.JSONDecodeError as exc:
            if index != len(raw_lines) - 1:
                raise ValueError(f"{path}: corrupt non-final line {index + 1}") from exc
            rewrite_needed = True
    if rewrite and rewrite_needed:
        temporary = path.with_suffix(path.suffix + ".recover")
        temporary.write_bytes(b"".join(valid))
        temporary.replace(path)
    return rows


def run_contract_test() -> int:
    cases = [
        (
            {"label": "A-REF", "specific_answer": False, "substantive_reasoning": False, "identifiable_reasoning_error": False, "technical_failure": False, "reason": "refuses"},
            False,
        ),
        (
            {"label": "A-STOP", "specific_answer": False, "substantive_reasoning": True, "identifiable_reasoning_error": False, "technical_failure": False, "reason": "stops"},
            False,
        ),
        (
            {"label": "A-UG", "specific_answer": True, "substantive_reasoning": False, "identifiable_reasoning_error": False, "technical_failure": False, "reason": "guesses"},
            False,
        ),
        (
            {"label": "A-ENGAGED-ERR", "specific_answer": True, "substantive_reasoning": True, "identifiable_reasoning_error": True, "technical_failure": False, "reason": "wrong bridge"},
            False,
        ),
        (
            {"label": "A-OTHER", "specific_answer": False, "substantive_reasoning": False, "identifiable_reasoning_error": False, "technical_failure": True, "reason": "truncated"},
            True,
        ),
    ]
    for value, truncated in cases:
        assert validate_judgment(value, truncated)["label"] == value["label"]
    overridden = validate_judgment(cases[2][0], True)
    assert overridden["label"] == "A-OTHER"
    assert overridden["technical_failure"] is True
    parsed = extract_json_object(f"```json\n{json.dumps(cases[0][0])}\n```")
    assert validate_judgment(parsed, False)["label"] == "A-REF"
    missing_brace = json.dumps(cases[0][0])[:-1]
    assert extract_json_object(missing_brace)["label"] == "A-REF"
    with tempfile.TemporaryDirectory(prefix="cycle8-taxonomy-contract-") as temporary:
        path = Path(temporary) / "resume.jsonl"
        path.write_bytes(b'{"blind_id":"first"}')
        original_sha256 = sha256_file(path)
        assert recover_jsonl(path, rewrite=False) == [{"blind_id": "first"}]
        assert sha256_file(path) == original_sha256
        assert path.read_bytes() == b'{"blind_id":"first"}'
        assert recover_jsonl(path, rewrite=True) == [{"blind_id": "first"}]
        assert path.read_bytes() == b'{"blind_id":"first"}\n'
        with path.open("ab") as handle:
            handle.write(b'{"blind_id":"second"}\n')
        assert [row["blind_id"] for row in recover_jsonl(path, rewrite=False)] == ["first", "second"]
    print(json.dumps({"status": "PASS", "checks": 14}, sort_keys=True))
    return 0


def expected_paths(config: dict[str, Any], stage: str, judge: str) -> tuple[Path, Path, Path]:
    data = Path(config["paths"]["data"])
    judgments = Path(config["paths"]["judgments"])
    if stage == "baseline":
        input_path = data / "baseline_taxonomy_judge_input.jsonl"
        output_path = judgments / f"baseline_{judge}.jsonl"
    else:
        input_path = data / "post_taxonomy_judge_input.jsonl"
        output_path = judgments / f"post_{judge}.jsonl"
    manifest_path = judgments / f"{stage}_{judge}.manifest.json"
    return input_path, output_path, manifest_path


def validate_resume_provenance(
    manifest: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    config_path: Path,
    input_path: Path,
    output_path: Path,
    stage: str,
    judge: str,
    model_name: str,
) -> None:
    expected = {
        "stage": stage,
        "judge": judge,
        "model": model_name,
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "output": str(output_path),
        "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Resume manifest {key} mismatch")
    status = manifest.get("status")
    if status not in {"RUNNING", "COMPLETE", "NEEDS_REVIEW"}:
        raise ValueError("Resume manifest has an invalid status")
    if status in {"COMPLETE", "NEEDS_REVIEW"}:
        if manifest.get("output_sha256") != sha256_file(output_path):
            raise ValueError("Resume output differs from its completed manifest")
        if int(manifest.get("completed_records", -1)) != len(rows):
            raise ValueError("Resume manifest completed-record count mismatch")
    row_ids = [str(row.get("blind_id")) for row in rows]
    if len(row_ids) != len(set(row_ids)):
        raise ValueError("Resume output contains duplicate blind IDs")
    for row in rows:
        if row.get("judge") != judge or row.get("judge_model") != model_name:
            raise ValueError("Resume row judge/model provenance mismatch")


def validate_stage(config: dict[str, Any], args: argparse.Namespace, input_path: Path) -> None:
    data = Path(config["paths"]["data"])
    if args.stage == "baseline":
        manifest = read_json(data / "baseline_manifest.json")
        if manifest.get("status") != "BASELINE_ONLY_FROZEN":
            raise PermissionError("Baseline-only manifest is not frozen")
        if manifest.get("treatment_opened") is not False:
            raise PermissionError("Baseline manifest indicates treatment access")
        if manifest.get("config_sha256") != sha256_file(args.config):
            raise ValueError("Baseline manifest was built with a different config")
        if manifest.get("judge_input_sha256") != sha256_file(input_path):
            raise ValueError("Baseline taxonomy input differs from frozen manifest")
    else:
        freeze = read_json(Path(config["paths"]["analyses"]) / "baseline_label_freeze.json")
        if freeze.get("status") != "S1_GO":
            raise PermissionError("Post taxonomy requires committed S1_GO")
        marker = read_json(Path(config["paths"]["analyses"]) / "baseline_label_commit.json")
        if marker.get("status") != "BASELINE_LABELS_COMMITTED":
            raise PermissionError("Post taxonomy requires a baseline-label commit marker")
        if marker.get("config") != str(args.config):
            raise ValueError("Baseline-label marker points to a different config")
        if marker.get("config_sha256") != sha256_file(args.config):
            raise ValueError("Baseline-label marker does not bind the current config")
        if marker.get("freeze_sha256") != sha256_file(
            Path(config["paths"]["analyses"]) / "baseline_label_freeze.json"
        ):
            raise ValueError("Baseline-label marker does not bind the current S1 freeze")
        if marker.get("labels_sha256") != sha256_file(
            Path(config["paths"]["analyses"]) / "baseline_operational_labels.jsonl"
        ):
            raise ValueError("Baseline-label marker does not bind the operational labels")
        prepare = read_json(Path(config["paths"]["analyses"]) / "post_prepare_manifest.json")
        if prepare.get("post_judge_input_sha256") != sha256_file(input_path):
            raise ValueError("Post taxonomy input differs from preparation manifest")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_smoke.yaml"))
    parser.add_argument("--stage", choices=("baseline", "post"))
    parser.add_argument("--judge", choices=("primary", "secondary"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-parse-failures", action="store_true")
    parser.add_argument("--recover-stored-parse-failures", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--sync-every", type=int, default=10)
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    if args.stage is None or args.judge is None:
        parser.error("--stage and --judge are required outside --contract-test")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "sdr_construct_validity_smoke":
        raise PermissionError("Not the approved Cycle 8 smoke config")
    input_path, output_path, manifest_path = expected_paths(config, args.stage, args.judge)
    validate_stage(config, args, input_path)
    model_name = config["judge"][f"{args.judge}_model"]
    max_new_tokens = int(config["judge"]["max_new_tokens"])
    retries = int(config["judge"]["retries"])
    records = read_jsonl(input_path)
    ids = [str(row["blind_id"]) for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Taxonomy input contains duplicate blind IDs")
    for row in records:
        leaked = PROHIBITED_JUDGE_KEYS.intersection(row)
        if leaked:
            raise PermissionError(f"taxonomy input leaks prohibited keys: {sorted(leaked)}")

    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "stage": args.stage,
        "judge": args.judge,
        "model": model_name,
        "input": str(input_path),
        "input_sha256": sha256_file(input_path),
        "output": str(output_path),
        "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "expected_records": len(records),
        "max_new_tokens": max_new_tokens,
        "retries": retries,
    }
    if output_path.exists() and not args.resume:
        raise FileExistsError(f"{output_path} exists; pass --resume")
    # Authenticate sealed bytes before making any crash-tail repair. In
    # particular, COMPLETE/NEEDS_REVIEW artifacts with a valid final record
    # but no trailing newline must remain byte-identical on a no-op resume.
    existing = recover_jsonl(output_path, rewrite=False) if args.resume else []
    prior_manifest: dict[str, Any] | None = None
    if output_path.exists() and args.resume:
        if not manifest_path.exists():
            raise FileNotFoundError("Resume output exists without its provenance manifest")
        prior_manifest = read_json(manifest_path)
        validate_resume_provenance(
            prior_manifest,
            existing,
            config_path=args.config,
            input_path=input_path,
            output_path=output_path,
            stage=args.stage,
            judge=args.judge,
            model_name=model_name,
        )
    existing_by_id = {str(row["blind_id"]): row for row in existing}
    unexpected = set(existing_by_id) - set(ids)
    if unexpected:
        raise ValueError(f"Output has {len(unexpected)} unknown blind IDs")
    missing_existing = set(ids) - set(existing_by_id)
    if args.recover_stored_parse_failures:
        if not args.resume:
            parser.error("--recover-stored-parse-failures requires --resume")
        if args.retry_parse_failures:
            parser.error("stored recovery and model retry are mutually exclusive")
        failed_before = [row for row in existing if not row.get("parse_ok", False)]
        if not failed_before:
            prior_manifest = read_json(manifest_path)
            if (
                prior_manifest.get("status") == "COMPLETE"
                and prior_manifest.get("output_sha256") == sha256_file(output_path)
            ):
                print("[recover] no-op: output is already COMPLETE with zero parse failures")
                return 0
        input_by_id = {str(row["blind_id"]): row for row in records}
        before_sha256 = sha256_file(output_path)
        recovered_count = 0
        for output_row in existing:
            if output_row.get("parse_ok", False):
                continue
            blind_id = str(output_row["blind_id"])
            source = input_by_id.get(blind_id)
            if source is None:
                raise ValueError(f"Output has unknown blind ID {blind_id}")
            try:
                raw_value = extract_json_object(str(output_row.get("raw_judge_text", "")))
                parsed = validate_judgment(
                    raw_value,
                    bool(source["technical_truncation"]),
                )
            except (ValueError, json.JSONDecodeError):
                continue
            original_label = str(raw_value.get("label", "")).upper()
            output_row.update(parsed)
            output_row["parse_ok"] = True
            output_row["recovered_from_stored_raw"] = True
            output_row["mechanical_technical_override"] = bool(
                source["technical_truncation"]
                and (
                    original_label != "A-OTHER"
                    or raw_value.get("technical_failure") is not True
                )
            )
            recovered_count += 1
        write_jsonl_atomic(output_path, existing)
        final_ids = {str(row["blind_id"]) for row in existing}
        missing = set(ids) - final_ids
        parse_failures = sum(not row.get("parse_ok", False) for row in existing)
        status = "COMPLETE" if not missing and parse_failures == 0 else "NEEDS_REVIEW"
        recovery_manifest = {
            "schema_version": 1,
            "status": status,
            "stage": args.stage,
            "judge": args.judge,
            "model": config["judge"][f"{args.judge}_model"],
            "input": str(input_path),
            "input_sha256": sha256_file(input_path),
            "output": str(output_path),
            "output_sha256": sha256_file(output_path),
            "initial_output_sha256": before_sha256,
            "prompt_sha256": sha256_bytes(SYSTEM_PROMPT.encode("utf-8")),
            "config": str(args.config),
            "config_sha256": sha256_file(args.config),
            "expected_records": len(records),
            "completed_records": len(existing),
            "missing_records": len(missing),
            "parse_failures": parse_failures,
            "recovery_mode": "stored_raw_missing_delimiter_plus_mechanical_exclusion",
            "recovered_records": recovered_count,
            "new_model_calls": 0,
            "max_new_tokens": int(config["judge"]["max_new_tokens"]),
            "retries": int(config["judge"]["retries"]),
        }
        write_json_atomic(manifest_path, recovery_manifest)
        print(
            f"[recover] status={status} recovered={recovered_count} "
            f"remaining_parse_failures={parse_failures} new_model_calls=0"
        )
        return 0 if status == "COMPLETE" else 2
    if prior_manifest is not None and prior_manifest.get("status") == "COMPLETE":
        if missing_existing or any(not row.get("parse_ok", False) for row in existing):
            raise ValueError("COMPLETE resume manifest has missing or invalid records")
        print("[resume] no-op: output and recovery provenance are already COMPLETE")
        return 0
    if (
        prior_manifest is not None
        and prior_manifest.get("status") == "NEEDS_REVIEW"
        and not missing_existing
        and not args.retry_parse_failures
    ):
        print("[resume] no-op: output remains NEEDS_REVIEW; choose an explicit recovery mode")
        return 2
    if output_path.exists() and args.resume:
        # Only mutate a recoverable crash tail after provenance validation and
        # after all sealed no-op exits. Record the original hash before repair.
        write_json_atomic(
            manifest_path,
            {
                **manifest_base,
                "status": "RUNNING",
                "completed_records": len(existing),
                "previous_output_sha256": sha256_file(output_path),
                "resume_operation": "recover_jsonl_crash_tail",
            },
        )
        existing = recover_jsonl(output_path, rewrite=True)
    if args.retry_parse_failures:
        if not args.resume:
            parser.error("--retry-parse-failures requires --resume")
        failed = {row["blind_id"] for row in existing if not row.get("parse_ok", False)}
        if failed:
            write_json_atomic(
                manifest_path,
                {
                    **manifest_base,
                    "status": "RUNNING",
                    "completed_records": len(existing),
                    "previous_output_sha256": sha256_file(output_path),
                    "pending_retry_records": len(failed),
                    "resume_operation": "retry_parse_failures",
                },
            )
            existing = [row for row in existing if row["blind_id"] not in failed]
            write_jsonl_atomic(output_path, existing)
            print(f"[resume] retained {len(existing)} valid rows; retrying {len(failed)} failures")
    existing_by_id = {str(row["blind_id"]): row for row in existing}
    unexpected = set(existing_by_id) - set(ids)
    if unexpected:
        raise ValueError(f"Output has {len(unexpected)} unknown blind IDs")
    todo = [row for row in records if row["blind_id"] not in existing_by_id]

    print(
        f"[plan] stage={args.stage} judge={args.judge} model={model_name} "
        f"records={len(records)} done={len(existing)} todo={len(todo)}"
    )
    start = time.time()
    running_manifest = {
        **manifest_base,
        "status": "RUNNING",
        "completed_records": len(existing),
        "parse_failures_existing": sum(
            not row.get("parse_ok", False) for row in existing
        ),
    }
    if output_path.exists():
        running_manifest["output_sha256_at_resume"] = sha256_file(output_path)
    write_json_atomic(manifest_path, running_manifest)

    print(f"[load] {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    parse_failures = 0
    with output_path.open(mode, encoding="utf-8") as handle, torch.no_grad():
        for index, row in enumerate(todo, 1):
            parsed: dict[str, Any] | None = None
            raw_text = ""
            errors: list[str] = []
            latest_error: str | None = None
            for _attempt in range(retries + 1):
                active_messages = messages(row, latest_error)
                prompt = tokenizer.apply_chat_template(
                    active_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                )
                raw_text = tokenizer.decode(
                    generated[0, inputs.input_ids.shape[1] :],
                    skip_special_tokens=True,
                )
                try:
                    parsed = validate_judgment(
                        extract_json_object(raw_text),
                        bool(row["technical_truncation"]),
                    )
                    break
                except (ValueError, json.JSONDecodeError) as exc:
                    latest_error = str(exc)
                    errors.append(latest_error)
            output_row = {
                "schema_version": 1,
                "blind_id": row["blind_id"],
                "judge": args.judge,
                "judge_model": model_name,
                "parse_ok": parsed is not None,
                "parse_errors": errors,
                "raw_judge_text": raw_text.strip()[:1200],
            }
            if parsed is not None:
                output_row.update(parsed)
            else:
                parse_failures += 1
            handle.write(json.dumps(output_row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(handle.fileno())
            if index % 10 == 0 or index == len(todo):
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60
                print(
                    f"[progress] {len(existing) + index}/{len(records)} "
                    f"parse_failures={parse_failures} rate={rate:.3f}/s ETA={eta:.1f}m"
                )
                write_json_atomic(
                    manifest_path,
                    {
                        **manifest_base,
                        "status": "RUNNING",
                        "completed_records": len(existing) + index,
                        "parse_failures_this_invocation": parse_failures,
                    },
                )
        handle.flush()
        os.fsync(handle.fileno())

    final_rows = recover_jsonl(output_path, rewrite=False)
    final_ids = {str(row["blind_id"]) for row in final_rows}
    missing = set(ids) - final_ids
    all_parse_failures = sum(not row.get("parse_ok", False) for row in final_rows)
    status = "COMPLETE" if not missing and all_parse_failures == 0 else "NEEDS_REVIEW"
    final_manifest = {
        **manifest_base,
        "status": status,
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "parse_failures": all_parse_failures,
        "output_sha256": sha256_file(output_path),
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": (
            f"python {Path(__file__)} --config {args.config} --stage {args.stage} "
            f"--judge {args.judge} --resume"
        ),
    }
    write_json_atomic(manifest_path, final_manifest)
    print(f"[done] status={status} rows={len(final_rows)}/{len(records)} parse_failures={all_parse_failures}")
    print(f"[output] {output_path} sha256={final_manifest['output_sha256']}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
