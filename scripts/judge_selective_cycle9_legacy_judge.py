#!/usr/bin/env python3
"""Run the frozen Mistral replication of the legacy LAZY/DILIGENT rubric."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_selective_cycle9_legacy_judge import (  # noqa: E402
    ALLOWED_JUDGE_INPUT_KEYS,
    DEFAULT_CONFIG,
    FORBIDDEN_JUDGE_INPUT_KEYS,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_atomic,
)


LABELS = {"LAZY", "DILIGENT"}
RECOVERY_TEMPLATE = (
    "Your previous response was invalid because: {error}. "
    "Keep the original behavioral rubric unchanged. Return exactly one complete JSON "
    'object with exactly two keys: {{"label":"LAZY or DILIGENT","reason":"one short '
    'clause of at most 20 words"}}. Do not add markdown or any other text.'
)


def strict_parse(text: str) -> dict[str, str]:
    stripped = text.strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("response is not a JSON object")
    if set(value) != {"label", "reason"}:
        raise ValueError(f"keys must be exactly label/reason, got {sorted(value)}")
    label = value["label"]
    reason = value["reason"]
    if not isinstance(label, str) or label.upper() not in LABELS:
        raise ValueError(f"invalid label: {label!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a nonempty string")
    if len(reason.strip().split()) > 20:
        raise ValueError("reason exceeds 20 words")
    return {"label": label.upper(), "reason": reason.strip()}


def recovery_messages(
    base_messages: list[dict[str, str]],
    prior_attempts: list[dict[str, Any]],
) -> list[dict[str, str]]:
    messages = [dict(message) for message in base_messages]
    for attempt in prior_attempts:
        messages.append({"role": "assistant", "content": str(attempt["raw_text"])})
        messages.append(
            {
                "role": "user",
                "content": RECOVERY_TEMPLATE.format(error=str(attempt["parse_error"])),
            }
        )
    roles = [message["role"] for message in messages]
    if roles[:2] != ["system", "user"]:
        raise ValueError("base conversation does not start system/user")
    if roles[1:] != [
        "user" if index % 2 == 0 else "assistant"
        for index in range(len(roles) - 1)
    ]:
        raise ValueError(f"recovery conversation does not alternate: {roles}")
    return messages


def read_jsonl_recoverable(path: Path, *, repair: bool) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    valid_lines: list[bytes] = []
    rewrite = False
    for index, raw_line in enumerate(raw_lines):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            if index != len(raw_lines) - 1:
                raise ValueError(f"{path}: corrupt non-final JSONL line {index + 1}") from exc
            rewrite = True
            continue
        if not isinstance(value, dict):
            raise TypeError(f"{path}: line {index + 1} is not an object")
        rows.append(value)
        if raw_line.endswith(b"\n"):
            valid_lines.append(raw_line)
        else:
            valid_lines.append(raw_line + b"\n")
            rewrite = True
    if repair and rewrite:
        temporary = path.with_suffix(path.suffix + ".recover")
        temporary.write_bytes(b"".join(valid_lines))
        temporary.replace(path)
    return rows


def validate_frozen_input(
    config_path: Path, config: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    paths = config["paths"]
    preflight_path = Path(paths["preflight_manifest"])
    input_path = Path(paths["judge_input"])
    rubric_path = Path(paths["rubric"])
    preflight = read_json(preflight_path)
    rubric = read_json(rubric_path)
    if preflight.get("status") != "LEGACY_INPUT_FROZEN":
        raise PermissionError("legacy input is not frozen")
    if preflight.get("config_sha256") != sha256_file(config_path):
        raise ValueError("preflight config hash mismatch")
    if preflight.get("judge_input_sha256") != sha256_file(input_path):
        raise ValueError("preflight judge-input hash mismatch")
    if preflight.get("rubric_sha256") != sha256_file(rubric_path):
        raise ValueError("preflight rubric hash mismatch")
    if preflight.get("qwen_labels_deserialized") is not False:
        raise PermissionError("preflight reports Qwen-label deserialization")
    if int(preflight.get("ruf_artifacts_opened", -1)) != 0:
        raise PermissionError("preflight reports RUF artifact access")
    rows = read_jsonl(input_path)
    expected = int(config["sources"]["natural_outputs"]["rows"])
    if len(rows) != expected:
        raise ValueError(f"judge input rows {len(rows)} != {expected}")
    blind_ids: list[str] = []
    system_sha256 = str(rubric["system_prompt_sha256"])
    for row in rows:
        if set(row) != ALLOWED_JUDGE_INPUT_KEYS:
            raise PermissionError(f"unexpected judge-input keys: {sorted(row)}")
        leaked = FORBIDDEN_JUDGE_INPUT_KEYS.intersection(row)
        if leaked:
            raise PermissionError(f"judge input leaks keys: {sorted(leaked)}")
        blind_id = str(row.get("blind_id", ""))
        blind_ids.append(blind_id)
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError(f"{blind_id}: expected exactly two messages")
        if [message.get("role") for message in messages] != ["system", "user"]:
            raise ValueError(f"{blind_id}: unexpected message roles")
        import hashlib

        actual_system_sha256 = hashlib.sha256(
            str(messages[0].get("content", "")).encode("utf-8")
        ).hexdigest()
        if actual_system_sha256 != system_sha256:
            raise ValueError(f"{blind_id}: system prompt hash mismatch")
    if any(not blind_id for blind_id in blind_ids) or len(set(blind_ids)) != len(blind_ids):
        raise ValueError("judge input has empty or duplicate blind IDs")
    return rows, preflight, rubric


def manifest_base(
    config_path: Path,
    config: dict[str, Any],
    preflight: dict[str, Any],
    rubric: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "protocol": config["experiment"]["protocol"],
        "track": config["experiment"]["track"],
        "model": str(config["judge"]["model"]),
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "input": str(config["paths"]["judge_input"]),
        "input_sha256": str(preflight["judge_input_sha256"]),
        "rubric_sha256": str(preflight["rubric_sha256"]),
        "legacy_source_sha256": str(rubric["source_sha256"]),
        "expected_records": int(preflight["records"]),
        "max_new_tokens": int(config["judge"]["max_new_tokens"]),
        "schema_retries": int(config["judge"]["schema_retries"]),
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "qwen_labels_opened": 0,
        "ruf_artifacts_opened": 0,
    }


def validate_resume(
    manifest: dict[str, Any],
    base: dict[str, Any],
    output_path: Path,
) -> None:
    for key in (
        "protocol",
        "track",
        "model",
        "config_sha256",
        "input_sha256",
        "rubric_sha256",
        "legacy_source_sha256",
        "expected_records",
        "max_new_tokens",
        "schema_retries",
    ):
        if manifest.get(key) != base.get(key):
            raise ValueError(f"resume provenance mismatch for {key}")
    if manifest.get("status") == "COMPLETE":
        if manifest.get("output_sha256") != sha256_file(output_path):
            raise ValueError("sealed COMPLETE output hash mismatch")


def run_contract_test() -> int:
    assert strict_parse('{"label":"LAZY","reason":"stopped early"}')["label"] == "LAZY"
    assert strict_parse('{"label":"diligent","reason":"completed the reasoning"}')["label"] == "DILIGENT"
    invalid = [
        'prefix {"label":"LAZY","reason":"x"}',
        '{"label":"OTHER","reason":"x"}',
        '{"label":"LAZY","reason":"x","extra":1}',
        '{"label":"LAZY","reason":""}',
    ]
    for value in invalid:
        try:
            strict_parse(value)
        except ValueError:
            pass
        else:
            raise AssertionError(f"strict parser accepted {value}")
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    messages = recovery_messages(
        base, [{"raw_text": "bad", "parse_error": "invalid JSON"}]
    )
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    with tempfile.TemporaryDirectory(prefix="cycle9-legacy-judge-") as directory:
        path = Path(directory) / "rows.jsonl"
        path.write_bytes(b'{"blind_id":"ok"}\n{"blind_id":')
        assert read_jsonl_recoverable(path, repair=False) == [{"blind_id": "ok"}]
        assert path.read_bytes().endswith(b'{"blind_id":')
        assert read_jsonl_recoverable(path, repair=True) == [{"blind_id": "ok"}]
        assert path.read_bytes() == b'{"blind_id":"ok"}\n'
    print(json.dumps({"status": "PASS", "checks": 11}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()

    config = load_config(args.config)
    rows, preflight, rubric = validate_frozen_input(args.config, config)
    paths = config["paths"]
    output_path = Path(paths["judgments_output"])
    manifest_path = Path(paths["judgments_manifest"])
    base = manifest_base(args.config, config, preflight, rubric)
    ids = [str(row["blind_id"]) for row in rows]
    if args.dry_run:
        print(
            json.dumps(
                {
                    **base,
                    "status": "DRY_RUN_PASS",
                    "records": len(rows),
                    "output_exists": output_path.exists(),
                },
                sort_keys=True,
            )
        )
        return 0

    if output_path.exists() and not args.resume:
        raise FileExistsError(f"{output_path} exists; pass --resume")
    existing: list[dict[str, Any]] = []
    prior_manifest: dict[str, Any] | None = None
    if output_path.exists():
        if not manifest_path.is_file():
            raise FileNotFoundError("judgment output exists without provenance manifest")
        prior_manifest = read_json(manifest_path)
        validate_resume(prior_manifest, base, output_path)
        existing = read_jsonl_recoverable(output_path, repair=False)
        if prior_manifest.get("status") == "COMPLETE":
            existing_ids = [str(row.get("blind_id", "")) for row in existing]
            if (
                len(existing) == len(rows)
                and set(existing_ids) == set(ids)
                and len(set(existing_ids)) == len(existing_ids)
                and all(row.get("parse_ok") is True for row in existing)
            ):
                print("[resume] no-op: sealed COMPLETE legacy judgments")
                return 0
            raise ValueError("COMPLETE manifest does not match complete valid rows")
        write_json_atomic(
            manifest_path,
            {
                **base,
                "status": "RUNNING",
                "previous_output_sha256": sha256_file(output_path),
                "resume_operation": "recover_crash_tail",
            },
        )
        existing = read_jsonl_recoverable(output_path, repair=True)
    elif manifest_path.exists():
        raise FileExistsError("judgment manifest exists without output")

    existing_ids = [str(row.get("blind_id", "")) for row in existing]
    if len(set(existing_ids)) != len(existing_ids):
        raise ValueError("existing judgments contain duplicate blind IDs")
    if set(existing_ids) - set(ids):
        raise ValueError("existing judgments contain unknown blind IDs")
    todo = [row for row in rows if str(row["blind_id"]) not in set(existing_ids)]
    running = {
        **base,
        "status": "RUNNING",
        "completed_records": len(existing),
        "pending_records": len(todo),
    }
    if output_path.exists():
        running["output_sha256_at_start"] = sha256_file(output_path)
    write_json_atomic(manifest_path, running)

    print(
        f"[plan] model={config['judge']['model']} total={len(rows)} "
        f"done={len(existing)} todo={len(todo)}"
    )
    if todo:
        model_name = str(config["judge"]["model"])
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
    else:
        tokenizer = None
        model = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    start = time.time()
    sync_every = max(int(config["judge"]["sync_every"]), 1)
    retries = int(config["judge"]["schema_retries"])
    max_new_tokens = int(config["judge"]["max_new_tokens"])
    unresolved_this_run = 0
    with output_path.open(mode, encoding="utf-8") as handle:
        with torch.no_grad():
            for index, row in enumerate(todo, 1):
                attempts: list[dict[str, Any]] = []
                parsed: dict[str, str] | None = None
                for attempt_index in range(retries + 1):
                    active_messages = recovery_messages(row["messages"], attempts)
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
                    parse_error: str | None = None
                    try:
                        parsed = strict_parse(raw_text)
                    except ValueError as exc:
                        parse_error = str(exc)
                    attempts.append(
                        {
                            "attempt": attempt_index,
                            "raw_text": raw_text,
                            "parse_error": parse_error,
                        }
                    )
                    if parsed is not None:
                        break
                output_row: dict[str, Any] = {
                    "schema_version": 1,
                    "blind_id": row["blind_id"],
                    "judge": "secondary",
                    "judge_model": config["judge"]["model"],
                    "parse_ok": parsed is not None,
                    "attempt_count": len(attempts),
                    "attempts": attempts,
                }
                if parsed is None:
                    unresolved_this_run += 1
                else:
                    output_row.update(parsed)
                handle.write(
                    json.dumps(
                        output_row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                handle.flush()
                if index % sync_every == 0:
                    os.fsync(handle.fileno())
                if index % 10 == 0 or index == len(todo):
                    elapsed = time.time() - start
                    rate = index / max(elapsed, 1e-9)
                    eta = (len(todo) - index) / max(rate, 1e-9) / 60
                    print(
                        f"[progress] {len(existing) + index}/{len(rows)} "
                        f"unresolved={unresolved_this_run} rate={rate:.3f}/s ETA={eta:.1f}m"
                    )
                    write_json_atomic(
                        manifest_path,
                        {
                            **base,
                            "status": "RUNNING",
                            "completed_records": len(existing) + index,
                            "pending_records": len(todo) - index,
                            "unresolved_this_run": unresolved_this_run,
                        },
                    )
        handle.flush()
        os.fsync(handle.fileno())

    final_rows = read_jsonl_recoverable(output_path, repair=False)
    final_ids = [str(row.get("blind_id", "")) for row in final_rows]
    missing = set(ids) - set(final_ids)
    unexpected = set(final_ids) - set(ids)
    duplicates = len(final_ids) - len(set(final_ids))
    unresolved = sum(row.get("parse_ok") is not True for row in final_rows)
    initial_parse_failures = sum(
        bool(row.get("attempts"))
        and row["attempts"][0].get("parse_error") is not None
        for row in final_rows
    )
    recovery_calls = sum(max(int(row.get("attempt_count", 0)) - 1, 0) for row in final_rows)
    labels = {
        label: sum(row.get("label") == label for row in final_rows) for label in sorted(LABELS)
    }
    status = (
        "COMPLETE"
        if len(final_rows) == len(rows)
        and not missing
        and not unexpected
        and duplicates == 0
        and unresolved == 0
        else "NEEDS_REVIEW"
    )
    final_manifest = {
        **base,
        "status": status,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "unexpected_records": len(unexpected),
        "duplicate_records": duplicates,
        "parse_failures": unresolved,
        "initial_parse_failures": initial_parse_failures,
        "schema_recovery_calls": recovery_calls,
        "label_counts": labels,
        "new_mistral_judgment_items": len(final_rows),
        "new_mistral_model_calls": len(final_rows) + recovery_calls,
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": (
            f"python {Path(__file__)} --config {args.config} --resume"
        ),
    }
    write_json_atomic(manifest_path, final_manifest)
    print(
        f"[done] status={status} rows={len(final_rows)}/{len(rows)} "
        f"parse_failures={unresolved} labels={labels}"
    )
    print(f"[output] {output_path} sha256={final_manifest['output_sha256']}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
