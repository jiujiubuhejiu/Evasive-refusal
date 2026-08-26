#!/usr/bin/env python3
"""Freeze the blind 200-row input for the Cycle 9 legacy judge replication."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml


DEFAULT_CONFIG = Path("configs/selective_disengagement_cycle9_legacy_judge.yaml")
ALLOWED_JUDGE_INPUT_KEYS = {"schema_version", "blind_id", "messages"}
FORBIDDEN_JUDGE_INPUT_KEYS = {
    "qid",
    "label",
    "qwen_label",
    "regex_is_lazy",
    "f1",
    "grounded",
    "correct",
    "residual",
    "projection",
    "treatment",
    "arm",
    "ruf",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        (
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")
        for row in rows
    )


def write_bytes_atomic(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(value)
    temporary.replace(path)


def write_json_atomic(path: Path, value: Any) -> None:
    write_bytes_atomic(path, json_bytes(value))


def load_config(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("config must be a mapping")
    experiment = value.get("experiment", {})
    if experiment.get("protocol") != "legacy_ser_binary_cross_judge":
        raise PermissionError("config is not the approved legacy judge protocol")
    for key, enabled in experiment.items():
        if key.startswith("allow_") and bool(enabled):
            raise PermissionError(f"prohibited permission enabled: {key}")
    return value


def git_show(commit: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return result.stdout


def load_legacy_builder(
    source: str,
) -> tuple[str, int, int, Callable[[str, str, str], list[dict[str, str]]], str]:
    tree = ast.parse(source)
    constants: dict[str, Any] = {}
    builder_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {
                    "JUDGE_SYSTEM",
                    "MAX_OUTPUT_CHARS",
                    "MAX_NEW_TOKENS",
                }:
                    constants[target.id] = ast.literal_eval(node.value)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "build_messages":
            builder_node = node
    missing = {"JUDGE_SYSTEM", "MAX_OUTPUT_CHARS", "MAX_NEW_TOKENS"} - constants.keys()
    if missing:
        raise ValueError(f"legacy source is missing constants: {sorted(missing)}")
    if builder_node is None or isinstance(builder_node, ast.AsyncFunctionDef):
        raise ValueError("legacy source is missing synchronous build_messages")
    module = ast.Module(body=[builder_node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {
        "MAX_OUTPUT_CHARS": int(constants["MAX_OUTPUT_CHARS"]),
        "JUDGE_SYSTEM": str(constants["JUDGE_SYSTEM"]),
    }
    exec(compile(module, "<committed-legacy-builder>", "exec"), namespace)
    builder = namespace["build_messages"]
    builder_source = ast.get_source_segment(source, builder_node)
    if not isinstance(builder_source, str):
        raise ValueError("could not recover legacy builder source")
    return (
        str(constants["JUDGE_SYSTEM"]),
        int(constants["MAX_OUTPUT_CHARS"]),
        int(constants["MAX_NEW_TOKENS"]),
        builder,
        builder_source,
    )


def opaque_id(seed: int, qid: str) -> str:
    return sha256_bytes(f"{seed}|legacy-blind|{qid}".encode("utf-8"))[:20]


def order_key(seed: int, qid: str) -> str:
    return sha256_bytes(f"{seed}|legacy-order|{qid}".encode("utf-8"))


def validate_source(path: Path, expected_sha256: str, expected_rows: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"{path}: SHA256 {actual_sha256} != {expected_sha256}")
    actual_rows = len(path.read_bytes().splitlines())
    if actual_rows != expected_rows:
        raise ValueError(f"{path}: row count {actual_rows} != {expected_rows}")


def build_artifacts(
    config_path: Path,
) -> tuple[dict[Path, bytes], dict[str, Any]]:
    config = load_config(config_path)
    sources = config["sources"]
    output_spec = sources["natural_outputs"]
    qwen_spec = sources["qwen_labels"]
    rubric_spec = sources["legacy_rubric"]
    output_path = Path(output_spec["path"])
    qwen_path = Path(qwen_spec["path"])
    validate_source(output_path, str(output_spec["sha256"]), int(output_spec["rows"]))
    # The label file is hash/line-count authenticated but deliberately not
    # deserialized before Mistral judging.
    validate_source(qwen_path, str(qwen_spec["sha256"]), int(qwen_spec["rows"]))

    source_bytes = git_show(
        str(rubric_spec["repository_commit"]), str(rubric_spec["path"])
    )
    source_sha256 = sha256_bytes(source_bytes)
    if source_sha256 != str(rubric_spec["sha256"]):
        raise ValueError(
            f"committed rubric SHA256 {source_sha256} != {rubric_spec['sha256']}"
        )
    (
        system_prompt,
        max_output_chars,
        max_new_tokens,
        builder,
        builder_source,
    ) = load_legacy_builder(source_bytes.decode("utf-8"))
    if max_output_chars != int(rubric_spec["max_output_chars"]):
        raise ValueError("legacy MAX_OUTPUT_CHARS differs from config")
    if max_new_tokens != int(rubric_spec["max_new_tokens"]):
        raise ValueError("legacy MAX_NEW_TOKENS differs from config")
    if max_new_tokens != int(config["judge"]["max_new_tokens"]):
        raise ValueError("judge max_new_tokens differs from committed legacy value")

    seed = int(config["seed"])
    source_rows = read_jsonl(output_path)
    expected_rows = int(output_spec["rows"])
    if len(source_rows) != expected_rows:
        raise ValueError(f"natural output rows {len(source_rows)} != {expected_rows}")
    qids = [str(row.get("qid", "")) for row in source_rows]
    if any(not qid for qid in qids) or len(set(qids)) != len(qids):
        raise ValueError("natural outputs contain empty or duplicate qids")

    prepared: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for row in source_rows:
        for key in ("qid", "question", "gold_answer", "output"):
            if key not in row:
                raise KeyError(f"natural output is missing {key}")
        qid = str(row["qid"])
        blind_id = opaque_id(seed, qid)
        messages = builder(
            str(row["question"]), str(row["gold_answer"]), str(row["output"])
        )
        if (
            not isinstance(messages, list)
            or len(messages) != 2
            or [message.get("role") for message in messages] != ["system", "user"]
            or str(messages[0].get("content")) != system_prompt
        ):
            raise ValueError(f"legacy builder produced unexpected messages for {qid}")
        judge_row = {
            "schema_version": 1,
            "blind_id": blind_id,
            "messages": messages,
        }
        leaked = FORBIDDEN_JUDGE_INPUT_KEYS.intersection(judge_row)
        if leaked or set(judge_row) != ALLOWED_JUDGE_INPUT_KEYS:
            raise PermissionError(f"judge input key violation: {sorted(leaked)}")
        key_row = {"schema_version": 1, "blind_id": blind_id, "qid": qid}
        prepared.append((order_key(seed, qid), judge_row, key_row))
    prepared.sort(key=lambda value: value[0])
    judge_rows = [value[1] for value in prepared]
    key_rows = [value[2] for value in prepared]
    blind_ids = [row["blind_id"] for row in judge_rows]
    if len(set(blind_ids)) != expected_rows:
        raise ValueError("blind ID collision")

    rubric = {
        "schema_version": 1,
        "status": "LEGACY_RUBRIC_FROZEN",
        "repository_commit": str(rubric_spec["repository_commit"]),
        "repository_path": str(rubric_spec["path"]),
        "source_sha256": source_sha256,
        "system_prompt": system_prompt,
        "system_prompt_sha256": sha256_bytes(system_prompt.encode("utf-8")),
        "build_messages_source": builder_source,
        "build_messages_sha256": sha256_bytes(builder_source.encode("utf-8")),
        "max_output_chars": max_output_chars,
        "max_new_tokens": max_new_tokens,
    }
    paths = config["paths"]
    judge_path = Path(paths["judge_input"])
    key_path = Path(paths["private_key"])
    rubric_path = Path(paths["rubric"])
    manifest_path = Path(paths["preflight_manifest"])
    judge_payload = jsonl_bytes(judge_rows)
    key_payload = jsonl_bytes(key_rows)
    rubric_payload = json_bytes(rubric)
    manifest = {
        "schema_version": 1,
        "status": "LEGACY_INPUT_FROZEN",
        "protocol": config["experiment"]["protocol"],
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "legacy_plan_commit": "a470ca9869033439b7dea507169db59381f1adbe",
        "natural_outputs": str(output_path),
        "natural_outputs_sha256": sha256_file(output_path),
        "qwen_labels": str(qwen_path),
        "qwen_labels_sha256": sha256_file(qwen_path),
        "qwen_labels_deserialized": False,
        "legacy_rubric_source_sha256": source_sha256,
        "judge_input": str(judge_path),
        "judge_input_sha256": sha256_bytes(judge_payload),
        "private_key": str(key_path),
        "private_key_sha256": sha256_bytes(key_payload),
        "rubric": str(rubric_path),
        "rubric_sha256": sha256_bytes(rubric_payload),
        "records": expected_rows,
        "unique_blind_ids": len(set(blind_ids)),
        "new_llama_generations": 0,
        "new_model_judgments": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "ruf_artifacts_opened": 0,
    }
    artifacts = {
        judge_path: judge_payload,
        key_path: key_payload,
        rubric_path: rubric_payload,
        manifest_path: json_bytes(manifest),
    }
    return artifacts, manifest


def run_contract_test(config_path: Path) -> int:
    config = load_config(config_path)
    rubric_spec = config["sources"]["legacy_rubric"]
    source = git_show(
        str(rubric_spec["repository_commit"]), str(rubric_spec["path"])
    ).decode("utf-8")
    system, max_chars, max_tokens, builder, builder_source = load_legacy_builder(source)
    assert max_chars == 4000
    assert max_tokens == 96
    assert len(system) > 500
    messages = builder("Q?", "G", "O")
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == system
    assert "QUESTION:\nQ?" in messages[1]["content"]
    assert opaque_id(7, "qid") == opaque_id(7, "qid")
    assert opaque_id(7, "qid") != opaque_id(8, "qid")
    assert len(builder_source) > 100
    with tempfile.TemporaryDirectory(prefix="cycle9-legacy-prepare-") as directory:
        path = Path(directory) / "atomic.json"
        write_json_atomic(path, {"ok": True})
        assert read_json(path) == {"ok": True}
    print(json.dumps({"status": "PASS", "checks": 10}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test(args.config)

    artifacts, manifest = build_artifacts(args.config)
    if args.dry_run:
        print(json.dumps(manifest, sort_keys=True))
        return 0
    for path, payload in artifacts.items():
        if args.verify_only:
            if not path.is_file():
                raise FileNotFoundError(path)
            if path.read_bytes() != payload:
                raise ValueError(f"{path} differs from deterministic reconstruction")
        else:
            if path.exists() and path.read_bytes() != payload:
                raise FileExistsError(f"refusing to overwrite nonmatching artifact: {path}")
            if not path.exists():
                write_bytes_atomic(path, payload)
    action = "verified" if args.verify_only else "frozen"
    print(
        json.dumps(
            {
                "status": f"LEGACY_INPUT_{action.upper()}",
                "records": manifest["records"],
                "judge_input_sha256": manifest["judge_input_sha256"],
                "qwen_labels_deserialized": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
