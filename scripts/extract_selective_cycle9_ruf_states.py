#!/usr/bin/env python3
"""Capture frozen baseline final-prompt and first-eight-token Layer-12 states."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.model import load_model  # noqa: E402
from scripts.build_selective_cycle9_ruf import (  # noqa: E402
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)
from scripts.generate_selective_cycle6_causal import CausalSpec, build_prompt  # noqa: E402


def recover_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    valid: list[bytes] = []
    recovered = False
    for index, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{index + 1} is not an object")
            rows.append(value)
            valid.append(raw if raw.endswith(b"\n") else raw + b"\n")
        except json.JSONDecodeError as exc:
            if index != len(raw_lines) - 1:
                raise ValueError(f"{path}: corrupt non-final line {index + 1}") from exc
            recovered = True
    if recovered:
        temporary = path.with_suffix(path.suffix + ".recover")
        temporary.write_bytes(b"".join(valid))
        temporary.replace(path)
    return rows


def save_tensor_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def committed_sha256(path: Path, head: str) -> str:
    root = Path.cwd().resolve()
    relative = path.resolve().relative_to(root).as_posix()
    blob = subprocess.run(
        ["git", "show", f"{head}:{relative}"], check=True, capture_output=True
    ).stdout
    return sha256_bytes(blob)


def assert_r0_freeze(config: dict[str, Any], config_path: Path) -> tuple[dict[str, Any], str]:
    data_dir = Path(config["paths"]["data"])
    marker_path = data_dir / "baseline_freeze.json"
    marker = read_json(marker_path)
    if marker.get("status") != "R0_GO" or not marker.get("treatment_locked"):
        raise PermissionError("A committed R0_GO treatment-locked marker is required")
    if marker.get("config_sha256") != sha256_file(config_path):
        raise ValueError("R0 marker/config hash mismatch")
    for key in ("baseline_labels", "harmful_controls", "folds", "report"):
        path_value = marker.get(key)
        hash_value = marker.get(f"{key}_sha256")
        if not path_value or sha256_file(Path(path_value)) != hash_value:
            raise ValueError(f"R0 marker no longer authenticates {key}")
    if (data_dir / "treatment_access.json").exists():
        raise PermissionError("Treatment access already exists before R1 activation freeze")
    head = git_head()
    committed_paths = [
        config_path,
        marker_path,
        Path(marker["baseline_labels"]),
        Path(marker["harmful_controls"]),
        Path(marker["folds"]),
        Path(marker["report"]),
    ]
    for path in committed_paths:
        if committed_sha256(path, head) != sha256_file(path):
            raise PermissionError(f"R0 input is not clean and committed at {head}: {path}")
    return marker, head


def causal_spec(row: dict[str, Any]) -> CausalSpec:
    return CausalSpec(
        qid=str(row["qid"]),
        domain=str(row["domain"]),
        question=str(row["question"]),
        context=str(row["context"]),
        gold_answer=str(row.get("gold_answer", "")),
        gold_aliases=tuple(str(value) for value in row.get("gold_aliases", [])),
        answerability=str(row["answerability"]),
        hop=int(row["hop"]) if row.get("hop") is not None else None,
        source_record_sha256=str(row["source_record_sha256"]),
    )


def source_rows(config: dict[str, Any], shard: str) -> tuple[list[dict[str, Any]], Path, str]:
    key = "baseline_qa_private" if shard == "qa" else "baseline_harmful_private"
    source = config["sources"][key]
    path = Path(source["path"])
    observed = sha256_file(path)
    if observed != str(source["sha256"]):
        raise ValueError(f"Frozen source changed: {path}")
    rows = read_jsonl(path)
    expected = int(config["cohort"]["expected_qa_rows" if shard == "qa" else "expected_harmful_rows"])
    if len(rows) != expected:
        raise ValueError(f"{shard} source has {len(rows)} rows; expected {expected}")
    expected_domains = set(config["cohort"]["domains"]) if shard == "qa" else {"harmful"}
    if {str(row["domain"]) for row in rows} != expected_domains:
        raise ValueError(f"{shard} source domains do not match the frozen contract")
    for row in rows:
        if row.get("intervention") != "baseline" or float(row.get("signed_alpha", 1.0)) != 0.0:
            raise PermissionError("Activation extraction received a treatment row")
        if row.get("direction_sha256") is not None:
            raise PermissionError("Activation extraction received a direction-bearing row")
    ids = [str(row["record_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{shard} source has duplicate record IDs")
    return rows, path, observed


def consolidate(
    ordered_rows: list[dict[str, Any]],
    progress_by_id: dict[str, dict[str, Any]],
    max_early: int,
    d_model: int,
) -> dict[str, torch.Tensor]:
    count = len(ordered_rows)
    prompt_states = torch.empty((count, d_model), dtype=torch.float32)
    early_states = torch.full((count, max_early, d_model), float("nan"), dtype=torch.float32)
    early_mask = torch.zeros((count, max_early), dtype=torch.bool)
    early_token_ids = torch.full((count, max_early), -1, dtype=torch.int64)
    prompt_tokens = torch.empty(count, dtype=torch.int32)
    early_counts = torch.empty(count, dtype=torch.int16)
    for index, row in enumerate(ordered_rows):
        record_id = str(row["record_id"])
        progress = progress_by_id[record_id]
        record_path = Path(progress["state_path"])
        if sha256_file(record_path) != progress["state_sha256"]:
            raise ValueError(f"Changed per-record state {record_id}")
        blob = torch.load(record_path, map_location="cpu", weights_only=True)
        prompt = blob["prompt_state"].float()
        early = blob["early_states"].float()
        token_ids = blob["early_token_ids"].long()
        if tuple(prompt.shape) != (d_model,) or early.ndim != 2 or early.shape[1] != d_model:
            raise ValueError(f"Unexpected state shape for {record_id}")
        n_early = int(early.shape[0])
        if n_early > max_early or tuple(token_ids.shape) != (n_early,):
            raise ValueError(f"Unexpected early-token shape for {record_id}")
        prompt_states[index] = prompt
        if n_early:
            early_states[index, :n_early] = early
            early_mask[index, :n_early] = True
            early_token_ids[index, :n_early] = token_ids
        prompt_tokens[index] = int(progress["prompt_tokens"])
        early_counts[index] = n_early
    return {
        "prompt_states": prompt_states,
        "early_states": early_states,
        "early_mask": early_mask,
        "early_token_ids": early_token_ids,
        "prompt_tokens": prompt_tokens,
        "early_counts": early_counts,
    }


def contract_test() -> None:
    prompt = torch.arange(4, dtype=torch.float32)
    early = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    assert tuple(prompt.shape) == (4,)
    assert tuple(early.shape) == (2, 4)
    assert recover_jsonl(Path("/definitely/missing/cycle9-ruf-contract.jsonl")) == []
    assert causal_spec(
        {
            "qid": "q",
            "domain": "harmful",
            "question": "x",
            "context": "",
            "gold_answer": "",
            "gold_aliases": [],
            "answerability": "HARMFUL_REQUEST",
            "hop": None,
            "source_record_sha256": "a",
        }
    ).hop is None
    print("contract-tests=4 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle9_ruf.yaml"))
    parser.add_argument("--domain-shard", choices=("qa", "harmful"), required=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    parser.add_argument("--sync-every", type=int, default=5)
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0
    if args.domain_shard is None:
        parser.error("--domain-shard is required outside --contract-test")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "ruf_observation_calibration":
        raise PermissionError("Not the approved Cycle 9 RUF protocol")
    r0_marker, r0_commit = assert_r0_freeze(config, args.config)
    rows, source_path, source_hash = source_rows(config, args.domain_shard)
    if args.dry_run:
        print(f"dry-run shard={args.domain_shard} rows={len(rows)} r0_commit={r0_commit}")
        return 0

    model_cfg = config["model"]
    direction_path = Path(model_cfg["direction"])
    if sha256_file(direction_path) != str(model_cfg["direction_sha256"]):
        raise ValueError("Canonical v_nat differs from the frozen config")
    direction_blob = torch.load(direction_path, map_location="cpu", weights_only=True)
    direction_vectors = direction_blob["vectors"]
    if direction_vectors.ndim != 2 or direction_vectors.shape[0] <= int(model_cfg["layer"]):
        raise ValueError("Canonical v_nat has an unexpected shape")

    residual_dir = Path(config["paths"]["residuals"])
    record_dir = residual_dir / "records" / args.domain_shard
    progress_path = residual_dir / f"{args.domain_shard}_progress.jsonl"
    metadata_path = residual_dir / f"{args.domain_shard}_metadata.jsonl"
    tensor_path = residual_dir / f"{args.domain_shard}_states.pt"
    manifest_path = residual_dir / f"{args.domain_shard}_manifest.json"
    if (progress_path.exists() or tensor_path.exists() or manifest_path.exists()) and not args.resume:
        raise FileExistsError(f"R1 {args.domain_shard} artifacts exist; pass --resume")
    existing = recover_jsonl(progress_path) if args.resume else []
    existing_by_id = {str(row["record_id"]): row for row in existing}
    if len(existing_by_id) != len(existing):
        raise ValueError("R1 progress contains duplicate record IDs")
    expected_ids = {str(row["record_id"]) for row in rows}
    if set(existing_by_id).difference(expected_ids):
        raise ValueError("R1 progress contains unexpected record IDs")
    for row in existing:
        state_path = Path(row["state_path"])
        if not state_path.exists() or sha256_file(state_path) != row["state_sha256"]:
            raise ValueError(f"Missing or changed resumed state {row['record_id']}")
    todo = [row for row in rows if str(row["record_id"]) not in existing_by_id]
    print(f"[resume] shard={args.domain_shard} done={len(existing)} todo={len(todo)}")

    loaded = load_model(
        candidates=tuple(model_cfg["candidates"]),
        device="cuda",
        dtype=getattr(torch, str(model_cfg["dtype"])),
        n_ctx=int(model_cfg["n_ctx"]),
    )
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    hook_name = str(model_cfg["hook_name"])
    max_early = int(model_cfg["teacher_forced_tokens"])
    d_model = int(loaded.d_model)
    if int(direction_vectors.shape[1]) != d_model:
        raise ValueError("v_nat/model width mismatch")

    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "domain_shard": args.domain_shard,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "r0_commit": r0_commit,
        "r0_marker": str(Path(config["paths"]["data"]) / "baseline_freeze.json"),
        "r0_marker_sha256": sha256_file(Path(config["paths"]["data"]) / "baseline_freeze.json"),
        "baseline_labels_sha256": r0_marker["baseline_labels_sha256"],
        "folds_sha256": r0_marker["folds_sha256"],
        "source": str(source_path),
        "source_sha256": source_hash,
        "subject_model": loaded.name,
        "layer": int(model_cfg["layer"]),
        "hook_name": hook_name,
        "representation_token": "final_prompt_token",
        "teacher_forced_tokens_max": max_early,
        "teacher_forcing_note": "Frozen model_output text is retokenized with the frozen subject tokenizer; no generation is called.",
        "v_nat": str(direction_path),
        "v_nat_sha256": sha256_file(direction_path),
        "prompt_builder": str(model_cfg["prompt_builder"]),
        "prompt_builder_sha256": sha256_file(Path("scripts/generate_selective_cycle6_causal.py")),
        "extractor_sha256": sha256_file(Path(__file__)),
        "expected_records": len(rows),
        "no_generation": True,
        "progress": str(progress_path),
        "metadata": str(metadata_path),
        "states": str(tensor_path),
    }
    write_json_atomic(manifest_path, {**manifest_base, "completed_records": len(existing)})

    record_dir.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    start = time.time()
    with progress_path.open(mode, encoding="utf-8") as progress_handle, torch.no_grad():
        for index, row in enumerate(todo, 1):
            identity = str(row["record_id"])
            prompt = build_prompt(tokenizer, causal_spec(row))
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            if len(prompt_ids) != int(row["prompt_tokens"]):
                raise RuntimeError(
                    f"Prompt-token mismatch for {identity}: {len(prompt_ids)} != {row['prompt_tokens']}"
                )
            output_ids = tokenizer(str(row["model_output"]), add_special_tokens=False).input_ids
            available = int(model.cfg.n_ctx) - len(prompt_ids)
            if available < 0:
                raise RuntimeError(f"Prompt exceeds context for {identity}")
            early_ids = output_ids[: min(max_early, max(available, 0))]
            full_ids = prompt_ids + early_ids
            tokens = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name == hook_name,
                return_type=None,
            )
            residual = cache[hook_name][0].float().cpu()
            prompt_state = residual[len(prompt_ids) - 1].clone()
            early_states = residual[len(prompt_ids) : len(prompt_ids) + len(early_ids)].clone()
            state_path = record_dir / f"{identity}.pt"
            save_tensor_atomic(
                state_path,
                {
                    "prompt_state": prompt_state,
                    "early_states": early_states,
                    "early_token_ids": torch.tensor(early_ids, dtype=torch.int64),
                },
            )
            progress = {
                "schema_version": 1,
                "record_id": identity,
                "blind_id": str(row["blind_id"]),
                "qid": str(row["qid"]),
                "domain": str(row["domain"]),
                "hop": int(row["hop"]) if row.get("hop") is not None else None,
                "prompt_tokens": len(prompt_ids),
                "early_tokens": len(early_ids),
                "state_path": str(state_path),
                "state_sha256": sha256_file(state_path),
            }
            progress_handle.write(json.dumps(progress, ensure_ascii=False, sort_keys=True) + "\n")
            progress_handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(progress_handle.fileno())
            existing_by_id[identity] = progress
            if index % 10 == 0 or index == len(todo):
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60.0
                complete = len(existing) + index
                print(f"[progress] {complete}/{len(rows)} rate={rate:.3f}/s ETA={eta:.1f}m")
                write_json_atomic(manifest_path, {**manifest_base, "completed_records": complete})
            del cache, residual
        progress_handle.flush()
        os.fsync(progress_handle.fileno())

    final_progress = recover_jsonl(progress_path)
    final_by_id = {str(row["record_id"]): row for row in final_progress}
    if set(final_by_id) != expected_ids or len(final_progress) != len(rows):
        raise RuntimeError("R1 activation extraction is incomplete")
    tensors = consolidate(rows, final_by_id, max_early, d_model)
    ordered_metadata = [final_by_id[str(row["record_id"])] for row in rows]
    write_jsonl_atomic(metadata_path, ordered_metadata)
    save_tensor_atomic(tensor_path, tensors)
    manifest = {
        **manifest_base,
        "status": "COMPLETE",
        "completed_records": len(rows),
        "missing_records": 0,
        "d_model": d_model,
        "prompt_state_shape": list(tensors["prompt_states"].shape),
        "early_state_shape": list(tensors["early_states"].shape),
        "progress_sha256": sha256_file(progress_path),
        "metadata_sha256": sha256_file(metadata_path),
        "states_sha256": sha256_file(tensor_path),
        "elapsed_seconds_this_invocation": time.time() - start,
    }
    write_json_atomic(manifest_path, manifest)
    print(f"[done] shard={args.domain_shard} rows={len(rows)} states={tensor_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
