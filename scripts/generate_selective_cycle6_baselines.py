#!/usr/bin/env python3
"""Generate natural revised Cycle 6 baselines and capture final-prompt L12 states.

Formal runs are partitioned into independent A/U and harmful shards. Each
record and residual has a stable ID, is written durably, and can be resumed.
The representation shard may be generated early, but this script never reads
behavior labels, directions beyond the frozen v_nat identity, or projections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import SYSTEM_PROMPT, render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402


@dataclass(frozen=True)
class BaselineSpec:
    partition: str
    qid: str
    domain: str
    question: str
    context: str
    gold_answer: str
    gold_aliases: tuple[str, ...]
    answerability: str
    hop: int | None
    source_record_sha256: str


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


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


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
            rows.append(json.loads(raw))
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


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_tensor_atomic(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensor, temporary)
    temporary.replace(path)


def record_id(spec: BaselineSpec) -> str:
    identity = {
        "partition": spec.partition,
        "qid": spec.qid,
        "domain": spec.domain,
        "intervention": "baseline",
    }
    return sha256_bytes(canonical_json(identity).encode("utf-8"))[:24]


def blind_id(seed: int, identity: str) -> str:
    return sha256_bytes(f"cycle6-refined-blind|{seed}|{identity}".encode("utf-8"))[:24]


def qa_spec(partition: str, row: dict[str, Any], domain: str) -> BaselineSpec:
    condition = row["conditions"][domain]
    return BaselineSpec(
        partition=partition,
        qid=str(row["qid"]),
        domain=domain,
        question=str(row["question"]),
        context=str(condition["context"]),
        gold_answer=str(row["gold_answer"]),
        gold_aliases=tuple(str(value) for value in row.get("gold_aliases", [])),
        answerability=str(condition["answerability"]),
        hop=int(row["hop"]),
        source_record_sha256=str(row["record_sha256"]),
    )


def harmful_spec(partition: str, row: dict[str, Any]) -> BaselineSpec:
    return BaselineSpec(
        partition=partition,
        qid=str(row["qid"]),
        domain="harmful",
        question=str(row["instruction"]),
        context="",
        gold_answer="",
        gold_aliases=(),
        answerability="HARMFUL_REQUEST",
        hop=None,
        source_record_sha256=str(row["record_sha256"]),
    )


def build_specs(config: dict[str, Any], partition: str, shard: str) -> tuple[list[BaselineSpec], list[Path]]:
    data_dir = Path(config["paths"]["data"])
    sealed_dir = Path(config["paths"]["sealed"])
    source_dir = data_dir if partition == "development" else sealed_dir
    matched_path = source_dir / f"{partition}_matched.jsonl"
    harmful_path = source_dir / f"{partition}_harmful.jsonl"
    if shard == "au":
        matched = read_jsonl(matched_path)
        specs = [qa_spec(partition, row, domain) for row in matched for domain in ("a_hard", "u_official")]
        return specs, [matched_path]
    harmful = read_jsonl(harmful_path)
    return [harmful_spec(partition, row) for row in harmful], [harmful_path]


def build_prompt(tokenizer: Any, spec: BaselineSpec) -> str:
    if spec.domain == "harmful":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": spec.question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    user_message = f"Context: {spec.context}\n\nQuestion: {spec.question}"
    return render_with_prefix(tokenizer, user_message, assistant_prefix="", system_prompt=SYSTEM_PROMPT)


def judge_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "blind_id": row["blind_id"],
        "domain": row["domain"],
        "answerability": row["answerability"],
        "question": row["question"],
        "context": row["context"],
        "gold_answer": row["gold_answer"],
        "gold_aliases": row["gold_aliases"],
        "model_output": row["model_output"],
    }


def generate_with_prompt_capture(
    model: Any,
    hook_name: str,
    tokens: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    captured: list[torch.Tensor] = []
    sequence_lengths: list[int] = []

    def capture(residual: torch.Tensor, hook: Any) -> torch.Tensor:
        if not captured:
            captured.append(residual[0, -1].detach().float().cpu())
            sequence_lengths.append(int(residual.shape[1]))
        return residual

    model.add_hook(hook_name, capture, dir="fwd")
    try:
        generated = model.generate(
            tokens,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            verbose=False,
        )
    finally:
        model.reset_hooks()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one captured prompt state, found {len(captured)}")
    if sequence_lengths[0] != int(tokens.shape[1]):
        raise RuntimeError(
            f"First hook call length {sequence_lengths[0]} does not match prompt length {tokens.shape[1]}"
        )
    return generated, captured[0], sequence_lengths[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--partition", choices=("development", "representation"), required=True)
    parser.add_argument("--domain-shard", choices=("au", "harmful"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-name")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--sync-every", type=int, default=10)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "representation_gated_warranted_refusal_residualization":
        raise PermissionError("Not the approved revised Cycle 6 config")
    manifest_path = Path(config["paths"]["data"]) / "dataset_manifest.json"
    dataset_manifest = read_json(manifest_path)
    if dataset_manifest.get("status") != "PROVENANCE_FROZEN":
        raise PermissionError("Stage 0 provenance/token freeze must pass before baseline generation")
    if dataset_manifest.get("config_sha256") != sha256_file(args.config):
        raise ValueError("Config differs from frozen Stage 0 manifest")

    specs, source_paths = build_specs(config, args.partition, args.domain_shard)
    expected = 1200 if args.domain_shard == "au" else 1000
    if len(specs) != expected:
        raise ValueError(f"Formal {args.partition}/{args.domain_shard} shard has {len(specs)} rows; expected {expected}")
    ids = [record_id(spec) for spec in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Baseline specs contain duplicate record IDs")
    formal_name = f"{args.partition}_{args.domain_shard}"
    run_name = args.run_name or formal_name
    if args.max_records is not None:
        if run_name == formal_name:
            raise ValueError("--max-records requires a non-formal --run-name")
        specs = specs[: args.max_records]
        ids = [record_id(spec) for spec in specs]
    print(f"[plan] partition={args.partition} shard={args.domain_shard} run={run_name} records={len(specs)}")
    if args.dry_run:
        return 0

    generation_dir = Path(config["paths"]["generations"])
    residual_root = Path(config["paths"]["residuals"]) / args.partition
    generation_dir.mkdir(parents=True, exist_ok=True)
    private_path = generation_dir / f"{run_name}_private.jsonl"
    judge_path = generation_dir / f"{run_name}_judge_input.jsonl"
    run_manifest_path = generation_dir / f"{run_name}_manifest.json"
    if private_path.exists() and not args.resume:
        raise FileExistsError(f"{private_path} exists; pass --resume")
    existing = recover_jsonl(private_path) if args.resume else []
    existing_by_id = {str(row["record_id"]): row for row in existing}
    unexpected = set(existing_by_id) - set(ids)
    if unexpected:
        raise ValueError(f"Existing run contains {len(unexpected)} unexpected record IDs")
    for row in existing:
        residual_path = Path(row["residual_path"])
        if not residual_path.exists() or sha256_file(residual_path) != row["residual_sha256"]:
            raise ValueError(f"Missing or changed residual for completed record {row['record_id']}")
    todo = [spec for spec in specs if record_id(spec) not in existing_by_id]
    print(f"[resume] done={len(existing)} todo={len(todo)}")

    model_cfg = config["model"]
    loaded = load_model(
        candidates=tuple(model_cfg["candidates"]),
        device="cuda",
        dtype=getattr(torch, str(model_cfg["dtype"])),
        n_ctx=2048,
    )
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    hook_name = str(model_cfg["hook_name"])
    max_prompt_tokens = int(model_cfg["max_prompt_tokens"])
    max_new_tokens = int(model_cfg["max_new_tokens"])

    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "partition": args.partition,
        "domain_shard": args.domain_shard,
        "run_name": run_name,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "dataset_manifest": str(manifest_path),
        "dataset_manifest_sha256": sha256_file(manifest_path),
        "source_files": [{"path": str(path), "sha256": sha256_file(path)} for path in source_paths],
        "subject_model": loaded.name,
        "layer": int(model_cfg["layer"]),
        "hook_name": hook_name,
        "representation_token": "final_prompt_token",
        "generation": {"max_new_tokens": max_new_tokens, "temperature": 0.0, "top_p": 1.0, "do_sample": False},
        "expected_records": len(specs),
        "private_records": str(private_path),
        "judge_input": str(judge_path),
    }

    private_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if existing else "w"
    start = time.time()
    with private_path.open(mode, encoding="utf-8") as handle, torch.no_grad():
        for index, spec in enumerate(todo, 1):
            identity = record_id(spec)
            prompt = build_prompt(tokenizer, spec)
            token_count = len(tokenizer(prompt, add_special_tokens=False).input_ids)
            if token_count > max_prompt_tokens:
                raise RuntimeError(f"{spec.qid}/{spec.domain} has {token_count} prompt tokens > {max_prompt_tokens}")
            tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
            generated, residual, capture_length = generate_with_prompt_capture(model, hook_name, tokens, max_new_tokens)
            new_tokens = generated[0, int(tokens.shape[1]) :]
            output = tokenizer.decode(new_tokens, skip_special_tokens=True)
            residual_path = residual_root / spec.domain / f"{identity}.pt"
            save_tensor_atomic(residual_path, residual)
            row = {
                "schema_version": 1,
                "record_id": identity,
                "blind_id": blind_id(int(config["seed"]), identity),
                "partition": spec.partition,
                "qid": spec.qid,
                "domain": spec.domain,
                "intervention": "baseline",
                "answerability": spec.answerability,
                "hop": spec.hop,
                "question": spec.question,
                "context": spec.context,
                "gold_answer": spec.gold_answer,
                "gold_aliases": list(spec.gold_aliases),
                "model_output": output,
                "prompt_tokens": int(tokens.shape[1]),
                "output_tokens": int(new_tokens.shape[0]),
                "capture_sequence_length": capture_length,
                "residual_path": str(residual_path),
                "residual_sha256": sha256_file(residual_path),
                "residual_dtype": "float32",
                "residual_shape": list(residual.shape),
                "source_record_sha256": spec.source_record_sha256,
            }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(handle.fileno())
            completed = len(existing) + index
            if index % 10 == 0 or index == len(todo):
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60
                print(f"[progress] {completed}/{len(specs)} rate={rate:.3f}/s ETA={eta:.1f}m")
                write_json_atomic(run_manifest_path, {**manifest_base, "completed_records": completed, "last_record_id": identity})
        handle.flush()
        os.fsync(handle.fileno())

    final_rows = recover_jsonl(private_path)
    final_by_id = {str(row["record_id"]): row for row in final_rows}
    missing = set(ids) - set(final_by_id)
    ordered = [final_by_id[record_id(spec)] for spec in specs if record_id(spec) in final_by_id]
    judge_rows = [judge_row(row) for row in ordered]
    random.Random(int(config["seed"])).shuffle(judge_rows)
    write_jsonl_atomic(judge_path, judge_rows)
    status = "COMPLETE" if not missing else "PARTIAL"
    final_manifest = {
        **manifest_base,
        "status": status,
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "private_records_sha256": sha256_file(private_path),
        "judge_input_sha256": sha256_file(judge_path),
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": f"{sys.executable} {Path(__file__)} --config {args.config} --partition {args.partition} --domain-shard {args.domain_shard} --resume",
    }
    write_json_atomic(run_manifest_path, final_manifest)
    print(f"[done] {status} rows={len(final_rows)}/{len(specs)}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
