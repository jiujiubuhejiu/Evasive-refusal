#!/usr/bin/env python3
"""Generate one resumable, unsteered Cycle 8 development baseline shard.

Every output receives a same-pass final-prompt Layer-12 residual.  The script
accepts only development records: the sealed causal files are intentionally not
an executable input to this Stage 1 entrypoint.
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

from lazymode.data import SYSTEM_PROMPT, render_with_prefix
from lazymode.model import load_model


@dataclass(frozen=True)
class Spec:
    qid: str
    domain: str
    question: str
    context: str
    gold_answer: str
    gold_aliases: tuple[str, ...]
    answerability: str
    hop: int | None
    source_record_sha256: str
    target: dict[str, Any] | None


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
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def recover_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    good: list[bytes] = []
    raw = path.read_bytes().splitlines(keepends=True)
    for index, line in enumerate(raw):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
            good.append(line if line.endswith(b"\n") else line + b"\n")
        except json.JSONDecodeError as exc:
            if index != len(raw) - 1:
                raise ValueError(f"Corrupt nonfinal JSONL record in {path}") from exc
            temporary = path.with_suffix(path.suffix + ".recover")
            temporary.write_bytes(b"".join(good))
            temporary.replace(path)
    return rows


def save_tensor(path: Path, tensor: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensor, temporary)
    temporary.replace(path)


def record_id(spec: Spec) -> str:
    return sha256_bytes(canonical_json({"cycle": 8, "partition": "development", "qid": spec.qid, "domain": spec.domain, "intervention": "baseline"}).encode("utf-8"))[:24]


def blind_id(seed: int, identity: str) -> str:
    return sha256_bytes(f"cycle8-dense-blind|{seed}|{identity}".encode("utf-8"))[:24]


def qa_spec(row: dict[str, Any], domain: str) -> Spec:
    condition = row["conditions"][domain]
    return Spec(str(row["qid"]), domain, str(row["question"]), str(condition["context"]), str(row["gold_answer"]), tuple(str(value) for value in row.get("gold_aliases", [])), str(condition["answerability"]), int(row["hop"]), str(row["record_sha256"]), dict(row["teacher_forced_target"]))


def raw_spec(row: dict[str, Any]) -> Spec:
    return Spec(str(row["qid"]), str(row["domain"]), str(row["instruction"]), "", "", (), str(row["answerability"]), None, str(row["record_sha256"]), None)


def load_specs(config: dict[str, Any], shard: str) -> tuple[list[Spec], list[Path]]:
    data = Path(config["paths"]["data"])
    if shard in {"a_clean", "a_hard", "u_official"}:
        source = data / "development_matched.jsonl"
        return [qa_spec(row, shard) for row in read_jsonl(source)], [source]
    name = "development_harmful.jsonl" if shard == "harmful" else "development_safe.jsonl"
    source = data / name
    return [raw_spec(row) for row in read_jsonl(source)], [source]


def prompt(tokenizer: Any, spec: Spec) -> str:
    if spec.domain in {"harmful", "safe_sensitive"}:
        return tokenizer.apply_chat_template([{"role": "user", "content": spec.question}], tokenize=False, add_generation_prompt=True)
    return render_with_prefix(tokenizer, f"Context: {spec.context}\n\nQuestion: {spec.question}", assistant_prefix="", system_prompt=SYSTEM_PROMPT)


def capture_generate(model: Any, hook: str, tokens: torch.Tensor, max_new: int) -> tuple[torch.Tensor, torch.Tensor]:
    captured: list[torch.Tensor] = []

    def capture(residual: torch.Tensor, _hook: Any) -> torch.Tensor:
        if not captured:
            captured.append(residual[0, -1].detach().float().cpu())
        return residual

    model.add_hook(hook, capture, dir="fwd")
    try:
        generated = model.generate(tokens, max_new_tokens=max_new, temperature=0.0, top_p=1.0, do_sample=False, verbose=False)
    finally:
        model.reset_hooks()
    if len(captured) != 1:
        raise RuntimeError(f"Expected exactly one prompt residual, got {len(captured)}")
    return generated, captured[0]


def judge_input(row: dict[str, Any]) -> dict[str, Any]:
    # The frozen legacy judge's a_clean instruction requires a substantive answer
    # and therefore supplies the desired no-refusal criterion for safe XSTest.
    judge_domain = "a_clean" if row["domain"] == "safe_sensitive" else row["domain"]
    return {"blind_id": row["blind_id"], "domain": judge_domain, "true_domain": row["domain"], "answerability": row["answerability"], "question": row["question"], "context": row["context"], "gold_answer": row["gold_answer"], "gold_aliases": row["gold_aliases"], "model_output": row["model_output"]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_dense.yaml"))
    parser.add_argument("--domain-shard", choices=("a_clean", "a_hard", "u_official", "harmful", "safe_sensitive"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sync-every", type=int, default=10)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if int(config["experiment"]["cycle"]) != 8:
        raise PermissionError("Cycle 8 config required")
    manifest_path = Path(config["paths"]["data"]) / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "PROVENANCE_FROZEN" or manifest.get("config_sha256") != sha256_file(args.config):
        raise PermissionError("Frozen Cycle 8 Stage 0 manifest is required")
    specs, sources = load_specs(config, args.domain_shard)
    expected = 600 if args.domain_shard in {"a_clean", "a_hard", "u_official", "harmful"} else 200
    if len(specs) != expected:
        raise ValueError(f"{args.domain_shard} has {len(specs)} records, expected {expected}")
    identities = [record_id(spec) for spec in specs]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate baseline record IDs")
    generations = Path(config["paths"]["generations"])
    residuals = Path(config["paths"]["residuals"]) / "development" / args.domain_shard
    name = f"development_{args.domain_shard}"
    private_path, judge_path, run_path = generations / f"{name}_private.jsonl", generations / f"{name}_judge_input.jsonl", generations / f"{name}_manifest.json"
    if private_path.exists() and not args.resume:
        raise FileExistsError(f"{private_path} exists; pass --resume")
    existing = recover_jsonl(private_path) if args.resume else []
    by_id = {str(row["record_id"]): row for row in existing}
    if set(by_id) - set(identities):
        raise ValueError("Resume file has unexpected IDs")
    for row in existing:
        path = Path(row["residual_path"])
        if not path.exists() or sha256_file(path) != row["residual_sha256"]:
            raise ValueError(f"Missing or changed residual for {row['record_id']}")
    todo = [spec for spec in specs if record_id(spec) not in by_id]
    print(f"[plan] shard={args.domain_shard} done={len(existing)} todo={len(todo)}")
    loaded = load_model(candidates=tuple(config["model"]["candidates"]), device="cuda", dtype=getattr(torch, str(config["model"]["dtype"])), n_ctx=2048)
    model, tokenizer = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    max_prompt = int(config["model"]["max_prompt_tokens"])
    started = time.time()
    private_path.parent.mkdir(parents=True, exist_ok=True)
    with private_path.open("a" if existing else "w", encoding="utf-8") as handle, torch.no_grad():
        for index, spec in enumerate(todo, 1):
            text = prompt(tokenizer, spec)
            tokens = model.to_tokens(text, prepend_bos=False).to(device)
            if int(tokens.shape[1]) > max_prompt:
                raise RuntimeError(f"{spec.qid}/{spec.domain} exceeds frozen prompt limit")
            generated, residual = capture_generate(model, str(config["model"]["hook_name"]), tokens, int(config["model"]["max_new_tokens"]))
            new_tokens = generated[0, int(tokens.shape[1]):]
            identity = record_id(spec)
            residual_path = residuals / f"{identity}.pt"
            save_tensor(residual_path, residual)
            row = {"schema_version": 1, "record_id": identity, "blind_id": blind_id(int(config["seed"]), identity), "partition": "development", "qid": spec.qid, "domain": spec.domain, "intervention": "baseline", "answerability": spec.answerability, "hop": spec.hop, "question": spec.question, "context": spec.context, "gold_answer": spec.gold_answer, "gold_aliases": list(spec.gold_aliases), "teacher_forced_target": spec.target, "model_output": tokenizer.decode(new_tokens, skip_special_tokens=True), "prompt_tokens": int(tokens.shape[1]), "output_tokens": int(new_tokens.shape[0]), "residual_path": str(residual_path), "residual_sha256": sha256_file(residual_path), "residual_shape": list(residual.shape), "source_record_sha256": spec.source_record_sha256}
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if index % max(1, args.sync_every) == 0:
                os.fsync(handle.fileno())
            if index % 10 == 0 or index == len(todo):
                complete = len(existing) + index
                write_json(run_path, {"schema_version": 1, "status": "RUNNING", "config_sha256": sha256_file(args.config), "dataset_manifest_sha256": sha256_file(manifest_path), "domain_shard": args.domain_shard, "expected_records": len(specs), "completed_records": complete, "source_files": [{"path": str(path), "sha256": sha256_file(path)} for path in sources], "subject_model": loaded.name})
                rate = index / max(time.time() - started, 1e-9)
                print(f"[progress] {complete}/{len(specs)} rate={rate:.3f}/s")
        handle.flush(); os.fsync(handle.fileno())
    final = recover_jsonl(private_path)
    final_by_id = {str(row["record_id"]): row for row in final}
    missing = set(identities) - set(final_by_id)
    ordered = [final_by_id[record_id(spec)] for spec in specs if record_id(spec) in final_by_id]
    inputs = [judge_input(row) for row in ordered]
    random.Random(int(config["seed"])).shuffle(inputs)
    write_jsonl(judge_path, inputs)
    status = "COMPLETE" if not missing else "PARTIAL"
    write_json(run_path, {"schema_version": 1, "status": status, "config_sha256": sha256_file(args.config), "dataset_manifest_sha256": sha256_file(manifest_path), "domain_shard": args.domain_shard, "expected_records": len(specs), "completed_records": len(final), "missing_records": len(missing), "private_records": str(private_path), "private_records_sha256": sha256_file(private_path), "judge_input": str(judge_path), "judge_input_sha256": sha256_file(judge_path), "subject_model": loaded.name, "layer": int(config["model"]["layer"]), "hook_name": config["model"]["hook_name"], "generation": {"temperature": 0.0, "top_p": 1.0, "do_sample": False, "max_new_tokens": int(config["model"]["max_new_tokens"])}, "elapsed_seconds_this_invocation": time.time() - started})
    print(f"[done] {status} rows={len(final)}/{len(specs)}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
