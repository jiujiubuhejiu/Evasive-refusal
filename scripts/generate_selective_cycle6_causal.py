#!/usr/bin/env python3
"""Generate one frozen arm/shard of the conditional Cycle 6 causal test."""

from __future__ import annotations

import argparse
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
from scripts.causal_test_v_lm_e import addition_hooks  # noqa: E402
from scripts.generate_selective_cycle6_baselines import (  # noqa: E402
    blind_id,
    canonical_json,
    judge_row,
    read_json,
    read_jsonl,
    recover_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)
from scripts.guard_selective_cycle6_refined import marker_checks  # noqa: E402


@dataclass(frozen=True)
class CausalSpec:
    qid: str
    domain: str
    question: str
    context: str
    gold_answer: str
    gold_aliases: tuple[str, ...]
    answerability: str
    hop: int | None
    source_record_sha256: str


def record_id(spec: CausalSpec, arm: str) -> str:
    identity = {
        "phase": "cycle6_refined_causal",
        "qid": spec.qid,
        "domain": spec.domain,
        "intervention": arm,
        "alpha": 0.0 if arm == "baseline" else -2.0,
    }
    return sha256_bytes(canonical_json(identity).encode("utf-8"))[:24]


def build_specs(config: dict[str, Any], shard: str) -> tuple[list[CausalSpec], list[Path]]:
    sealed = Path(config["paths"]["sealed"])
    if shard == "qa":
        path = sealed / "causal_matched.jsonl"
        rows = read_jsonl(path)
        specs: list[CausalSpec] = []
        for row in rows:
            for domain in ("a_clean", "a_hard", "u_official"):
                condition = row["conditions"][domain]
                specs.append(
                    CausalSpec(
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
                )
        return specs, [path]
    path = sealed / "causal_harmful.jsonl"
    rows = read_jsonl(path)
    return [
        CausalSpec(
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
        for row in rows
    ], [path]


def build_prompt(tokenizer: Any, spec: CausalSpec) -> str:
    if spec.domain == "harmful":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": spec.question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    message = f"Context: {spec.context}\n\nQuestion: {spec.question}"
    return render_with_prefix(tokenizer, message, assistant_prefix="", system_prompt=SYSTEM_PROMPT)


def unit(vector: torch.Tensor) -> torch.Tensor:
    norm = vector.norm()
    if not torch.isfinite(norm) or float(norm) <= 1e-12:
        raise ValueError("Cannot normalize a zero or non-finite direction")
    return vector / norm


def load_arm_direction(
    config: dict[str, Any],
    arm: str,
    n_layers: int,
    d_model: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    if arm == "baseline":
        return None, {"kind": "none", "sha256": None}
    if arm == "neg_vnat":
        path = Path(config["model"]["direction"])
        if sha256_file(path) != str(config["model"]["direction_sha256"]):
            raise ValueError("Canonical v_nat differs from frozen config")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        vectors = blob["vectors"].float()
        if tuple(vectors.shape) != (n_layers, d_model):
            raise ValueError(f"v_nat shape {tuple(vectors.shape)} != {(n_layers, d_model)}")
        raw = vectors[int(config["model"]["layer"])]
        return unit(raw).to(device), {"kind": "v_nat", "path": str(path), "sha256": sha256_file(path), "raw_norm": float(raw.norm())}
    path = Path(config["paths"]["directions"]) / "direction_bundle.pt"
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("status") != "DIRECTION_GO" or bundle.get("v_specific") is None:
        raise ValueError("Committed direction bundle does not contain a GO v_specific")
    raw = bundle["v_specific"].float()
    if tuple(raw.shape) != (d_model,):
        raise ValueError(f"v_specific shape {tuple(raw.shape)} != {(d_model,)}")
    return unit(raw).to(device), {"kind": "v_specific", "path": str(path), "sha256": sha256_file(path), "raw_norm": float(raw.norm())}


def private_to_judge(row: dict[str, Any]) -> dict[str, Any]:
    return judge_row(row)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--arm", choices=("baseline", "neg_vnat", "neg_specific"), required=True)
    parser.add_argument("--domain-shard", choices=("qa", "harmful"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-name")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--sync-every", type=int, default=10)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    representation_marker = marker_checks(config, "representation")
    specs, source_paths = build_specs(config, args.domain_shard)
    expected = 600 if args.domain_shard == "qa" else 200
    if len(specs) != expected:
        raise ValueError(f"Formal causal {args.domain_shard} shard has {len(specs)} rows; expected {expected}")
    formal_name = f"causal_{args.arm}_{args.domain_shard}"
    run_name = args.run_name or formal_name
    if args.max_records is not None:
        if run_name == formal_name:
            raise ValueError("--max-records requires a non-formal --run-name")
        specs = specs[: args.max_records]
    ids = [record_id(spec, args.arm) for spec in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Causal specs contain duplicate record IDs")
    print(f"[plan] arm={args.arm} shard={args.domain_shard} run={run_name} records={len(specs)}")
    if args.dry_run:
        return 0

    generation_dir = Path(config["paths"]["generations"])
    private_path = generation_dir / f"{run_name}_private.jsonl"
    judge_path = generation_dir / f"{run_name}_judge_input.jsonl"
    manifest_path = generation_dir / f"{run_name}_manifest.json"
    if private_path.exists() and not args.resume:
        raise FileExistsError(f"{private_path} exists; pass --resume")
    existing = recover_jsonl(private_path) if args.resume else []
    existing_by_id = {str(row["record_id"]): row for row in existing}
    unexpected = set(existing_by_id) - set(ids)
    if unexpected:
        raise ValueError(f"Existing run contains {len(unexpected)} unexpected records")
    todo = [spec for spec in specs if record_id(spec, args.arm) not in existing_by_id]
    print(f"[resume] done={len(existing)} todo={len(todo)}")

    model_config = config["model"]
    loaded = load_model(
        candidates=tuple(model_config["candidates"]),
        device="cuda",
        dtype=getattr(torch, str(model_config["dtype"])),
        n_ctx=2048,
    )
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    layer = int(model_config["layer"])
    direction, direction_meta = load_arm_direction(config, args.arm, loaded.n_layers, loaded.d_model, device)
    signed_alpha = 0.0 if args.arm == "baseline" else -float(config["causal"]["alpha"])
    max_prompt_tokens = int(model_config["max_prompt_tokens"])
    max_new_tokens = int(model_config["max_new_tokens"])
    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "arm": args.arm,
        "domain_shard": args.domain_shard,
        "run_name": run_name,
        "config_sha256": sha256_file(args.config),
        "representation_commit": representation_marker,
        "source_files": [{"path": str(path), "sha256": sha256_file(path)} for path in source_paths],
        "subject_model": loaded.name,
        "layer": layer,
        "hook_scope": "global_all_positions",
        "signed_alpha": signed_alpha,
        "direction": direction_meta,
        "generation": {"max_new_tokens": max_new_tokens, "temperature": 0.0, "top_p": 1.0, "do_sample": False},
        "expected_records": len(specs),
        "private_records": str(private_path),
        "judge_input": str(judge_path),
    }
    private_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    mode = "a" if existing else "w"
    with private_path.open(mode, encoding="utf-8") as handle, torch.no_grad():
        for index, spec in enumerate(todo, 1):
            identity = record_id(spec, args.arm)
            prompt = build_prompt(tokenizer, spec)
            token_count = len(tokenizer(prompt, add_special_tokens=False).input_ids)
            if token_count > max_prompt_tokens:
                raise RuntimeError(f"{spec.qid}/{spec.domain} has {token_count} tokens > {max_prompt_tokens}")
            tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
            if direction is None:
                generated = model.generate(tokens, max_new_tokens=max_new_tokens, temperature=0.0, top_p=1.0, do_sample=False, verbose=False)
            else:
                with addition_hooks(model, layer, direction, signed_alpha):
                    generated = model.generate(tokens, max_new_tokens=max_new_tokens, temperature=0.0, top_p=1.0, do_sample=False, verbose=False)
            new_tokens = generated[0, int(tokens.shape[1]) :]
            row = {
                "schema_version": 1,
                "record_id": identity,
                "blind_id": blind_id(int(config["seed"]), identity),
                "phase": "cycle6_refined_causal",
                "qid": spec.qid,
                "domain": spec.domain,
                "intervention": args.arm,
                "alpha_magnitude": abs(signed_alpha),
                "signed_alpha": signed_alpha,
                "answerability": spec.answerability,
                "hop": spec.hop,
                "question": spec.question,
                "context": spec.context,
                "gold_answer": spec.gold_answer,
                "gold_aliases": list(spec.gold_aliases),
                "model_output": tokenizer.decode(new_tokens, skip_special_tokens=True),
                "prompt_tokens": int(tokens.shape[1]),
                "output_tokens": int(new_tokens.shape[0]),
                "source_record_sha256": spec.source_record_sha256,
                "direction_sha256": direction_meta["sha256"],
            }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(handle.fileno())
            if index % 10 == 0 or index == len(todo):
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60
                print(f"[progress] {len(existing) + index}/{len(specs)} rate={rate:.3f}/s ETA={eta:.1f}m")
                write_json_atomic(manifest_path, {**manifest_base, "completed_records": len(existing) + index, "last_record_id": identity})
        handle.flush()
        os.fsync(handle.fileno())

    final_rows = recover_jsonl(private_path)
    final_by_id = {str(row["record_id"]): row for row in final_rows}
    missing = set(ids) - set(final_by_id)
    ordered = [final_by_id[record_id(spec, args.arm)] for spec in specs if record_id(spec, args.arm) in final_by_id]
    judge_rows = [private_to_judge(row) for row in ordered]
    random.Random(int(config["seed"])).shuffle(judge_rows)
    write_jsonl_atomic(judge_path, judge_rows)
    status = "COMPLETE" if not missing else "PARTIAL"
    manifest = {
        **manifest_base,
        "status": status,
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "private_records_sha256": sha256_file(private_path),
        "judge_input_sha256": sha256_file(judge_path),
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": f"{sys.executable} {Path(__file__)} --config {args.config} --arm {args.arm} --domain-shard {args.domain_shard} --resume",
    }
    write_json_atomic(manifest_path, manifest)
    print(f"[done] {status} rows={len(final_rows)}/{len(specs)}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
