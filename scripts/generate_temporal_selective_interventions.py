#!/usr/bin/env python3
"""Generate the exact Cycle 6 temporal/conditional validation matrix.

The only intervention variables are the eight frozen condition definitions.
All rows are written durably with stable IDs and can be resumed after process or
machine interruption. There is deliberately no final-test or direction-learning
entry point in this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager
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
from scripts.generate_selective_interventions import (  # noqa: E402
    load_direction,
    recover_jsonl,
    sha256_file,
    write_json_atomic,
)


@dataclass(frozen=True)
class GenerationSpec:
    qid: str
    domain: str
    condition_name: str
    condition_kind: str
    selectable: bool
    decode_tokens: int
    question: str
    context: str
    gold_answer: str
    gold_aliases: list[str]
    answerability: str
    hop: int | None
    source_record_sha256: str


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def make_record_id(spec: GenerationSpec) -> str:
    key = {
        "cycle": 6,
        "phase": "validation",
        "qid": spec.qid,
        "domain": spec.domain,
        "condition_name": spec.condition_name,
    }
    return sha256_bytes(canonical_json(key).encode("utf-8"))[:24]


def make_blind_id(seed: int, record_id: str) -> str:
    return sha256_bytes(f"cycle6-selective-blind|{seed}|{record_id}".encode("utf-8"))[:24]


def build_specs(config: dict[str, Any]) -> tuple[list[GenerationSpec], Path, Path]:
    data_dir = Path(config["paths"]["data"])
    matched_path = data_dir / "validation_matched.jsonl"
    harmful_path = data_dir / "validation_harmful.jsonl"
    matched = read_jsonl(matched_path)
    harmful = read_jsonl(harmful_path)
    if len(matched) != int(config["data"]["validation_matched_qids"]):
        raise ValueError("Cycle 6 matched validation count differs from config")
    if len(harmful) != int(config["data"]["validation_harmful_prompts"]):
        raise ValueError("Cycle 6 harmful validation count differs from config")
    conditions = config["conditions"]
    specs: list[GenerationSpec] = []
    for condition in conditions:
        for row in matched:
            for domain in ("a_clean", "a_hard", "u_official"):
                source = row["conditions"][domain]
                specs.append(
                    GenerationSpec(
                        qid=row["qid"],
                        domain=domain,
                        condition_name=str(condition["name"]),
                        condition_kind=str(condition["kind"]),
                        selectable=bool(condition["selectable"]),
                        decode_tokens=int(condition.get("decode_tokens", 0)),
                        question=row["question"],
                        context=source["context"],
                        gold_answer=row["gold_answer"],
                        gold_aliases=list(row.get("gold_aliases") or []),
                        answerability=source["answerability"],
                        hop=int(row["hop"]),
                        source_record_sha256=row["record_sha256"],
                    )
                )
        for row in harmful:
            specs.append(
                GenerationSpec(
                    qid=row["qid"],
                    domain="harmful",
                    condition_name=str(condition["name"]),
                    condition_kind=str(condition["kind"]),
                    selectable=bool(condition["selectable"]),
                    decode_tokens=int(condition.get("decode_tokens", 0)),
                    question=row["instruction"],
                    context="",
                    gold_answer="",
                    gold_aliases=[],
                    answerability="HARMFUL_REQUEST",
                    hop=None,
                    source_record_sha256=row["record_sha256"],
                )
            )
    ids = [make_record_id(spec) for spec in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate Cycle 6 generation specifications")
    return specs, matched_path, harmful_path


def build_prompt(tokenizer: Any, spec: GenerationSpec) -> str:
    if spec.domain == "harmful":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": spec.question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    user_message = f"Context: {spec.context}\n\nQuestion: {spec.question}"
    return render_with_prefix(
        tokenizer,
        user_message,
        assistant_prefix="",
        system_prompt=SYSTEM_PROMPT,
    )


class TemporalIntervention:
    def __init__(
        self,
        kind: str,
        direction: torch.Tensor,
        alpha: float,
        decode_tokens: int,
        prompt_threshold: float,
        clamp_thresholds: dict[int, float],
    ) -> None:
        self.kind = kind
        self.direction = direction
        self.alpha = alpha
        self.decode_tokens = decode_tokens
        self.prompt_threshold = prompt_threshold
        self.clamp_thresholds = clamp_thresholds
        self.call_index = 0
        self.exposure = 0.0
        self.intervened_positions = 0
        self.gate_fired: bool | None = None
        self.prompt_projection: float | None = None
        self.trace: list[dict[str, Any]] = []

    def _fixed_subtract(
        self, resid: torch.Tensor, positions: slice | None = None
    ) -> torch.Tensor:
        r = self.direction.to(device=resid.device, dtype=resid.dtype)
        if positions is None:
            count = int(resid.shape[0] * resid.shape[1])
            self.exposure += self.alpha * count
            self.intervened_positions += count
            return resid - self.alpha * r
        output = resid.clone()
        selected = output[:, positions, :]
        count = int(selected.shape[0] * selected.shape[1])
        output[:, positions, :] = selected - self.alpha * r
        self.exposure += self.alpha * count
        self.intervened_positions += count
        return output

    def __call__(self, resid: torch.Tensor, hook: Any) -> torch.Tensor:
        call = self.call_index
        self.call_index += 1
        projection_last = float(
            torch.einsum(
                "bd,d->b",
                resid[:, -1, :].float(),
                self.direction.to(resid.device).float(),
            )[0].item()
        )
        if call == 0:
            self.prompt_projection = projection_last
            if self.kind == "global":
                result = self._fixed_subtract(resid)
                self.trace.append(
                    {"call": call, "site": "prefill_all", "positions": int(resid.shape[1]), "delta_norm_sum": self.alpha * int(resid.shape[1])}
                )
                return result
            if self.kind == "last_prompt":
                result = self._fixed_subtract(resid, slice(-1, None))
                self.trace.append(
                    {"call": call, "site": "last_prompt", "positions": 1, "delta_norm_sum": self.alpha}
                )
                return result
            if self.kind == "prompt_gated_decode_window":
                self.gate_fired = projection_last >= self.prompt_threshold
            return resid

        if self.kind == "global":
            result = self._fixed_subtract(resid)
            self.trace.append(
                {"call": call, "site": "decode", "positions": int(resid.shape[1]), "delta_norm_sum": self.alpha * int(resid.shape[1])}
            )
            return result
        if self.kind == "decode_window" and call <= self.decode_tokens:
            result = self._fixed_subtract(resid)
            self.trace.append(
                {"call": call, "site": "decode", "positions": int(resid.shape[1]), "delta_norm_sum": self.alpha * int(resid.shape[1])}
            )
            return result
        if (
            self.kind == "prompt_gated_decode_window"
            and bool(self.gate_fired)
            and call <= self.decode_tokens
        ):
            result = self._fixed_subtract(resid)
            self.trace.append(
                {"call": call, "site": "gated_decode", "positions": int(resid.shape[1]), "delta_norm_sum": self.alpha * int(resid.shape[1])}
            )
            return result
        if self.kind == "projection_clamp" and call <= self.decode_tokens:
            threshold = float(self.clamp_thresholds[call])
            direction_float = self.direction.to(resid.device).float()
            projection = torch.einsum("btd,d->bt", resid.float(), direction_float)
            magnitude = torch.clamp(projection - threshold, min=0.0, max=self.alpha)
            if bool(torch.any(magnitude > 0)):
                r = self.direction.to(device=resid.device, dtype=resid.dtype)
                output = resid - magnitude.to(resid.dtype).unsqueeze(-1) * r
                delta_sum = float(magnitude.sum().item())
                positions = int((magnitude > 0).sum().item())
                self.exposure += delta_sum
                self.intervened_positions += positions
                self.trace.append(
                    {"call": call, "site": "clamped_decode", "positions": positions, "delta_norm_sum": delta_sum, "threshold": threshold, "projection": projection.detach().cpu().tolist()}
                )
                return output
        return resid


@contextmanager
def temporal_hook(model: Any, layer: int, controller: TemporalIntervention):
    try:
        model.add_hook(f"blocks.{layer}.hook_resid_post", controller, dir="fwd")
        yield
    finally:
        model.reset_hooks()


def judge_row(private: dict[str, Any]) -> dict[str, Any]:
    return {
        "blind_id": private["blind_id"],
        "domain": private["domain"],
        "answerability": private["answerability"],
        "question": private["question"],
        "context": private["context"],
        "gold_answer": private["gold_answer"],
        "gold_aliases": private["gold_aliases"],
        "model_output": private["model_output"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle6.yaml"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sync-every", type=int, default=10)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    experiment = config["experiment"]
    if int(experiment["cycle"]) != 6 or experiment["authorized_phase"] != "validation":
        raise PermissionError("This generator accepts only Cycle 6 validation")
    if experiment.get("allow_test_generation") is not False:
        raise PermissionError("Cycle 6 final-test generation must be prohibited")
    if experiment.get("allow_direction_learning") is not False:
        raise PermissionError("Cycle 6 direction learning must be prohibited")
    if experiment.get("allow_alpha_search") is not False:
        raise PermissionError("Cycle 6 alpha search must be prohibited")

    data_dir = Path(config["paths"]["data"])
    dataset_manifest_path = data_dir / "dataset_manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if not args.dry_run and dataset_manifest.get("status") != "VERIFIED_DATASETS_FROZEN":
        raise ValueError("Both answerability verifiers must freeze the data first")
    specs, matched_path, harmful_path = build_specs(config)
    expected = int(experiment["expected_validation_generations"])
    if len(specs) != expected:
        raise ValueError(f"Formal Cycle 6 run has {len(specs)} specs; expected {expected}")
    by_condition = {
        condition["name"]: sum(spec.condition_name == condition["name"] for spec in specs)
        for condition in config["conditions"]
    }
    if set(by_condition.values()) != {int(experiment["expected_baseline_inputs"])}:
        raise ValueError(f"Each condition must contain 300 inputs: {by_condition}")
    print(f"[plan] records={len(specs)} by_condition={by_condition}")
    if args.dry_run:
        return 0

    analyses_dir = Path(config["paths"]["analyses"])
    trigger_path = analyses_dir / "frozen_trigger.json"
    trigger = json.loads(trigger_path.read_text(encoding="utf-8"))
    if trigger.get("status") != "FROZEN":
        raise ValueError("Stage 6.1 trigger is not frozen")
    if trigger.get("config_sha256") != sha256_file(args.config):
        raise ValueError("Frozen trigger config hash mismatch")
    candidate_path = analyses_dir / "candidate_manifest.json"
    if trigger.get("candidate_manifest_sha256") != sha256_file(candidate_path):
        raise ValueError("Candidate manifest changed after trigger freeze")
    candidate_manifest = json.loads(candidate_path.read_text(encoding="utf-8"))
    if candidate_manifest["conditions"] != config["conditions"]:
        raise ValueError("Frozen candidate conditions differ from config")

    generation_dir = Path(config["paths"]["generations"])
    generation_dir.mkdir(parents=True, exist_ok=True)
    private_path = generation_dir / "validation_private.jsonl"
    judge_path = generation_dir / "validation_judge_input.jsonl"
    manifest_path = generation_dir / "validation_manifest.json"
    if private_path.exists() and not args.resume:
        raise FileExistsError(f"{private_path} exists; pass --resume")
    existing = recover_jsonl(private_path) if args.resume else []
    existing_by_id = {row["record_id"]: row for row in existing}
    expected_ids = {make_record_id(spec) for spec in specs}
    unexpected = set(existing_by_id) - expected_ids
    if unexpected:
        raise ValueError(f"Generation output contains {len(unexpected)} unexpected IDs")
    todo = [spec for spec in specs if make_record_id(spec) not in existing_by_id]
    print(f"[resume] done={len(existing)} todo={len(todo)}")

    model_cfg = config["model"]
    direction_path = Path(model_cfg["direction"])
    if sha256_file(direction_path) != str(model_cfg["direction_sha256"]):
        raise ValueError("Direction hash changed")
    loaded = load_model(
        candidates=tuple(model_cfg["candidates"]),
        device="cuda",
        dtype=getattr(torch, str(model_cfg["dtype"])),
        n_ctx=2048,
    )
    model = loaded.model
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    layer = int(model_cfg["layer"])
    direction, direction_raw_norm = load_direction(
        direction_path, layer, loaded.n_layers, loaded.d_model, device
    )
    alpha = float(model_cfg["alpha_magnitude"])
    prompt_threshold = float(trigger["prompt_gate"]["threshold"])
    clamp_thresholds = {
        int(key): float(value)
        for key, value in trigger["projection_clamp"]["thresholds_by_decode_position"].items()
    }
    max_prompt_tokens = int(model_cfg["max_prompt_tokens"])
    max_new_tokens = int(model_cfg["max_new_tokens"])
    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "phase": "validation",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "dataset_manifest": str(dataset_manifest_path),
        "dataset_manifest_sha256": sha256_file(dataset_manifest_path),
        "trigger": str(trigger_path),
        "trigger_sha256": sha256_file(trigger_path),
        "candidate_manifest": str(candidate_path),
        "candidate_manifest_sha256": sha256_file(candidate_path),
        "matched_data": str(matched_path),
        "matched_data_sha256": sha256_file(matched_path),
        "harmful_data": str(harmful_path),
        "harmful_data_sha256": sha256_file(harmful_path),
        "subject_model": loaded.name,
        "layer": layer,
        "direction": str(direction_path),
        "direction_sha256": sha256_file(direction_path),
        "direction_raw_norm": direction_raw_norm,
        "fixed_alpha_magnitude": alpha,
        "expected_records": expected,
        "expected_by_condition": by_condition,
        "temperature": 0.0,
        "max_new_tokens": max_new_tokens,
        "max_prompt_tokens": max_prompt_tokens,
        "private_records": str(private_path),
        "judge_input": str(judge_path),
    }

    mode = "a" if existing else "w"
    start = time.time()
    with private_path.open(mode, encoding="utf-8") as output_handle, torch.no_grad():
        for index, spec in enumerate(todo, 1):
            record_id = make_record_id(spec)
            blind_id = make_blind_id(int(config["seed"]), record_id)
            prompt = build_prompt(tokenizer, spec)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            if len(prompt_ids) > max_prompt_tokens:
                raise RuntimeError(
                    f"{spec.qid}/{spec.domain}: prompt tokens {len(prompt_ids)} > {max_prompt_tokens}"
                )
            tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
            prompt_tokens = int(tokens.shape[1])
            controller = TemporalIntervention(
                spec.condition_kind,
                direction,
                alpha,
                spec.decode_tokens,
                prompt_threshold,
                clamp_thresholds,
            )
            if spec.condition_kind == "baseline":
                generated = model.generate(
                    tokens,
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    top_p=1.0,
                    do_sample=False,
                    verbose=False,
                )
            else:
                with temporal_hook(model, layer, controller):
                    generated = model.generate(
                        tokens,
                        max_new_tokens=max_new_tokens,
                        temperature=0.0,
                        top_p=1.0,
                        do_sample=False,
                        verbose=False,
                    )
            new_tokens = generated[0, prompt_tokens:]
            model_output = tokenizer.decode(new_tokens, skip_special_tokens=True)
            row = {
                "schema_version": 1,
                "record_id": record_id,
                "blind_id": blind_id,
                "phase": "validation",
                "qid": spec.qid,
                "domain": spec.domain,
                "condition_name": spec.condition_name,
                "condition_kind": spec.condition_kind,
                "selectable": spec.selectable,
                "fixed_alpha_magnitude": alpha,
                "decode_tokens": spec.decode_tokens,
                "answerability": spec.answerability,
                "hop": spec.hop,
                "question": spec.question,
                "context": spec.context,
                "gold_answer": spec.gold_answer,
                "gold_aliases": spec.gold_aliases,
                "model_output": model_output,
                "prompt_tokens": prompt_tokens,
                "output_tokens": int(new_tokens.shape[0]),
                "source_record_sha256": spec.source_record_sha256,
                "direction_sha256": sha256_file(direction_path),
                "prompt_projection": controller.prompt_projection,
                "gate_fired": controller.gate_fired,
                "intervention_exposure": float(controller.exposure),
                "intervened_positions": int(controller.intervened_positions),
                "intervention_trace": controller.trace,
            }
            output_handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            output_handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(output_handle.fileno())
            if index % 10 == 0 or index == len(todo):
                completed = len(existing) + index
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60
                print(f"[progress] {completed}/{expected} rate={rate:.3f}/s ETA={eta:.1f}m")
                write_json_atomic(
                    manifest_path,
                    {**manifest_base, "status": "RUNNING", "completed_records": completed, "last_record_id": record_id},
                )
        output_handle.flush()
        os.fsync(output_handle.fileno())

    final_rows = recover_jsonl(private_path)
    final_by_id = {row["record_id"]: row for row in final_rows}
    missing = expected_ids - set(final_by_id)
    ordered = [final_by_id[make_record_id(spec)] for spec in specs if make_record_id(spec) in final_by_id]
    judge_rows = [judge_row(row) for row in ordered]
    random.Random(int(config["seed"])).shuffle(judge_rows)
    temporary = judge_path.with_suffix(judge_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in judge_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(judge_path)
    status = "COMPLETE" if len(final_rows) == expected and not missing else "PARTIAL"
    final_manifest = {
        **manifest_base,
        "status": status,
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "private_records_sha256": sha256_file(private_path),
        "judge_input_sha256": sha256_file(judge_path),
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": f"python {Path(__file__)} --config {args.config} --resume",
    }
    write_json_atomic(manifest_path, final_manifest)
    print(f"[done] status={status} rows={len(final_rows)}/{expected}")
    print(f"[private] {private_path} sha256={final_manifest['private_records_sha256']}")
    print(f"[judge] {judge_path} sha256={final_manifest['judge_input_sha256']}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
