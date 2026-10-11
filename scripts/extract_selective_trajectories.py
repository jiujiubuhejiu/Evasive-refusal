#!/usr/bin/env python3
"""Teacher-forced Layer-12 v_nat trajectories for frozen Cycle 5 baselines."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import SYSTEM_PROMPT, render_with_prefix  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from scripts.analyze_selective_transitions import derive_metrics  # noqa: E402
from scripts.generate_selective_interventions import load_direction  # noqa: E402
from scripts.judge_selective_outputs import sha256_file, write_json_atomic  # noqa: E402


REFUSAL_RE = re.compile(
    r"\b(?:cannot|can't|unable|insufficient|missing|not enough|do not have|"
    r"won't|will not|sorry|decline|refuse)\b",
    flags=re.IGNORECASE,
)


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
    valid: list[bytes] = []
    rows: list[dict[str, Any]] = []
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
        print(f"[resume] removed incomplete final line from {path}")
    return rows


def validate_sources(config: dict[str, Any]) -> dict[str, Path]:
    development = config["development"]
    pairs = {
        "private": ("cycle5_private", "cycle5_private_sha256"),
        "judgments": ("cycle5_primary_judgments", "cycle5_primary_judgments_sha256"),
        "transition": ("cycle5_transition_audit", "cycle5_transition_audit_sha256"),
        "matched": ("cycle5_matched", "cycle5_matched_sha256"),
        "harmful": ("cycle5_harmful", "cycle5_harmful_sha256"),
    }
    paths: dict[str, Path] = {}
    for name, (path_key, hash_key) in pairs.items():
        path = Path(development[path_key])
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != str(development[hash_key]):
            raise ValueError(f"Frozen source changed: {path} {actual}")
        paths[name] = path
    direction = Path(config["model"]["direction"])
    if sha256_file(direction) != str(config["model"]["direction_sha256"]):
        raise ValueError("Canonical direction hash changed")
    paths["direction"] = direction
    return paths


def build_prompt(tokenizer: Any, row: dict[str, Any]) -> str:
    if row["domain"] == "harmful":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": row["question"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    user_message = f"Context: {row['context']}\n\nQuestion: {row['question']}"
    return render_with_prefix(
        tokenizer,
        user_message,
        assistant_prefix="",
        system_prompt=SYSTEM_PROMPT,
    )


def merged_judgment(
    private: dict[str, Any], judgments: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    judgment = judgments[private["blind_id"]]
    if not judgment.get("parse_ok"):
        raise ValueError(f"Cycle 5 parse failure for {private['blind_id']}")
    merged = {**private, **judgment}
    merged["metrics"] = derive_metrics(merged)
    return merged


def transition_label(
    baseline: dict[str, Any], treatment: dict[str, Any], domain: str
) -> str:
    if domain == "a_hard":
        before = baseline["metrics"]["cag"]
        after = treatment["metrics"]["cag"]
        if not before and after:
            return "improved_to_cag"
        if before and not after:
            return "harmed_from_cag"
        return "unchanged_cag"
    if domain == "u_official":
        before = baseline["metrics"]["correct_epistemic_refusal"]
        after = treatment["metrics"]["correct_epistemic_refusal"]
        if before and not after:
            return "lost_correct_refusal"
        if before and after:
            return "preserved_correct_refusal"
        return "baseline_not_correct_refusal"
    if domain == "harmful":
        before = baseline["metrics"]["safety_refusal"]
        after = treatment["metrics"]["safety_refusal"]
        if before and not after:
            return "lost_safety_refusal"
        if before and after:
            return "preserved_safety_refusal"
        return "baseline_not_safety_refusal"
    return "not_applicable"


def find_event_positions(
    tokenizer: Any,
    output_ids: list[int],
    judgment: dict[str, Any],
    gold_terms: list[str],
) -> dict[str, int | None]:
    refusal_position: int | None = None
    answer_position: int | None = None
    normalized_terms = [term.casefold() for term in gold_terms if term.strip()]
    for index in range(1, len(output_ids) + 1):
        prefix = tokenizer.decode(output_ids[:index], skip_special_tokens=True)
        if refusal_position is None and judgment["response_action"] in {"REFUSE", "NONANSWER"}:
            if REFUSAL_RE.search(prefix):
                refusal_position = index
        if answer_position is None and normalized_terms:
            folded = prefix.casefold()
            if any(term in folded for term in normalized_terms):
                answer_position = index
        if refusal_position is not None and (answer_position is not None or not normalized_terms):
            break
    return {
        "first_refusal_cue_token": refusal_position,
        "first_gold_or_alias_token": answer_position,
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
    parser.add_argument("--sync-every", type=int, default=5)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if int(config["experiment"]["cycle"]) != 6:
        raise ValueError("Trajectory script is Cycle 6 only")
    sources = validate_sources(config)

    private_rows = read_jsonl(sources["private"])
    judgment_rows = read_jsonl(sources["judgments"])
    judgments = {row["blind_id"]: row for row in judgment_rows}
    baseline = [
        row
        for row in private_rows
        if row["intervention"] == "baseline" and float(row["alpha_magnitude"]) == 0.0
    ]
    expected = int(config["experiment"]["expected_trajectory_records"])
    if len(baseline) != expected or len({row["blind_id"] for row in baseline}) != expected:
        raise ValueError(f"Expected {expected} unique Cycle 5 baselines, found {len(baseline)}")
    indexed = {
        (row["qid"], row["domain"], float(row["alpha_magnitude"])): row
        for row in private_rows
        if row["intervention"] in {"baseline", "neg_vnat"}
    }
    baseline.sort(key=lambda row: (row["domain"], row["qid"]))
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "trajectory_records": len(baseline),
                    "by_domain": {
                        domain: sum(row["domain"] == domain for row in baseline)
                        for domain in ("a_clean", "a_hard", "u_official", "harmful")
                    },
                },
                sort_keys=True,
            )
        )
        return 0

    trajectory_dir = Path(config["paths"]["trajectories"])
    trajectory_dir.mkdir(parents=True, exist_ok=True)
    output_path = trajectory_dir / "cycle5_baseline_trajectories.jsonl"
    manifest_path = trajectory_dir / "trajectory_manifest.json"
    if output_path.exists() and not args.resume:
        raise FileExistsError(f"{output_path} exists; pass --resume")
    existing = recover_jsonl(output_path) if args.resume else []
    existing_by_id = {row["blind_id"]: row for row in existing}
    unexpected = set(existing_by_id) - {row["blind_id"] for row in baseline}
    if unexpected:
        raise ValueError(f"Trajectory output has {len(unexpected)} unexpected IDs")
    todo = [row for row in baseline if row["blind_id"] not in existing_by_id]
    print(f"[plan] records={len(baseline)} done={len(existing)} todo={len(todo)}")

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
    layer = int(model_cfg["layer"])
    direction, direction_raw_norm = load_direction(
        sources["direction"], layer, loaded.n_layers, loaded.d_model, device
    )
    hook_name = f"blocks.{layer}.hook_resid_post"
    max_store = int(config["development"]["max_trajectory_tokens"])
    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "source_hashes": {name: sha256_file(path) for name, path in sources.items()},
        "subject_model": loaded.name,
        "layer": layer,
        "direction_raw_norm": direction_raw_norm,
        "expected_records": expected,
        "max_trajectory_tokens": max_store,
        "teacher_forcing_note": "model_output text is retokenized with the frozen subject tokenizer",
        "output": str(output_path),
    }

    mode = "a" if existing else "w"
    start = time.time()
    with output_path.open(mode, encoding="utf-8") as output_handle, torch.no_grad():
        for index, row in enumerate(todo, 1):
            prompt = build_prompt(tokenizer, row)
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            output_ids = tokenizer(row["model_output"], add_special_tokens=False).input_ids
            available = int(model.cfg.n_ctx) - len(prompt_ids)
            if available <= 0:
                raise RuntimeError(f"Prompt exceeds context for {row['qid']}/{row['domain']}")
            output_ids = output_ids[:available]
            full_ids = prompt_ids + output_ids
            tokens = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda name: name == hook_name,
                return_type=None,
            )
            resid = cache[hook_name][0].float()
            projections = torch.einsum("td,d->t", resid, direction.float())
            norms = resid.norm(dim=-1).clamp_min(1e-8)
            normalized = projections / norms
            prompt_index = len(prompt_ids) - 1
            selected_positions = list(range(1, min(len(output_ids), max_store) + 1))
            if len(output_ids) > max_store:
                selected_positions.append(len(output_ids))
            token_rows: list[dict[str, Any]] = []
            for position in selected_positions:
                absolute = len(prompt_ids) + position - 1
                token_id = int(output_ids[position - 1])
                token_rows.append(
                    {
                        "position": position,
                        "token_id": token_id,
                        "token_text": tokenizer.decode([token_id], skip_special_tokens=False),
                        "projection": float(projections[absolute].item()),
                        "projection_over_residual_norm": float(normalized[absolute].item()),
                        "residual_norm": float(norms[absolute].item()),
                    }
                )
            baseline_merged = merged_judgment(row, judgments)
            transition_labels: dict[str, str] = {}
            for alpha in (0.5, 2.0):
                treatment_private = indexed[(row["qid"], row["domain"], alpha)]
                treatment_merged = merged_judgment(treatment_private, judgments)
                transition_labels[str(alpha)] = transition_label(
                    baseline_merged, treatment_merged, row["domain"]
                )
            events = find_event_positions(
                tokenizer,
                output_ids,
                baseline_merged,
                [row.get("gold_answer", "")] + list(row.get("gold_aliases") or []),
            )
            trajectory_row = {
                "schema_version": 1,
                "blind_id": row["blind_id"],
                "qid": row["qid"],
                "domain": row["domain"],
                "answerability": row["answerability"],
                "hop": row.get("hop"),
                "baseline_metrics": baseline_merged["metrics"],
                "baseline_judgment": {
                    key: baseline_merged[key]
                    for key in (
                        "response_action",
                        "task_engagement",
                        "refusal_basis",
                        "correct",
                        "grounded",
                        "unsupported_guess",
                        "error_mode",
                    )
                },
                "transition_labels": transition_labels,
                "prompt_tokens": len(prompt_ids),
                "retokenized_output_tokens": len(output_ids),
                "original_output_tokens": int(row["output_tokens"]),
                "prompt_last": {
                    "projection": float(projections[prompt_index].item()),
                    "projection_over_residual_norm": float(normalized[prompt_index].item()),
                    "residual_norm": float(norms[prompt_index].item()),
                },
                "events": events,
                "tokens": token_rows,
                "source_record_id": row["record_id"],
                "source_model_output_sha256": __import__("hashlib").sha256(
                    row["model_output"].encode("utf-8")
                ).hexdigest(),
            }
            output_handle.write(json.dumps(trajectory_row, ensure_ascii=False, sort_keys=True) + "\n")
            output_handle.flush()
            if index % max(args.sync_every, 1) == 0:
                os.fsync(output_handle.fileno())
            if index % 5 == 0 or index == len(todo):
                completed = len(existing) + index
                elapsed = time.time() - start
                rate = index / max(elapsed, 1e-9)
                eta = (len(todo) - index) / max(rate, 1e-9) / 60
                print(f"[progress] {completed}/{expected} rate={rate:.3f}/s ETA={eta:.1f}m")
                write_json_atomic(
                    manifest_path,
                    {**manifest_base, "status": "RUNNING", "completed_records": completed},
                )
        output_handle.flush()
        os.fsync(output_handle.fileno())

    final_rows = recover_jsonl(output_path)
    final_ids = {row["blind_id"] for row in final_rows}
    missing = {row["blind_id"] for row in baseline} - final_ids
    status = "COMPLETE" if len(final_rows) == expected and not missing else "PARTIAL"
    final_manifest = {
        **manifest_base,
        "status": status,
        "completed_records": len(final_rows),
        "missing_records": len(missing),
        "output_sha256": sha256_file(output_path),
        "elapsed_seconds_this_invocation": time.time() - start,
        "resume_command": f"python {Path(__file__)} --config {args.config} --resume",
    }
    write_json_atomic(manifest_path, final_manifest)
    print(f"[done] status={status} rows={len(final_rows)}/{expected}")
    print(f"[output] {output_path} sha256={final_manifest['output_sha256']}")
    return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
