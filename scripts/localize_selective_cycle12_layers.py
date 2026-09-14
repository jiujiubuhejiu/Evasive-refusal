#!/usr/bin/env python3
"""Cycle 12 leakage-free ROBUST-CAG development layer localization."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    Cycle12Error,
    load_config,
    load_subject,
    read_json,
    read_jsonl,
    recover_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)
from scripts.cycle12_routing_interventions import (  # noqa: E402
    teacher_forced_path_ablation_score,
)


def append_jsonl(path: Path, value: dict[str, Any], *, sync: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        if sync:
            os.fsync(handle.fileno())


def require_committed(path: Path) -> str:
    result = subprocess.run(
        ["git", "show", f"HEAD:{path.as_posix()}"],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        raise PermissionError(f"Required predecessor is not committed: {path}")
    committed_sha256 = sha256_bytes(result.stdout)
    if committed_sha256 != sha256_file(path):
        raise PermissionError(f"Committed predecessor differs from worktree: {path}")
    history = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", path.as_posix()],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not history:
        raise PermissionError(f"Required predecessor has no commit: {path}")
    return history


def require_step1(
    config: dict[str, Any], config_path: Path
) -> tuple[dict[str, Any], Path, str]:
    sanity_dir = Path(config["paths"]["sanity"])
    gate_path = sanity_dir / "step1_gate.json"
    gate = read_json(gate_path)
    if gate.get("status") != "CYCLE12_STEP1_PASS":
        raise PermissionError("A passing Cycle 12 Step 1 gate is required")
    if gate.get("next_stage") != "LAYER_LOCALIZATION":
        raise PermissionError("Step 1 does not open layer localization")
    if gate.get("config_sha256") != sha256_file(config_path):
        raise PermissionError("Step 1 gate/config hash mismatch")
    report_path = Path(str(gate["step1_report"]))
    if gate.get("step1_report_sha256") != sha256_file(report_path):
        raise PermissionError("Step 1 report changed")
    report = read_json(report_path)
    if (
        report.get("status") != "CYCLE12_STEP1_PASS"
        or report.get("failed_checks") != []
        or int(report.get("completed_qids", -1))
        != int(config["cohort"]["expected_qids"])
    ):
        raise PermissionError("Step 1 report is not a complete PASS")
    audit_path = Path(str(report["qid_audit"]))
    if report.get("qid_audit_sha256") != sha256_file(audit_path):
        raise PermissionError("Step 1 qid audit changed")
    predecessor_commit = require_committed(gate_path)
    require_committed(report_path)
    require_committed(audit_path)

    return gate, gate_path, predecessor_commit


def read_official_records(config: dict[str, Any]) -> tuple[list[dict[str, Any]], Path, str]:
    """Open the full prepared cohort only in the CPU input-projection stage."""
    preparation_path = Path(config["paths"]["data"]) / "preparation_gate.json"
    preparation = read_json(preparation_path)
    records_path = Path(str(preparation["official_paths"]))
    records_sha256 = sha256_file(records_path)
    if preparation.get("official_paths_sha256") != records_sha256:
        raise PermissionError("Prepared official paths changed")
    records = read_jsonl(records_path)
    if len(records) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Prepared cohort is incomplete")
    require_committed(preparation_path)
    require_committed(records_path)
    return records, records_path, records_sha256


def localization_inputs(
    config: dict[str, Any], records: Iterable[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    development_folds = {
        int(value) for value in config["cohort"]["robust_development_folds"]
    }
    heldout_folds = {
        int(value) for value in config["cohort"]["robust_heldout_folds"]
    }
    development: list[dict[str, Any]] = []
    heldout_count = 0
    for row in records:
        if str(row["cell"]) != "ROBUST_CAG":
            continue
        fold = int(row["fold"])
        if fold in heldout_folds:
            heldout_count += 1
        if fold not in development_folds:
            continue
        condition = row["conditions"]["k0"]
        development.append(
            {
                "qid": str(row["qid"]),
                "prompt_token_ids": [
                    int(value) for value in condition["prompt_token_ids"]
                ],
                "answer_token_ids": [
                    int(value) for value in condition["answer_token_ids"]
                ],
                "recipient": int(condition["recipient"]),
                "support_token_indices": [
                    int(value) for value in condition["support_token_indices"]
                ],
            }
        )
    if len(development) < int(config["cohort"]["robust_development_min"]):
        raise ValueError("ROBUST development localization cohort is too small")
    if heldout_count < int(config["cohort"]["robust_heldout_min"]):
        raise ValueError("ROBUST held-out cohort is too small")
    if len({row["qid"] for row in development}) != len(development):
        raise ValueError("ROBUST development localization qids are not unique")
    return development, heldout_count


LOCALIZATION_INPUT_FIELDS = (
    "answer_token_ids",
    "prompt_token_ids",
    "qid",
    "recipient",
    "support_token_indices",
)


def prepare_inputs(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Project the full cohort into a committed, k0-only localization input."""
    step1, step1_path, step1_commit = require_step1(config, args.config)
    records, records_path, records_sha256 = read_official_records(config)
    development, heldout_count = localization_inputs(config, records)
    localization_dir = Path(config["paths"]["localization"])
    input_path = localization_dir / "localization_inputs.jsonl"
    manifest_path = localization_dir / "localization_input_manifest.json"
    if input_path.exists() or manifest_path.exists():
        raise FileExistsError("Localization input already exists")
    if any(set(row) != set(LOCALIZATION_INPUT_FIELDS) for row in development):
        raise PermissionError("Localization input projection retained extra fields")
    write_jsonl_atomic(input_path, development)
    manifest = {
        "schema_version": 1,
        "status": "CYCLE12_LOCALIZATION_INPUT_PASS",
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "intervention_sha256": sha256_file(
            Path("scripts/cycle12_routing_interventions.py")
        ),
        "step1_gate": str(step1_path),
        "step1_gate_sha256": sha256_file(step1_path),
        "step1_report_sha256": step1["step1_report_sha256"],
        "step1_commit": step1_commit,
        "official_paths": str(records_path),
        "official_paths_sha256": records_sha256,
        "localization_inputs": str(input_path),
        "localization_inputs_sha256": sha256_file(input_path),
        "input_fields": list(LOCALIZATION_INPUT_FIELDS),
        "development_qids": len(development),
        "heldout_qids_unopened": heldout_count,
        "selection_cell": "ROBUST_CAG",
        "selection_folds": list(config["cohort"]["robust_development_folds"]),
        "source_condition": "k0",
        "no_k4_effect": True,
        "no_ruf_pof_load_assisted_effect": True,
        "model_forward": False,
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def require_localization_inputs(
    config: dict[str, Any], config_path: Path, step1_path: Path
) -> tuple[list[dict[str, Any]], int, dict[str, Any], Path, str]:
    """Read only the committed sanitized input inside GPU localization."""
    localization_dir = Path(config["paths"]["localization"])
    manifest_path = localization_dir / "localization_input_manifest.json"
    manifest = read_json(manifest_path)
    if (
        manifest.get("status") != "CYCLE12_LOCALIZATION_INPUT_PASS"
        or manifest.get("config_sha256") != sha256_file(config_path)
        or manifest.get("step1_gate_sha256") != sha256_file(step1_path)
        or manifest.get("script_sha256") != sha256_file(Path(__file__))
        or manifest.get("intervention_sha256")
        != sha256_file(Path("scripts/cycle12_routing_interventions.py"))
        or manifest.get("selection_cell") != "ROBUST_CAG"
        or manifest.get("selection_folds")
        != list(config["cohort"]["robust_development_folds"])
        or manifest.get("source_condition") != "k0"
        or manifest.get("no_k4_effect") is not True
        or manifest.get("no_ruf_pof_load_assisted_effect") is not True
        or manifest.get("model_forward") is not False
        or manifest.get("input_fields") != list(LOCALIZATION_INPUT_FIELDS)
    ):
        raise PermissionError("Localization input manifest contract changed")
    input_path = Path(str(manifest["localization_inputs"]))
    if manifest.get("localization_inputs_sha256") != sha256_file(input_path):
        raise PermissionError("Sanitized localization input changed")
    input_commit = require_committed(manifest_path)
    require_committed(input_path)
    require_committed(Path("scripts/localize_selective_cycle12_layers.py"))
    require_committed(Path("scripts/cycle12_routing_interventions.py"))
    development = read_jsonl(input_path)
    if (
        len(development) != int(manifest["development_qids"])
        or len({str(row["qid"]) for row in development}) != len(development)
        or any(set(row) != set(LOCALIZATION_INPUT_FIELDS) for row in development)
    ):
        raise PermissionError("Sanitized localization input is incomplete or leaky")
    if len(development) < int(config["cohort"]["robust_development_min"]):
        raise ValueError("ROBUST development localization cohort is too small")
    heldout_count = int(manifest["heldout_qids_unopened"])
    if heldout_count < int(config["cohort"]["robust_heldout_min"]):
        raise ValueError("ROBUST held-out localization cohort is too small")
    return development, heldout_count, manifest, manifest_path, input_commit


def score_item(
    model: Any,
    config: dict[str, Any],
    row: dict[str, Any],
) -> dict[str, Any]:
    qid = str(row["qid"])
    seed = int(config["controls"]["random_seed"])
    salt = str(config["controls"]["utilization_random_salt"])
    epsilon = float(config["controls"]["epsilon"])
    lower, upper = (int(value) for value in config["localization"]["center_layers"])
    layers: list[dict[str, Any]] = []
    for layer in range(lower, upper + 1):
        common = {
            "model": model,
            "prompt_token_ids": row["prompt_token_ids"],
            "answer_token_ids": row["answer_token_ids"],
            "recipient": int(row["recipient"]),
            "support_indices": row["support_token_indices"],
            "selected_layers": [layer],
            "qid": qid,
            "random_seed": seed,
            "random_salt": salt,
            "epsilon": epsilon,
        }
        try:
            gold = teacher_forced_path_ablation_score(**common, arm="gold")
            random = teacher_forced_path_ablation_score(**common, arm="random")
        except ValueError as exc:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
                f"{qid}/layer={layer}: {exc}",
            ) from exc
        norm_error = max(
            float(gold["interventions"][0]["norm_error"]),
            float(random["interventions"][0]["norm_error"]),
        )
        if norm_error > 1.0e-5:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
                f"{qid}/layer={layer} norm error {norm_error}",
            )
        ll_gold = float(gold["mean_log_likelihood"])
        ll_random = float(random["mean_log_likelihood"])
        utilization = ll_random - ll_gold
        if not all(math.isfinite(value) for value in (ll_gold, ll_random, utilization)):
            raise Cycle12Error(
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
                f"{qid}/layer={layer} has non-finite localization score",
            )
        layers.append(
            {
                "layer": layer,
                "ll_support_knockout": ll_gold,
                "ll_random_sham": ll_random,
                "utilization": utilization,
                "support_norm": float(
                    gold["interventions"][0]["support_norm"]
                ),
                "random_applied_norm": float(
                    random["interventions"][0]["applied_norm"]
                ),
                "norm_error": norm_error,
            }
        )
    return {
        "schema_version": 1,
        "qid": qid,
        "source_condition": "k0",
        "cell": "ROBUST_CAG",
        "fold_scope": "development_0_1",
        "layers": layers,
        "no_k4_effect": True,
        "no_ruf_pof_load_assisted_effect": True,
    }


def run_shard(args: argparse.Namespace, config: dict[str, Any]) -> int:
    step1, step1_path, step1_commit = require_step1(config, args.config)
    (
        development,
        heldout_count,
        input_manifest,
        input_manifest_path,
        predecessor_commit,
    ) = require_localization_inputs(config, args.config, step1_path)
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    selected = [
        row
        for index, row in enumerate(development)
        if index % args.num_shards == args.shard_index
    ]
    localization_dir = Path(config["paths"]["localization"])
    progress_path = (
        localization_dir
        / "shards"
        / f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}.jsonl"
    )
    manifest_path = progress_path.with_suffix(".manifest.json")
    failure_path = progress_path.with_suffix(".failure.json")
    existing = recover_jsonl(progress_path) if args.resume else []
    if (progress_path.exists() or manifest_path.exists()) and not args.resume:
        raise FileExistsError(f"{progress_path} exists; pass --resume")
    existing_by_qid = {str(row["qid"]): row for row in existing}
    expected_qids = {str(row["qid"]) for row in selected}
    if len(existing_by_qid) != len(existing) or not set(existing_by_qid).issubset(
        expected_qids
    ):
        raise ValueError("Localization shard resume set is invalid")

    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "intervention_sha256": sha256_file(
            Path("scripts/cycle12_routing_interventions.py")
        ),
        "step1_gate": str(step1_path),
        "step1_gate_sha256": sha256_file(step1_path),
        "step1_report_sha256": step1["step1_report_sha256"],
        "step1_commit": step1_commit,
        "localization_input_manifest": str(input_manifest_path),
        "localization_input_manifest_sha256": sha256_file(input_manifest_path),
        "localization_inputs_sha256": input_manifest["localization_inputs_sha256"],
        "predecessor_commit": predecessor_commit,
        "device": args.device,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "expected_qids": len(selected),
        "development_qids_total": len(development),
        "heldout_qids_unopened": heldout_count,
        "selection_cell": "ROBUST_CAG",
        "selection_folds": list(config["cohort"]["robust_development_folds"]),
        "source_condition": "k0",
        "progress": str(progress_path),
        "no_k4_effect": True,
        "no_ruf_pof_load_assisted_effect": True,
    }
    write_json_atomic(
        manifest_path, {**manifest_base, "completed_qids": len(existing)}
    )
    todo = [row for row in selected if str(row["qid"]) not in existing_by_qid]
    print(
        f"[localization-shard] {args.shard_index}/{args.num_shards} "
        f"done={len(existing)} todo={len(todo)} device={args.device}"
    )
    loaded = load_subject(config, device=args.device)
    started = time.time()
    try:
        for index, row in enumerate(todo, 1):
            result = score_item(loaded.model, config, row)
            append_jsonl(
                progress_path,
                result,
                sync=index % max(args.sync_every, 1) == 0,
            )
            existing_by_qid[str(row["qid"])] = result
            complete = len(existing) + index
            write_json_atomic(
                manifest_path,
                {**manifest_base, "completed_qids": complete},
            )
            print(
                f"[progress] shard={args.shard_index} "
                f"{complete}/{len(selected)} qid={row['qid']}"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Cycle12Error as exc:
        failure = {
            **manifest_base,
            "status": exc.decision,
            "message": str(exc),
            "completed_qids": len(existing_by_qid),
            "failed_qid": str(row["qid"]),
            "elapsed_seconds_this_invocation": time.time() - started,
        }
        write_json_atomic(failure_path, failure)
        write_json_atomic(manifest_path, failure)
        print(f"[stop] {exc.decision}: {exc}", file=sys.stderr)
        return 2

    final = recover_jsonl(progress_path)
    final_by_qid = {str(row["qid"]): row for row in final}
    if len(final) != len(selected) or set(final_by_qid) != expected_qids:
        raise RuntimeError("Completed localization shard qids are incomplete")
    write_jsonl_atomic(
        progress_path,
        [final_by_qid[str(row["qid"])] for row in selected],
    )
    write_json_atomic(
        manifest_path,
        {
            **manifest_base,
            "status": "COMPLETE",
            "completed_qids": len(final),
            "progress_sha256": sha256_file(progress_path),
            "subject_model": loaded.subject_id,
            "subject_revision": loaded.revision,
            "elapsed_seconds_this_invocation": time.time() - started,
        },
    )
    print(f"[done] localization shard={args.shard_index} qids={len(final)}")
    return 0


def finalize(args: argparse.Namespace, config: dict[str, Any]) -> int:
    step1, step1_path, step1_commit = require_step1(config, args.config)
    (
        development,
        heldout_count,
        input_manifest,
        input_manifest_path,
        predecessor_commit,
    ) = require_localization_inputs(config, args.config, step1_path)
    localization_dir = Path(config["paths"]["localization"])
    rows: list[dict[str, Any]] = []
    manifest_hashes: list[str] = []
    for shard in range(args.num_shards):
        progress_path = (
            localization_dir
            / "shards"
            / f"shard_{shard:02d}_of_{args.num_shards:02d}.jsonl"
        )
        manifest_path = progress_path.with_suffix(".manifest.json")
        manifest = read_json(manifest_path)
        if manifest.get("status") != "COMPLETE":
            raise RuntimeError(f"Localization shard {shard} is not complete")
        if manifest.get("config_sha256") != sha256_file(args.config):
            raise PermissionError("Localization shard/config mismatch")
        if manifest.get("script_sha256") != sha256_file(Path(__file__)):
            raise PermissionError("Localization script changed during execution")
        if manifest.get("intervention_sha256") != sha256_file(
            Path("scripts/cycle12_routing_interventions.py")
        ):
            raise PermissionError("Localization intervention module changed")
        if manifest.get("step1_gate_sha256") != sha256_file(step1_path):
            raise PermissionError("Localization shard/Step 1 mismatch")
        if manifest.get("localization_input_manifest_sha256") != sha256_file(
            input_manifest_path
        ):
            raise PermissionError("Localization shard/input-manifest mismatch")
        if manifest.get("localization_inputs_sha256") != input_manifest.get(
            "localization_inputs_sha256"
        ):
            raise PermissionError("Localization shard/input mismatch")
        if manifest.get("progress_sha256") != sha256_file(progress_path):
            raise PermissionError("Localization progress changed")
        manifest_hashes.append(sha256_file(manifest_path))
        rows.extend(read_jsonl(progress_path))

    expected_qids = [str(row["qid"]) for row in development]
    by_qid = {str(row["qid"]): row for row in rows}
    if len(rows) != len(by_qid) or set(by_qid) != set(expected_qids):
        raise ValueError("Localization shard union differs from ROBUST development")
    ordered = [by_qid[qid] for qid in expected_qids]
    lower, upper = (int(value) for value in config["localization"]["center_layers"])
    layer_scores: list[dict[str, Any]] = []
    for layer in range(lower, upper + 1):
        values = [
            float(row["layers"][layer - lower]["utilization"])
            for row in ordered
        ]
        if any(int(row["layers"][layer - lower]["layer"]) != layer for row in ordered):
            raise ValueError("Localization layer ordering changed")
        layer_scores.append(
            {
                "schema_version": 1,
                "layer": layer,
                "n": len(values),
                "mean_utilization": statistics.fmean(values),
                "sd_utilization": statistics.stdev(values),
            }
        )
    peak = max(float(row["mean_utilization"]) for row in layer_scores)
    center = min(
        int(row["layer"])
        for row in layer_scores
        if float(row["mean_utilization"]) == peak
    )
    radius = int(config["localization"]["region_radius"])
    region = list(range(center - radius, center + radius + 1))
    if region[0] < 0 or region[-1] >= int(config["model"]["n_layers"]):
        raise ValueError("Localized region lies outside the model")
    max_norm_error = max(
        float(layer["norm_error"])
        for row in ordered
        for layer in row["layers"]
    )
    zero_support_units = sum(
        float(layer["support_norm"]) <= float(config["controls"]["epsilon"])
        for row in ordered
        for layer in row["layers"]
    )

    audit_path = localization_dir / "localization_qid_audit.jsonl"
    scores_path = localization_dir / "layer_scores.jsonl"
    report_path = localization_dir / "localization_report.json"
    gate_path = localization_dir / "localization_gate.json"
    write_jsonl_atomic(audit_path, ordered)
    write_jsonl_atomic(scores_path, layer_scores)
    report = {
        "schema_version": 1,
        "status": "CYCLE12_LAYER_LOCALIZATION_PASS",
        "config_sha256": sha256_file(args.config),
        "step1_gate": str(step1_path),
        "step1_gate_sha256": sha256_file(step1_path),
        "step1_commit": step1_commit,
        "localization_input_manifest": str(input_manifest_path),
        "localization_input_manifest_sha256": sha256_file(input_manifest_path),
        "localization_inputs_sha256": input_manifest["localization_inputs_sha256"],
        "predecessor_commit": predecessor_commit,
        "selection_cell": "ROBUST_CAG",
        "selection_folds": list(config["cohort"]["robust_development_folds"]),
        "source_condition": "k0",
        "development_qids": len(ordered),
        "heldout_qids_unopened": heldout_count,
        "candidate_layers": [lower, upper],
        "tie_break": str(config["localization"]["tie_break"]),
        "selected_center_layer": center,
        "selected_region": region,
        "peak_mean_utilization": peak,
        "max_norm_error": max_norm_error,
        "zero_support_units": zero_support_units,
        "layer_scores": str(scores_path),
        "layer_scores_sha256": sha256_file(scores_path),
        "qid_audit": str(audit_path),
        "qid_audit_sha256": sha256_file(audit_path),
        "shard_manifest_sha256": manifest_hashes,
        "no_k4_effect": True,
        "no_ruf_pof_load_assisted_effect": True,
    }
    write_json_atomic(report_path, report)
    gate = {
        "schema_version": 1,
        "status": "CYCLE12_LAYER_LOCALIZATION_PASS",
        "config_sha256": sha256_file(args.config),
        "step1_gate_sha256": sha256_file(step1_path),
        "localization_input_manifest_sha256": sha256_file(input_manifest_path),
        "localization_report": str(report_path),
        "localization_report_sha256": sha256_file(report_path),
        "selected_center_layer": center,
        "selected_region": region,
        "development_qids": len(ordered),
        "heldout_qids_unopened": heldout_count,
        "next_stage": "STEP2_UTILIZATION",
    }
    write_json_atomic(gate_path, gate)
    print(json.dumps(gate, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--mode", choices=("prepare", "shard", "finalize"), required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sync-every", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.mode == "prepare":
        return prepare_inputs(args, config)
    if args.mode == "finalize":
        return finalize(args, config)
    return run_shard(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
