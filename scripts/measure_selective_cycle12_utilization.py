#!/usr/bin/env python3
"""Measure frozen-region Cycle 12 path utilization on the 200-qid cohort."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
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


CONDITIONS = ("k0", "k4R", "k4F")
TOP_LEVEL_FIELDS = ("cell", "conditions", "fold", "qid")
BASE_CONDITION_FIELDS = {
    "answer_token_ids",
    "prompt_token_ids",
    "recipient",
    "support_token_indices",
}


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
    if sha256_bytes(result.stdout) != sha256_file(path):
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


def require_localization(
    config: dict[str, Any], config_path: Path
) -> tuple[dict[str, Any], Path, str]:
    localization_dir = Path(config["paths"]["localization"])
    gate_path = localization_dir / "localization_gate.json"
    gate = read_json(gate_path)
    if (
        gate.get("status") != "CYCLE12_LAYER_LOCALIZATION_PASS"
        or gate.get("config_sha256") != sha256_file(config_path)
        or gate.get("next_stage") != "STEP2_UTILIZATION"
    ):
        raise PermissionError("A passing frozen localization gate is required")
    report_path = Path(str(gate["localization_report"]))
    if gate.get("localization_report_sha256") != sha256_file(report_path):
        raise PermissionError("Localization gate/report hash mismatch")
    report = read_json(report_path)
    region = [int(value) for value in gate["selected_region"]]
    center = int(gate["selected_center_layer"])
    if (
        report.get("status") != "CYCLE12_LAYER_LOCALIZATION_PASS"
        or [int(value) for value in report["selected_region"]] != region
        or int(report["selected_center_layer"]) != center
        or region != [center - 1, center, center + 1]
        or report.get("selection_cell") != "ROBUST_CAG"
        or report.get("selection_folds") != [0, 1]
        or report.get("source_condition") != "k0"
        or report.get("no_k4_effect") is not True
        or report.get("no_ruf_pof_load_assisted_effect") is not True
    ):
        raise PermissionError("Localization report or selected region changed")
    for key, hash_key in (
        ("qid_audit", "qid_audit_sha256"),
        ("layer_scores", "layer_scores_sha256"),
        ("localization_input_manifest", "localization_input_manifest_sha256"),
    ):
        path = Path(str(report[key]))
        if report.get(hash_key) != sha256_file(path):
            raise PermissionError(f"Localization predecessor changed: {key}")
        require_committed(path)
    localization_commit = require_committed(gate_path)
    require_committed(report_path)
    require_committed(Path("scripts/cycle12_routing_interventions.py"))
    require_committed(Path("scripts/localize_selective_cycle12_layers.py"))
    return gate, gate_path, localization_commit


def read_official_records(
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], Path, str]:
    preparation_path = Path(config["paths"]["data"]) / "preparation_gate.json"
    preparation = read_json(preparation_path)
    records_path = Path(str(preparation["official_paths"]))
    records_sha256 = sha256_file(records_path)
    if (
        preparation.get("status") != "CYCLE12_PREPARATION_PASS"
        or preparation.get("official_paths_sha256") != records_sha256
    ):
        raise PermissionError("Prepared official-path predecessor changed")
    records = read_jsonl(records_path)
    if len(records) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Prepared cohort is incomplete")
    require_committed(preparation_path)
    require_committed(records_path)
    return records, records_path, records_sha256


def project_utilization_inputs(
    config: dict[str, Any], records: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    projected: list[dict[str, Any]] = []
    for row in records:
        conditions: dict[str, dict[str, Any]] = {}
        for condition_name in CONDITIONS:
            source = row["conditions"][condition_name]
            condition = {
                "prompt_token_ids": [
                    int(value) for value in source["prompt_token_ids"]
                ],
                "answer_token_ids": [
                    int(value) for value in source["answer_token_ids"]
                ],
                "recipient": int(source["recipient"]),
                "support_token_indices": [
                    int(value) for value in source["support_token_indices"]
                ],
            }
            if condition_name == "k4R":
                condition["distractor_token_indices"] = [
                    int(value) for value in source["distractor_token_indices"]
                ]
            expected_fields = set(BASE_CONDITION_FIELDS)
            if condition_name == "k4R":
                expected_fields.add("distractor_token_indices")
            if set(condition) != expected_fields:
                raise PermissionError("Utilization projection retained extra fields")
            if (
                not condition["prompt_token_ids"]
                or not condition["answer_token_ids"]
                or not condition["support_token_indices"]
                or int(condition["recipient"]) < 0
                or int(condition["recipient"])
                >= len(condition["prompt_token_ids"])
                or max(condition["support_token_indices"])
                > int(condition["recipient"])
                or len(condition["prompt_token_ids"])
                + len(condition["answer_token_ids"])
                > int(config["model"]["n_ctx"])
            ):
                raise ValueError("Utilization condition has invalid causal shape")
            if condition_name == "k4R" and (
                not condition["distractor_token_indices"]
                or max(condition["distractor_token_indices"])
                > int(condition["recipient"])
            ):
                raise ValueError("k4R official distractor source is invalid")
            conditions[condition_name] = condition
        projected.append(
            {
                "qid": str(row["qid"]),
                "cell": str(row["cell"]),
                "fold": int(row["fold"]),
                "conditions": conditions,
            }
        )
    expected_counts = {
        str(key): int(value)
        for key, value in config["cohort"]["expected_cells"].items()
    }
    if len(projected) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Utilization input projection is incomplete")
    if len({row["qid"] for row in projected}) != len(projected):
        raise ValueError("Utilization input projection has duplicate qids")
    if dict(Counter(row["cell"] for row in projected)) != expected_counts:
        raise ValueError("Utilization input projection changed frozen cells")
    return projected


def prepare_inputs(args: argparse.Namespace, config: dict[str, Any]) -> int:
    localization, localization_path, localization_commit = require_localization(
        config, args.config
    )
    records, records_path, records_sha256 = read_official_records(config)
    projected = project_utilization_inputs(config, records)
    utilization_dir = Path(config["paths"]["utilization"])
    input_path = utilization_dir / "utilization_inputs.jsonl"
    manifest_path = utilization_dir / "utilization_input_manifest.json"
    if input_path.exists() or manifest_path.exists():
        raise FileExistsError("Utilization input already exists")
    write_jsonl_atomic(input_path, projected)
    manifest = {
        "schema_version": 1,
        "status": "CYCLE12_UTILIZATION_INPUT_PASS",
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "intervention_sha256": sha256_file(
            Path("scripts/cycle12_routing_interventions.py")
        ),
        "localization_gate": str(localization_path),
        "localization_gate_sha256": sha256_file(localization_path),
        "localization_report_sha256": localization["localization_report_sha256"],
        "localization_commit": localization_commit,
        "selected_center_layer": int(localization["selected_center_layer"]),
        "selected_region": [int(value) for value in localization["selected_region"]],
        "official_paths": str(records_path),
        "official_paths_sha256": records_sha256,
        "utilization_inputs": str(input_path),
        "utilization_inputs_sha256": sha256_file(input_path),
        "top_level_fields": list(TOP_LEVEL_FIELDS),
        "conditions": list(CONDITIONS),
        "arms": list(config["utilization"]["arms"]),
        "qids": len(projected),
        "cell_counts": dict(Counter(row["cell"] for row in projected)),
        "model_forward": False,
        "no_oracle_generation_judgment_or_transfer": True,
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def require_utilization_inputs(
    config: dict[str, Any], config_path: Path, localization_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], Path, str]:
    utilization_dir = Path(config["paths"]["utilization"])
    manifest_path = utilization_dir / "utilization_input_manifest.json"
    manifest = read_json(manifest_path)
    if (
        manifest.get("status") != "CYCLE12_UTILIZATION_INPUT_PASS"
        or manifest.get("config_sha256") != sha256_file(config_path)
        or manifest.get("script_sha256") != sha256_file(Path(__file__))
        or manifest.get("intervention_sha256")
        != sha256_file(Path("scripts/cycle12_routing_interventions.py"))
        or manifest.get("localization_gate_sha256")
        != sha256_file(localization_path)
        or manifest.get("conditions") != list(CONDITIONS)
        or manifest.get("arms") != list(config["utilization"]["arms"])
        or manifest.get("top_level_fields") != list(TOP_LEVEL_FIELDS)
        or manifest.get("model_forward") is not False
        or manifest.get("no_oracle_generation_judgment_or_transfer") is not True
    ):
        raise PermissionError("Utilization input manifest contract changed")
    input_path = Path(str(manifest["utilization_inputs"]))
    if manifest.get("utilization_inputs_sha256") != sha256_file(input_path):
        raise PermissionError("Utilization input changed")
    input_commit = require_committed(manifest_path)
    require_committed(input_path)
    require_committed(Path("scripts/measure_selective_cycle12_utilization.py"))
    require_committed(Path("scripts/cycle12_routing_interventions.py"))
    rows = read_jsonl(input_path)
    if (
        len(rows) != int(config["cohort"]["expected_qids"])
        or len({str(row["qid"]) for row in rows}) != len(rows)
        or any(set(row) != set(TOP_LEVEL_FIELDS) for row in rows)
        or any(set(row["conditions"]) != set(CONDITIONS) for row in rows)
    ):
        raise PermissionError("Utilization input is incomplete or leaky")
    expected_counts = {
        str(key): int(value)
        for key, value in config["cohort"]["expected_cells"].items()
    }
    if dict(Counter(str(row["cell"]) for row in rows)) != expected_counts:
        raise PermissionError("Utilization input cells changed")
    return rows, manifest, manifest_path, input_commit


def score_condition(
    model: Any,
    config: dict[str, Any],
    qid: str,
    condition_name: str,
    condition: dict[str, Any],
    selected_region: list[int],
) -> dict[str, Any]:
    common = {
        "model": model,
        "prompt_token_ids": condition["prompt_token_ids"],
        "answer_token_ids": condition["answer_token_ids"],
        "recipient": int(condition["recipient"]),
        "support_indices": condition["support_token_indices"],
        "selected_layers": selected_region,
        "qid": qid,
        "random_seed": int(config["controls"]["random_seed"]),
        "random_salt": str(config["controls"]["utilization_random_salt"]),
        "epsilon": float(config["controls"]["epsilon"]),
    }
    try:
        arms = {
            "self": teacher_forced_path_ablation_score(**common, arm="self"),
            "gold": teacher_forced_path_ablation_score(**common, arm="gold"),
            "random": teacher_forced_path_ablation_score(**common, arm="random"),
        }
        if condition_name == "k4R":
            arms["distractor"] = teacher_forced_path_ablation_score(
                **common,
                arm="distractor",
                distractor_indices=condition["distractor_token_indices"],
            )
    except ValueError as exc:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid}/{condition_name}: {exc}",
        ) from exc
    except (IndexError, RuntimeError) as exc:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            f"{qid}/{condition_name}: {exc}",
        ) from exc

    values = {
        arm: float(result["mean_log_likelihood"])
        for arm, result in arms.items()
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid}/{condition_name}: non-finite answer score",
        )
    norm_errors = [
        float(intervention["norm_error"])
        for arm, result in arms.items()
        if arm != "self"
        for intervention in result["interventions"]
    ]
    max_norm_error = max(norm_errors, default=0.0)
    if max_norm_error > 1.0e-5:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid}/{condition_name}: norm error {max_norm_error}",
        )
    delta_support = values["self"] - values["gold"]
    delta_random = values["self"] - values["random"]
    utilization = delta_support - delta_random
    semantic_specific = None
    if condition_name == "k4R":
        delta_distractor = values["self"] - values["distractor"]
        semantic_specific = delta_support - delta_distractor
    else:
        delta_distractor = None
    derived = [delta_support, delta_random, utilization]
    if delta_distractor is not None:
        derived.extend([delta_distractor, float(semantic_specific)])
    if not all(math.isfinite(value) for value in derived):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid}/{condition_name}: non-finite derived score",
        )
    return {
        "prompt_tokens": len(condition["prompt_token_ids"]),
        "answer_tokens": len(condition["answer_token_ids"]),
        "arms": arms,
        "delta_support": delta_support,
        "delta_random": delta_random,
        "delta_distractor": delta_distractor,
        "utilization": utilization,
        "semantic_specific": semantic_specific,
        "max_norm_error": max_norm_error,
    }


def score_item(
    model: Any,
    config: dict[str, Any],
    row: dict[str, Any],
    selected_region: list[int],
) -> dict[str, Any]:
    qid = str(row["qid"])
    conditions = {
        condition_name: score_condition(
            model,
            config,
            qid,
            condition_name,
            row["conditions"][condition_name],
            selected_region,
        )
        for condition_name in CONDITIONS
    }
    gap = float(conditions["k0"]["utilization"]) - float(
        conditions["k4R"]["utilization"]
    )
    filler_recovery = float(conditions["k4F"]["utilization"]) - float(
        conditions["k4R"]["utilization"]
    )
    return {
        "schema_version": 1,
        "qid": qid,
        "cell": str(row["cell"]),
        "fold": int(row["fold"]),
        "selected_region": selected_region,
        "conditions": conditions,
        "gap_k0_minus_k4R": gap,
        "filler_recovery_k4F_minus_k4R": filler_recovery,
        "no_oracle_generation_judgment_or_transfer": True,
    }


def run_shard(args: argparse.Namespace, config: dict[str, Any]) -> int:
    localization, localization_path, localization_commit = require_localization(
        config, args.config
    )
    rows, input_manifest, input_manifest_path, input_commit = (
        require_utilization_inputs(config, args.config, localization_path)
    )
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    selected = [
        row for index, row in enumerate(rows) if index % args.num_shards == args.shard_index
    ]
    utilization_dir = Path(config["paths"]["utilization"])
    progress_path = (
        utilization_dir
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
        raise ValueError("Utilization shard resume set is invalid")

    selected_region = [int(value) for value in localization["selected_region"]]
    manifest_base = {
        "schema_version": 1,
        "status": "RUNNING",
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "intervention_sha256": sha256_file(
            Path("scripts/cycle12_routing_interventions.py")
        ),
        "localization_gate": str(localization_path),
        "localization_gate_sha256": sha256_file(localization_path),
        "localization_commit": localization_commit,
        "utilization_input_manifest": str(input_manifest_path),
        "utilization_input_manifest_sha256": sha256_file(input_manifest_path),
        "utilization_inputs_sha256": input_manifest["utilization_inputs_sha256"],
        "predecessor_commit": input_commit,
        "selected_region": selected_region,
        "conditions": list(CONDITIONS),
        "device": args.device,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "expected_qids": len(selected),
        "progress": str(progress_path),
        "no_oracle_generation_judgment_or_transfer": True,
    }
    write_json_atomic(
        manifest_path, {**manifest_base, "completed_qids": len(existing)}
    )
    todo = [row for row in selected if str(row["qid"]) not in existing_by_qid]
    print(
        f"[utilization-shard] {args.shard_index}/{args.num_shards} "
        f"done={len(existing)} todo={len(todo)} device={args.device}"
    )
    loaded = load_subject(config, device=args.device)
    started = time.time()
    current_qid: str | None = None
    try:
        for index, row in enumerate(todo, 1):
            current_qid = str(row["qid"])
            result = score_item(loaded.model, config, row, selected_region)
            append_jsonl(
                progress_path,
                result,
                sync=index % max(args.sync_every, 1) == 0,
            )
            existing_by_qid[current_qid] = result
            complete = len(existing) + index
            write_json_atomic(
                manifest_path,
                {**manifest_base, "completed_qids": complete},
            )
            print(
                f"[progress] shard={args.shard_index} "
                f"{complete}/{len(selected)} qid={current_qid}"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    except Cycle12Error as exc:
        failure = {
            **manifest_base,
            "status": exc.decision,
            "message": str(exc),
            "completed_qids": len(existing_by_qid),
            "failed_qid": current_qid,
            "elapsed_seconds_this_invocation": time.time() - started,
        }
        write_json_atomic(failure_path, failure)
        write_json_atomic(manifest_path, failure)
        print(f"[stop] {exc.decision}: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        failure = {
            **manifest_base,
            "status": "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            "message": f"{type(exc).__name__}: {exc}",
            "completed_qids": len(existing_by_qid),
            "failed_qid": current_qid,
            "elapsed_seconds_this_invocation": time.time() - started,
        }
        write_json_atomic(failure_path, failure)
        write_json_atomic(manifest_path, failure)
        print(f"[stop] runtime failure: {exc}", file=sys.stderr)
        return 2

    final = recover_jsonl(progress_path)
    final_by_qid = {str(row["qid"]): row for row in final}
    if len(final) != len(selected) or set(final_by_qid) != expected_qids:
        raise RuntimeError("Completed utilization shard qids are incomplete")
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
    print(f"[done] utilization shard={args.shard_index} qids={len(final)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--mode", choices=("prepare", "shard"), required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sync-every", type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.mode == "prepare":
        return prepare_inputs(args, config)
    return run_shard(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
