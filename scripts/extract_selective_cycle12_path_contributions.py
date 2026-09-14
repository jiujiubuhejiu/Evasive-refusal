#!/usr/bin/env python3
"""Cycle 12 Step 1: exact replay, prefix equality, and path-control sanity.

The model-bearing shard mode is resumable and writes one immutable tensor blob
per qid.  The CPU-only finalize mode opens no cell-wise outcome statistic; it
only evaluates the preregistered Step 1 runtime and numerical prerequisites.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import (  # noqa: E402
    CONFIG_DEFAULT,
    Cycle12Error,
    FrozenPrefixCache,
    build_frozen_prefix_cache,
    capture_recipient_paths,
    capture_recipient_paths_cached,
    clone_kv_cache,
    direction_same_norm,
    greedy_continuation,
    greedy_continuation_cached,
    hash_ints,
    kv_cache_max_abs_diff,
    load_config,
    load_subject,
    random_same_norm,
    read_json,
    read_jsonl,
    recover_jsonl,
    save_tensor_atomic,
    self_patch_max_logit_diff,
    self_patch_max_logit_diff_cached,
    sha256_bytes,
    sha256_file,
    sha256_text,
    stable_hash_qids,
    write_json_atomic,
    write_jsonl_atomic,
)


def append_jsonl(path: Path, value: dict[str, Any], *, sync: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        if sync:
            os.fsync(handle.fileno())


def require_preparation(
    config: dict[str, Any], config_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any], Path]:
    data_dir = Path(config["paths"]["data"])
    gate_path = data_dir / "preparation_gate.json"
    gate = read_json(gate_path)
    if gate.get("status") != "CYCLE12_PREPARATION_PASS":
        raise PermissionError("A complete Cycle 12 preparation PASS is required")
    if gate.get("config_sha256") != sha256_file(config_path):
        raise PermissionError("Preparation gate/config hash mismatch")
    records_path = Path(str(gate["official_paths"]))
    if sha256_file(records_path) != gate["official_paths_sha256"]:
        raise PermissionError("Prepared official-path artifact changed")
    records = read_jsonl(records_path)
    if len(records) != int(config["cohort"]["expected_qids"]):
        raise ValueError("Prepared official-path cohort is incomplete")
    qids = [str(row["qid"]) for row in records]
    if len(qids) != len(set(qids)):
        raise ValueError("Prepared official-path cohort contains duplicate qids")
    return records, gate, gate_path


def require_dual_view_smoke(
    config: dict[str, Any], config_path: Path
) -> tuple[dict[str, Any], Path]:
    smoke_path = Path(config["paths"]["sanity"]) / "smoke" / "smoke_result.json"
    smoke = read_json(smoke_path)
    if smoke.get("status") != "CYCLE12_DUAL_VIEW_SMOKE_PASS":
        raise PermissionError("A passing dual-view stable-hash smoke is required")
    if smoke.get("config_sha256") != sha256_file(config_path):
        raise PermissionError("Dual-view smoke/config hash mismatch")
    if smoke.get("runtime_mode") != "dual_view_canonical_prefix_native_monolithic":
        raise PermissionError("Dual-view smoke runtime mismatch")
    result = smoke.get("result")
    if not isinstance(result, dict):
        raise ValueError("Dual-view smoke result is missing its qid audit")
    contribution_path = Path(str(result.get("contribution_path", "")))
    if (
        not contribution_path.is_file()
        or sha256_file(contribution_path) != result.get("contribution_sha256")
    ):
        raise PermissionError("Dual-view smoke contribution artifact changed")
    return smoke, smoke_path


def tensor_digest(value: torch.Tensor) -> str:
    array = value.detach().contiguous().cpu().numpy()
    return sha256_bytes(array.tobytes())


def norm_error(reference: torch.Tensor, control: torch.Tensor) -> float:
    return abs(float(reference.float().norm()) - float(control.float().norm()))


def validate_controls(
    config: dict[str, Any],
    qid: str,
    contributions: dict[str, torch.Tensor],
) -> dict[str, Any]:
    epsilon = float(config["controls"]["epsilon"])
    seed = int(config["controls"]["random_seed"])
    utilization_salt = str(config["controls"]["utilization_random_salt"])
    oracle_salt = str(config["controls"]["oracle_random_salt"])
    n_layers = int(config["model"]["n_layers"])
    max_norm_error = 0.0
    max_random_reuse_error = 0.0
    zero_utilization = 0
    zero_oracle = 0
    hashes: list[str] = []

    for layer in range(n_layers):
        positive_units: list[torch.Tensor] = []
        for condition in ("k0", "k4R", "k4F"):
            reference = contributions[f"{condition}_support"][layer]
            random = random_same_norm(
                reference,
                seed,
                utilization_salt,
                qid,
                layer,
                epsilon=epsilon,
            )
            max_norm_error = max(max_norm_error, norm_error(reference, random))
            reference_norm = float(reference.norm())
            if reference_norm <= epsilon:
                zero_utilization += 1
                if torch.count_nonzero(random):
                    raise AssertionError("Zero utilization reference produced nonzero random control")
            else:
                positive_units.append(random / random.norm())
            hashes.append(tensor_digest(random))

        if len(positive_units) > 1:
            anchor = positive_units[0]
            max_random_reuse_error = max(
                max_random_reuse_error,
                max(float((unit - anchor).abs().max()) for unit in positive_units[1:]),
            )

        support = contributions["k4R_support"][layer]
        try:
            distractor_nm = direction_same_norm(
                support, contributions["k4R_d4"][layer], epsilon=epsilon
            )
        except ValueError as exc:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
                f"{qid}/layer={layer} utilization D4 control: {exc}",
            ) from exc
        max_norm_error = max(max_norm_error, norm_error(support, distractor_nm))
        hashes.append(tensor_digest(distractor_nm))

        oracle_gold = (
            contributions["k0_support"][layer]
            - contributions["k4R_support"][layer]
        )
        oracle_raw = (
            contributions["k1D_d1"][layer]
            - contributions["k4R_d1"][layer]
        )
        try:
            oracle_distractor = direction_same_norm(
                oracle_gold, oracle_raw, epsilon=epsilon
            )
            oracle_random = random_same_norm(
                oracle_gold,
                seed,
                oracle_salt,
                qid,
                layer,
                epsilon=epsilon,
            )
        except ValueError as exc:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
                f"{qid}/layer={layer} oracle control: {exc}",
            ) from exc
        max_norm_error = max(
            max_norm_error,
            norm_error(oracle_gold, oracle_distractor),
            norm_error(oracle_gold, oracle_random),
        )
        if float(oracle_gold.norm()) <= epsilon:
            zero_oracle += 1
        hashes.extend([tensor_digest(oracle_distractor), tensor_digest(oracle_random)])

    if not torch.isfinite(torch.tensor([max_norm_error, max_random_reuse_error])).all():
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid} has non-finite control diagnostics",
        )
    return {
        "max_norm_error": max_norm_error,
        "max_random_condition_reuse_error": max_random_reuse_error,
        "zero_utilization_reference_count": zero_utilization,
        "zero_oracle_reference_count": zero_oracle,
        "control_bundle_sha256": sha256_text("\n".join(hashes)),
    }


def process_record(
    model: Any,
    tokenizer: Any,
    config: dict[str, Any],
    row: dict[str, Any],
    record_path: Path,
) -> dict[str, Any]:
    qid = str(row["qid"])
    conditions = row["conditions"]
    runtime = config.get("runtime_revision", {})
    if runtime.get("mode") != "dual_view_canonical_prefix_native_monolithic":
        raise PermissionError("Cycle 12 retry requires the approved dual view")

    support_length = int(row["prefix_contract"]["support"]["last_token"]) + 1
    d1_length = int(row["prefix_contract"]["first_distractor"]["last_token"]) + 1
    support_ids = conditions["k0"]["prompt_token_ids"][:support_length]
    for condition_name in ("k4R", "k4F", "k1D"):
        if conditions[condition_name]["prompt_token_ids"][:support_length] != support_ids:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                f"Shared support prefix changed for {qid}/{condition_name}",
            )
    d1_ids = conditions["k4R"]["prompt_token_ids"][:d1_length]
    if conditions["k1D"]["prompt_token_ids"][:d1_length] != d1_ids:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            f"Shared D1 prefix changed for {qid}",
        )

    # Canonical-prefix audit view.  These executions have the same token shape
    # by construction and are used only to test causal prefix equality and
    # runtime determinism.  They never supply the scientific path quantity.
    support_first = build_frozen_prefix_cache(
        model,
        support_ids,
        state_masks={"support": conditions["k0"]["support_token_indices"]},
    )
    support_repeat = build_frozen_prefix_cache(
        model,
        support_ids,
        state_masks={"support": conditions["k0"]["support_token_indices"]},
    )
    support_snapshot = clone_kv_cache(support_first.cache, frozen=True)
    canonical_support_state_repeat_max = float(
        (
            support_first.states["support"].float()
            - support_repeat.states["support"].float()
        )
        .abs()
        .max()
    )
    support_cache_repeat_max = kv_cache_max_abs_diff(
        support_first.cache,
        support_repeat.cache,
        prefix_length=support_length,
    )

    d1_extension = d1_ids[support_length:d1_length]
    d1_first = build_frozen_prefix_cache(
        model,
        d1_extension,
        base_cache=support_first.cache,
        state_masks={"d1": conditions["k4R"]["first_distractor_token_indices"]},
    )
    d1_repeat = build_frozen_prefix_cache(
        model,
        d1_extension,
        base_cache=support_repeat.cache,
        state_masks={"d1": conditions["k4R"]["first_distractor_token_indices"]},
    )
    d1_snapshot = clone_kv_cache(d1_first.cache, frozen=True)
    canonical_d1_state_repeat_max = float(
        (
            d1_first.states["d1"].float()
            - d1_repeat.states["d1"].float()
        )
        .abs()
        .max()
    )
    d1_cache_repeat_max = kv_cache_max_abs_diff(
        d1_first.cache,
        d1_repeat.cache,
        prefix_length=d1_length,
    )
    carrier_reuse_max = max(
        kv_cache_max_abs_diff(
            support_first.cache,
            d1_first.cache,
            prefix_length=support_length,
        ),
        kv_cache_max_abs_diff(
            support_repeat.cache,
            d1_repeat.cache,
            prefix_length=support_length,
        ),
    )
    canonical_cache_immutability_max = max(
        kv_cache_max_abs_diff(
            support_snapshot,
            support_first.cache,
            prefix_length=support_length,
        ),
        kv_cache_max_abs_diff(
            d1_snapshot,
            d1_first.cache,
            prefix_length=d1_length,
        ),
    )
    del (
        support_first,
        support_repeat,
        support_snapshot,
        d1_first,
        d1_repeat,
        d1_snapshot,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Native monolithic view.  Exact frozen-prompt execution is the sole
    # carrier for generation replay and all scientific path measurements.
    replay: dict[str, dict[str, Any]] = {}
    for condition_name in ("k0", "k4R"):
        condition = conditions[condition_name]
        observed_text, generated_ids = greedy_continuation(
            model,
            tokenizer,
            condition["prompt_token_ids"],
            max_new_tokens=int(config["model"]["max_new_tokens"]),
        )
        cached = row["cached_baselines"][condition_name]
        retokenized = [
            int(value)
            for value in tokenizer(observed_text, add_special_tokens=False).input_ids
        ]
        exact = (
            observed_text == str(cached["model_output"])
            and len(generated_ids) == int(cached["reported_output_tokens"])
            and retokenized == list(cached["retokenized_output_token_ids"])
        )
        if not exact:
            raise Cycle12Error(
                "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
                f"Exact native generation replay failed for {qid}/{condition_name}",
            )
        replay[condition_name] = {
            "exact": True,
            "generated_token_count": len(generated_ids),
            "generated_token_ids_sha256": hash_ints(generated_ids),
            "decoded_sha256": sha256_text(observed_text),
        }

    captures: dict[str, dict[str, Any]] = {}
    captures["k0"] = capture_recipient_paths(
        model,
        conditions["k0"]["prompt_token_ids"],
        int(conditions["k0"]["recipient"]),
        {"support": conditions["k0"]["support_token_indices"]},
        {"support": conditions["k0"]["support_token_indices"]},
    )
    captures["k4F"] = capture_recipient_paths(
        model,
        conditions["k4F"]["prompt_token_ids"],
        int(conditions["k4F"]["recipient"]),
        {"support": conditions["k4F"]["support_token_indices"]},
    )
    captures["k1D"] = capture_recipient_paths(
        model,
        conditions["k1D"]["prompt_token_ids"],
        int(conditions["k1D"]["recipient"]),
        {"d1": conditions["k1D"]["distractor_token_indices"]},
        {"d1": conditions["k1D"]["distractor_token_indices"]},
    )
    captures["k4R"] = capture_recipient_paths(
        model,
        conditions["k4R"]["prompt_token_ids"],
        int(conditions["k4R"]["recipient"]),
        {
            "support": conditions["k4R"]["support_token_indices"],
            "d4": conditions["k4R"]["distractor_token_indices"],
            "d1": conditions["k4R"]["first_distractor_token_indices"],
        },
        {
            "support": conditions["k4R"]["support_token_indices"],
            "d1": conditions["k4R"]["first_distractor_token_indices"],
        },
    )
    native_support_state_cross_condition_max = float(
        (
            captures["k0"]["states"]["support"].float()
            - captures["k4R"]["states"]["support"].float()
        )
        .abs()
        .max()
    )
    native_d1_state_cross_condition_max = float(
        (
            captures["k1D"]["states"]["d1"].float()
            - captures["k4R"]["states"]["d1"].float()
        )
        .abs()
        .max()
    )
    for capture in captures.values():
        capture.pop("states", None)
    contribution_map = {
        "k0_support": captures["k0"]["contributions"]["support"],
        "k4F_support": captures["k4F"]["contributions"]["support"],
        "k1D_d1": captures["k1D"]["contributions"]["d1"],
        "k4R_support": captures["k4R"]["contributions"]["support"],
        "k4R_d4": captures["k4R"]["contributions"]["d4"],
        "k4R_d1": captures["k4R"]["contributions"]["d1"],
    }
    if any(not torch.isfinite(value).all() for value in contribution_map.values()):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_NUMERICAL_CONTROL_DEGENERACY",
            f"{qid} has non-finite source contribution",
        )
    control_audit = validate_controls(config, qid, contribution_map)

    answer_sequence = [
        *conditions["k4R"]["prompt_token_ids"],
        *conditions["k4R"]["answer_token_ids"],
    ]
    self_patch_diff = self_patch_max_logit_diff(
        model,
        answer_sequence,
        int(conditions["k4R"]["recipient"]),
    )
    if not torch.isfinite(torch.tensor(self_patch_diff)):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            f"{qid} self-patch logits are non-finite",
        )

    save_tensor_atomic(
        record_path,
        {
            "schema_version": 2,
            "qid": qid,
            "config_sha256": sha256_file(CONFIG_DEFAULT),
            "measurement_view": "native_monolithic",
            "contributions": contribution_map,
        },
    )
    return {
        "schema_version": 2,
        "qid": qid,
        "replay": replay,
        "runtime_mode": str(runtime["mode"]),
        "canonical_prefix_audit_only": True,
        "native_measurement_monolithic": True,
        "native_cross_condition_state_diagnostic_only": True,
        "canonical_support_state_repeat_max_abs": canonical_support_state_repeat_max,
        "canonical_d1_state_repeat_max_abs": canonical_d1_state_repeat_max,
        "support_cache_repeat_max_abs": support_cache_repeat_max,
        "d1_cache_repeat_max_abs": d1_cache_repeat_max,
        "carrier_reuse_max_abs": carrier_reuse_max,
        "canonical_cache_immutability_max_abs": canonical_cache_immutability_max,
        "native_support_state_cross_condition_max_abs_diagnostic": (
            native_support_state_cross_condition_max
        ),
        "native_d1_state_cross_condition_max_abs_diagnostic": (
            native_d1_state_cross_condition_max
        ),
        "self_patch_logit_max_abs": self_patch_diff,
        "linear_reconstruction_max_abs": max(
            float(capture["linear_reconstruction_error"].max())
            for capture in captures.values()
        ),
        "native_output_reconstruction_max_abs": max(
            float(capture["native_output_reconstruction_error"].max())
            for capture in captures.values()
        ),
        "control_audit": control_audit,
        "contribution_path": str(record_path),
        "contribution_sha256": sha256_file(record_path),
    }


def run_shard(args: argparse.Namespace, config: dict[str, Any]) -> int:
    records, preparation, preparation_path = require_preparation(config, args.config)
    smoke, smoke_path = require_dual_view_smoke(config, args.config)
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index/count")
    selected = [
        row
        for index, row in enumerate(records)
        if index % args.num_shards == args.shard_index
    ]
    sanity_dir = Path(config["paths"]["sanity"])
    progress_path = (
        sanity_dir
        / "shards"
        / f"shard_{args.shard_index:02d}_of_{args.num_shards:02d}.jsonl"
    )
    manifest_path = progress_path.with_suffix(".manifest.json")
    failure_path = progress_path.with_suffix(".failure.json")
    existing = recover_jsonl(progress_path) if args.resume else []
    if (progress_path.exists() or manifest_path.exists()) and not args.resume:
        raise FileExistsError(f"{progress_path} exists; pass --resume")
    existing_by_qid = {str(row["qid"]): row for row in existing}
    if len(existing_by_qid) != len(existing):
        raise ValueError("Shard progress contains duplicate qids")
    expected_qids = {str(row["qid"]) for row in selected}
    if set(existing_by_qid).difference(expected_qids):
        raise ValueError("Shard progress contains unexpected qids")
    for previous in existing:
        path = Path(str(previous["contribution_path"]))
        if not path.is_file() or sha256_file(path) != previous["contribution_sha256"]:
            raise PermissionError(f"Changed contribution blob for {previous['qid']}")

    manifest_base = {
        "schema_version": 2,
        "status": "RUNNING",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "script_sha256": sha256_file(Path(__file__)),
        "common_sha256": sha256_file(Path("scripts/cycle12_routing_common.py")),
        "preparation_gate": str(preparation_path),
        "preparation_gate_sha256": sha256_file(preparation_path),
        "official_paths_sha256": preparation["official_paths_sha256"],
        "smoke_gate": str(smoke_path),
        "smoke_gate_sha256": sha256_file(smoke_path),
        "smoke_contribution_sha256": smoke["result"]["contribution_sha256"],
        "device": args.device,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "expected_qids": len(selected),
        "progress": str(progress_path),
        "no_cellwise_statistics": True,
        "no_new_judgment": True,
        "runtime_mode": str(config["runtime_revision"]["mode"]),
        "canonical_prefix_audit_only": True,
        "native_measurement_monolithic": True,
    }
    write_json_atomic(
        manifest_path, {**manifest_base, "completed_qids": len(existing)}
    )
    todo = [row for row in selected if str(row["qid"]) not in existing_by_qid]
    print(
        f"[shard] {args.shard_index}/{args.num_shards} "
        f"done={len(existing)} todo={len(todo)} device={args.device}"
    )
    loaded = load_subject(config, device=args.device)
    print(
        f"[model] loaded={loaded.subject_id} revision={loaded.revision} "
        f"device={loaded.device}"
    )
    record_dir = sanity_dir / "records"
    record_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        for index, row in enumerate(todo, 1):
            qid = str(row["qid"])
            result = process_record(
                loaded.model,
                loaded.tokenizer,
                config,
                row,
                record_dir / f"{qid}.pt",
            )
            append_jsonl(
                progress_path,
                result,
                sync=index % max(args.sync_every, 1) == 0,
            )
            existing_by_qid[qid] = result
            complete = len(existing) + index
            write_json_atomic(
                manifest_path,
                {**manifest_base, "completed_qids": complete},
            )
            elapsed = time.time() - started
            rate = index / max(elapsed, 1.0)
            print(
                f"[progress] shard={args.shard_index} {complete}/{len(selected)} "
                f"qid={qid} rate={rate:.4f}/s"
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
    if set(final_by_qid) != expected_qids or len(final) != len(selected):
        raise RuntimeError("Completed shard does not match its expected qids")
    write_jsonl_atomic(progress_path, [final_by_qid[str(row["qid"])] for row in selected])
    final_manifest = {
        **manifest_base,
        "status": "COMPLETE",
        "completed_qids": len(final),
        "progress_sha256": sha256_file(progress_path),
        "subject_model": loaded.subject_id,
        "subject_revision": loaded.revision,
        "elapsed_seconds_this_invocation": time.time() - started,
    }
    write_json_atomic(manifest_path, final_manifest)
    print(f"[done] shard={args.shard_index} qids={len(final)}")
    return 0


def run_smoke(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Run one outcome-blind stable-hash qid through the complete retry runtime."""
    records, preparation, preparation_path = require_preparation(config, args.config)
    selected_qid = stable_hash_qids(
        (str(row["qid"]) for row in records),
        int(config["seed"]),
        "shared-prefix-runtime-smoke",
        1,
    )[0]
    row = next(row for row in records if str(row["qid"]) == selected_qid)
    smoke_dir = Path(config["paths"]["sanity"]) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    output_name = str(args.smoke_output)
    if Path(output_name).name != output_name or not output_name.endswith(".json"):
        raise ValueError("--smoke-output must be a JSON basename")
    output_path = smoke_dir / output_name
    contribution_path = smoke_dir / f"{selected_qid}.pt"
    if output_path.exists() or contribution_path.exists():
        raise FileExistsError(
            "Refusing to overwrite immutable dual-view smoke artifacts"
        )
    loaded = load_subject(config, device=args.device)
    try:
        result = process_record(
            loaded.model,
            loaded.tokenizer,
            config,
            row,
            contribution_path,
        )
        smoke = {
            "schema_version": 2,
            "status": "CYCLE12_DUAL_VIEW_SMOKE_PASS",
            "selection": "stable_hash",
            "selection_namespace": "shared-prefix-runtime-smoke",
            "selection_retained_from_predecessor": True,
            "qid": selected_qid,
            "config_sha256": sha256_file(args.config),
            "preparation_gate": str(preparation_path),
            "preparation_gate_sha256": sha256_file(preparation_path),
            "official_paths_sha256": preparation["official_paths_sha256"],
            "runtime_mode": str(config["runtime_revision"]["mode"]),
            "canonical_prefix_audit_only": True,
            "native_measurement_monolithic": True,
            "native_cross_condition_state_diagnostic_only": True,
            "result": result,
        }
        return_code = 0
    except Cycle12Error as exc:
        smoke = {
            "schema_version": 2,
            "status": exc.decision,
            "message": str(exc),
            "selection": "stable_hash",
            "selection_namespace": "shared-prefix-runtime-smoke",
            "selection_retained_from_predecessor": True,
            "qid": selected_qid,
            "config_sha256": sha256_file(args.config),
            "preparation_gate": str(preparation_path),
            "preparation_gate_sha256": sha256_file(preparation_path),
            "official_paths_sha256": preparation["official_paths_sha256"],
            "runtime_mode": str(config["runtime_revision"]["mode"]),
            "canonical_prefix_audit_only": True,
            "native_measurement_monolithic": True,
            "native_cross_condition_state_diagnostic_only": True,
        }
        return_code = 2
    write_json_atomic(output_path, smoke)
    print(json.dumps(smoke, ensure_ascii=False, sort_keys=True, indent=2))
    return return_code


def replay_summary(
    tokenizer: Any,
    observed_text: str,
    generated_ids: Sequence[int],
    cached: dict[str, Any],
) -> dict[str, Any]:
    """Summarize exact replay without exposing or judging response semantics."""
    observed_ids = [
        int(value)
        for value in tokenizer(observed_text, add_special_tokens=False).input_ids
    ]
    expected_ids = [int(value) for value in cached["retokenized_output_token_ids"]]
    mismatch = next(
        (
            index
            for index, (observed, expected) in enumerate(
                zip(observed_ids, expected_ids, strict=False)
            )
            if observed != expected
        ),
        min(len(observed_ids), len(expected_ids))
        if len(observed_ids) != len(expected_ids)
        else None,
    )
    return {
        "decoded_exact": observed_text == str(cached["model_output"]),
        "decoded_sha256": sha256_text(observed_text),
        "expected_decoded_sha256": str(cached["model_output_sha256"]),
        "generated_token_count": len(generated_ids),
        "expected_reported_token_count": int(cached["reported_output_tokens"]),
        "generated_token_ids_sha256": hash_ints(generated_ids),
        "retokenized_exact": observed_ids == expected_ids,
        "retokenized_token_count": len(observed_ids),
        "expected_retokenized_token_count": len(expected_ids),
        "first_retokenized_mismatch": mismatch,
    }


def slice_frozen_prefix_cache(
    source: FrozenPrefixCache, prefix_length: int
) -> FrozenPrefixCache:
    """Slice a native-shape cache for a causally earlier carrier diagnostic."""
    if prefix_length <= 0 or prefix_length > source.length:
        raise ValueError("Invalid native-shape cache slice length")
    cache = clone_kv_cache(source.cache, frozen=False)
    for entry in cache.entries:
        entry.past_keys = entry.past_keys[:, :prefix_length].clone()
        entry.past_values = entry.past_values[:, :prefix_length].clone()
    cache.previous_attention_mask = cache.previous_attention_mask[
        :, :prefix_length
    ].clone()
    cache.freeze()
    return FrozenPrefixCache(cache=cache, length=prefix_length, states={})


def run_replay_diagnostic(args: argparse.Namespace, config: dict[str, Any]) -> int:
    """Compare monolithic, support-split, and D1-split replay on one fixed qid."""
    records, preparation, preparation_path = require_preparation(config, args.config)
    selected_qid = stable_hash_qids(
        (str(row["qid"]) for row in records),
        int(config["seed"]),
        "shared-prefix-runtime-smoke",
        1,
    )[0]
    row = next(row for row in records if str(row["qid"]) == selected_qid)
    conditions = row["conditions"]
    support_length = int(row["prefix_contract"]["support"]["last_token"]) + 1
    d1_length = int(row["prefix_contract"]["first_distractor"]["last_token"]) + 1
    loaded = load_subject(config, device=args.device)
    support = build_frozen_prefix_cache(
        loaded.model,
        conditions["k0"]["prompt_token_ids"][:support_length],
    )
    d1 = build_frozen_prefix_cache(
        loaded.model,
        conditions["k4R"]["prompt_token_ids"][support_length:d1_length],
        base_cache=support.cache,
    )
    native_k4r = build_frozen_prefix_cache(
        loaded.model,
        conditions["k4R"]["prompt_token_ids"],
    )
    native_k4r_support = slice_frozen_prefix_cache(native_k4r, support_length)
    native_k4r_d1 = slice_frozen_prefix_cache(native_k4r, d1_length)
    max_new_tokens = int(config["model"]["max_new_tokens"])
    strategies: dict[str, tuple[str, list[int]]] = {}
    strategies["k0_support_split"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        support,
        conditions["k0"]["prompt_token_ids"][support_length:],
        max_new_tokens=max_new_tokens,
    )
    strategies["k4R_monolithic"] = greedy_continuation(
        loaded.model,
        loaded.tokenizer,
        conditions["k4R"]["prompt_token_ids"],
        max_new_tokens=max_new_tokens,
    )
    strategies["k4R_support_split"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        support,
        conditions["k4R"]["prompt_token_ids"][support_length:],
        max_new_tokens=max_new_tokens,
    )
    strategies["k4R_d1_split"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        d1,
        conditions["k4R"]["prompt_token_ids"][d1_length:],
        max_new_tokens=max_new_tokens,
    )
    strategies["k0_native_k4R_support_carrier"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        native_k4r_support,
        conditions["k0"]["prompt_token_ids"][support_length:],
        max_new_tokens=max_new_tokens,
    )
    strategies["k4R_native_k4R_support_carrier"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        native_k4r_support,
        conditions["k4R"]["prompt_token_ids"][support_length:],
        max_new_tokens=max_new_tokens,
    )
    strategies["k4R_native_k4R_d1_carrier"] = greedy_continuation_cached(
        loaded.model,
        loaded.tokenizer,
        native_k4r_d1,
        conditions["k4R"]["prompt_token_ids"][d1_length:],
        max_new_tokens=max_new_tokens,
    )
    summaries = {
        name: replay_summary(
            loaded.tokenizer,
            text,
            token_ids,
            row["cached_baselines"]["k0" if name.startswith("k0") else "k4R"],
        )
        for name, (text, token_ids) in strategies.items()
    }
    diagnostic = {
        "schema_version": 1,
        "status": "CYCLE12_REPLAY_DIAGNOSTIC_COMPLETE",
        "selection": "stable_hash",
        "selection_namespace": "shared-prefix-runtime-smoke",
        "qid": selected_qid,
        "config_sha256": sha256_file(args.config),
        "preparation_gate": str(preparation_path),
        "preparation_gate_sha256": sha256_file(preparation_path),
        "official_paths_sha256": preparation["official_paths_sha256"],
        "no_cellwise_statistics": True,
        "no_judgment": True,
        "carrier_differences": {
            "prefix_only_vs_native_k4R_support_max_abs": kv_cache_max_abs_diff(
                support.cache,
                native_k4r_support.cache,
                prefix_length=support_length,
            ),
            "prefix_only_vs_native_k4R_d1_max_abs": kv_cache_max_abs_diff(
                d1.cache,
                native_k4r_d1.cache,
                prefix_length=d1_length,
            ),
        },
        "strategies": summaries,
    }
    output_name = str(args.diagnostic_output)
    if Path(output_name).name != output_name or not output_name.endswith(".json"):
        raise ValueError("--diagnostic-output must be a JSON basename")
    output_path = Path(config["paths"]["sanity"]) / "smoke" / output_name
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite diagnostic {output_path}")
    write_json_atomic(output_path, diagnostic)
    print(json.dumps(diagnostic, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def finalize(args: argparse.Namespace, config: dict[str, Any]) -> int:
    records, preparation, preparation_path = require_preparation(config, args.config)
    smoke, smoke_path = require_dual_view_smoke(config, args.config)
    sanity_dir = Path(config["paths"]["sanity"])
    manifests: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for shard in range(args.num_shards):
        progress_path = (
            sanity_dir / "shards" / f"shard_{shard:02d}_of_{args.num_shards:02d}.jsonl"
        )
        manifest_path = progress_path.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing Step 1 shard manifest {manifest_path}")
        manifest = read_json(manifest_path)
        manifests.append(manifest)
        status = str(manifest.get("status"))
        if status.startswith("H16_NOT_EVALUATED"):
            if progress_path.is_file():
                rows.extend(recover_jsonl(progress_path))
            rows_path = sanity_dir / "step1_qid_audit.jsonl"
            report_path = sanity_dir / "step1_report.json"
            write_jsonl_atomic(rows_path, rows)
            report = {
                "schema_version": 2,
                "status": status,
                "message": manifest.get("message"),
                "failed_qid": manifest.get("failed_qid"),
                "completed_qids": len(rows),
                "config_sha256": sha256_file(args.config),
                "preparation_gate": str(preparation_path),
                "preparation_gate_sha256": sha256_file(preparation_path),
                "official_paths_sha256": preparation["official_paths_sha256"],
                "smoke_gate": str(smoke_path),
                "smoke_gate_sha256": sha256_file(smoke_path),
                "smoke_contribution_sha256": smoke["result"]["contribution_sha256"],
                "maxima": {},
                "failed_checks": ["shard_runtime"],
                "qid_audit": str(rows_path),
                "qid_audit_sha256": sha256_file(rows_path),
                "shard_manifest_sha256": [
                    sha256_file(
                        sanity_dir
                        / "shards"
                        / f"shard_{seen_shard:02d}_of_{args.num_shards:02d}.manifest.json"
                    )
                    for seen_shard in range(args.num_shards)
                ],
                "no_cellwise_statistics": True,
                "no_new_generation_artifact": True,
                "no_judgment": True,
                "runtime_mode": str(config["runtime_revision"]["mode"]),
                "canonical_prefix_audit_only": True,
                "native_measurement_monolithic": True,
                "native_cross_condition_state_diagnostic_gating": False,
            }
            write_json_atomic(report_path, report)
            gate = {
                "schema_version": 2,
                "status": status,
                "message": manifest.get("message"),
                "failed_qid": manifest.get("failed_qid"),
                "config_sha256": sha256_file(args.config),
                "step1_report": str(report_path),
                "step1_report_sha256": sha256_file(report_path),
                "qid_audit_sha256": sha256_file(rows_path),
                "completed_qids": len(rows),
                "next_stage": None,
                "runtime_mode": str(config["runtime_revision"]["mode"]),
                "smoke_gate_sha256": sha256_file(smoke_path),
                "canonical_prefix_audit_only": True,
                "native_measurement_monolithic": True,
            }
            write_json_atomic(sanity_dir / "step1_gate.json", gate)
            print(json.dumps(gate, sort_keys=True))
            return 2
        if status != "COMPLETE":
            raise RuntimeError(f"Step 1 shard {shard} is not complete: {status}")
        if manifest.get("config_sha256") != sha256_file(args.config):
            raise PermissionError("Step 1 shard/config mismatch")
        if sha256_file(progress_path) != manifest["progress_sha256"]:
            raise PermissionError("Step 1 shard progress changed")
        rows.extend(read_jsonl(progress_path))

    expected_qids = [str(row["qid"]) for row in records]
    by_qid = {str(row["qid"]): row for row in rows}
    if len(rows) != len(by_qid) or set(by_qid) != set(expected_qids):
        raise ValueError("Step 1 shard union does not equal the frozen 200 qids")
    ordered = [by_qid[qid] for qid in expected_qids]
    stable_qids = set(
        stable_hash_qids(
            expected_qids,
            int(config["seed"]),
            "attention-reconstruction",
            int(config["sanity"]["reconstruction_qids"]),
        )
    )
    maxima = {
        "canonical_support_state_repeat_max_abs": max(
            float(row["canonical_support_state_repeat_max_abs"]) for row in ordered
        ),
        "canonical_d1_state_repeat_max_abs": max(
            float(row["canonical_d1_state_repeat_max_abs"]) for row in ordered
        ),
        "support_cache_repeat_max_abs": max(
            float(row["support_cache_repeat_max_abs"]) for row in ordered
        ),
        "d1_cache_repeat_max_abs": max(
            float(row["d1_cache_repeat_max_abs"]) for row in ordered
        ),
        "carrier_reuse_max_abs": max(
            float(row["carrier_reuse_max_abs"]) for row in ordered
        ),
        "canonical_cache_immutability_max_abs": max(
            float(row["canonical_cache_immutability_max_abs"]) for row in ordered
        ),
        "native_support_state_cross_condition_max_abs_diagnostic": max(
            float(row["native_support_state_cross_condition_max_abs_diagnostic"])
            for row in ordered
        ),
        "native_d1_state_cross_condition_max_abs_diagnostic": max(
            float(row["native_d1_state_cross_condition_max_abs_diagnostic"])
            for row in ordered
        ),
        "self_patch_logit_max_abs": max(
            float(row["self_patch_logit_max_abs"]) for row in ordered
        ),
        "attention_reconstruction_max_abs": max(
            float(row["linear_reconstruction_max_abs"])
            for row in ordered
            if str(row["qid"]) in stable_qids
        ),
        "native_output_reconstruction_max_abs_diagnostic": max(
            float(row["native_output_reconstruction_max_abs"]) for row in ordered
        ),
        "control_norm_max_abs_error": max(
            float(row["control_audit"]["max_norm_error"]) for row in ordered
        ),
        "random_condition_reuse_max_abs_error": max(
            float(row["control_audit"]["max_random_condition_reuse_error"])
            for row in ordered
        ),
    }
    tolerances = config["sanity"]
    failures: list[str] = []
    if maxima["canonical_support_state_repeat_max_abs"] > float(
        tolerances["source_state_max_abs"]
    ):
        failures.append("canonical_support_state_repeat")
    if maxima["canonical_d1_state_repeat_max_abs"] > float(
        tolerances["source_state_max_abs"]
    ):
        failures.append("canonical_d1_state_repeat")
    for name in (
        "support_cache_repeat_max_abs",
        "d1_cache_repeat_max_abs",
        "carrier_reuse_max_abs",
        "canonical_cache_immutability_max_abs",
    ):
        if maxima[name] > float(tolerances["source_state_max_abs"]):
            failures.append(name.removesuffix("_max_abs"))
    if maxima["self_patch_logit_max_abs"] > float(
        tolerances["self_patch_logit_max_abs"]
    ):
        failures.append("self_patch_logits")
    if maxima["attention_reconstruction_max_abs"] > float(
        tolerances["attention_reconstruction_max_abs"]
    ):
        failures.append("attention_reconstruction")
    if maxima["control_norm_max_abs_error"] > 1.0e-5:
        failures.append("control_norm")
    if maxima["random_condition_reuse_max_abs_error"] > 1.0e-6:
        failures.append("random_condition_reuse")
    if any(
        not row["replay"]["k0"]["exact"] or not row["replay"]["k4R"]["exact"]
        for row in ordered
    ):
        failures.append("native_generation_replay")

    status = (
        "CYCLE12_STEP1_PASS"
        if not failures
        else "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE"
    )
    report_path = sanity_dir / "step1_report.json"
    rows_path = sanity_dir / "step1_qid_audit.jsonl"
    write_jsonl_atomic(rows_path, ordered)
    report = {
        "schema_version": 2,
        "status": status,
        "completed_qids": len(ordered),
        "config_sha256": sha256_file(args.config),
        "preparation_gate": str(preparation_path),
        "preparation_gate_sha256": sha256_file(preparation_path),
        "official_paths_sha256": preparation["official_paths_sha256"],
        "smoke_gate": str(smoke_path),
        "smoke_gate_sha256": sha256_file(smoke_path),
        "smoke_contribution_sha256": smoke["result"]["contribution_sha256"],
        "reconstruction_qids": sorted(stable_qids),
        "maxima": maxima,
        "failed_checks": failures,
        "qid_audit": str(rows_path),
        "qid_audit_sha256": sha256_file(rows_path),
        "shard_manifest_sha256": [
            sha256_file(
                sanity_dir
                / "shards"
                / f"shard_{shard:02d}_of_{args.num_shards:02d}.manifest.json"
            )
            for shard in range(args.num_shards)
        ],
        "no_cellwise_statistics": True,
        "no_new_generation_artifact": True,
        "no_judgment": True,
        "runtime_mode": str(config["runtime_revision"]["mode"]),
        "canonical_prefix_audit_only": True,
        "native_measurement_monolithic": True,
        "native_cross_condition_state_diagnostic_gating": False,
    }
    write_json_atomic(report_path, report)
    gate = {
        "schema_version": 2,
        "status": status,
        "config_sha256": sha256_file(args.config),
        "step1_report": str(report_path),
        "step1_report_sha256": sha256_file(report_path),
        "qid_audit_sha256": sha256_file(rows_path),
        "completed_qids": len(ordered),
        "next_stage": "LAYER_LOCALIZATION" if not failures else None,
        "runtime_mode": str(config["runtime_revision"]["mode"]),
        "smoke_gate_sha256": sha256_file(smoke_path),
        "canonical_prefix_audit_only": True,
        "native_measurement_monolithic": True,
    }
    write_json_atomic(sanity_dir / "step1_gate.json", gate)
    print(json.dumps(gate, ensure_ascii=False, sort_keys=True, indent=2))
    return 0 if not failures else 2


def contract_test() -> None:
    reference = torch.arange(1, 9, dtype=torch.float32)
    direction = torch.arange(8, 0, -1, dtype=torch.float32)
    control = direction_same_norm(reference, direction)
    assert abs(float(control.norm()) - float(reference.norm())) < 1.0e-5
    assert direction_same_norm(torch.zeros_like(reference), direction).count_nonzero() == 0
    assert hash_ints([1, 2, 3]) == hash_ints([1, 2, 3])
    print("contract-tests=3 pass")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument(
        "--mode", choices=("smoke", "replay-diagnostic", "shard", "finalize")
    )
    parser.add_argument("--smoke-output", default="smoke_result.json")
    parser.add_argument("--diagnostic-output", default="replay_diagnostic.json")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sync-every", type=int, default=1)
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        return 0
    if args.mode is None:
        parser.error("--mode is required outside --contract-test")
    config = load_config(args.config)
    if args.mode == "finalize":
        return finalize(args, config)
    if args.mode == "smoke":
        return run_smoke(args, config)
    if args.mode == "replay-diagnostic":
        return run_replay_diagnostic(args, config)
    return run_shard(args, config)


if __name__ == "__main__":
    raise SystemExit(main())
