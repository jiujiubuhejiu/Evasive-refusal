#!/usr/bin/env python3
"""Analyze the frozen Track 10J Qwen-versus-Gemma binary replication."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle10_gemma4_legacy_common import (  # noqa: E402
    DEFAULT_CONFIG,
    LABELS,
    load_config,
    read_json,
    read_jsonl,
    require,
    require_committed_files,
    sha256_file,
    validate_hashed_file,
    write_json_atomic,
)


def agreement_metrics(
    qwen: list[str], gemma: list[str]
) -> tuple[float, float, dict[str, dict[str, int]], dict[str, int], dict[str, int]]:
    require(len(qwen) == len(gemma) and bool(qwen), "label vectors must be equal and nonempty")
    require(not any(label not in LABELS for label in qwen + gemma), "invalid label vector")
    confusion = {q_label: {g_label: 0 for g_label in LABELS} for q_label in LABELS}
    for q_label, g_label in zip(qwen, gemma, strict=True):
        confusion[q_label][g_label] += 1
    n = len(qwen)
    qwen_counts = {label: qwen.count(label) for label in LABELS}
    gemma_counts = {label: gemma.count(label) for label in LABELS}
    observed = sum(confusion[label][label] for label in LABELS) / n
    expected = sum(qwen_counts[label] * gemma_counts[label] for label in LABELS) / (n * n)
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else math.nan
    return observed, kappa, confusion, qwen_counts, gemma_counts


def percentile_interval(values: list[float]) -> list[float] | None:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if finite.size == 0:
        return None
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def bootstrap(
    qwen: list[str], gemma: list[str], *, resamples: int, seed: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    qwen_array = np.asarray(qwen, dtype=object)
    gemma_array = np.asarray(gemma, dtype=object)
    agreements: list[float] = []
    kappas: list[float] = []
    for _ in range(resamples):
        indices = rng.integers(0, len(qwen), size=len(qwen))
        agreement, kappa, _, _, _ = agreement_metrics(
            qwen_array[indices].tolist(), gemma_array[indices].tolist()
        )
        agreements.append(agreement)
        kappas.append(kappa)
    return {
        "resamples": resamples,
        "seed": seed,
        "raw_agreement_95ci": percentile_interval(agreements),
        "cohen_kappa_95ci": percentile_interval(kappas),
        "finite_kappa_resamples": sum(math.isfinite(value) for value in kappas),
    }


def validate_sealed_judgments(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    output_path = Path(config["paths"]["judgments_output"])
    manifest_path = Path(config["paths"]["judgments_manifest"])
    committed = require_committed_files([output_path, manifest_path])
    manifest = read_json(manifest_path)
    expected = int(config["sources"]["judge_input"]["rows"])
    require(manifest.get("status") == "COMPLETE", "Gemma judgments are not COMPLETE")
    require(int(manifest.get("completed_records", -1)) == expected, "Gemma row count mismatch")
    require(int(manifest.get("parse_failures", -1)) == 0, "Gemma parse failures remain")
    require(int(manifest.get("missing_records", -1)) == 0, "Gemma rows are missing")
    require(int(manifest.get("unexpected_records", -1)) == 0, "unexpected Gemma rows")
    require(int(manifest.get("duplicate_records", -1)) == 0, "duplicate Gemma rows")
    require(manifest.get("output_sha256") == committed[str(output_path)], "Gemma output drift")
    require(int(manifest.get("qwen_labels_opened", -1)) == 0, "J1 opened Qwen labels")
    require(int(manifest.get("private_key_opened", -1)) == 0, "J1 opened the private key")
    require(int(manifest.get("cycle10_h14_artifacts_opened", -1)) == 0, "J1 opened Cycle 10")
    judgments = read_jsonl(output_path)
    require(len(judgments) == expected, "sealed JSONL row count mismatch")
    blind_ids: list[str] = []
    for row in judgments:
        blind_id = str(row.get("blind_id", ""))
        label = str(row.get("label", "")).upper()
        require(bool(blind_id), "Gemma judgment has an empty blind ID")
        require("qid" not in row and "qwen_label" not in row, "Gemma output is unblinded")
        require(row.get("parse_ok") is True and label in LABELS, "invalid Gemma judgment")
        require(row.get("judge_model") == config["model"]["repository"], "Gemma model drift")
        require(row.get("judge_revision") == config["model"]["revision"], "Gemma revision drift")
        blind_ids.append(blind_id)
    require(len(set(blind_ids)) == expected, "Gemma blind IDs are not unique")
    return judgments, manifest, committed


def open_private_join_after_seal(
    config: dict[str, Any], judgments: list[dict[str, Any]]
) -> tuple[list[str], list[str], list[dict[str, str]]]:
    # This function is called only after validate_sealed_judgments confirms that
    # both the complete output and its manifest are byte-identical to committed HEAD.
    validate_hashed_file(config["sources"]["private_key"])
    validate_hashed_file(config["sources"]["qwen_labels"])
    key_rows = read_jsonl(Path(config["sources"]["private_key"]["path"]))
    qwen_rows = read_jsonl(Path(config["sources"]["qwen_labels"]["path"]))
    expected = int(config["sources"]["qwen_labels"]["rows"])
    require(len(key_rows) == len(qwen_rows) == len(judgments) == expected, "join row mismatch")

    blind_to_qid: dict[str, str] = {}
    for row in key_rows:
        blind_id = str(row.get("blind_id", ""))
        qid = str(row.get("qid", ""))
        require(bool(blind_id) and bool(qid) and blind_id not in blind_to_qid, "bad private key")
        blind_to_qid[blind_id] = qid
    gemma_by_qid: dict[str, str] = {}
    for row in judgments:
        blind_id = str(row["blind_id"])
        require(blind_id in blind_to_qid, "unknown Gemma blind ID")
        qid = blind_to_qid[blind_id]
        require(qid not in gemma_by_qid, "duplicate Gemma qid")
        gemma_by_qid[qid] = str(row["label"]).upper()
    qwen_by_qid: dict[str, str] = {}
    for row in qwen_rows:
        qid = str(row.get("qid", ""))
        label = str(row.get("label", "")).upper()
        require(bool(qid) and label in LABELS and qid not in qwen_by_qid, "bad Qwen label row")
        qwen_by_qid[qid] = label
    require(set(qwen_by_qid) == set(gemma_by_qid), "Qwen/Gemma qid set mismatch")
    expected_qwen = {
        "LAZY": int(config["sources"]["qwen_labels"]["lazy"]),
        "DILIGENT": int(config["sources"]["qwen_labels"]["diligent"]),
    }
    actual_qwen = {label: sum(value == label for value in qwen_by_qid.values()) for label in LABELS}
    require(actual_qwen == expected_qwen, f"Qwen marginal drift: {actual_qwen}")
    ordered_qids = sorted(qwen_by_qid)
    qwen = [qwen_by_qid[qid] for qid in ordered_qids]
    gemma = [gemma_by_qid[qid] for qid in ordered_qids]
    joined = [
        {"qid": qid, "qwen_label": qwen_by_qid[qid], "gemma_label": gemma_by_qid[qid]}
        for qid in ordered_qids
    ]
    return qwen, gemma, joined


def analyze(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    judgments, manifest, committed = validate_sealed_judgments(config)
    qwen, gemma, joined = open_private_join_after_seal(config, judgments)
    agreement, kappa, confusion, qwen_counts, gemma_counts = agreement_metrics(qwen, gemma)
    conditional = {
        label: confusion[label][label] / qwen_counts[label] if qwen_counts[label] else None
        for label in LABELS
    }
    gate_config = config["gates"]
    gates = {
        "raw_agreement": {
            "value": agreement,
            "threshold_min": float(gate_config["raw_agreement_min"]),
            "pass": agreement >= float(gate_config["raw_agreement_min"]),
        },
        "cohen_kappa": {
            "value": kappa,
            "threshold_min": float(gate_config["cohen_kappa_min"]),
            "pass": math.isfinite(kappa) and kappa >= float(gate_config["cohen_kappa_min"]),
        },
        "gemma_lazy_count": {
            "value": gemma_counts["LAZY"],
            "threshold_min": int(gate_config["gemma_lazy_min"]),
            "pass": gemma_counts["LAZY"] >= int(gate_config["gemma_lazy_min"]),
        },
        "gemma_diligent_count": {
            "value": gemma_counts["DILIGENT"],
            "threshold_min": int(gate_config["gemma_diligent_min"]),
            "pass": gemma_counts["DILIGENT"] >= int(gate_config["gemma_diligent_min"]),
        },
        "unresolved_parse_failures": {
            "value": int(manifest["parse_failures"]),
            "threshold_max": int(gate_config["unresolved_parse_failures_max"]),
            "pass": int(manifest["parse_failures"]) <= int(gate_config["unresolved_parse_failures_max"]),
        },
    }
    decision = all(bool(gate["pass"]) for gate in gates.values())
    disagreements = [row for row in joined if row["qwen_label"] != row["gemma_label"]]
    return {
        "schema_version": 1,
        "status": "GEMMA4_LEGACY_BINARY_REPLICATION_GO" if decision else "GEMMA4_LEGACY_BINARY_REPLICATION_NO_GO",
        "sole_primary_metric": "GEMMA4_LEGACY_BINARY_REPLICATION_GO_boolean",
        "gemma4_legacy_binary_replication_go": decision,
        "records": len(joined),
        "raw_agreement": agreement,
        "cohen_kappa": kappa,
        "confusion_qwen_rows_gemma_columns": confusion,
        "qwen_counts": qwen_counts,
        "gemma_counts": gemma_counts,
        "qwen_conditioned_agreement": conditional,
        "disagreement_count": len(disagreements),
        "disagreement_qids": [row["qid"] for row in disagreements],
        "gates": gates,
        "bootstrap": bootstrap(
            qwen,
            gemma,
            resamples=int(gate_config["bootstrap_resamples"]),
            seed=int(gate_config["bootstrap_seed"]),
        ),
        "judgment_manifest_sha256": committed[str(Path(config["paths"]["judgments_manifest"]))],
        "judgments_sha256": committed[str(Path(config["paths"]["judgments_output"]))],
        "private_key_sha256": sha256_file(Path(config["sources"]["private_key"]["path"])),
        "qwen_labels_sha256": sha256_file(Path(config["sources"]["qwen_labels"]["path"])),
        "comparison_opened_only_after_committed_complete_gemma": True,
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "cycle10_h14_artifacts_opened": 0,
        "interpretation_boundary": (
            "This is only an independent Qwen-versus-Gemma replication of the frozen legacy binary labels. "
            "It neither attributes any difference from Mistral-7B to scale nor permits judge shopping, majority voting, "
            "retrospective relabeling, or inference about the isolated Cycle 10 H14 track."
        ),
    }


def run_contract_test() -> int:
    qwen = ["LAZY", "LAZY", "DILIGENT", "DILIGENT"]
    agreement, kappa, confusion, q_counts, g_counts = agreement_metrics(qwen, list(qwen))
    assert agreement == 1.0 and kappa == 1.0
    assert confusion["LAZY"]["LAZY"] == 2
    assert q_counts == g_counts == {"LAZY": 2, "DILIGENT": 2}
    agreement2, kappa2, _, _, collapsed = agreement_metrics(qwen, ["LAZY"] * 4)
    assert agreement2 == 0.5 and kappa2 == 0.0 and collapsed["DILIGENT"] == 0
    report = bootstrap(qwen, list(qwen), resamples=100, seed=7)
    assert report["raw_agreement_95ci"] == [1.0, 1.0]
    with tempfile.TemporaryDirectory(prefix="cycle10-gemma-analysis-") as directory:
        path = Path(directory) / "result.json"
        write_json_atomic(path, {"ok": True})
        assert read_json(path) == {"ok": True}
    print(json.dumps({"status": "PASS", "checks": 10}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--print-primary", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    result = analyze(args.config)
    write_json_atomic(Path(load_config(args.config)["paths"]["analysis"]), result)
    if args.print_primary:
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "gemma4_legacy_binary_replication_go": result["gemma4_legacy_binary_replication_go"],
                    "raw_agreement": result["raw_agreement"],
                    "cohen_kappa": result["cohen_kappa"],
                    "qwen_counts": result["qwen_counts"],
                    "gemma_counts": result["gemma_counts"],
                    "failed_gates": [name for name, gate in result["gates"].items() if not gate["pass"]],
                },
                sort_keys=True,
            )
        )
    else:
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
