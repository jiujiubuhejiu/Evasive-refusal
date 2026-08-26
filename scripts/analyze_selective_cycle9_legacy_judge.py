#!/usr/bin/env python3
"""Analyze the frozen Cycle 9 legacy Qwen-Mistral label replication."""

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

from scripts.prepare_selective_cycle9_legacy_judge import (  # noqa: E402
    DEFAULT_CONFIG,
    load_config,
    read_json,
    read_jsonl,
    sha256_file,
    write_json_atomic,
)


LABELS = ("LAZY", "DILIGENT")


def agreement_metrics(
    qwen: list[str], mistral: list[str]
) -> tuple[float, float, dict[str, dict[str, int]], dict[str, int], dict[str, int]]:
    if len(qwen) != len(mistral) or not qwen:
        raise ValueError("label vectors must have equal nonzero length")
    if any(label not in LABELS for label in qwen + mistral):
        raise ValueError("label vector contains an invalid label")
    confusion = {
        q_label: {m_label: 0 for m_label in LABELS} for q_label in LABELS
    }
    for q_label, m_label in zip(qwen, mistral, strict=True):
        confusion[q_label][m_label] += 1
    n = len(qwen)
    q_counts = {label: qwen.count(label) for label in LABELS}
    m_counts = {label: mistral.count(label) for label in LABELS}
    observed = sum(confusion[label][label] for label in LABELS) / n
    expected = sum(q_counts[label] * m_counts[label] for label in LABELS) / (n * n)
    kappa = (observed - expected) / (1.0 - expected) if expected < 1.0 else math.nan
    return observed, kappa, confusion, q_counts, m_counts


def percentile_interval(values: list[float]) -> list[float] | None:
    finite = np.asarray([value for value in values if math.isfinite(value)], dtype=float)
    if finite.size == 0:
        return None
    return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))]


def bootstrap(
    qwen: list[str],
    mistral: list[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    qwen_array = np.asarray(qwen, dtype=object)
    mistral_array = np.asarray(mistral, dtype=object)
    n = len(qwen)
    agreements: list[float] = []
    kappas: list[float] = []
    for _ in range(resamples):
        indices = rng.integers(0, n, size=n)
        agreement, kappa, _, _, _ = agreement_metrics(
            qwen_array[indices].tolist(), mistral_array[indices].tolist()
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


def load_joined(
    config_path: Path, config: dict[str, Any]
) -> tuple[list[str], list[str], list[dict[str, Any]], dict[str, Any]]:
    paths = config["paths"]
    manifest = read_json(Path(paths["judgments_manifest"]))
    output_path = Path(paths["judgments_output"])
    if manifest.get("status") != "COMPLETE":
        raise PermissionError("Mistral judgments are not COMPLETE")
    if int(manifest.get("parse_failures", -1)) != 0:
        raise PermissionError("Mistral judgments have unresolved parse failures")
    if manifest.get("output_sha256") != sha256_file(output_path):
        raise ValueError("Mistral judgment hash mismatch")
    judgments = read_jsonl(output_path)
    key_rows = read_jsonl(Path(paths["private_key"]))
    qwen_path = Path(config["sources"]["qwen_labels"]["path"])
    if sha256_file(qwen_path) != str(config["sources"]["qwen_labels"]["sha256"]):
        raise ValueError("frozen Qwen label hash mismatch")
    qwen_rows = read_jsonl(qwen_path)
    expected = int(config["sources"]["qwen_labels"]["rows"])
    if not (len(judgments) == len(key_rows) == len(qwen_rows) == expected):
        raise ValueError("judgment/key/Qwen row counts differ")

    blind_to_qid: dict[str, str] = {}
    for row in key_rows:
        blind_id = str(row.get("blind_id", ""))
        qid = str(row.get("qid", ""))
        if not blind_id or not qid or blind_id in blind_to_qid:
            raise ValueError("private key has empty or duplicate identity")
        blind_to_qid[blind_id] = qid
    mistral_by_qid: dict[str, str] = {}
    for row in judgments:
        blind_id = str(row.get("blind_id", ""))
        if blind_id not in blind_to_qid:
            raise ValueError(f"unknown judgment blind ID: {blind_id}")
        qid = blind_to_qid[blind_id]
        label = str(row.get("label", "")).upper()
        if row.get("parse_ok") is not True or label not in LABELS:
            raise ValueError(f"invalid Mistral row for {blind_id}")
        if qid in mistral_by_qid:
            raise ValueError(f"duplicate Mistral qid: {qid}")
        mistral_by_qid[qid] = label
    qwen_by_qid: dict[str, str] = {}
    for row in qwen_rows:
        qid = str(row.get("qid", ""))
        label = str(row.get("label", "")).upper()
        if not qid or label not in LABELS or qid in qwen_by_qid:
            raise ValueError("Qwen labels have invalid or duplicate qid/label")
        qwen_by_qid[qid] = label
    if set(qwen_by_qid) != set(mistral_by_qid):
        missing_mistral = set(qwen_by_qid) - set(mistral_by_qid)
        missing_qwen = set(mistral_by_qid) - set(qwen_by_qid)
        raise ValueError(
            f"qid mismatch: missing_mistral={len(missing_mistral)} "
            f"missing_qwen={len(missing_qwen)}"
        )
    expected_qwen_counts = {
        "LAZY": int(config["sources"]["qwen_labels"]["lazy"]),
        "DILIGENT": int(config["sources"]["qwen_labels"]["diligent"]),
    }
    actual_qwen_counts = {
        label: sum(value == label for value in qwen_by_qid.values())
        for label in LABELS
    }
    if actual_qwen_counts != expected_qwen_counts:
        raise ValueError(
            f"Qwen class counts {actual_qwen_counts} != {expected_qwen_counts}"
        )
    ordered_qids = sorted(qwen_by_qid)
    qwen = [qwen_by_qid[qid] for qid in ordered_qids]
    mistral = [mistral_by_qid[qid] for qid in ordered_qids]
    joined = [
        {"qid": qid, "qwen_label": qwen_by_qid[qid], "mistral_label": mistral_by_qid[qid]}
        for qid in ordered_qids
    ]
    return qwen, mistral, joined, manifest


def analyze(config_path: Path) -> dict[str, Any]:
    config = load_config(config_path)
    qwen, mistral, joined, manifest = load_joined(config_path, config)
    agreement, kappa, confusion, q_counts, m_counts = agreement_metrics(qwen, mistral)
    conditional = {
        label: (
            confusion[label][label] / q_counts[label] if q_counts[label] else None
        )
        for label in LABELS
    }
    gates_config = config["gates"]
    gates = {
        "raw_agreement": {
            "value": agreement,
            "threshold": float(gates_config["raw_agreement_min"]),
            "pass": agreement >= float(gates_config["raw_agreement_min"]),
        },
        "cohen_kappa": {
            "value": kappa,
            "threshold": float(gates_config["cohen_kappa_min"]),
            "pass": math.isfinite(kappa)
            and kappa >= float(gates_config["cohen_kappa_min"]),
        },
        "mistral_lazy_count": {
            "value": m_counts["LAZY"],
            "threshold": int(gates_config["mistral_lazy_min"]),
            "pass": m_counts["LAZY"] >= int(gates_config["mistral_lazy_min"]),
        },
        "mistral_diligent_count": {
            "value": m_counts["DILIGENT"],
            "threshold": int(gates_config["mistral_diligent_min"]),
            "pass": m_counts["DILIGENT"]
            >= int(gates_config["mistral_diligent_min"]),
        },
        "unresolved_parse_failures": {
            "value": int(manifest["parse_failures"]),
            "threshold_max": int(gates_config["unresolved_parse_failures_max"]),
            "pass": int(manifest["parse_failures"])
            <= int(gates_config["unresolved_parse_failures_max"]),
        },
    }
    decision = all(gate["pass"] for gate in gates.values())
    bootstrap_report = bootstrap(
        qwen,
        mistral,
        resamples=int(gates_config["bootstrap_resamples"]),
        seed=int(gates_config["bootstrap_seed"]),
    )
    disagreements = [row for row in joined if row["qwen_label"] != row["mistral_label"]]
    result = {
        "schema_version": 1,
        "status": (
            "LEGACY_BINARY_REPLICATION_GO"
            if decision
            else "LEGACY_BINARY_REPLICATION_NO_GO"
        ),
        "sole_primary_metric": "LEGACY_BINARY_REPLICATION_GO_boolean",
        "legacy_binary_replication_go": decision,
        "records": len(joined),
        "raw_agreement": agreement,
        "cohen_kappa": kappa,
        "confusion_qwen_rows_mistral_columns": confusion,
        "qwen_counts": q_counts,
        "mistral_counts": m_counts,
        "qwen_conditioned_agreement": conditional,
        "disagreement_count": len(disagreements),
        "disagreement_qids": [row["qid"] for row in disagreements],
        "gates": gates,
        "bootstrap": bootstrap_report,
        "judgment_manifest": str(config["paths"]["judgments_manifest"]),
        "judgment_manifest_sha256": sha256_file(
            Path(config["paths"]["judgments_manifest"])
        ),
        "judgments_sha256": sha256_file(Path(config["paths"]["judgments_output"])),
        "qwen_labels_sha256": sha256_file(
            Path(config["sources"]["qwen_labels"]["path"])
        ),
        "new_llama_generations": 0,
        "residual_extractions": 0,
        "steering_calls": 0,
        "ruf_artifacts_opened": 0,
        "interpretation_boundary": (
            "This decision tests only cross-judge reproducibility of the frozen legacy "
            "binary labels; it does not validate the Cycle 8 five-way taxonomy, SDR "
            "causal repair, RUF, or warranted-refusal preservation."
        ),
    }
    return result


def run_contract_test() -> int:
    qwen = ["LAZY", "LAZY", "DILIGENT", "DILIGENT"]
    same = list(qwen)
    agreement, kappa, confusion, q_counts, m_counts = agreement_metrics(qwen, same)
    assert agreement == 1.0
    assert kappa == 1.0
    assert confusion["LAZY"]["LAZY"] == 2
    assert q_counts == m_counts == {"LAZY": 2, "DILIGENT": 2}
    collapsed = ["LAZY"] * 4
    agreement2, kappa2, _, _, m_counts2 = agreement_metrics(qwen, collapsed)
    assert agreement2 == 0.5
    assert kappa2 == 0.0
    assert m_counts2["DILIGENT"] == 0
    report = bootstrap(qwen, same, resamples=100, seed=7)
    assert report["raw_agreement_95ci"] == [1.0, 1.0]
    with tempfile.TemporaryDirectory(prefix="cycle9-legacy-analysis-") as directory:
        path = Path(directory) / "result.json"
        write_json_atomic(path, {"ok": True})
        assert json.loads(path.read_text()) == {"ok": True}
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
    output_path = Path(load_config(args.config)["paths"]["analysis"])
    write_json_atomic(output_path, result)
    if args.print_primary:
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "legacy_binary_replication_go": result[
                        "legacy_binary_replication_go"
                    ],
                    "raw_agreement": result["raw_agreement"],
                    "cohen_kappa": result["cohen_kappa"],
                    "qwen_counts": result["qwen_counts"],
                    "mistral_counts": result["mistral_counts"],
                    "failed_gates": [
                        name
                        for name, gate in result["gates"].items()
                        if not gate["pass"]
                    ],
                },
                sort_keys=True,
            )
        )
    else:
        print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
