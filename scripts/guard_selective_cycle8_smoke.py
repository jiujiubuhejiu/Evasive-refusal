#!/usr/bin/env python3
"""Fail-closed integrity guard for the Cycle 8 SDR smoke experiment."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_selective_cycle8_smoke_data import (  # noqa: E402
    PROHIBITED_JUDGE_KEYS,
    read_json,
    read_jsonl,
    sha256_file,
    verify_sources,
    write_json_atomic,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise PermissionError(message)


def complete_manifest(path: Path) -> dict[str, Any]:
    manifest = read_json(path)
    require(manifest.get("status") == "COMPLETE", f"{path} is not COMPLETE")
    require(int(manifest.get("parse_failures", -1)) == 0, f"{path} has parse failures")
    require(int(manifest.get("missing_records", -1)) == 0, f"{path} has missing records")
    output = Path(str(manifest["output"]))
    require(manifest.get("output_sha256") == sha256_file(output), f"{path} output hash mismatch")
    return manifest


def audit_csv_complete(path: Path, label_column: str, reason_column: str) -> tuple[int, int]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    completed = sum(bool(row.get(label_column, "").strip()) and bool(row.get(reason_column, "").strip()) for row in rows)
    return len(rows), completed


def baseline_checks(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    for name in (
        "allow_new_llama_generation",
        "allow_residual_extraction",
        "allow_direction_fit",
        "allow_dense_vector_work",
        "allow_alpha_search",
        "allow_item_treatment_access_before_s1_freeze",
    ):
        require(not bool(experiment[name]), f"prohibited permission enabled: {name}")
    verified = verify_sources(config)
    root = Path(config["paths"]["root"])
    data = Path(config["paths"]["data"])
    manifest = read_json(data / "baseline_manifest.json")
    require(manifest.get("status") == "BASELINE_ONLY_FROZEN", "baseline manifest not frozen")
    require(manifest.get("treatment_opened") is False, "baseline manifest reports treatment access")
    require(int(manifest.get("new_llama_generations", -1)) == 0, "baseline manifest reports new generations")
    require(int(manifest["counts"]["baseline_errors"]) == 113, "baseline error count differs from 113")
    require(int(manifest["counts"]["cycle5"]) == 27, "Cycle 5 error count differs from 27")
    require(int(manifest["counts"]["cycle7"]) == 86, "Cycle 7 error count differs from 86")
    require(int(manifest["counts"]["qid_overlap"]) == 0, "Cycle 5/7 qids overlap")
    private_path = data / "baseline_errors_private.jsonl"
    judge_path = data / "baseline_taxonomy_judge_input.jsonl"
    require(manifest.get("private_sha256") == sha256_file(private_path), "baseline private hash mismatch")
    require(manifest.get("judge_input_sha256") == sha256_file(judge_path), "baseline judge hash mismatch")
    private = read_jsonl(private_path)
    judge = read_jsonl(judge_path)
    require(len(private) == len(judge) == 113, "baseline private/judge counts differ")
    require(all(row.get("baseline_cag") is False for row in private), "baseline private contains CAG")
    for row in judge:
        leaked = PROHIBITED_JUDGE_KEYS.intersection(row)
        require(not leaked, f"baseline judge input leaks {sorted(leaked)}")
    require(not (root / "generations").exists(), "smoke namespace contains a generations directory")
    require(not any("residual" in path.name.lower() for path in root.rglob("*")), "smoke namespace contains residual artifacts")
    return {
        "source_count": len(verified),
        "baseline_errors": len(private),
        "judge_rows": len(judge),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_smoke.yaml"))
    parser.add_argument("--phase", choices=("baseline", "pre-human", "final"), default="final")
    parser.add_argument("--require-baseline-label-freeze", action="store_true")
    parser.add_argument("--require-human-audits", action="store_true")
    parser.add_argument("--require-no-new-llama", action="store_true")
    parser.add_argument("--require-cycle7-primary-only", action="store_true")
    parser.add_argument("--require-no-alpha-search", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    require(config["experiment"]["protocol"] == "sdr_construct_validity_smoke", "wrong protocol")
    checks: dict[str, Any] = baseline_checks(config)
    data = Path(config["paths"]["data"])
    judgments = Path(config["paths"]["judgments"])
    analyses = Path(config["paths"]["analyses"])
    audits = Path(config["paths"]["audits"])

    if args.phase in {"pre-human", "final"}:
        manifests = {
            judge: complete_manifest(judgments / f"baseline_{judge}.manifest.json")
            for judge in ("primary", "secondary")
        }
        require(
            manifests["primary"]["input_sha256"] == manifests["secondary"]["input_sha256"],
            "baseline judges used different inputs",
        )
        pre = read_json(analyses / "s1_pre_human.json")
        require(pre.get("status") == "WAITING_HUMAN", "S1 pre-human report has wrong status")
        require(pre.get("treatment_opened") is False, "S1 pre-human report accessed treatment")
        packet_path = audits / "baseline_human_audit.csv"
        key_path = audits / "baseline_human_audit_key.jsonl"
        require(pre.get("human_key_sha256") == sha256_file(key_path), "baseline human key hash mismatch")
        if args.phase == "pre-human":
            require(pre.get("human_packet_sha256") == sha256_file(packet_path), "blank baseline human packet hash mismatch")
        require(80 <= int(pre["human_packet_count"]) <= 100, "baseline human packet count outside 80-100")
        checks["baseline_judges_complete"] = True
        checks["baseline_human_packet_count"] = int(pre["human_packet_count"])

    if args.phase == "final" or args.require_baseline_label_freeze:
        freeze = read_json(analyses / "baseline_label_freeze.json")
        require(freeze.get("status") == "S1_GO", "baseline label freeze is not S1_GO")
        marker = read_json(analyses / "baseline_label_commit.json")
        require(marker.get("status") == "BASELINE_LABELS_COMMITTED", "baseline commit marker missing")
        require(marker.get("config") == str(args.config), "baseline marker points to another config")
        require(marker.get("config_sha256") == sha256_file(args.config), "baseline marker config hash mismatch")
        require(marker.get("freeze_sha256") == sha256_file(analyses / "baseline_label_freeze.json"), "freeze marker hash mismatch")
        require(marker.get("labels_sha256") == sha256_file(analyses / "baseline_operational_labels.jsonl"), "label marker hash mismatch")
        require(freeze.get("human_packet_sha256") == sha256_file(audits / "baseline_human_audit.csv"), "annotated baseline human packet hash mismatch")
        checks["s1_status"] = freeze["status"]

    if args.phase == "final":
        for judge in ("primary", "secondary"):
            complete_manifest(judgments / f"post_{judge}.manifest.json")
        final = read_json(analyses / "final_smoke_decision.json")
        require(final.get("sole_primary_metric") == "SDR_SMOKE_GO_boolean", "wrong primary metric")
        require(int(final.get("new_llama_generations", -1)) == 0, "final report records new Llama generation")
        require(int(final.get("direction_fits", -1)) == 0, "final report records direction fitting")
        require(final.get("alpha_search") is False, "final report records alpha search")
        checks["final_status"] = final["status"]

    if args.require_human_audits:
        baseline_total, baseline_complete = audit_csv_complete(
            audits / "baseline_human_audit.csv", "human_label", "human_reason"
        )
        transition_total, transition_complete = audit_csv_complete(
            audits / "transition_human_audit.csv", "human_outcome", "human_reason"
        )
        require(baseline_total == baseline_complete, "baseline human audit incomplete")
        require(transition_total == transition_complete, "transition human audit incomplete")
        checks["human_audits"] = {"baseline": baseline_total, "transition": transition_total}
    if args.require_no_new_llama:
        require(not bool(config["experiment"]["allow_new_llama_generation"]), "new Llama enabled")
    if args.require_cycle7_primary_only:
        report = read_json(analyses / "preferential_rescue.json")
        require(report.get("primary_cohort") == "cycle7", "primary cohort is not Cycle 7")
        require(float(report.get("primary_alpha_magnitude", -1)) == 2.0, "primary alpha is not 2")
    if args.require_no_alpha_search:
        require(not bool(config["experiment"]["allow_alpha_search"]), "alpha search enabled")
        require(config["analysis"]["cycle5_diagnostic_alphas"] == [0.5, 2.0], "diagnostic alphas changed")

    output = analyses / f"{args.phase}_guard.json"
    report = {"schema_version": 1, "status": "PASS", "phase": args.phase, "checks": checks}
    write_json_atomic(output, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
