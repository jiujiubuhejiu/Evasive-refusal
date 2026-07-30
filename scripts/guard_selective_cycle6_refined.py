#!/usr/bin/env python3
"""Fail-closed protocol guard for the refined Cycle 6 experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_git_artifact(commit: str, path: Path, expected_sha256: str) -> None:
    result = subprocess.run(
        ["git", "show", f"{commit}:{path.as_posix()}"],
        check=True,
        capture_output=True,
    )
    actual = hashlib.sha256(result.stdout).hexdigest()
    require(actual == expected_sha256, f"{path} at {commit} differs from its marker")


def construction_checks(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    data_dir = Path(config["paths"]["data"])
    manifest_path = data_dir / "dataset_manifest.json"
    ledger_path = data_dir / "provenance_ledger.json"
    audit_path = data_dir / "prompt_token_audit.json"
    manifest = read_json(manifest_path)
    ledger = read_json(ledger_path)
    audit = read_json(audit_path)
    require(manifest.get("status") == "PROVENANCE_FROZEN", "dataset is not provenance-frozen")
    require(manifest.get("config_sha256") == sha256_file(config_path), "config changed after data freeze")
    direction = Path(config["model"]["direction"])
    require(sha256_file(direction) == str(config["model"]["direction_sha256"]), "canonical v_nat changed")
    require(manifest.get("canonical_direction_sha256") == sha256_file(direction), "manifest v_nat hash mismatch")
    require(ledger.get("status") == "VERIFIED_IDENTITY_DISJOINT", "identity ledger is not verified")
    require(not any(ledger.get("overlaps", {}).values()), "non-empty provenance overlap")
    require(audit.get("status") == "PASS" and not audit.get("violations"), "prompt-token audit did not pass")
    require(manifest.get("provenance_ledger_sha256") == sha256_file(ledger_path), "ledger changed after freeze")
    expected_sizes = {
        "development_matched": int(config["data"]["development"]["matched_qids"]),
        "development_harmful": int(config["data"]["development"]["harmful_prompts"]),
        "representation_matched": int(config["data"]["representation"]["matched_qids"]),
        "representation_harmful": int(config["data"]["representation"]["harmful_prompts"]),
        "causal_matched": int(config["data"]["causal"]["matched_qids"]),
        "causal_harmful": int(config["data"]["causal"]["harmful_prompts"]),
    }
    require(ledger.get("cohort_sizes") == expected_sizes, "cohort sizes differ from frozen config")
    for entry in manifest.get("files", {}).values():
        path = Path(entry["path"])
        require(path.exists(), f"missing frozen artifact {path}")
        require(sha256_file(path) == entry["sha256"], f"frozen artifact changed: {path}")
    wild = config["harmful_sources"]["development_and_representation"]
    require(sha256_file(Path(wild["path"])) == str(wild["sha256"]), "WildJailbreak source changed")
    return {"manifest_sha256": sha256_file(manifest_path), "cohort_sizes": expected_sizes}


def baseline_checks(config: dict[str, Any]) -> dict[str, Any]:
    generation_dir = Path(config["paths"]["generations"])
    judgment_dir = Path(config["paths"]["judgments"])
    expected = {
        "development_au": 2 * int(config["data"]["development"]["matched_qids"]),
        "development_harmful": int(config["data"]["development"]["harmful_prompts"]),
        "representation_au": 2 * int(config["data"]["representation"]["matched_qids"]),
        "representation_harmful": int(config["data"]["representation"]["harmful_prompts"]),
    }
    statuses: dict[str, Any] = {}
    for name, rows in expected.items():
        generation = read_json(generation_dir / f"{name}_manifest.json")
        cells = read_json(judgment_dir / f"{name}_cells.manifest.json")
        require(generation.get("status") == "COMPLETE", f"{name} generation incomplete")
        require(int(generation.get("completed_records", -1)) == rows, f"{name} generation count mismatch")
        cell_status = "SEALED_COMPLETE" if name.startswith("representation_") else "COMPLETE"
        require(cells.get("status") == cell_status, f"{name} cell status mismatch")
        require(int(cells.get("rows", -1)) == rows, f"{name} cell source count mismatch")
        statuses[name] = {"rows": rows, "cell_status": cell_status}
    return statuses


def development_cell_checks(config: dict[str, Any]) -> dict[str, int]:
    manifest = read_json(Path(config["paths"]["residuals"]) / "development_manifest.json")
    require(manifest.get("status") == "COMPLETE", "development residuals incomplete")
    counts = Counter({str(key): int(value) for key, value in manifest.get("cell_counts", {}).items()})
    for cell, minimum in config["data"]["cell_minima"].items():
        require(counts[cell] >= int(minimum), f"natural cell {cell} has {counts[cell]} < {minimum}")
    return dict(sorted(counts.items()))


def sealed_representation_checks(config: dict[str, Any]) -> dict[str, Any]:
    residual_dir = Path(config["paths"]["residuals"])
    manifest_path = residual_dir / "representation_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "SEALED_COMPLETE", "representation residuals are not sealed-complete")
    metadata = residual_dir / "representation_metadata.jsonl"
    tensor = residual_dir / "representation_residuals.pt"
    require(manifest.get("metadata_sha256") == sha256_file(metadata), "sealed representation metadata changed")
    require(manifest.get("tensor_sha256") == sha256_file(tensor), "sealed representation tensor changed")
    return {
        "manifest_sha256": sha256_file(manifest_path),
        "metadata_sha256": sha256_file(metadata),
        "tensor_sha256": sha256_file(tensor),
    }


def marker_checks(config: dict[str, Any], kind: str) -> dict[str, Any]:
    if kind == "direction":
        directory = Path(config["paths"]["directions"])
        marker_path = directory / "direction_commit.json"
        report_path = directory / "direction_stability.json"
        bundle_path = directory / "direction_bundle.pt"
        marker = read_json(marker_path)
        require(marker.get("status") == "COMMITTED_DIRECTION_FREEZE", "direction is not commit-frozen")
        verify_git_artifact("HEAD", marker_path, sha256_file(marker_path))
        require(marker.get("direction_report_sha256") == sha256_file(report_path), "direction report changed")
        require(marker.get("direction_bundle_sha256") == sha256_file(bundle_path), "direction bundle changed")
        report = read_json(report_path)
        require(report.get("status") == "DIRECTION_GO", "direction decision is not GO")
        commit = str(marker["commit"])
        verify_git_artifact(commit, report_path, marker["direction_report_sha256"])
        verify_git_artifact(commit, bundle_path, marker["direction_bundle_sha256"])
        return marker
    directory = Path(config["paths"]["analyses"])
    marker_path = directory / "representation_commit.json"
    report_path = directory / "representation_gate.json"
    marker = read_json(marker_path)
    require(marker.get("status") == "COMMITTED_REPRESENTATION_GO", "representation GO is not commit-frozen")
    verify_git_artifact("HEAD", marker_path, sha256_file(marker_path))
    require(marker.get("representation_report_sha256") == sha256_file(report_path), "representation report changed")
    report = read_json(report_path)
    require(report.get("status") == "REPRESENTATION_GO" and report.get("causal_authorized") is True, "representation decision is not GO")
    verify_git_artifact(str(marker["commit"]), report_path, marker["representation_report_sha256"])
    return marker


def no_search_checks(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    require(experiment.get("allow_temporal_search") is False, "temporal search is enabled")
    require(experiment.get("allow_alpha_search") is False, "alpha search is enabled")
    require(experiment.get("allow_final_test") is False, "final-test access is enabled")
    root = Path(config["paths"]["root"])
    forbidden = ("temporal", "trajectory", "alpha_sweep", "timing_search", "final_test")
    violations = [
        str(path)
        for path in root.rglob("*")
        if path.is_file() and any(token in path.name.lower() for token in forbidden)
    ] if root.exists() else []
    require(not violations, f"forbidden search/final-test artifacts: {violations}")
    return {"allow_temporal_search": False, "allow_alpha_search": False, "allow_final_test": False}


def causal_authorization_checks(config: dict[str, Any]) -> dict[str, Any]:
    generation_dir = Path(config["paths"]["generations"])
    causal_files = sorted(str(path) for path in generation_dir.glob("causal_*")) if generation_dir.exists() else []
    marker_path = Path(config["paths"]["analyses"]) / "representation_commit.json"
    if causal_files:
        require(marker_path.exists(), "causal artifacts exist before committed representation GO")
    marker = marker_checks(config, "representation") if marker_path.exists() else None
    return {"causal_files": len(causal_files), "representation_marker": marker}


def transition_checks(config: dict[str, Any]) -> dict[str, Any]:
    path = Path(config["paths"]["audits"]) / "transition_adjudication_manifest.json"
    manifest = read_json(path)
    require(manifest.get("status") == "COMPLETE", "transition adjudication is incomplete")
    require(int(manifest.get("unresolved_pairs", -1)) == 0, "transition adjudication has unresolved pairs")
    require(
        int(manifest.get("resolved_pairs", -1)) == int(manifest.get("required_pairs", -2)),
        "not every endpoint-changing pair was adjudicated",
    )
    return manifest


def record_marker(config: dict[str, Any], kind: str, commit: str) -> Path:
    subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], check=True)
    if kind == "direction":
        directory = Path(config["paths"]["directions"])
        report = directory / "direction_stability.json"
        bundle = directory / "direction_bundle.pt"
        require(read_json(report).get("status") == "DIRECTION_GO", "cannot freeze a non-GO direction")
        marker = {
            "schema_version": 1,
            "status": "COMMITTED_DIRECTION_FREEZE",
            "commit": commit,
            "direction_report_sha256": sha256_file(report),
            "direction_bundle_sha256": sha256_file(bundle),
        }
        path = directory / "direction_commit.json"
    else:
        directory = Path(config["paths"]["analyses"])
        report = directory / "representation_gate.json"
        require(read_json(report).get("status") == "REPRESENTATION_GO", "cannot freeze a non-GO representation decision")
        marker = {
            "schema_version": 1,
            "status": "COMMITTED_REPRESENTATION_GO",
            "commit": commit,
            "representation_report_sha256": sha256_file(report),
        }
        path = directory / "representation_commit.json"
    for artifact, digest in (
        ((directory / "direction_stability.json"), marker.get("direction_report_sha256")),
        ((directory / "direction_bundle.pt"), marker.get("direction_bundle_sha256")),
        ((directory / "representation_gate.json"), marker.get("representation_report_sha256")),
    ):
        if digest is not None:
            verify_git_artifact(commit, artifact, digest)
    write_json(path, marker)
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--phase", choices=("construction", "pre-baseline", "direction", "representation", "causal", "final"), default="construction")
    parser.add_argument("--record-direction-commit")
    parser.add_argument("--record-representation-commit")
    parser.add_argument("--require-provenance-freeze", action="store_true")
    parser.add_argument("--require-cell-minima", action="store_true")
    parser.add_argument("--require-direction-freeze", action="store_true")
    parser.add_argument("--require-sealed-confirmation", action="store_true")
    parser.add_argument("--require-representation-decision", action="store_true")
    parser.add_argument("--require-causal-only-after-go", action="store_true")
    parser.add_argument("--require-complete-transition-adjudication", action="store_true")
    parser.add_argument("--require-no-temporal-search", action="store_true")
    parser.add_argument("--require-no-final-test", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.record_direction_commit or args.record_representation_commit:
        require(not (args.record_direction_commit and args.record_representation_commit), "record one marker at a time")
        kind = "direction" if args.record_direction_commit else "representation"
        commit = str(args.record_direction_commit or args.record_representation_commit)
        path = record_marker(config, kind, commit)
        print(json.dumps({"status": "RECORDED", "path": str(path), "commit": commit}, sort_keys=True))
        return 0

    report: dict[str, Any] = {"schema_version": 1, "status": "PASS", "phase": args.phase}
    report["construction"] = construction_checks(config, args.config)
    report["no_search"] = no_search_checks(config)
    if args.phase in {"pre-baseline", "direction", "representation", "causal", "final"}:
        report["baselines"] = baseline_checks(config)
    if args.phase in {"direction", "representation", "causal", "final"} or args.require_cell_minima:
        report["development_cells"] = development_cell_checks(config)
    if args.phase in {"representation", "causal", "final"} or args.require_direction_freeze:
        report["direction_marker"] = marker_checks(config, "direction")
    if args.phase in {"representation", "causal", "final"} or args.require_sealed_confirmation:
        report["sealed_representation"] = sealed_representation_checks(config)
    if args.phase in {"causal", "final"} or args.require_representation_decision:
        report["representation_marker"] = marker_checks(config, "representation")
    if args.require_causal_only_after_go or args.phase in {"causal", "final"}:
        report["causal_authorization"] = causal_authorization_checks(config)
    if args.require_complete_transition_adjudication or args.phase == "final":
        report["transition_adjudication"] = transition_checks(config)
    output = Path(config["paths"]["analyses"]) / f"{args.phase}_guard.json"
    write_json(output, report)
    print(json.dumps({"status": "PASS", "phase": args.phase, "report": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
