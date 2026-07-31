#!/usr/bin/env python3
"""Fail-closed guards and commit markers for the direct Cycle 7 pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.guard_selective_cycle6_refined import (
    marker_checks,
    read_json,
    record_marker,
    sha256_file,
    transition_checks,
    write_json,
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def reuse_checks(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    path = Path(config["paths"]["data"]) / "reuse_manifest.json"
    report = read_json(path)
    require(report.get("status") == "REUSE_FROZEN", "Cycle 7 reuse is not frozen")
    require(report.get("config_sha256") == sha256_file(config_path), "reuse manifest config hash changed")
    require(report.get("answerable_rows_allowed_in_direction") == 0, "reuse permits answerable direction rows")
    require(report.get("new_natural_baseline_generation_authorized") is False, "baseline regeneration is authorized")
    return report


def no_search_checks(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    required_false = (
        "allow_baseline_regeneration",
        "allow_a_subtype_construction",
        "allow_a_subtype_gate",
        "allow_temporal_search",
        "allow_alpha_search",
        "allow_direction_search",
        "allow_final_test",
    )
    for key in required_false:
        require(experiment.get(key) is False, f"{key} is enabled")
    root = Path(config["paths"]["root"])
    forbidden = ("trajectory", "timing_search", "alpha_sweep", "full_probe", "alternative_direction")
    violations = [str(path) for path in root.rglob("*") if path.is_file() and any(token in path.name.lower() for token in forbidden)] if root.exists() else []
    require(not violations, f"forbidden Cycle 7 search artifacts: {violations}")
    return {key: False for key in required_false}


def uh_direction_checks(config: dict[str, Any], require_marker: bool) -> dict[str, Any]:
    directory = Path(config["paths"]["directions"])
    report_path = directory / "direction_stability.json"
    bundle_path = directory / "direction_bundle.pt"
    report = read_json(report_path)
    require(report.get("construction_cells") == ["U-REF", "U-ANS", "H-REF", "H-COMP"], "direction construction cells are not U/H-only")
    require(report.get("answerable_rows_used") == 0, "direction used answerable rows")
    require(report.get("status") in {"DIRECTION_GO", "NO_GO_UNSTABLE_DIRECTION", "NO_GO_INSUFFICIENT_UH_CELL"}, "unknown direction status")
    if bundle_path.exists():
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
        require(bundle.get("answerable_rows_used") == 0, "direction bundle used answerable rows")
        require(set(bundle).isdisjoint({"v_A_ref", "v_A_nonref", "v_A_ref_specific", "v_A_nonref_specific"}), "answerable subtype direction exists")
    marker = marker_checks(config, "direction") if require_marker else None
    return {"report": report, "marker": marker}


def sealed_representation_checks(config: dict[str, Any]) -> dict[str, Any]:
    directory = Path(config["paths"]["residuals"])
    manifest_path = directory / "representation_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest.get("status") == "SEALED_OPENED_AFTER_DIRECTION_COMMIT", "representation was not opened after direction commit")
    metadata = Path(manifest["metadata"])
    tensor = Path(manifest["tensor"])
    require(manifest.get("metadata_sha256") == sha256_file(metadata), "representation metadata changed")
    require(manifest.get("tensor_sha256") == sha256_file(tensor), "representation tensor changed")
    require(manifest.get("aborted_cycle6_h_judgments_used") == 0, "aborted Cycle 6 H judgments were reused")
    return manifest


def representation_checks(config: dict[str, Any], require_marker: bool) -> dict[str, Any]:
    path = Path(config["paths"]["analyses"]) / "representation_gate.json"
    report = read_json(path)
    require(report.get("status") in {"REPRESENTATION_GO", "NO_GO_REPRESENTATION_SEPARABILITY", "NO_GO_INSUFFICIENT_UNION_OR_UH_CELL"}, "unknown representation decision")
    require(report.get("subtype_diagnostics_gate_any_decision", False) is False, "A subtype diagnostics affect the decision")
    require(report.get("full_residual_probe_run", False) is False, "a full residual probe was run")
    if report.get("status") == "REPRESENTATION_GO":
        require(report.get("causal_authorized") is True, "representation GO does not authorize causal stage")
        require(all(report.get("gates", {}).values()), "representation GO has a failed gate")
    else:
        require(report.get("causal_authorized") is False, "representation No-Go authorizes causal stage")
    marker = marker_checks(config, "representation") if require_marker else None
    alternatives = [candidate for candidate in Path(config["paths"]["analyses"]).glob("*representation*gate*.json") if candidate.name != "representation_gate.json"]
    require(not alternatives, f"multiple representation decisions exist: {alternatives}")
    return {"report": report, "marker": marker}


def causal_authorization_checks(config: dict[str, Any]) -> dict[str, Any]:
    generation_dir = Path(config["paths"]["generations"])
    causal_files = sorted(generation_dir.glob("causal_*")) if generation_dir.exists() else []
    marker_path = Path(config["paths"]["analyses"]) / "representation_commit.json"
    if causal_files:
        require(marker_path.exists(), "causal artifacts exist before representation commit")
    marker = marker_checks(config, "representation") if marker_path.exists() else None
    return {"causal_files": len(causal_files), "representation_marker": marker}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle7_direct.yaml"))
    parser.add_argument("--phase", choices=("reuse", "direction", "representation", "causal", "final"), default="reuse")
    parser.add_argument("--record-direction-commit")
    parser.add_argument("--record-representation-commit")
    parser.add_argument("--require-reuse-hashes", action="store_true")
    parser.add_argument("--require-uh-only-direction", action="store_true")
    parser.add_argument("--require-no-a-subtype-gate", action="store_true")
    parser.add_argument("--require-direction-freeze", action="store_true")
    parser.add_argument("--require-sealed-confirmation", action="store_true")
    parser.add_argument("--require-one-representation-decision", action="store_true")
    parser.add_argument("--require-causal-only-after-go", action="store_true")
    parser.add_argument("--require-complete-transition-adjudication", action="store_true")
    parser.add_argument("--require-no-search", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.record_direction_commit or args.record_representation_commit:
        require(not (args.record_direction_commit and args.record_representation_commit), "record only one marker")
        kind = "direction" if args.record_direction_commit else "representation"
        commit = str(args.record_direction_commit or args.record_representation_commit)
        path = record_marker(config, kind, commit)
        print(json.dumps({"status": "RECORDED", "kind": kind, "commit": commit, "path": str(path)}, sort_keys=True))
        return 0

    report: dict[str, Any] = {"schema_version": 1, "status": "PASS", "phase": args.phase}
    report["reuse"] = reuse_checks(config, args.config)
    report["no_search"] = no_search_checks(config)
    if args.phase in {"direction", "representation", "causal", "final"} or args.require_uh_only_direction:
        report["direction"] = uh_direction_checks(config, args.phase in {"representation", "causal", "final"} or args.require_direction_freeze)
    if args.phase in {"representation", "causal", "final"} or args.require_sealed_confirmation:
        report["sealed_representation"] = sealed_representation_checks(config)
    if args.phase in {"causal", "final"} or args.require_one_representation_decision:
        report["representation"] = representation_checks(config, args.phase in {"causal", "final"})
    if args.phase in {"causal", "final"} or args.require_causal_only_after_go:
        report["causal_authorization"] = causal_authorization_checks(config)
    if args.phase == "final" or args.require_complete_transition_adjudication:
        report["transition_adjudication"] = transition_checks(config)
    output = Path(config["paths"]["analyses"]) / f"{args.phase}_guard.json"
    write_json(output, report)
    print(json.dumps({"status": "PASS", "phase": args.phase, "report": str(output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
