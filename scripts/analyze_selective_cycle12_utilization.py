#!/usr/bin/env python3
"""Cycle 12 verify entrypoint; never opens an outcome after a failed predecessor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.cycle12_routing_common import CONFIG_DEFAULT, load_config, read_json, sha256_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG_DEFAULT)
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    if not args.print_primary:
        parser.error("--print-primary is required")
    config = load_config(args.config)
    gate_path = Path(config["paths"]["data"]) / "preparation_gate.json"
    gate = read_json(gate_path)
    if gate.get("config_sha256") != sha256_file(args.config):
        raise PermissionError("Preparation gate/config hash mismatch")
    status = str(gate["status"])
    if status.startswith("H16_NOT_EVALUATED"):
        result = {
            "cycle": 12,
            "hypothesis": "H16",
            "primary_decision": status,
            "evaluated": False,
            "failed_qids": int(gate.get("failed_qids", 0)),
            "next_stage": None,
            "reason": str(gate.get("message", "")),
        }
    else:
        step1_gate_path = Path(config["paths"]["sanity"]) / "step1_gate.json"
        if not step1_gate_path.exists():
            result = {
                "cycle": 12,
                "hypothesis": "H16",
                "primary_decision": "PENDING_STEP1",
                "evaluated": False,
            }
        else:
            step1_gate = read_json(step1_gate_path)
            if step1_gate.get("config_sha256") != sha256_file(args.config):
                raise PermissionError("Step 1 gate/config hash mismatch")
            report_path = Path(str(step1_gate["step1_report"]))
            if step1_gate.get("step1_report_sha256") != sha256_file(report_path):
                raise PermissionError("Step 1 gate/report hash mismatch")
            report = read_json(report_path)
            step1_status = str(step1_gate["status"])
            if report.get("status") != step1_status:
                raise PermissionError("Step 1 gate/report status mismatch")
            if step1_status.startswith("H16_NOT_EVALUATED"):
                result = {
                    "cycle": 12,
                    "hypothesis": "H16",
                    "primary_decision": step1_status,
                    "evaluated": False,
                    "completed_qids": int(report["completed_qids"]),
                    "failed_checks": list(report["failed_checks"]),
                    "maxima": dict(report["maxima"]),
                    "next_stage": None,
                }
            elif step1_status != "CYCLE12_STEP1_PASS":
                raise ValueError(f"Unexpected Step 1 status {step1_status}")
            else:
                localization_gate_path = (
                    Path(config["paths"]["localization"])
                    / "localization_gate.json"
                )
                if not localization_gate_path.exists():
                    input_manifest_path = (
                        Path(config["paths"]["localization"])
                        / "localization_input_manifest.json"
                    )
                    result = {
                        "cycle": 12,
                        "hypothesis": "H16",
                        "primary_decision": "PENDING_LAYER_LOCALIZATION",
                        "evaluated": False,
                        "localization_input_prepared": input_manifest_path.exists(),
                    }
                    print(
                        json.dumps(
                            result, ensure_ascii=False, sort_keys=True, indent=2
                        )
                    )
                    return 0
                localization_gate = read_json(localization_gate_path)
                if (
                    localization_gate.get("status")
                    != "CYCLE12_LAYER_LOCALIZATION_PASS"
                    or localization_gate.get("config_sha256")
                    != sha256_file(args.config)
                    or localization_gate.get("step1_gate_sha256")
                    != sha256_file(step1_gate_path)
                ):
                    raise PermissionError("Localization gate contract changed")
                localization_report_path = Path(
                    str(localization_gate["localization_report"])
                )
                if localization_gate.get(
                    "localization_report_sha256"
                ) != sha256_file(localization_report_path):
                    raise PermissionError("Localization gate/report hash mismatch")
                utilization_gate = (
                    Path(config["paths"]["utilization"]) / "step2_gate.json"
                )
                if not utilization_gate.exists():
                    result = {
                        "cycle": 12,
                        "hypothesis": "H16",
                        "primary_decision": "PENDING_STEP2",
                        "evaluated": False,
                        "selected_center_layer": int(
                            localization_gate["selected_center_layer"]
                        ),
                        "selected_region": list(
                            localization_gate["selected_region"]
                        ),
                    }
                else:
                    result = read_json(utilization_gate)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
