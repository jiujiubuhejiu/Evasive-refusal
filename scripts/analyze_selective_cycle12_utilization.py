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
        utilization_gate = Path(config["paths"]["utilization"]) / "step2_gate.json"
        if not utilization_gate.exists():
            result = {
                "cycle": 12,
                "hypothesis": "H16",
                "primary_decision": "PENDING_STEP1_OR_STEP2",
                "evaluated": False,
            }
        else:
            result = read_json(utilization_gate)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
