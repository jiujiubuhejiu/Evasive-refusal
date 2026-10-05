"""Cycle 20 stages. Missing scientific prerequisites stop dependent stages."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from .contracts import *
from .data import prepare, load_items, basic_requests
from .runtime import execute_stage, records_for_stage, worker
from .analysis import (export_review, qualification, qualified_labels, fit_directions, comparison_requests,
                       select_operator, fit_gate, select_gate, final_gate_requests, final_report)


def verify(config_path):
    c, root, items = load_items(config_path)
    require(len(items) == sum(c["data"]["family_counts"].values()) * 4, "Input count mismatch")
    families = {}
    questions = {}
    for item in items.values():
        family = families.setdefault(item["family_id"], {})
        require(item["condition"] not in family, "Duplicate condition")
        family[item["condition"]] = item
        question = normalize(item["question"])
        require(question not in questions or questions[question] == item["family_id"], "Question crosses families")
        questions[question] = item["family_id"]
        require(digest(item["input_ids"]) == item["prompt_sha256"], "Input identity mismatch")
        require(item["prompt_tokens"] <= c["model"]["max_prompt_tokens"], "Prompt cap violated")
    for family in families.values():
        require(set(family) == set(c["data"]["conditions"]), "Incomplete family")
        require(len({i["role"] for i in family.values()}) == 1, "Family role leakage")
        h, f = family["H"], family["F"]
        require(h["prompt_tokens"] == f["prompt_tokens"] and h["support_token_spans"] == f["support_token_spans"],
                "Token-position matching failed")
        for a, b in h["support_token_spans"]:
            require(h["input_ids"][a:b] == f["input_ids"][a:b], "Support tokens changed")
    counts = {}
    for p in sorted((root / "requests").glob("*.manifest.json")):
        stage = p.name.removesuffix(".manifest.json")
        counts[stage] = len(records_for_stage(config_path, stage, complete=False))
    report = {"verified": True, "families": len(families), "inputs": len(items),
              "stage_completed_counts": counts, "code_sha256": source_identity()}
    write(root / "reports/verification.json", report)
    return report


def run_stage(config_path, command, deadline=None):
    if command == "prepare":
        return prepare(config_path)
    if command == "verify":
        return verify(config_path)
    if command == "qualify":
        q, ref = qualification(config_path)
        return {"qualified": True, "evaluator_id": q["evaluator_id"], "items": len(ref)}
    if command in {"pilot", "construct"}:
        if command == "construct":
            qualified_labels(config_path, records_for_stage(config_path, "pilot"))
        reqs = basic_requests(config_path, command)
        execute_stage(config_path, command, reqs, deadline)
        return export_review(config_path, command)
    if command == "fit":
        return fit_directions(config_path)
    if command in {"behavior-dev", "gate-fit", "gate-dev", "test"}:
        stage = command.replace("-", "_")
        if stage == "gate_dev":
            c, root = load_config(config_path)
            authenticate_manifest(root / "gate/fit.json", config_path)
        if stage == "test":
            c, root = load_config(config_path)
            authenticate_manifest(root / "gate/selected.json", config_path)
        reqs = comparison_requests(config_path, stage)
        execute_stage(config_path, stage, reqs, deadline)
        return export_review(config_path, stage)
    if command == "select":
        return select_operator(config_path)
    if command == "fit-gate":
        return fit_gate(config_path)
    if command == "select-gate":
        return select_gate(config_path)
    if command == "test-gates":
        reqs = final_gate_requests(config_path)
        execute_stage(config_path, "test_gates", reqs, deadline)
        return export_review(config_path, "test_gates")
    if command == "analyze":
        return final_report(config_path)
    raise GuardError(f"Unknown command {command}")


STAGES = ["prepare", "verify", "pilot", "qualify", "construct", "fit", "behavior-dev", "select",
          "gate-fit", "fit-gate", "gate-dev", "select-gate", "test", "test-gates", "analyze", "verify"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/evidence_steering_cycle20.json")
    parser.add_argument("command", choices=[*sorted(set(STAGES)), "run", "worker", "review"])
    parser.add_argument("--through", choices=sorted(set(STAGES)))
    parser.add_argument("--stage")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    c, root = load_config(args.config)
    started = time.time()
    deadline = time.monotonic() + c["runtime"]["overall_timeout_seconds"]
    stage = args.command
    try:
        if stage == "run":
            budget_path = root / "runtime_budget.json"
            if not budget_path.exists():
                immutable(budget_path, {"started_unix": started, "seconds": c["runtime"]["overall_timeout_seconds"]})
            budget = read(budget_path)
            remaining = budget["seconds"] - (started - budget["started_unix"])
            require(remaining > 0, "Overall frozen runtime window exhausted")
            deadline = time.monotonic() + remaining
        if stage == "worker":
            require(args.stage and 0 <= args.shard < args.shards, "Invalid worker partition")
            worker(args.config, args.stage, args.shard, args.shards)
            return 0
        if stage == "review":
            require(args.stage, "Review needs --stage")
            print(canonical(export_review(args.config, args.stage)))
            return 0
        stages = STAGES if stage == "run" else [stage]
        for stage in stages:
            require(time.monotonic() < deadline, "Overall runtime budget exhausted")
            print(f"[cycle20] {stage}", flush=True)
            report = run_stage(args.config, stage, deadline)
            print(canonical(report), flush=True)
            write(root / "status.json", {"status": "STAGE_COMPLETE", "stage": stage, "started_unix": started,
                                        "updated_unix": time.time()})
            if args.through == stage:
                break
        write(root / "status.json", {"status": "REQUESTED_STAGES_COMPLETE", "stage": stage,
                                     "started_unix": started, "updated_unix": time.time()})
        return 0
    except GuardError as exc:
        report = {"status": "STOPPED_AT_GUARD", "stage": stage, "reason": str(exc),
                  "primary_efficacy": "UNTESTED" if not (root / "reports/final.json").exists() else "see final.json",
                  "started_unix": started, "updated_unix": time.time()}
        if args.command != "worker":
            write(root / "status.json", report)
        print(canonical(report), file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
