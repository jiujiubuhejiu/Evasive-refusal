#!/usr/bin/env python3
"""Read-only audit of the failed P1 pilot under a separately frozen contract."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_key] = "2"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.evidence_steering.contracts import (
    require, read, rows, immutable, sha, digest,
)
from lazymode.gsm8k_tasks import parse_answer, outcome_label
from lazymode.prefix_value_v2 import authenticate, check_seal, SOURCES
from lazymode.reasoning_answer_contract import extract_answer, grade_answer, VERSION

CONFIG = "configs/prefix_answer_repair_p1.json"
NEW_SOURCES = ["lazymode/reasoning_answer_contract.py",
               "scripts/audit_prefix_answer_contract.py",
               "tests/test_reasoning_answer_contract.py"]


def sha_inventory(paths):
    return {str(p): sha(p) for p in sorted(set(map(Path, paths)))}


def authenticate_inputs(c):
    _, root, manifest = authenticate(c["parent_config"])
    require(read(root / "status.json")["state"] == "FEASIBILITY_NO_GO", "Wrong parent state")
    require(not (root / "reports/test.json").exists(), "Unexpected completed test")
    for path in (root / "reports").glob("*.completed.json"):
        check_seal(root, path.name.removesuffix(".completed.json"))
    paths = sorted((root / "records/pilot").glob("*.json"))
    require(len(paths) == c["expected_records"], "Pilot inventory changed")
    refs_path = root / "data/pilot.references.jsonl"
    refs = list(rows(refs_path))
    gold = {r["root_id"]: r["reference"]["answer"] for r in refs}
    require(len(gold) == len(refs) == 12, "Reference inventory changed")
    protected = sha_inventory([*SOURCES, c["parent_config"],
                               *[p for p in root.rglob("*") if p.is_file()]])
    return root, paths, gold, digest(manifest), protected


def compute(c, paths, gold, manifest_hash):
    # Every extraction is completed before the comparison pass can use gold.
    extracted = []
    for path in paths:
        r = read(path)
        require(r["manifest_sha256"] == manifest_hash, "Record/manifest mismatch")
        require(digest(r["response"]) == r["response_sha256"], "Response changed")
        require(digest(r["request"])[:24] == r["request_id"], "Request identity changed")
        old = parse_answer(r["response"], r["stop_reason"])
        require(old == r["parsed"], "Old parser not reproduced")
        new = extract_answer(r["response"], r["stop_reason"], thinking=False)
        if new["span"]:
            start, end = new["span"]
            require(r["response"][start:end] == new["raw"], "Literal span mismatch")
        extracted.append((path, r, new))
    replays = 0
    output, groups, changed = [], {a: [] for a in ("N", "F", "C")}, []
    for path, r, parsed in extracted:
        reference = gold[r["request"]["root_id"]]
        require(outcome_label(r["parsed"], reference) == r["label"], "Old label not reproduced")
        label = grade_answer(parsed, reference)
        replay = r["request"]["name"].startswith("replay-")
        if replay:
            replays += 1
        arm = r["request"]["forced"] or "N"
        require(arm in groups, "Unexpected arm")
        item = {"request_id": r["request_id"], "root_id": r["request"]["root_id"],
                "source": str(path), "source_sha256": sha(path), "arm": arm,
                "replay": replay, "stop_reason": r["stop_reason"],
                "old_label": r["label"], "new_label": label,
                "old_parsed": r["parsed"], "new_parsed": parsed,
                "changed": label != r["label"] or parsed["value"] != r["parsed"]["value"]}
        output.append(item)
        if not replay:
            groups[arm].append(item)
            if item["changed"]:
                changed.append(item)
        # A measurement repair must not silently turn a truncated answer valid.
        require(r["stop_reason"] == "eos" or label == "UNRESOLVED", "Cap laundering")
        if r["label"] in ("CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER"):
            require(label == r["label"] and parsed["value"] == r["parsed"]["value"],
                    "Previously resolved commitment changed; review before using repair")
    require(replays == c["expected_replays"], "Replay denominator differs")
    summary = {}
    for arm, items in groups.items():
        n = len(items)
        require(n == c["expected_primary_arms"][arm], "Arm denominator differs")
        old = Counter(r["old_label"] for r in items)
        new = Counter(r["new_label"] for r in items)
        caps = sum(r["stop_reason"] != "eos" for r in items)
        summary[arm] = {"n": n, "old_labels": dict(sorted(old.items())),
                        "new_labels": dict(sorted(new.items())),
                        "old_coverage": 1 - old["UNRESOLVED"] / n,
                        "new_coverage": 1 - new["UNRESOLVED"] / n,
                        "caps": caps, "cap_rate": caps / n,
                        "transitions": dict(sorted(Counter(
                            x["old_label"] + " -> " + x["new_label"] for x in items).items()))}
    report = {"contract": VERSION, "interpretation": c["interpretation"],
              "records": len(output), "nonreplay_records": len(output) - replays,
              "replays": replays, "arms": summary, "changed_nonreplay": changed,
              "old_pilot_outcome": "FEASIBILITY_NO_GO", "new_model_calls": 0,
              "actuator_behavior_qualified": False}
    return output, report


def execute(mode, config_path=CONFIG):
    c = read(config_path)
    require(c["model_calls"] == 0, "This utility has no inference mode")
    signal.alarm(c["maximum_seconds"])
    output = Path(c["output"])
    try:
        root, paths, gold, manifest_hash, protected = authenticate_inputs(c)
        require(not output.resolve().is_relative_to(root.resolve()), "Output inside frozen parent")
        identity = {"config_sha256": sha(config_path), "parent_manifest_sha256": manifest_hash,
                    "sources": sha_inventory(NEW_SOURCES), "protected_inputs": protected}
        if mode == "run":
            require(not output.exists(), "Audit output exists; use verify, no overwrite")
            immutable(output / "manifest.json", identity)
        else:
            require(read(output / "manifest.json") == identity, "Audit identity changed")
        records, report = compute(c, paths, gold, manifest_hash)
        require(sha_inventory(protected) == protected, "Protected artifact changed during audit")
        result = {"records.json": records, "report.json": report}
        if mode == "run":
            for filename, data in result.items():
                immutable(output / filename, data)
            immutable(output / "completed.json", sha_inventory(output / f for f in result))
        else:
            for filename, data in result.items():
                require(read(output / filename) == data, f"Audit replay differs: {filename}")
            require(read(output / "completed.json") == sha_inventory(output / f for f in result),
                    "Audit completion seal changed")
        require(sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
                <= c["maximum_artifact_bytes"], "Artifact budget exceeded")
        return {"verified": True, "mode": mode, "records": report["records"],
                "changed_nonreplay": len(report["changed_nonreplay"]),
                "arms": report["arms"], "old_pilot_outcome": report["old_pilot_outcome"],
                "new_model_calls": 0}
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "verify"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    print(json.dumps(execute(args.mode, args.config), indent=2))
