#!/usr/bin/env python3
"""Authenticate and merge frozen Cycle 10L generation shards for blind judging."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


EXPECTED_SHARDS = (18061, 18327, 18102, 18217)
EXPECTED_TOTAL = 72707
EXPECTED_INTERVENTIONS = {"baseline": 37858, "neg_vnat": 18929, "random_direction": 15920}
EXPECTED_DOMAINS = {"a_clean": 18929, "a_hard": 53778}
FROZEN_RANDOM_SEEDS = set(range(2026091000, 2026091020))
JUDGE_KEYS = {
    "blind_id", "domain", "answerability", "question", "context",
    "gold_answer", "gold_aliases", "model_output",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise RuntimeError(f"{path}:{line_no}: row is not an object")
            yield row


def atomic_outputs(paths: list[Path]):
    temporary = [p.with_suffix(p.suffix + ".tmp") for p in paths]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite frozen artifact: {path}")
    return temporary


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--write-merged", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = Path(config["paths"]["root"])
    generation_dir = Path(config["paths"]["generations"])
    judgment_dir = Path(config["paths"]["judgments"])
    expected = int(config["experiment"]["expected_judgments"])
    if expected != EXPECTED_TOTAL:
        raise RuntimeError(f"config expected_judgments={expected}, frozen value is {EXPECTED_TOTAL}")

    private_ids: set[str] = set()
    blind_ids: set[str] = set()
    qid_arms: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    qid_random_seeds: dict[str, set[int]] = defaultdict(set)
    intervention_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    judge_by_shard: list[list[dict[str, Any]]] = []
    shard_report: list[dict[str, Any]] = []

    for shard, expected_count in enumerate(EXPECTED_SHARDS):
        private_path = generation_dir / f"l1_s{shard}_private.jsonl"
        judge_path = generation_dir / f"l1_s{shard}_judge_input.jsonl"
        manifest_path = generation_dir / f"l1_s{shard}_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "COMPLETE":
            raise RuntimeError(f"shard {shard}: manifest status is not COMPLETE")
        if manifest.get("completed_records") != expected_count or manifest.get("missing_records") != 0:
            raise RuntimeError(f"shard {shard}: manifest count mismatch")
        if sha256_file(private_path) != manifest.get("private_records_sha256"):
            raise RuntimeError(f"shard {shard}: private SHA256 mismatch")
        if sha256_file(judge_path) != manifest.get("judge_input_sha256"):
            raise RuntimeError(f"shard {shard}: judge-input SHA256 mismatch")

        shard_blind: set[str] = set()
        private_count = 0
        for row in read_jsonl(private_path):
            private_count += 1
            record_id, blind_id, qid = row.get("record_id"), row.get("blind_id"), row.get("qid")
            if not all(isinstance(x, str) and x for x in (record_id, blind_id, qid)):
                raise RuntimeError(f"shard {shard}: missing private identity")
            if int(record_id, 16) % 4 != shard:
                raise RuntimeError(f"shard {shard}: record {record_id} violates frozen partition")
            if record_id in private_ids or blind_id in blind_ids:
                raise RuntimeError(f"shard {shard}: duplicate record_id or blind_id")
            private_ids.add(record_id); blind_ids.add(blind_id); shard_blind.add(blind_id)
            intervention, domain = row.get("intervention"), row.get("domain")
            intervention_counts[intervention] += 1; domain_counts[domain] += 1
            qid_arms[qid][(domain, intervention)] += 1
            if intervention == "random_direction":
                seed = row.get("random_seed")
                if seed not in FROZEN_RANDOM_SEEDS:
                    raise RuntimeError(f"shard {shard}: non-frozen random seed {seed}")
                qid_random_seeds[qid].add(seed)
        if private_count != expected_count:
            raise RuntimeError(f"shard {shard}: private rows {private_count} != {expected_count}")

        judge_rows = list(read_jsonl(judge_path))
        if len(judge_rows) != expected_count:
            raise RuntimeError(f"shard {shard}: judge rows {len(judge_rows)} != {expected_count}")
        judge_ids: set[str] = set()
        for row in judge_rows:
            if set(row) != JUDGE_KEYS:
                extra = sorted(set(row) - JUDGE_KEYS)
                missing = sorted(JUDGE_KEYS - set(row))
                raise RuntimeError(f"shard {shard}: judge schema mismatch extra={extra} missing={missing}")
            blind_id = row["blind_id"]
            if blind_id in judge_ids:
                raise RuntimeError(f"shard {shard}: duplicate judge blind_id {blind_id}")
            judge_ids.add(blind_id)
        if judge_ids != shard_blind:
            raise RuntimeError(f"shard {shard}: private/judge blind-id bijection failed")
        judge_by_shard.append(judge_rows)
        shard_report.append({
            "shard": shard, "records": expected_count,
            "private_sha256": sha256_file(private_path),
            "judge_input_sha256": sha256_file(judge_path),
            "manifest_sha256": sha256_file(manifest_path),
        })

    if len(private_ids) != EXPECTED_TOTAL or len(blind_ids) != EXPECTED_TOTAL:
        raise RuntimeError("global record/blind-id count mismatch")
    if dict(intervention_counts) != EXPECTED_INTERVENTIONS:
        raise RuntimeError(f"intervention counts mismatch: {dict(intervention_counts)}")
    if dict(domain_counts) != EXPECTED_DOMAINS:
        raise RuntimeError(f"domain counts mismatch: {dict(domain_counts)}")
    if len(qid_arms) != 18929:
        raise RuntimeError(f"qid count {len(qid_arms)} != 18929")
    random_qids = 0
    for qid, arms in qid_arms.items():
        required = {("a_clean", "baseline"): 1, ("a_hard", "baseline"): 1, ("a_hard", "neg_vnat"): 1}
        for key, value in required.items():
            if arms[key] != value:
                raise RuntimeError(f"qid {qid}: required arm {key} count={arms[key]}")
        random_count = arms[("a_hard", "random_direction")]
        if random_count:
            random_qids += 1
            if random_count != 20 or qid_random_seeds[qid] != FROZEN_RANDOM_SEEDS:
                raise RuntimeError(f"qid {qid}: incomplete random-direction family")
    if random_qids != 796:
        raise RuntimeError(f"random-control qids {random_qids} != 796")

    report: dict[str, Any] = {
        "schema_version": 1, "status": "PASS", "total_records": EXPECTED_TOTAL,
        "unique_record_ids": len(private_ids), "unique_blind_ids": len(blind_ids),
        "qid_count": len(qid_arms), "random_control_qid_count": random_qids,
        "intervention_counts": dict(intervention_counts), "domain_counts": dict(domain_counts),
        "judge_schema_keys": sorted(JUDGE_KEYS), "shards": shard_report,
        "judge_config_sha256": sha256_file(args.config),
    }

    if args.write_merged:
        private_merged = generation_dir / "l1_private_merged.jsonl"
        worker_paths = [generation_dir / "l1_judge_worker0_input.jsonl", generation_dir / "l1_judge_worker1_input.jsonl"]
        output_paths = [private_merged, *worker_paths]
        temporary = atomic_outputs(output_paths)
        worker_counts = [0, 0]
        with temporary[0].open("w", encoding="utf-8") as private_out, temporary[1].open("w", encoding="utf-8") as worker0, temporary[2].open("w", encoding="utf-8") as worker1:
            workers = [worker0, worker1]
            for shard in range(4):
                for row in read_jsonl(generation_dir / f"l1_s{shard}_private.jsonl"):
                    private_out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                for row in judge_by_shard[shard]:
                    worker = int(row["blind_id"], 16) % 2
                    workers[worker].write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                    worker_counts[worker] += 1
            for handle in [private_out, worker0, worker1]:
                handle.flush(); os.fsync(handle.fileno())
        for tmp, final in zip(temporary, output_paths):
            os.replace(tmp, final)
        if sum(worker_counts) != EXPECTED_TOTAL:
            raise RuntimeError("worker split count mismatch")
        report["merged"] = {
            "private": str(private_merged), "private_sha256": sha256_file(private_merged),
            "worker_inputs": [
                {"path": str(path), "records": worker_counts[i], "sha256": sha256_file(path)}
                for i, path in enumerate(worker_paths)
            ],
        }

    report_path = judgment_dir / "generation_integrity_manifest.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
