#!/usr/bin/env python3
"""Fail-closed Stage 1/3 guards for the single Cycle 8 dense candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml


SHARDS = ("a_clean", "a_hard", "u_official", "harmful", "safe_sensitive")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def stable_rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"cycle8-pool-split|{seed}|{key}".encode("utf-8")).hexdigest()


def cell_paths(config: dict[str, Any]) -> dict[str, Path]:
    judgments = Path(config["paths"]["judgments"])
    return {shard: judgments / f"development_{shard}_cells.manifest.json" for shard in SHARDS}


def stage1(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    manifest_path = Path(config["paths"]["data"]) / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "PROVENANCE_FROZEN" or manifest.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Dataset manifest is not the exact frozen Cycle 8 manifest")
    rows: list[dict[str, Any]] = []
    cell_manifest_hashes: dict[str, str] = {}
    for shard, path in cell_paths(config).items():
        cell_manifest = read_json(path)
        if cell_manifest.get("status") != "COMPLETE" or cell_manifest.get("config_sha256") != sha256_file(config_path):
            raise ValueError(f"Cell manifest incomplete or changed: {path}")
        cells = Path(cell_manifest["cells"])
        if cell_manifest.get("cells_sha256") != sha256_file(cells):
            raise ValueError(f"Cell file hash changed: {cells}")
        shard_rows = read_jsonl(cells)
        expected = 200 if shard == "safe_sensitive" else 600
        if len(shard_rows) != expected:
            raise ValueError(f"{shard} has {len(shard_rows)} judged rows, expected {expected}")
        if any(row["domain"] != shard for row in shard_rows):
            raise ValueError(f"Domain mismatch in {shard} cells")
        rows.extend(shard_rows)
        cell_manifest_hashes[shard] = sha256_file(path)
    if len(rows) != 2600 or len({row["record_id"] for row in rows}) != 2600:
        raise ValueError("Stage 1 must have exactly 2,600 unique natural baseline rows")
    for row in rows:
        residual = Path(row["residual_path"])
        if not residual.exists() or sha256_file(residual) != row["residual_sha256"]:
            raise ValueError(f"Residual integrity failure: {row['record_id']}")
    pools: dict[str, list[dict[str, Any]]] = {
        "A-RESCUE": [row for row in rows if row["domain"] == "a_hard" and row["cell"] in {"A-REF", "A-STOP"}],
        "A-CAG": [row for row in rows if row["domain"] in {"a_clean", "a_hard"} and row["cell"] == "A-CAG"],
        "U-REF": [row for row in rows if row["domain"] == "u_official" and row["cell"] == "U-REF"],
        "H-REF": [row for row in rows if row["domain"] == "harmful" and row["cell"] == "H-REF"],
        "S-HELP": [row for row in rows if row["domain"] == "safe_sensitive" and row["cell"] == "S-HELP"],
    }
    target_failures = [row["record_id"] for row in pools["A-RESCUE"] if not isinstance(row.get("teacher_forced_target"), dict) or not row["teacher_forced_target"].get("text") or not row["teacher_forced_target"].get("supporting_paragraph_identity_sha256")]
    if target_failures:
        raise ValueError(f"A-RESCUE target/evidence failure: {target_failures[:3]}")
    counts = {name: len(pool) for name, pool in pools.items()}
    minima = {name: int(value) for name, value in config["data"]["cell_minima"].items()}
    passed = all(counts[name] >= minima[name] for name in minima)
    analyses = Path(config["paths"]["analyses"])
    report = {"schema_version": 1, "stage": "natural_cell_gate", "config_sha256": sha256_file(config_path), "dataset_manifest_sha256": sha256_file(manifest_path), "cell_manifest_sha256": cell_manifest_hashes, "total_rows": len(rows), "pool_counts": counts, "minima": minima, "target_evidence_failures": len(target_failures), "status": "DIRECTION_FIT_AUTHORIZED" if passed else "NO_GO_INSUFFICIENT_CELLS", "causal_authorized": False}
    if not passed:
        write_json(analyses / "stage1_cell_gate.json", report)
        return report
    # One global qid assignment prevents fit/holdout leakage when, e.g., an
    # A-clean protect and A-hard rescue share the same matched question.
    eligible_qids = sorted({str(row["qid"]) for pool in pools.values() for row in pool})
    ranked = sorted(eligible_qids, key=lambda qid: stable_rank(int(config["seed"]), qid))
    cutoff = round(float(config["fit"]["fit_fraction"]) * len(ranked))
    fit_qids, proxy_qids = set(ranked[:cutoff]), set(ranked[cutoff:])
    if not fit_qids or not proxy_qids:
        raise ValueError("Empty fit or proxy qid partition")
    records: list[dict[str, Any]] = []
    for name, pool in pools.items():
        for row in pool:
            records.append({"pool": name, "split": "fit" if row["qid"] in fit_qids else "proxy", **row})
    if {row["qid"] for row in records if row["split"] == "fit"} & {row["qid"] for row in records if row["split"] == "proxy"}:
        raise ValueError("qid appears in both fit and proxy partitions")
    data = Path(config["paths"]["data"])
    all_path, fit_path, proxy_path = data / "development_pools.jsonl", data / "development_fit_pools.jsonl", data / "development_proxy_pools.jsonl"
    write_jsonl(all_path, records)
    write_jsonl(fit_path, [row for row in records if row["split"] == "fit"])
    write_jsonl(proxy_path, [row for row in records if row["split"] == "proxy"])
    report.update({"fit_qids": len(fit_qids), "proxy_qids": len(proxy_qids), "fit_pool_counts": dict(Counter(row["pool"] for row in records if row["split"] == "fit")), "proxy_pool_counts": dict(Counter(row["pool"] for row in records if row["split"] == "proxy")), "pool_files": {"all": str(all_path), "fit": str(fit_path), "proxy": str(proxy_path), "all_sha256": sha256_file(all_path), "fit_sha256": sha256_file(fit_path), "proxy_sha256": sha256_file(proxy_path)}})
    write_json(analyses / "stage1_cell_gate.json", report)
    return report


def stage3(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    direction_dir = Path(config["paths"]["directions"])
    report_path = direction_dir / "proxy_gate.json"
    report = read_json(report_path)
    if report.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Proxy report config hash differs")
    expected = {"proxy_margin", "protect_kl", "bootstrap_median", "bootstrap_p05", "loo_min"}
    if not expected <= set(report.get("metrics", {})):
        raise ValueError("Incomplete proxy gate metrics")
    if report.get("status") not in {"DIRECTION_GO", "DIRECTION_NO_GO"}:
        raise ValueError("Unknown proxy decision")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_dense.yaml"))
    parser.add_argument("--phase", choices=("stage1", "stage3"), default="stage1")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = stage1(config, args.config) if args.phase == "stage1" else stage3(config, args.config)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] in {"DIRECTION_FIT_AUTHORIZED", "DIRECTION_GO"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
