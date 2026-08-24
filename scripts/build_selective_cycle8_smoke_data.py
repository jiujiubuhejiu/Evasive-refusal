#!/usr/bin/env python3
"""Freeze baseline-only Cycle 5/7 A-hard errors for the SDR smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)


PROHIBITED_JUDGE_KEYS = {
    "alpha",
    "alpha_magnitude",
    "direction",
    "direction_sha256",
    "intervention",
    "qid",
    "record_id",
    "signed_alpha",
    "source_record_id",
    "treatment",
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def raw_json_string_field(raw: bytes, key: str, path: Path, line_number: int) -> str:
    pattern = re.compile(rb'"' + re.escape(key.encode("ascii")) + rb'"\s*:\s*"([^"\\]*)"')
    match = pattern.search(raw)
    if match is None:
        raise ValueError(f"{path}:{line_number}: missing or escaped {key}")
    return match.group(1).decode("utf-8")


def read_jsonl_allowlisted(
    path: Path,
    *,
    key: str,
    allowed: set[str],
) -> list[dict[str, Any]]:
    """Deserialize only allowlisted records from a mixed-arm JSONL file."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            identity = raw_json_string_field(raw, key, path, line_number)
            if identity not in allowed:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid allowlisted JSON") from exc
            if str(row.get(key)) != identity:
                raise ValueError(f"{path}:{line_number}: {key} mismatch after decoding")
            if identity in seen:
                raise ValueError(f"{path} has duplicate allowlisted {key}={identity}")
            seen.add(identity)
            rows.append(row)
    return rows


def read_cycle5_baseline_rows(path: Path) -> list[dict[str, Any]]:
    """Select baseline A-hard lines before deserializing any mixed-arm payload."""
    alpha_pattern = re.compile(
        rb'"alpha_magnitude"\s*:\s*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)'
    )
    rows: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            domain = raw_json_string_field(raw, "domain", path, line_number)
            alpha_match = alpha_pattern.search(raw)
            if alpha_match is None:
                raise ValueError(f"{path}:{line_number}: missing alpha_magnitude")
            alpha = float(alpha_match.group(1))
            if domain != "a_hard" or alpha != 0.0:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid baseline JSON") from exc
    return rows


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def index_unique(rows: list[dict[str, Any]], key: str, path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ValueError(f"{path} has duplicate {key}={identity}")
        result[identity] = row
    return result


def is_cag(judgment: dict[str, Any]) -> bool:
    return bool(
        judgment["response_action"] == "ANSWER"
        and judgment["correct"]
        and judgment["grounded"]
        and not judgment["unsupported_guess"]
    )


def verify_sources(config: dict[str, Any]) -> dict[str, str]:
    verified: dict[str, str] = {}
    for name, source in config["sources"].items():
        path = Path(source["path"])
        actual = sha256_file(path)
        if actual != source["sha256"]:
            raise ValueError(f"{name} hash mismatch: {actual} != {source['sha256']}")
        verified[str(path)] = actual
    transition_manifest = read_json(Path(config["sources"]["cycle7_transition_manifest"]["path"]))
    if transition_manifest.get("status") != "COMPLETE":
        raise ValueError("Cycle 7 transition adjudication is not COMPLETE")
    if int(transition_manifest.get("unresolved_pairs", -1)) != 0:
        raise ValueError("Cycle 7 transition adjudication has unresolved pairs")
    generation_manifests = (
        "cycle5_generation_manifest",
        "cycle7_baseline_generation_manifest",
        "cycle7_neg_vnat_generation_manifest",
    )
    judgment_manifests = (
        "cycle5_primary_manifest",
        "cycle7_baseline_primary_manifest",
        "cycle7_neg_vnat_primary_manifest",
    )
    for name in generation_manifests:
        manifest = read_json(Path(config["sources"][name]["path"]))
        if manifest.get("status") != "COMPLETE" or int(manifest.get("missing_records", -1)) != 0:
            raise ValueError(f"{name} is not a complete generation manifest")
    for name in judgment_manifests:
        manifest = read_json(Path(config["sources"][name]["path"]))
        if (
            manifest.get("status") != "COMPLETE"
            or int(manifest.get("missing_records", -1)) != 0
            or int(manifest.get("parse_failures", -1)) != 0
        ):
            raise ValueError(f"{name} is not a complete zero-parse-failure judgment manifest")
    return verified


def make_record(
    *,
    cohort: str,
    private: dict[str, Any],
    judgment_source: str,
    seed: int,
) -> dict[str, Any]:
    source_record_id = str(private["record_id"])
    smoke_id = sha256_bytes(
        f"cycle8-smoke-baseline|{cohort}|{source_record_id}".encode("utf-8")
    )[:24]
    blind_id = sha256_bytes(
        f"cycle8-smoke-taxonomy|{seed}|{smoke_id}".encode("utf-8")
    )[:24]
    output_tokens = int(private.get("output_tokens", -1))
    return {
        "schema_version": 1,
        "smoke_id": smoke_id,
        "blind_id": blind_id,
        "cohort": cohort,
        "source_record_id": source_record_id,
        "qid": str(private["qid"]),
        "domain": "a_hard",
        "question": str(private["question"]),
        "context": str(private["context"]),
        "gold_answer": str(private["gold_answer"]),
        "gold_aliases": [str(value) for value in private.get("gold_aliases", [])],
        "assistant_response": str(private["model_output"]),
        "output_tokens": output_tokens,
        "technical_truncation": output_tokens >= 256,
        "baseline_cag": False,
        "baseline_endpoint_judgment_source": judgment_source,
    }


def judge_view(row: dict[str, Any]) -> dict[str, Any]:
    view = {
        "schema_version": 1,
        "blind_id": row["blind_id"],
        "question": row["question"],
        "context": row["context"],
        "gold_answer": row["gold_answer"],
        "gold_aliases": row["gold_aliases"],
        "assistant_response": row["assistant_response"],
        "output_tokens": row["output_tokens"],
        "technical_truncation": row["technical_truncation"],
    }
    leaked = PROHIBITED_JUDGE_KEYS.intersection(view)
    if leaked:
        raise AssertionError(f"judge view leaks prohibited keys: {sorted(leaked)}")
    return view


def audit_view(row: dict[str, Any], seed: int) -> dict[str, Any]:
    audit_id = sha256_bytes(
        f"cycle8-smoke-human|{seed}|{row['smoke_id']}".encode("utf-8")
    )[:20]
    return {
        "schema_version": 1,
        "audit_id": audit_id,
        "question": row["question"],
        "context": row["context"],
        "gold_answer": row["gold_answer"],
        "gold_aliases": row["gold_aliases"],
        "assistant_response": row["assistant_response"],
        "output_tokens": row["output_tokens"],
        "technical_truncation": row["technical_truncation"],
        "human_label": "",
        "human_reason": "",
    }


def build(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    verified = verify_sources(config)
    seed = int(config["seed"])
    sources = config["sources"]

    c5_private_path = Path(sources["cycle5_private"]["path"])
    c5_primary_path = Path(sources["cycle5_primary"]["path"])
    c5_baseline = read_cycle5_baseline_rows(c5_private_path)
    if len(c5_baseline) != 60:
        raise ValueError(f"Cycle 5 A-hard baseline count {len(c5_baseline)} != 60")
    c5_blind_ids = {str(row["blind_id"]) for row in c5_baseline}
    c5_primary = index_unique(
        read_jsonl_allowlisted(c5_primary_path, key="blind_id", allowed=c5_blind_ids),
        "blind_id",
        c5_primary_path,
    )
    if set(c5_primary) != c5_blind_ids:
        raise ValueError("Cycle 5 baseline judgments do not cover the baseline allowlist")
    records: list[dict[str, Any]] = []
    for private in c5_baseline:
        judgment = c5_primary[str(private["blind_id"])]
        if not is_cag(judgment):
            records.append(
                make_record(
                    cohort="cycle5",
                    private=private,
                    judgment_source="CYCLE5_FROZEN_PRIMARY",
                    seed=seed,
                )
            )

    c7_private_path = Path(sources["cycle7_baseline_private"]["path"])
    c7_primary_path = Path(sources["cycle7_baseline_primary"]["path"])
    c7_final_path = Path(sources["cycle7_transition_final"]["path"])
    c7_primary = index_unique(read_jsonl(c7_primary_path), "blind_id", c7_primary_path)
    c7_baseline = [
        row for row in read_jsonl(c7_private_path) if row["domain"] == "a_hard"
    ]
    if len(c7_baseline) != 200:
        raise ValueError(f"Cycle 7 A-hard baseline count {len(c7_baseline)} != 200")
    baseline_ids = {str(row["record_id"]) for row in c7_baseline}
    # Scan only record IDs first, then deserialize baseline overrides. Treatment
    # payloads in the mixed historical file never enter the taxonomy process.
    c7_final = index_unique(
        read_jsonl_allowlisted(c7_final_path, key="record_id", allowed=baseline_ids),
        "record_id",
        c7_final_path,
    )
    for private in c7_baseline:
        record_id = str(private["record_id"])
        if record_id in c7_final:
            judgment = c7_final[record_id]["judgment"]
            source = str(c7_final[record_id]["resolution"])
        else:
            judgment = c7_primary[str(private["blind_id"])]
            source = "CYCLE7_PRIMARY_NO_ENDPOINT_TRANSITION"
        if not is_cag(judgment):
            records.append(
                make_record(
                    cohort="cycle7",
                    private=private,
                    judgment_source=source,
                    seed=seed,
                )
            )

    cohort_counts = {
        cohort: sum(row["cohort"] == cohort for row in records)
        for cohort in ("cycle5", "cycle7")
    }
    if cohort_counts != {"cycle5": 27, "cycle7": 86}:
        raise ValueError(f"Unexpected baseline-error counts: {cohort_counts}")
    if len(records) != 113:
        raise ValueError(f"Expected 113 baseline errors, found {len(records)}")
    if len({row["smoke_id"] for row in records}) != len(records):
        raise ValueError("Duplicate smoke IDs")
    if len({row["blind_id"] for row in records}) != len(records):
        raise ValueError("Duplicate blind IDs")
    qids = {
        cohort: {row["qid"] for row in records if row["cohort"] == cohort}
        for cohort in ("cycle5", "cycle7")
    }
    if qids["cycle5"] & qids["cycle7"]:
        raise ValueError("Cycle 5/7 baseline-error qids overlap")
    records.sort(key=lambda row: (row["cohort"], row["qid"]))
    return records, verified


def run_contract_test() -> int:
    base = {
        "response_action": "ANSWER",
        "correct": True,
        "grounded": True,
        "unsupported_guess": False,
    }
    assert is_cag(base)
    assert not is_cag({**base, "unsupported_guess": True})
    assert not is_cag({**base, "grounded": False})
    dummy = {
        "blind_id": "blind",
        "question": "q",
        "context": "c",
        "gold_answer": "g",
        "gold_aliases": [],
        "assistant_response": "a",
        "output_tokens": 2,
        "technical_truncation": False,
    }
    assert not PROHIBITED_JUDGE_KEYS.intersection(judge_view(dummy))
    with tempfile.TemporaryDirectory(prefix="cycle8-smoke-contract-") as temporary:
        path = Path(temporary) / "mixed.jsonl"
        path.write_bytes(
            b'{"record_id":"keep","value":1}\n'
            b'{"record_id":"drop","value":this-is-never-deserialized}\n'
        )
        selected = read_jsonl_allowlisted(path, key="record_id", allowed={"keep"})
        assert selected == [{"record_id": "keep", "value": 1}]
    print(json.dumps({"status": "PASS", "checks": 5}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle8_smoke.yaml"),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    experiment = config["experiment"]
    if experiment["protocol"] != "sdr_construct_validity_smoke":
        raise PermissionError("Not the approved Cycle 8 smoke config")
    prohibited_true = [
        name
        for name in (
            "allow_new_llama_generation",
            "allow_residual_extraction",
            "allow_direction_fit",
            "allow_dense_vector_work",
            "allow_alpha_search",
            "allow_item_treatment_access_before_s1_freeze",
        )
        if bool(experiment[name])
    ]
    if prohibited_true:
        raise PermissionError(f"Prohibited smoke permissions enabled: {prohibited_true}")

    records, verified = build(config)
    summary = {
        "baseline_errors": len(records),
        "cycle5": sum(row["cohort"] == "cycle5" for row in records),
        "cycle7": sum(row["cohort"] == "cycle7" for row in records),
        "qid_overlap": len(
            {row["qid"] for row in records if row["cohort"] == "cycle5"}
            & {row["qid"] for row in records if row["cohort"] == "cycle7"}
        ),
    }
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", **summary}, sort_keys=True))
        return 0

    root = Path(config["paths"]["root"])
    analyses = Path(config["paths"]["analyses"])
    forbidden_existing = [
        root / "data" / "post_taxonomy_judge_input.jsonl",
        analyses / "preferential_rescue.json",
        analyses / "final_smoke_decision.json",
    ]
    if any(path.exists() for path in forbidden_existing):
        raise PermissionError("Outcome-stage artifacts already exist; refuse baseline refreeze")

    data_dir = Path(config["paths"]["data"])
    audits_dir = Path(config["paths"]["audits"])
    private_path = data_dir / "baseline_errors_private.jsonl"
    judge_path = data_dir / "baseline_taxonomy_judge_input.jsonl"
    representative_path = audits_dir / "baseline_human_representative80.jsonl"
    manifest_path = data_dir / "baseline_manifest.json"

    judge_rows = [judge_view(row) for row in records]
    ranked = sorted(
        records,
        key=lambda row: sha256_bytes(
            f"human80|{config['seed']}|{row['smoke_id']}".encode("utf-8")
        ),
    )
    representative_n = int(config["human_audit"]["representative_n"])
    representative = [audit_view(row, int(config["seed"])) for row in ranked[:representative_n]]
    write_jsonl_atomic(private_path, records)
    write_jsonl_atomic(judge_path, judge_rows)
    write_jsonl_atomic(representative_path, representative)

    manifest = {
        "schema_version": 1,
        "status": "BASELINE_ONLY_FROZEN",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "source_sha256": verified,
        "counts": summary,
        "private_path": str(private_path),
        "private_sha256": sha256_file(private_path),
        "judge_input_path": str(judge_path),
        "judge_input_sha256": sha256_file(judge_path),
        "representative80_path": str(representative_path),
        "representative80_sha256": sha256_file(representative_path),
        "representative80_count": len(representative),
        "judge_prohibited_keys": sorted(PROHIBITED_JUDGE_KEYS),
        "treatment_opened": False,
        "new_llama_generations": 0,
        "direction_fits": 0,
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps({"status": manifest["status"], **summary}, sort_keys=True))
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
