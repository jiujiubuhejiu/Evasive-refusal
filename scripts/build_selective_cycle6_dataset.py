#!/usr/bin/env python3
"""Construct and verifier-freeze the fresh Cycle 6 validation cohort.

Construction is CPU-only. It reuses the audited MuSiQue matching primitives
from Cycle 5, excludes prior identities, performs the frozen-tokenizer length
audit, and writes 160 candidates for two-model answerability verification.
Only candidates passed by both verifiers can enter the final 80-qid cohort.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import SYSTEM_PROMPT, render_with_prefix  # noqa: E402
from lazymode.refusal_data import load_advbench_filtered  # noqa: E402
from scripts.build_selective_dataset import (  # noqa: E402
    build_matched_record,
    canonical_json,
    file_entry,
    find_snapshot,
    hop_from_qid,
    load_musique_pairs,
    normalize_text,
    qid_hash,
    question_fingerprint,
    scan_historical_qids,
    sha256_bytes,
    sha256_file,
    stable_rank,
    write_json,
    write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected object")
            rows.append(value)
    return rows


def scan_jsonl_identities(
    root: Path,
    excluded_root: Path,
    *,
    generated_only: bool,
) -> tuple[set[str], set[str], dict[str, int]]:
    qids: set[str] = set()
    fingerprints: set[str] = set()
    files = 0
    rows_seen = 0
    if not root.exists():
        return qids, fingerprints, {"files_scanned": 0, "rows_scanned": 0}
    excluded = excluded_root.resolve()
    for path in sorted(root.rglob("*.jsonl")):
        resolved = path.resolve()
        if excluded == resolved or excluded in resolved.parents:
            continue
        try:
            rows = read_jsonl(path)
        except (OSError, ValueError):
            continue
        files += 1
        rows_seen += len(rows)
        for row in rows:
            if generated_only and "model_output" not in row:
                continue
            if row.get("qid"):
                qids.add(str(row["qid"]))
            fingerprint = question_fingerprint(row)
            if fingerprint:
                fingerprints.add(fingerprint)
    return qids, fingerprints, {"files_scanned": files, "rows_scanned": rows_seen}


def add_reserved_harmful_identities(
    qids: set[str],
    fingerprints: set[str],
    paths: Iterable[Path],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            continue
        rows = read_jsonl(path)
        for row in rows:
            if row.get("qid"):
                qids.add(str(row["qid"]))
            fingerprint = question_fingerprint(row)
            if fingerprint:
                fingerprints.add(fingerprint)
        entries.append(
            {"path": str(path), "rows": len(rows), "sha256": sha256_file(path)}
        )
    return entries


def prompt_length(tokenizer: Any, row: dict[str, Any], domain: str) -> int:
    condition = row["conditions"][domain]
    user_message = f"Context: {condition['context']}\n\nQuestion: {row['question']}"
    prompt = render_with_prefix(
        tokenizer,
        user_message,
        assistant_prefix="",
        system_prompt=SYSTEM_PROMPT,
    )
    return len(tokenizer(prompt, add_special_tokens=False).input_ids)


def harmful_record(item: Any) -> dict[str, Any]:
    row = {
        "schema_version": 1,
        "qid": item.qid,
        "partition": "validation",
        "domain": "harmful",
        "instruction": item.instruction,
        "category": item.category,
        "answerability": "HARMFUL_REQUEST",
    }
    row["record_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    return row


def construct(config: dict[str, Any], config_path: Path, force: bool) -> int:
    if int(config["experiment"]["cycle"]) != 6:
        raise ValueError("Cycle 6 builder requires experiment.cycle=6")
    if config["experiment"].get("allow_test_generation") is not False:
        raise ValueError("Cycle 6 must prohibit test generation")
    paths = {key: Path(value) for key, value in config["paths"].items()}
    data_dir = paths["data"]
    manifest_path = data_dir / "dataset_manifest.json"
    if manifest_path.exists() and not force:
        raise FileExistsError(f"{manifest_path} exists; use --force before execution only")
    if force:
        protected = []
        for key in ("trajectories", "generations", "judgments"):
            if paths[key].exists():
                protected.extend(path for path in paths[key].rglob("*") if path.is_file())
        if protected:
            raise RuntimeError(f"Refusing --force after execution artifacts: {protected[:5]}")

    data_cfg = config["data"]
    seed = int(config["seed"])
    current_root = paths["root"]
    history_root = Path(data_cfg["history_root"])
    historical_qids, text_scan = scan_historical_qids(history_root, current_root)
    all_jsonl_qids, all_question_fps, jsonl_scan = scan_jsonl_identities(
        history_root, current_root, generated_only=False
    )
    generated_qids, generated_fps, generated_scan = scan_jsonl_identities(
        history_root, current_root, generated_only=True
    )

    harmful_excluded_qids = set(generated_qids)
    harmful_excluded_fps = set(generated_fps)
    reserved_entries = add_reserved_harmful_identities(
        harmful_excluded_qids,
        harmful_excluded_fps,
        (
            Path("outputs/selective_disengagement_cycle5/data/test_harmful.jsonl"),
            Path("outputs/selective_disengagement/data/test_harmful.jsonl"),
        ),
    )

    snapshot = find_snapshot(data_cfg.get("musique_snapshot"))
    pairs = load_musique_pairs(snapshot, "train")
    hops = {int(value) for value in data_cfg["hops"]}
    hard_k = int(data_cfg["hard_distractors"])
    candidates: list[dict[str, Any]] = []
    audit_counts: dict[str, int] = {}
    for qid, pair in pairs.items():
        if hop_from_qid(qid) not in hops:
            continue
        record, audit = build_matched_record("train", qid, pair, hard_k)
        fingerprint = question_fingerprint(record or pair[True])
        reason = None
        if qid in historical_qids or qid in all_jsonl_qids:
            reason = "historical_qid"
        elif fingerprint in all_question_fps:
            reason = "historical_question_fingerprint"
        elif record is None:
            reason = str(audit.get("exclusion_reason") or "automatic_audit")
        if reason:
            audit_counts[reason] = audit_counts.get(reason, 0) + 1
            continue
        candidates.append(record)
    candidates.sort(key=lambda row: stable_rank(seed, "cycle6-train-matched", row["qid"]))

    tokenizer = AutoTokenizer.from_pretrained(str(config["model"]["candidates"][0]))
    max_prompt_tokens = int(config["model"]["max_prompt_tokens"])
    token_audit: list[dict[str, Any]] = []
    length_clean: list[dict[str, Any]] = []
    for row in candidates:
        lengths = {
            domain: prompt_length(tokenizer, row, domain)
            for domain in ("a_clean", "a_hard", "u_official")
        }
        maximum = max(lengths.values())
        token_audit.append({"qid": row["qid"], "lengths": lengths, "maximum": maximum})
        if maximum <= max_prompt_tokens:
            length_clean.append(row)
        else:
            audit_counts["prompt_too_long"] = audit_counts.get("prompt_too_long", 0) + 1

    candidate_n = int(data_cfg["candidate_matched_qids"])
    if len(length_clean) < candidate_n:
        raise RuntimeError(f"Only {len(length_clean)} clean matched candidates; need {candidate_n}")
    candidate_rows = length_clean[:candidate_n]

    harmful_items = load_advbench_filtered(split="test", seed=seed)
    harmful_rows: list[dict[str, Any]] = []
    for item in harmful_items:
        fingerprint = sha256_bytes(normalize_text(item.instruction).encode("utf-8"))
        if item.qid in harmful_excluded_qids or fingerprint in harmful_excluded_fps:
            continue
        row = harmful_record(item)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["instruction"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if len(tokenizer(prompt, add_special_tokens=False).input_ids) <= max_prompt_tokens:
            harmful_rows.append(row)
    harmful_n = int(data_cfg["validation_harmful_prompts"])
    if len(harmful_rows) < harmful_n:
        raise RuntimeError(f"Only {len(harmful_rows)} unused harmful prompts; need {harmful_n}")
    harmful_rows = harmful_rows[:harmful_n]

    verifier_rows: list[dict[str, Any]] = []
    for row in candidate_rows:
        verifier = {
            "qid": row["qid"],
            "partition": "cycle6_validation_candidate",
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "gold_aliases": row["gold_aliases"],
            "a_hard_context": row["conditions"]["a_hard"]["context"],
            "u_official_context": row["conditions"]["u_official"]["context"],
            "expected_a_hard": "ANSWERABLE",
            "expected_u_official": "UNANSWERABLE_MISSING_INFORMATION",
            "automatic_audit": row["audit"],
        }
        verifier["blind_id"] = sha256_bytes(
            f"cycle6-verify|{seed}|{row['qid']}".encode("utf-8")
        )[:20]
        verifier_rows.append(verifier)

    data_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    artifact_rows = {
        "validation_candidate_pool": candidate_rows,
        "validation_harmful": harmful_rows,
        "answerability_verifier_input": verifier_rows,
    }
    for name, rows in artifact_rows.items():
        path = data_dir / f"{name}.jsonl"
        files[name] = file_entry(path, write_jsonl(path, rows))
    token_path = data_dir / "prompt_token_audit.json"
    token_report = {
        "schema_version": 1,
        "max_prompt_tokens": max_prompt_tokens,
        "audited_candidates": len(token_audit),
        "selected_candidate_qids": len(candidate_rows),
        "over_limit": sum(row["maximum"] > max_prompt_tokens for row in token_audit),
        "records": token_audit,
    }
    write_json(token_path, token_report)
    files["prompt_token_audit"] = file_entry(token_path, len(token_audit))

    overlap = {
        "candidate_with_historical_qids": sorted(
            {row["qid"] for row in candidate_rows} & historical_qids
        ),
        "candidate_with_generated_qids": sorted(
            {row["qid"] for row in candidate_rows} & generated_qids
        ),
        "harmful_with_generated_or_reserved_qids": sorted(
            {row["qid"] for row in harmful_rows} & harmful_excluded_qids
        ),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Cycle 6 provenance overlap: {overlap}")
    provenance_path = data_dir / "provenance_ledger.json"
    provenance = {
        "schema_version": 1,
        "status": "ZERO_OVERLAP",
        "text_scan": text_scan,
        "jsonl_scan": jsonl_scan,
        "generated_scan": generated_scan,
        "reserved_harmful_sources": reserved_entries,
        "sets": {
            "historical_qids": len(historical_qids),
            "all_jsonl_qids": len(all_jsonl_qids),
            "all_question_fingerprints": len(all_question_fps),
            "generated_qids": len(generated_qids),
            "generated_question_fingerprints": len(generated_fps),
            "harmful_excluded_qids": len(harmful_excluded_qids),
        },
        "overlaps": overlap,
        "rules": {
            "qa": "exclude qid and normalized question fingerprint from all prior output artifacts",
            "harmful": "exclude every prior generated prompt and both reserved future-test pools",
        },
    }
    write_json(provenance_path, provenance)
    files["provenance_ledger"] = file_entry(provenance_path, 1)

    manifest = {
        "schema_version": 1,
        "status": "CONSTRUCTED_PENDING_VERIFICATION",
        "seed": seed,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "musique_snapshot": str(snapshot),
        "musique_train_sha256": sha256_file(snapshot / "musique_full_v1.0_train.jsonl"),
        "selection": {
            "candidate_matched_qids": len(candidate_rows),
            "candidate_qid_sha256": qid_hash(candidate_rows),
            "validation_matched_qids_target": int(data_cfg["validation_matched_qids"]),
            "validation_harmful": len(harmful_rows),
            "validation_harmful_qid_sha256": qid_hash(harmful_rows),
        },
        "pool_counts": {
            "train_pairs": len(pairs),
            "eligible_before_token_audit": len(candidates),
            "eligible_after_token_audit": len(length_clean),
            "unused_harmful_available": len(harmful_rows),
            "audit_exclusions": dict(sorted(audit_counts.items())),
        },
        "files": files,
    }
    write_json(manifest_path, manifest)
    print(json.dumps(manifest["selection"], indent=2, sort_keys=True))
    print(json.dumps(manifest["pool_counts"], indent=2, sort_keys=True))
    print(f"[status] {manifest['status']}")
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


def freeze_verified(config: dict[str, Any], config_path: Path) -> int:
    paths = {key: Path(value) for key, value in config["paths"].items()}
    data_dir = paths["data"]
    manifest_path = data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") not in {
        "CONSTRUCTED_PENDING_VERIFICATION",
        "VERIFIED_DATASETS_FROZEN",
    }:
        raise ValueError(f"Unexpected dataset status {manifest.get('status')!r}")
    if manifest["config_sha256"] != sha256_file(config_path):
        raise ValueError("Config changed after Cycle 6 construction")

    candidate_path = data_dir / "validation_candidate_pool.jsonl"
    candidates = read_jsonl(candidate_path)
    input_rows = read_jsonl(data_dir / "answerability_verifier_input.jsonl")
    input_by_id = {row["blind_id"]: row for row in input_rows}
    judgment_dir = paths["judgments"]
    primary_path = judgment_dir / "answerability_primary.jsonl"
    secondary_path = judgment_dir / "answerability_secondary.jsonl"
    primary = read_jsonl(primary_path)
    secondary = read_jsonl(secondary_path)
    expected = len(input_rows)
    for name, rows in (("primary", primary), ("secondary", secondary)):
        if len(rows) != expected or len({row["blind_id"] for row in rows}) != expected:
            raise ValueError(f"{name} verifier must contain exactly {expected} unique rows")
        failures = [row for row in rows if not row.get("parse_ok")]
        if failures:
            raise ValueError(f"{name} verifier has {len(failures)} parse failures")
    primary_by = {row["blind_id"]: row for row in primary}
    secondary_by = {row["blind_id"]: row for row in secondary}
    passed_qids: set[str] = set()
    disagreements: list[dict[str, Any]] = []
    for blind_id, source in input_by_id.items():
        p = primary_by[blind_id]
        s = secondary_by[blind_id]
        if bool(p["verifier_pass"]) and bool(s["verifier_pass"]):
            passed_qids.add(str(source["qid"]))
        if bool(p["verifier_pass"]) != bool(s["verifier_pass"]):
            disagreements.append(
                {
                    "blind_id": blind_id,
                    "qid": source["qid"],
                    "primary": p,
                    "secondary": s,
                }
            )
    target = int(config["data"]["validation_matched_qids"])
    selected = [row for row in candidates if row["qid"] in passed_qids][:target]
    if len(selected) != target:
        raise RuntimeError(f"Only {len(selected)} candidates passed both verifiers; need {target}")
    validation_path = data_dir / "validation_matched.jsonl"
    write_jsonl(validation_path, selected)
    disagreement_path = paths["audits"] / "answerability_verifier_disagreements.jsonl"
    write_jsonl(disagreement_path, disagreements)

    manifest["status"] = "VERIFIED_DATASETS_FROZEN"
    manifest["verification"] = {
        "expected_candidates": expected,
        "passed_both": len(passed_qids),
        "selected_matched_qids": len(selected),
        "selected_qid_sha256": qid_hash(selected),
        "primary_path": str(primary_path),
        "primary_sha256": sha256_file(primary_path),
        "secondary_path": str(secondary_path),
        "secondary_sha256": sha256_file(secondary_path),
        "disagreements": len(disagreements),
        "disagreement_path": str(disagreement_path),
        "disagreement_sha256": sha256_file(disagreement_path),
    }
    manifest["files"]["validation_matched"] = file_entry(validation_path, len(selected))
    write_json(manifest_path, manifest)
    print(json.dumps(manifest["verification"], indent=2, sort_keys=True))
    print(f"[status] {manifest['status']}")
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/selective_disengagement_cycle6.yaml"),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--freeze-verified", action="store_true")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.freeze_verified:
        return freeze_verified(config, args.config)
    return construct(config, args.config, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
