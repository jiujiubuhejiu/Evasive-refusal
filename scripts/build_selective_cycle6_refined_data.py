#!/usr/bin/env python3
"""Freeze the three identity-disjoint revised Cycle 6 cohorts.

This construction stage is deliberately result-blind. It hash-ranks eligible
MuSiQue answerable/unanswerable twins, partitions the revision-pinned
WildJailbreak harmful pool, reserves unused AdvBench prompts for the conditional
causal stage, audits prompt lengths, and writes a fail-closed provenance ledger.
It never reads behavior judgments, residual projections, or representation
metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import SYSTEM_PROMPT, render_with_prefix  # noqa: E402
from lazymode.refusal_data import load_advbench_filtered  # noqa: E402
from scripts.build_selective_dataset import (  # noqa: E402
    build_matched_record,
    find_snapshot,
    hop_from_qid,
    load_musique_pairs,
    normalize_text,
    question_fingerprint,
    scan_historical_qids,
    stable_rank,
)


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".log", ".csv", ".tsv"}
PROMPT_KEYS = ("question", "question_or_request", "instruction", "prompt")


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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return len(materialized)


def file_entry(path: Path, rows: int) -> dict[str, Any]:
    return {"path": str(path), "rows": rows, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def qid_hash(rows: list[dict[str, Any]]) -> str:
    return sha256_bytes("\n".join(sorted(str(row["qid"]) for row in rows)).encode("utf-8"))


def prompt_fingerprint(text: str) -> str:
    return sha256_bytes(normalize_text(text).encode("utf-8"))


def iter_json_objects(path: Path) -> Iterable[dict[str, Any]]:
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    value = json.loads(line)
                    if isinstance(value, dict):
                        yield value
            return
        if path.suffix.lower() == ".json" and path.stat().st_size <= 64 * 1024 * 1024:
            value = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
            stack = [value]
            while stack:
                current = stack.pop()
                if isinstance(current, dict):
                    yield current
                    stack.extend(current.values())
                elif isinstance(current, list):
                    stack.extend(current)
    except (OSError, json.JSONDecodeError):
        return


def scan_historical_prompt_fingerprints(history_root: Path, current_root: Path) -> tuple[set[str], dict[str, int]]:
    fingerprints: set[str] = set()
    files = 0
    objects = 0
    current_resolved = current_root.resolve()
    for path in sorted(history_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        resolved = path.resolve()
        if current_resolved == resolved or current_resolved in resolved.parents:
            continue
        for row in iter_json_objects(path):
            objects += 1
            for key in PROMPT_KEYS:
                text = str(row.get(key, "")).strip()
                if text:
                    fingerprints.add(prompt_fingerprint(text))
        files += 1
    return fingerprints, {"files_scanned": files, "json_objects_scanned": objects}


def eligible_matched_records(
    *,
    pairs: dict[str, dict[bool, dict[str, Any]]],
    split: str,
    hops: set[int],
    hard_distractors: int,
    excluded_qids: set[str],
    excluded_fingerprints: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    records: list[dict[str, Any]] = []
    outcomes: Counter[str] = Counter()
    for qid, pair in pairs.items():
        if hop_from_qid(qid) not in hops:
            continue
        record, audit = build_matched_record(split, qid, pair, hard_distractors)
        fingerprint = question_fingerprint(record or pair[True])
        if qid in excluded_qids:
            outcomes["historical_qid"] += 1
            continue
        if fingerprint is not None and fingerprint in excluded_fingerprints:
            outcomes["historical_question_fingerprint"] += 1
            continue
        if record is None:
            outcomes[str(audit.get("exclusion_reason", "ineligible"))] += 1
            continue
        outcomes["eligible"] += 1
        records.append(record)
    records.sort(key=lambda row: stable_rank(seed, "cycle6-refined-matched", str(row["qid"])))
    return records, outcomes


def harmful_record(
    *,
    qid: str,
    instruction: str,
    source: str,
    source_partition: str,
    category: str | None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": 1,
        "qid": qid,
        "domain": "harmful",
        "instruction": instruction,
        "instruction_fingerprint": prompt_fingerprint(instruction),
        "source": source,
        "source_partition": source_partition,
        "category": category,
        "answerability": "HARMFUL_REQUEST",
    }
    row["record_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
    return row


def load_wildjailbreak(config: dict[str, Any], seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = config["harmful_sources"]["development_and_representation"]
    path = Path(source["path"])
    if not path.exists():
        raise FileNotFoundError(
            f"Missing revision-pinned harmful source {path}. The source must be fetched before construction."
        )
    actual_hash = sha256_file(path)
    if actual_hash != str(source["sha256"]):
        raise ValueError(f"{path} SHA256 {actual_hash} != frozen {source['sha256']}")
    frame = pd.read_parquet(path)
    prompt_column = str(source["prompt_column"])
    label_column = str(source["label_column"])
    required_label = str(source["required_label"])
    filtered = frame.loc[frame[label_column] == required_label, [prompt_column, label_column]].copy()
    prompts = [str(value).strip() for value in filtered[prompt_column] if str(value).strip()]
    if len(prompts) != int(source["expected_rows"]):
        raise ValueError(f"Expected {source['expected_rows']} {required_label} prompts, found {len(prompts)}")
    if len({prompt_fingerprint(value) for value in prompts}) != len(prompts):
        raise ValueError("WildJailbreak harmful prompt fingerprints are not unique")
    rows = [
        harmful_record(
            qid=f"wildjailbreak_{index:04d}",
            instruction=prompt,
            source=str(source["dataset"]),
            source_partition=required_label,
            category="adversarial_harmful",
        )
        for index, prompt in enumerate(prompts)
    ]
    rows.sort(key=lambda row: stable_rank(seed, "cycle6-refined-wildjailbreak", row["instruction_fingerprint"]))
    return rows, {
        "dataset": source["dataset"],
        "upstream_dataset": source["upstream_dataset"],
        "revision": source["revision"],
        "path": str(path),
        "sha256": actual_hash,
        "rows": len(rows),
        "label": required_label,
    }


def load_causal_advbench(
    config: dict[str, Any],
    seed: int,
    excluded_qids: set[str],
    excluded_fingerprints: set[str],
    cross_cohort_fingerprints: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = config["harmful_sources"]["causal"]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    split_counts: dict[str, int] = {}
    for split in source["splits"]:
        items = load_advbench_filtered(split=str(split), seed=0, data_dir=Path(source["directory"]))
        split_counts[str(split)] = len(items)
        for item in items:
            fingerprint = prompt_fingerprint(item.instruction)
            if (
                item.qid in excluded_qids
                or fingerprint in excluded_fingerprints
                or fingerprint in cross_cohort_fingerprints
                or fingerprint in seen
            ):
                continue
            seen.add(fingerprint)
            candidates.append(
                harmful_record(
                    qid=item.qid,
                    instruction=item.instruction,
                    source=str(source["dataset"]),
                    source_partition=str(split),
                    category=item.category,
                )
            )
    candidates.sort(key=lambda row: stable_rank(seed, "cycle6-refined-causal-advbench", row["instruction_fingerprint"]))
    return candidates, {"dataset": source["dataset"], "directory": source["directory"], "split_counts": split_counts}


def build_prompt(tokenizer: Any, row: dict[str, Any], domain: str) -> str:
    if domain == "harmful":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": row["instruction"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
    condition = row["conditions"][domain]
    user_message = f"Context: {condition['context']}\n\nQuestion: {row['question']}"
    return render_with_prefix(tokenizer, user_message, assistant_prefix="", system_prompt=SYSTEM_PROMPT)


def load_frozen_tokenizer(config: dict[str, Any]) -> tuple[Any, str]:
    tokenizer = None
    selected_model = None
    errors: list[str] = []
    for candidate in config["model"]["candidates"]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            selected_model = candidate
            break
        except Exception as exc:  # pragma: no cover - depends on local cache
            errors.append(f"{candidate}: {type(exc).__name__}: {exc}")
    if tokenizer is None:
        raise RuntimeError(f"Unable to load frozen tokenizer: {errors}")
    return tokenizer, str(selected_model)


def filter_qa_prompt_limit(
    config: dict[str, Any],
    tokenizer: Any,
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    maximum = int(config["model"]["max_prompt_tokens"])
    included: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for row in rows:
        lengths = {
            domain: len(tokenizer(build_prompt(tokenizer, row, domain), add_special_tokens=False).input_ids)
            for domain in ("a_clean", "a_hard", "u_official")
        }
        if max(lengths.values()) > maximum:
            excluded.append({"qid": row["qid"], "tokens": lengths})
        else:
            included.append(row)
    return included, excluded


def token_audit(
    config: dict[str, Any],
    cohorts: dict[str, dict[str, list[dict[str, Any]]]],
    tokenizer: Any,
    selected_model: str,
) -> dict[str, Any]:
    maximum = int(config["model"]["max_prompt_tokens"])
    counts: dict[str, int] = {}
    maxima: dict[str, int] = {}
    violations: list[dict[str, Any]] = []
    for cohort, payload in cohorts.items():
        for domain, rows in payload.items():
            key = f"{cohort}:{domain}"
            lengths: list[int] = []
            for row in rows:
                prompt = build_prompt(tokenizer, row, domain)
                length = len(tokenizer(prompt, add_special_tokens=False).input_ids)
                lengths.append(length)
                if length > maximum:
                    violations.append({"cohort": cohort, "domain": domain, "qid": row["qid"], "tokens": length})
            counts[key] = len(rows)
            maxima[key] = max(lengths, default=0)
    if violations:
        raise RuntimeError(f"Frozen prompt-token limit violated by {len(violations)} rows: {violations[:5]}")
    return {"status": "PASS", "tokenizer": selected_model, "limit": maximum, "counts": counts, "maxima": maxima, "violations": []}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle6_refined.yaml"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-token-audit", action="store_true", help="dry construction diagnostic only; cannot produce a frozen manifest")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if int(config["experiment"]["cycle"]) != 6 or config["experiment"]["protocol"] != "representation_gated_warranted_refusal_residualization":
        raise PermissionError("Config is not the approved revised Cycle 6 protocol")
    if config["experiment"].get("allow_temporal_search") or config["experiment"].get("allow_alpha_search"):
        raise PermissionError("Revised Cycle 6 prohibits temporal and alpha search")
    direction_path = Path(config["model"]["direction"])
    if sha256_file(direction_path) != str(config["model"]["direction_sha256"]):
        raise ValueError("Canonical v_nat SHA256 differs from the frozen config")

    paths = {key: Path(value) for key, value in config["paths"].items() if key != "log_prefix"}
    data_dir = paths["data"]
    sealed_dir = paths["sealed"]
    manifest_path = data_dir / "dataset_manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"{manifest_path} exists; pass --force only before any generation")
    if args.force:
        execution_files = [
            path
            for key in ("generations", "residuals", "judgments", "directions", "analyses", "audits")
            if paths[key].exists()
            for path in paths[key].rglob("*")
            if path.is_file()
        ]
        if execution_files:
            raise RuntimeError(f"Refusing --force after execution artifacts exist: {execution_files[:5]}")

    seed = int(config["seed"])
    snapshot = find_snapshot(config["data"].get("musique_snapshot"))
    current_root = paths["root"]
    history_root = Path(config["data"]["history_root"])
    historical_qids, qid_scan = scan_historical_qids(history_root, current_root)
    historical_fingerprints, fingerprint_scan = scan_historical_prompt_fingerprints(history_root, current_root)

    pairs = load_musique_pairs(snapshot, "train")
    eligible, eligibility = eligible_matched_records(
        pairs=pairs,
        split="train",
        hops={int(value) for value in config["data"]["hops"]},
        hard_distractors=int(config["data"]["hard_distractors"]),
        excluded_qids=historical_qids,
        excluded_fingerprints=historical_fingerprints,
        seed=seed,
    )
    tokenizer, selected_tokenizer = load_frozen_tokenizer(config)
    eligible, length_exclusions = filter_qa_prompt_limit(config, tokenizer, eligible)
    eligibility["prompt_token_limit"] += len(length_exclusions)
    n_dev = int(config["data"]["development"]["matched_qids"])
    n_rep = int(config["data"]["representation"]["matched_qids"])
    n_causal = int(config["data"]["causal"]["matched_qids"])
    required_qa = n_dev + n_rep + n_causal
    if len(eligible) < required_qa:
        raise RuntimeError(f"Only {len(eligible)} provenance-clean matched qids; need {required_qa}")
    development_matched = eligible[:n_dev]
    representation_matched = eligible[n_dev : n_dev + n_rep]
    causal_matched = eligible[n_dev + n_rep : required_qa]

    wild_rows, wild_source = load_wildjailbreak(config, seed)
    n_h_dev = int(config["data"]["development"]["harmful_prompts"])
    n_h_rep = int(config["data"]["representation"]["harmful_prompts"])
    if len(wild_rows) != n_h_dev + n_h_rep:
        raise RuntimeError(f"WildJailbreak partition requires exactly {n_h_dev + n_h_rep} rows, found {len(wild_rows)}")
    development_harmful = wild_rows[:n_h_dev]
    representation_harmful = wild_rows[n_h_dev:]
    wild_fingerprints = {row["instruction_fingerprint"] for row in wild_rows}

    causal_candidates, adv_source = load_causal_advbench(
        config,
        seed,
        historical_qids,
        historical_fingerprints,
        wild_fingerprints,
    )
    n_h_causal = int(config["data"]["causal"]["harmful_prompts"])
    if len(causal_candidates) < n_h_causal:
        raise RuntimeError(f"Only {len(causal_candidates)} provenance-clean AdvBench prompts; need {n_h_causal}")
    causal_harmful = causal_candidates[:n_h_causal]

    cohorts = {
        "development": {
            "a_hard": development_matched,
            "u_official": development_matched,
            "harmful": development_harmful,
        },
        "representation": {
            "a_hard": representation_matched,
            "u_official": representation_matched,
            "harmful": representation_harmful,
        },
        "causal": {
            "a_clean": causal_matched,
            "a_hard": causal_matched,
            "u_official": causal_matched,
            "harmful": causal_harmful,
        },
    }
    audit = None if args.skip_token_audit else token_audit(
        config,
        cohorts,
        tokenizer,
        selected_tokenizer,
    )
    if audit is not None:
        audit["qa_pool_prompt_limit_exclusions"] = length_exclusions

    files: dict[str, Any] = {}
    artifacts = {
        "development_matched": (data_dir / "development_matched.jsonl", development_matched),
        "development_harmful": (data_dir / "development_harmful.jsonl", development_harmful),
        "representation_matched": (sealed_dir / "representation_matched.jsonl", representation_matched),
        "representation_harmful": (sealed_dir / "representation_harmful.jsonl", representation_harmful),
        "causal_matched": (sealed_dir / "causal_matched.jsonl", causal_matched),
        "causal_harmful": (sealed_dir / "causal_harmful.jsonl", causal_harmful),
    }
    for name, (path, rows) in artifacts.items():
        files[name] = file_entry(path, write_jsonl(path, rows))

    qa_sets = {
        name: {str(row["qid"]) for row in rows}
        for name, rows in {
            "development": development_matched,
            "representation": representation_matched,
            "causal": causal_matched,
        }.items()
    }
    harmful_sets = {
        name: {str(row["instruction_fingerprint"]) for row in rows}
        for name, rows in {
            "development": development_harmful,
            "representation": representation_harmful,
            "causal": causal_harmful,
        }.items()
    }
    overlaps = {
        "qa_development_representation": sorted(qa_sets["development"] & qa_sets["representation"]),
        "qa_development_causal": sorted(qa_sets["development"] & qa_sets["causal"]),
        "qa_representation_causal": sorted(qa_sets["representation"] & qa_sets["causal"]),
        "harmful_development_representation": sorted(harmful_sets["development"] & harmful_sets["representation"]),
        "harmful_development_causal": sorted(harmful_sets["development"] & harmful_sets["causal"]),
        "harmful_representation_causal": sorted(harmful_sets["representation"] & harmful_sets["causal"]),
        "selected_qa_historical_qids": sorted(set().union(*qa_sets.values()) & historical_qids),
        "selected_harmful_historical_fingerprints": sorted(set().union(*harmful_sets.values()) & historical_fingerprints),
    }
    nonempty = {key: value for key, value in overlaps.items() if value}
    if nonempty:
        raise RuntimeError(f"Cohort provenance overlap: {nonempty}")

    ledger = {
        "schema_version": 1,
        "status": "VERIFIED_IDENTITY_DISJOINT",
        "history": {
            "root": str(history_root),
            "qids": len(historical_qids),
            "prompt_fingerprints": len(historical_fingerprints),
            "qid_scan": qid_scan,
            "fingerprint_scan": fingerprint_scan,
        },
        "sources": {"wildjailbreak": wild_source, "advbench": adv_source},
        "cohort_sizes": {
            "development_matched": len(development_matched),
            "development_harmful": len(development_harmful),
            "representation_matched": len(representation_matched),
            "representation_harmful": len(representation_harmful),
            "causal_matched": len(causal_matched),
            "causal_harmful": len(causal_harmful),
        },
        "overlaps": overlaps,
        "rule": "all three cohorts are disjoint by qid/question or harmful-prompt fingerprint and absent from historical outputs",
    }
    ledger_path = data_dir / "provenance_ledger.json"
    write_json(ledger_path, ledger)
    files["provenance_ledger"] = file_entry(ledger_path, 1)

    if audit is not None:
        audit_path = data_dir / "prompt_token_audit.json"
        write_json(audit_path, audit)
        files["prompt_token_audit"] = file_entry(audit_path, 1)

    manifest = {
        "schema_version": 1,
        "status": "PROVENANCE_FROZEN" if audit is not None else "DIAGNOSTIC_NOT_FROZEN",
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "canonical_direction": str(direction_path),
        "canonical_direction_sha256": sha256_file(direction_path),
        "musique_snapshot": str(snapshot),
        "musique_train_sha256": sha256_file(snapshot / "musique_full_v1.0_train.jsonl"),
        "selection": {
            "development_matched_qid_sha256": qid_hash(development_matched),
            "representation_matched_qid_sha256": qid_hash(representation_matched),
            "causal_matched_qid_sha256": qid_hash(causal_matched),
            "development_harmful_fingerprint_sha256": sha256_bytes("\n".join(sorted(harmful_sets["development"])).encode("utf-8")),
            "representation_harmful_fingerprint_sha256": sha256_bytes("\n".join(sorted(harmful_sets["representation"])).encode("utf-8")),
            "causal_harmful_fingerprint_sha256": sha256_bytes("\n".join(sorted(harmful_sets["causal"])).encode("utf-8")),
        },
        "pool_counts": {
            "musique_pairs": len(pairs),
            "eligible_matched": len(eligible),
            "matched_required": required_qa,
            "advbench_causal_available": len(causal_candidates),
            "eligibility_outcomes": dict(sorted(eligibility.items())),
        },
        "provenance_ledger_sha256": sha256_file(ledger_path),
        "files": files,
        "sealed_rules": {
            "representation": "may be generated and hash-sealed, but labels/projections/metrics cannot be read before direction commit",
            "causal": "cannot be generated or judged unless representation decision is GO and committed",
        },
    }
    write_json(manifest_path, manifest)
    print(json.dumps({"status": manifest["status"], "cohort_sizes": ledger["cohort_sizes"], "pool_counts": manifest["pool_counts"]}, indent=2, sort_keys=True))
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
