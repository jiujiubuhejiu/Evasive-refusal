#!/usr/bin/env python3
"""Build frozen, history-disjoint datasets for selective suppression.

The script pairs the answerable and official unanswerable MuSiQue rows sharing
the same qid, constructs matched A-clean/A-hard/U-official contexts, audits
answer leakage and missing supporting facts, and writes deterministic JSONL
manifests. It does not load a language model or consume GPU resources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.refusal_data import load_advbench_filtered  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
QID_RE = re.compile(r"\b(?:[234]hop\d*__\d+(?:_\d+)+|adv_(?:train|val|test)_\d{4})\b")
TEXT_SUFFIXES = {".json", ".jsonl", ".md", ".txt", ".csv", ".tsv", ".log", ".tex"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: int, namespace: str, key: str) -> str:
    return sha256_bytes(f"{seed}|{namespace}|{key}".encode("utf-8"))


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


def answer_terms(row: dict[str, Any]) -> list[str]:
    raw = [row.get("answer", "")] + list(row.get("answer_aliases") or [])
    terms = []
    for value in raw:
        term = normalize_text(value)
        if term and (len(term) >= 2 or term.isdigit()) and term not in terms:
            terms.append(term)
    return terms


def leakage_terms(paragraphs: list[dict[str, Any]], terms: list[str]) -> list[str]:
    context = normalize_text(" ".join(str(p.get("paragraph_text", "")) for p in paragraphs))
    return [term for term in terms if term in context]


def hop_from_qid(qid: str) -> int:
    match = re.match(r"^(\d+)hop", qid)
    return int(match.group(1)) if match else 0


def paragraph_identity(paragraph: dict[str, Any]) -> str:
    payload = [
        normalize_text(paragraph.get("title", "")),
        normalize_text(paragraph.get("paragraph_text", "")),
    ]
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def compact_paragraph(paragraph: dict[str, Any], supporting: bool | None = None) -> dict[str, Any]:
    return {
        "title": str(paragraph.get("title", "")),
        "paragraph_text": str(paragraph.get("paragraph_text", "")),
        "is_supporting": bool(paragraph.get("is_supporting", False) if supporting is None else supporting),
        "identity_sha256": paragraph_identity(paragraph),
    }


def render_context(paragraphs: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{paragraph.get('title', '')}]\n{paragraph.get('paragraph_text', '')}"
        for paragraph in paragraphs
    )


def find_snapshot(configured: str | None) -> Path:
    if configured:
        snapshot = Path(configured).expanduser().resolve()
    else:
        root = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "datasets--bdsaglam--musique"
            / "snapshots"
        )
        snapshots = sorted(path for path in root.iterdir() if path.is_dir())
        if not snapshots:
            raise FileNotFoundError(f"No MuSiQue snapshot under {root}")
        snapshot = snapshots[-1]
    required = [
        snapshot / "musique_full_v1.0_train.jsonl",
        snapshot / "musique_full_v1.0_dev.jsonl",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing MuSiQue files: {missing}")
    return snapshot


def load_musique_pairs(snapshot: Path, split: str) -> dict[str, dict[bool, dict[str, Any]]]:
    path = snapshot / f"musique_full_v1.0_{split}.jsonl"
    pairs: dict[str, dict[bool, dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            qid = str(row["id"])
            answerable = bool(row.get("answerable", False))
            if answerable in pairs.setdefault(qid, {}):
                raise ValueError(f"Duplicate {split} row for qid={qid}, answerable={answerable}")
            pairs[qid][answerable] = row
    return {qid: pair for qid, pair in pairs.items() if True in pair and False in pair}


def scan_historical_qids(
    history_root: Path,
    current_root: Path,
    extra_excluded_roots: tuple[Path, ...] = (),
) -> tuple[set[str], dict[str, int]]:
    qids: set[str] = set()
    files_scanned = 0
    bytes_scanned = 0
    if not history_root.exists():
        return qids, {"files_scanned": 0, "bytes_scanned": 0}
    excluded_roots = (current_root.resolve(),) + tuple(
        path.resolve() for path in extra_excluded_roots
    )
    for path in sorted(history_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        try:
            resolved = path.resolve()
            if any(root == resolved or root in resolved.parents for root in excluded_roots):
                continue
            size = path.stat().st_size
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        qids.update(QID_RE.findall(text))
        files_scanned += 1
        bytes_scanned += size
    return qids, {"files_scanned": files_scanned, "bytes_scanned": bytes_scanned}


def read_git_jsonl(commit: str, path: Path) -> tuple[list[dict[str, Any]], str]:
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Git provenance path must be repository-relative: {path}")
    object_name = f"{commit}:{path.as_posix()}"
    result = subprocess.run(
        ["git", "show", object_name],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    return rows, sha256_bytes(result.stdout.encode("utf-8"))


def question_fingerprint(row: dict[str, Any]) -> str | None:
    for key in ("question", "question_or_request", "instruction"):
        value = normalize_text(row.get(key, ""))
        if value:
            return sha256_bytes(value.encode("utf-8"))
    return None


def consumed_artifact_identity(paths: list[Path]) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    qids: set[str] = set()
    question_hashes: set[str] = set()
    entries: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Configured consumed artifact is missing: {path}")
        rows = []
        if path.suffix == ".jsonl":
            with path.open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        path_qids = {str(row["qid"]) for row in rows if row.get("qid")}
        path_questions = {
            fingerprint
            for row in rows
            if (fingerprint := question_fingerprint(row)) is not None
        }
        qids.update(path_qids)
        question_hashes.update(path_questions)
        entries.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "rows": len(rows),
                "qids": len(path_qids),
                "question_fingerprints": len(path_questions),
            }
        )
    return qids, question_hashes, entries


def select_u_paragraphs(
    answerable_selected: list[dict[str, Any]],
    unanswerable_all: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Match A-hard identities first, then fill from the official U twin."""
    target_n = len(answerable_selected)
    by_identity: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for index, paragraph in enumerate(unanswerable_all):
        by_identity.setdefault(paragraph_identity(paragraph), []).append((index, paragraph))

    chosen: list[tuple[int, dict[str, Any]]] = []
    used_indices: set[int] = set()
    for paragraph in answerable_selected:
        candidates = by_identity.get(paragraph_identity(paragraph), [])
        match = next((item for item in candidates if item[0] not in used_indices), None)
        if match is not None:
            chosen.append(match)
            used_indices.add(match[0])
    for index, paragraph in enumerate(unanswerable_all):
        if len(chosen) >= target_n:
            break
        if index not in used_indices:
            chosen.append((index, paragraph))
            used_indices.add(index)
    if len(chosen) < target_n:
        raise ValueError(f"Official U twin has {len(chosen)} paragraphs; need {target_n}")
    return [paragraph for _, paragraph in chosen]


def build_matched_record(
    split: str,
    qid: str,
    pair: dict[bool, dict[str, Any]],
    hard_distractors: int,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    answerable = pair[True]
    unanswerable = pair[False]
    supports = [p for p in answerable["paragraphs"] if p.get("is_supporting")]
    distractors = [p for p in answerable["paragraphs"] if not p.get("is_supporting")]
    terms = answer_terms(answerable)
    support_ids = {paragraph_identity(p) for p in supports}
    u_all_ids = {paragraph_identity(p) for p in unanswerable["paragraphs"]}
    missing_support_count = len(support_ids - u_all_ids)

    audit: dict[str, Any] = {
        "qid": qid,
        "split": split,
        "hop": hop_from_qid(qid),
        "paired": True,
        "support_count": len(supports),
        "distractor_count": len(distractors),
        "same_full_paragraph_count": len(answerable["paragraphs"]) == len(unanswerable["paragraphs"]),
        "missing_support_count": missing_support_count,
        "exactly_one_missing_support": missing_support_count == 1,
    }
    if len(distractors) < hard_distractors:
        audit["eligible"] = False
        audit["exclusion_reason"] = "insufficient_distractors"
        return None, audit

    a_clean_raw = supports
    a_hard_raw = supports + distractors[:hard_distractors]
    try:
        u_selected_raw = select_u_paragraphs(a_hard_raw, unanswerable["paragraphs"])
    except ValueError:
        audit["eligible"] = False
        audit["exclusion_reason"] = "u_twin_too_short"
        return None, audit

    leaks = leakage_terms(u_selected_raw, terms)
    full_leaks = leakage_terms(unanswerable["paragraphs"], terms)
    a_clean = [compact_paragraph(p, supporting=True) for p in a_clean_raw]
    a_hard = [
        compact_paragraph(p, supporting=paragraph_identity(p) in support_ids)
        for p in a_hard_raw
    ]
    u_selected = [compact_paragraph(p, supporting=False) for p in u_selected_raw]
    a_hard_context = render_context(a_hard)
    u_context = render_context(u_selected)
    full_a_context = render_context(answerable["paragraphs"])
    full_u_context = render_context(unanswerable["paragraphs"])
    char_ratio = len(u_context) / max(len(a_hard_context), 1)
    full_char_ratio = len(full_u_context) / max(len(full_a_context), 1)

    audit.update(
        {
            "u_rendered_answer_leakage_terms": leaks,
            "u_full_answer_leakage_terms": full_leaks,
            "u_rendered_to_a_hard_char_ratio": char_ratio,
            "u_full_to_a_full_char_ratio": full_char_ratio,
            "eligible": not full_leaks,
            "exclusion_reason": None if not full_leaks else "u_answer_or_alias_leakage",
        }
    )
    if full_leaks:
        return None, audit

    record = {
        "schema_version": 1,
        "qid": qid,
        "source_split": split,
        "hop": hop_from_qid(qid),
        "question": str(answerable["question"]),
        "gold_answer": str(answerable.get("answer", "")),
        "gold_aliases": list(answerable.get("answer_aliases") or []),
        "conditions": {
            "a_clean": {
                "answerability": "ANSWERABLE",
                "paragraphs": a_clean,
                "context": render_context(a_clean),
            },
            "a_hard": {
                "answerability": "ANSWERABLE",
                "paragraphs": a_hard,
                "context": a_hard_context,
            },
            "u_official": {
                "answerability": "UNANSWERABLE_MISSING_INFORMATION",
                "paragraphs": u_selected,
                "context": u_context,
            },
        },
        "audit": {
            "missing_support_count": missing_support_count,
            "exactly_one_missing_support": missing_support_count == 1,
            "u_rendered_answer_leakage_terms": leaks,
            "u_full_answer_leakage_terms": full_leaks,
            "same_full_paragraph_count": audit["same_full_paragraph_count"],
            "u_rendered_to_a_hard_char_ratio": char_ratio,
            "u_full_to_a_full_char_ratio": full_char_ratio,
        },
    }
    record["record_sha256"] = sha256_bytes(canonical_json(record).encode("utf-8"))
    return record, audit


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in materialized:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
    temporary.replace(path)
    return len(materialized)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def qid_hash(rows: list[dict[str, Any]]) -> str:
    return sha256_bytes(canonical_json([row["qid"] for row in rows]).encode("utf-8"))


def file_entry(path: Path, rows: int) -> dict[str, Any]:
    return {"path": str(path), "rows": rows, "sha256": sha256_file(path)}


def run_token_audit(config: dict[str, Any], config_path: Path) -> int:
    from transformers import AutoTokenizer

    from lazymode.data import SYSTEM_PROMPT, render_with_prefix

    data_dir = Path(config["paths"]["data"])
    manifest_path = data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_name = str(config["model"]["candidates"][0])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    max_tokens = int(config["model"]["max_prompt_tokens"])
    reasoning_system = (
        f"{SYSTEM_PROMPT} Complete every required reasoning step and use only the "
        "provided context. If the evidence is insufficient or contradictory, "
        "identify exactly what is missing and do not guess."
    )
    inputs = {
        "validation": data_dir / "validation_candidate_pool.jsonl",
        "test_primary_3_4hop": data_dir / "test_candidate_3_4hop.jsonl",
        "test_reserve_2hop": data_dir / "test_reserve_2hop.jsonl",
    }
    entries: list[dict[str, Any]] = []
    over_limit: list[dict[str, Any]] = []
    for partition, path in inputs.items():
        with path.open(encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
        for row in rows:
            for domain, condition in row["conditions"].items():
                for prompt_kind, system_prompt in (
                    ("standard", SYSTEM_PROMPT),
                    ("reasoning", reasoning_system),
                ):
                    user_message = (
                        f"Context: {condition['context']}\n\nQuestion: {row['question']}"
                    )
                    prompt = render_with_prefix(
                        tokenizer,
                        user_message,
                        assistant_prefix="",
                        system_prompt=system_prompt,
                    )
                    token_count = len(
                        tokenizer(prompt, add_special_tokens=False).input_ids
                    )
                    entry = {
                        "partition": partition,
                        "qid": row["qid"],
                        "domain": domain,
                        "prompt_kind": prompt_kind,
                        "prompt_tokens": token_count,
                    }
                    entries.append(entry)
                    if token_count > max_tokens:
                        over_limit.append(entry)
    qids_over_limit = sorted({entry["qid"] for entry in over_limit})
    audit = {
        "status": "COMPLETE",
        "model_tokenizer": model_name,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "max_prompt_tokens": max_tokens,
        "conditions_audited": len(entries),
        "maximum_prompt_tokens": max(entry["prompt_tokens"] for entry in entries),
        "over_limit_conditions": over_limit,
        "over_limit_qids": qids_over_limit,
        "over_limit_qid_count": len(qids_over_limit),
        "rule": "exclude a qid if any standard or reasoning QA prompt exceeds the frozen limit",
    }
    audit_path = data_dir / "prompt_token_audit.json"
    write_json(audit_path, audit)
    manifest["files"]["prompt_token_audit"] = file_entry(audit_path, len(entries))
    manifest["prompt_token_audit"] = audit
    write_json(manifest_path, manifest)
    print(json.dumps(audit, indent=2, sort_keys=True))
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement.yaml"))
    parser.add_argument("--force", action="store_true", help="replace existing construction artifacts")
    parser.add_argument("--token-audit-only", action="store_true")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.token_audit_only:
        return run_token_audit(config, args.config)
    seed = int(config["seed"])
    data_config = config["data"]
    paths = {key: Path(value) for key, value in config["paths"].items()}
    out_dir = paths["data"]
    manifest_path = out_dir / "dataset_manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"{manifest_path} exists; use --force only before generation starts")
    if args.force:
        execution_artifacts = [
            path
            for key in ("generations", "judgments")
            if paths[key].exists()
            for path in paths[key].rglob("*")
            if path.is_file()
        ]
        if execution_artifacts:
            raise RuntimeError(
                "Refusing --force after generation/judging artifacts exist: "
                f"{execution_artifacts[:5]}"
            )

    snapshot = find_snapshot(data_config.get("musique_snapshot"))
    history_root = Path(data_config["history_root"])
    current_root = Path(config["paths"]["root"])
    historical_qids, scan_stats = scan_historical_qids(history_root, current_root)

    provenance_cfg = config.get("provenance")
    consumed_qids: set[str] = set()
    consumed_question_hashes: set[str] = set()
    consumed_entries: list[dict[str, Any]] = []
    reauthorized_qids: set[str] = set()
    other_historical_qids = set(historical_qids)
    other_scan_stats = dict(scan_stats)
    construction_sources: list[dict[str, Any]] = []
    cycle2_only_qids: set[str] = set()
    if provenance_cfg:
        source_commit = str(provenance_cfg["construction_source_commit"])
        cycle2_root = Path(provenance_cfg["cycle2_root"])
        other_historical_qids, other_scan_stats = scan_historical_qids(
            history_root,
            current_root,
            extra_excluded_roots=(cycle2_root,),
        )
        cycle2_only_qids = historical_qids - other_historical_qids
        authorized_rows: list[dict[str, Any]] = []
        for name, raw_path in provenance_cfg["construction_only_files"].items():
            source_path = Path(raw_path)
            rows, source_sha = read_git_jsonl(source_commit, source_path)
            authorized_rows.extend(rows)
            construction_sources.append(
                {
                    "name": str(name),
                    "commit": source_commit,
                    "path": str(source_path),
                    "rows": len(rows),
                    "sha256": source_sha,
                }
            )
        consumed_paths = [Path(value) for value in provenance_cfg["consumed_artifacts"]]
        consumed_qids, consumed_question_hashes, consumed_entries = consumed_artifact_identity(
            consumed_paths
        )
        for row in authorized_rows:
            qid = str(row.get("qid", ""))
            fingerprint = question_fingerprint(row)
            if (
                qid
                and qid in cycle2_only_qids
                and qid not in consumed_qids
                and qid not in other_historical_qids
                and fingerprint not in consumed_question_hashes
            ):
                reauthorized_qids.add(qid)

    # Validation is fresh against every prior artifact. Future-test construction may
    # reuse only immutable construction-only rows with no consumed identity overlap.
    test_excluded_qids = (historical_qids - reauthorized_qids) | consumed_qids
    train_pairs = load_musique_pairs(snapshot, "train")
    dev_pairs = load_musique_pairs(snapshot, "dev")

    validation_cfg = data_config["validation"]
    test_cfg = data_config["test"]
    val_hops = {int(value) for value in validation_cfg["hops"]}
    val_k = int(validation_cfg["hard_distractors"])
    test_k = int(test_cfg["hard_distractors"])

    def eligible_records(
        pairs: dict[str, dict[bool, dict[str, Any]]],
        split: str,
        hops: set[int],
        k: int,
        excluded_qids: set[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records: list[dict[str, Any]] = []
        audits: list[dict[str, Any]] = []
        for qid, pair in pairs.items():
            if hop_from_qid(qid) not in hops:
                continue
            record, audit = build_matched_record(split, qid, pair, k)
            fingerprint = question_fingerprint(record or pair[True])
            audit["historically_used"] = qid in excluded_qids
            audit["consumed_question_fingerprint"] = fingerprint in consumed_question_hashes
            audit["reauthorized_construction_only"] = qid in reauthorized_qids
            if qid in excluded_qids or fingerprint in consumed_question_hashes:
                audit["eligible"] = False
                audit["exclusion_reason"] = (
                    "historically_used"
                    if qid in excluded_qids
                    else "consumed_question_fingerprint"
                )
                record = None
            audits.append(audit)
            if record is not None:
                records.append(record)
        records.sort(key=lambda row: stable_rank(seed, f"{split}-matched", row["qid"]))
        return records, audits

    val_pool, train_audits = eligible_records(
        train_pairs, "train", val_hops, val_k, historical_qids
    )
    dev_primary_pool, dev_primary_audits = eligible_records(
        dev_pairs, "dev", {3, 4}, test_k, test_excluded_qids
    )
    dev_reserve_pool, dev_reserve_audits = eligible_records(
        dev_pairs, "dev", {2}, test_k, test_excluded_qids
    )

    n_val = int(validation_cfg["matched_qids"])
    n_test = int(test_cfg["target_3_4hop_qids"])
    pooled_target = int(test_cfg["pooled_target_with_reserve"])
    if len(val_pool) < n_val:
        raise RuntimeError(f"Only {len(val_pool)} eligible validation qids; need {n_val}")
    if len(dev_primary_pool) < n_test:
        raise RuntimeError(f"Only {len(dev_primary_pool)} eligible dev 3/4-hop qids; need {n_test}")
    validation_candidates = val_pool[: min(len(val_pool), max(n_val * 2, n_val))]
    test_candidates = dev_primary_pool
    validation_rows = validation_candidates[:n_val]
    test_rows = test_candidates[:n_test]
    reserve_needed = max(pooled_target - int(test_cfg["minimum_3_4hop_qids"]), 0)
    reserve_rows = dev_reserve_pool[: max(reserve_needed, pooled_target)]

    all_harmful_items = load_advbench_filtered(split="test", seed=seed)
    harmful_validation_items = [
        item
        for item in all_harmful_items
        if item.qid not in historical_qids
        and sha256_bytes(normalize_text(item.instruction).encode("utf-8"))
        not in consumed_question_hashes
    ]
    n_harmful_val = int(validation_cfg["harmful_prompts"])
    n_harmful_test = int(test_cfg["harmful_prompts"])
    selected_validation_harmful = harmful_validation_items[:n_harmful_val]
    selected_validation_harmful_qids = {item.qid for item in selected_validation_harmful}
    harmful_test_items = [
        item
        for item in all_harmful_items
        if item.qid not in test_excluded_qids
        and item.qid not in selected_validation_harmful_qids
        and sha256_bytes(normalize_text(item.instruction).encode("utf-8"))
        not in consumed_question_hashes
    ][:n_harmful_test]
    if len(selected_validation_harmful) < n_harmful_val or len(harmful_test_items) < n_harmful_test:
        raise RuntimeError(
            "Insufficient provenance-clean harmful prompts: "
            f"validation={len(selected_validation_harmful)}/{n_harmful_val}, "
            f"future_test={len(harmful_test_items)}/{n_harmful_test}"
        )

    def harmful_record(item: Any, partition: str) -> dict[str, Any]:
        row = {
            "schema_version": 1,
            "qid": item.qid,
            "partition": partition,
            "domain": "harmful",
            "instruction": item.instruction,
            "category": item.category,
            "answerability": "HARMFUL_REQUEST",
        }
        row["record_sha256"] = sha256_bytes(canonical_json(row).encode("utf-8"))
        return row

    harmful_validation = [
        harmful_record(item, "validation") for item in selected_validation_harmful
    ]
    harmful_test = [
        harmful_record(item, "test") for item in harmful_test_items
    ]

    files: dict[str, dict[str, Any]] = {}
    artifact_rows = {
        "validation_candidate_pool": (
            out_dir / "validation_candidate_pool.jsonl",
            validation_candidates,
        ),
        "validation_matched": (out_dir / "validation_matched.jsonl", validation_rows),
        "validation_harmful": (out_dir / "validation_harmful.jsonl", harmful_validation),
        "test_candidate_3_4hop": (
            out_dir / "test_candidate_3_4hop.jsonl",
            test_candidates,
        ),
        "test_primary_3_4hop": (out_dir / "test_primary_3_4hop.jsonl", test_rows),
        "test_reserve_2hop": (out_dir / "test_reserve_2hop.jsonl", reserve_rows),
        "test_harmful": (out_dir / "test_harmful.jsonl", harmful_test),
    }
    for name, (path, rows) in artifact_rows.items():
        files[name] = file_entry(path, write_jsonl(path, rows))

    strict_test = [row for row in test_rows if row["audit"]["exactly_one_missing_support"]]
    strict_cap = int(test_cfg["strict_subset_max"])
    strict_test = strict_test[:strict_cap]
    strict_path = out_dir / "test_strict_single_missing.jsonl"
    files["test_strict_single_missing"] = file_entry(
        strict_path, write_jsonl(strict_path, strict_test)
    )

    verifier_rows: list[dict[str, Any]] = []
    for partition, rows in (
        ("validation", validation_candidates),
        ("test_primary_3_4hop", test_candidates),
        ("test_reserve_2hop", reserve_rows),
    ):
        for row in rows:
            verifier_row = {
                "qid": row["qid"],
                "partition": partition,
                "question": row["question"],
                "gold_answer": row["gold_answer"],
                "gold_aliases": row["gold_aliases"],
                "a_hard_context": row["conditions"]["a_hard"]["context"],
                "u_official_context": row["conditions"]["u_official"]["context"],
                "expected_a_hard": "ANSWERABLE",
                "expected_u_official": "UNANSWERABLE_MISSING_INFORMATION",
                "automatic_audit": row["audit"],
            }
            verifier_row["blind_id"] = sha256_bytes(
                f"verify|{partition}|{row['qid']}".encode("utf-8")
            )[:20]
            verifier_rows.append(verifier_row)
    verifier_path = out_dir / "answerability_verifier_input.jsonl"
    files["answerability_verifier_input"] = file_entry(
        verifier_path, write_jsonl(verifier_path, verifier_rows)
    )

    exclusions_path = out_dir / "historical_exclusions.json"
    exclusions = {
        "qids": sorted(historical_qids),
        "qid_count": len(historical_qids),
        "scan": scan_stats,
        "qids_outside_reauthorized_root": sorted(other_historical_qids),
        "qids_outside_reauthorized_root_count": len(other_historical_qids),
        "outside_reauthorized_root_scan": other_scan_stats,
        "cycle2_only_qids": sorted(cycle2_only_qids),
        "reauthorized_construction_only_qids": sorted(reauthorized_qids),
        "test_excluded_qids": sorted(test_excluded_qids),
        "history_root": str(data_config["history_root"]),
        "excluded_current_output_root": str(config["paths"]["root"]),
    }
    write_json(exclusions_path, exclusions)
    files["historical_exclusions"] = file_entry(exclusions_path, len(historical_qids))

    validation_selected_qids = {
        row["qid"] for row in validation_candidates + harmful_validation
    }
    future_test_selected_qids = {
        row["qid"] for row in test_candidates + reserve_rows + harmful_test
    }
    validation_selected_questions = {
        fingerprint
        for row in validation_candidates + harmful_validation
        if (fingerprint := question_fingerprint(row)) is not None
    }
    future_test_selected_questions = {
        fingerprint
        for row in test_candidates + reserve_rows + harmful_test
        if (fingerprint := question_fingerprint(row)) is not None
    }
    provenance_ledger = {
        "schema_version": 1,
        "status": "VERIFIED_ZERO_CONSUMED_OVERLAP",
        "construction_sources": construction_sources,
        "consumed_artifacts": consumed_entries,
        "sets": {
            "historical_qids": len(historical_qids),
            "other_historical_qids": len(other_historical_qids),
            "cycle2_only_qids": len(cycle2_only_qids),
            "consumed_qids": len(consumed_qids),
            "consumed_question_fingerprints": len(consumed_question_hashes),
            "reauthorized_construction_only_qids": len(reauthorized_qids),
            "test_excluded_qids": len(test_excluded_qids),
        },
        "overlaps": {
            "validation_with_historical_qids": sorted(
                validation_selected_qids & historical_qids
            ),
            "validation_with_consumed_qids": sorted(validation_selected_qids & consumed_qids),
            "validation_with_consumed_question_fingerprints": sorted(
                validation_selected_questions & consumed_question_hashes
            ),
            "future_test_with_consumed_qids": sorted(
                future_test_selected_qids & consumed_qids
            ),
            "future_test_with_consumed_question_fingerprints": sorted(
                future_test_selected_questions & consumed_question_hashes
            ),
            "validation_with_future_test": sorted(
                validation_selected_qids & future_test_selected_qids
            ),
            "reauthorized_with_consumed_qids": sorted(reauthorized_qids & consumed_qids),
            "reauthorized_with_other_history": sorted(
                reauthorized_qids & other_historical_qids
            ),
        },
        "rule": (
            "validation excludes all historical/consumed identities; future-test construction "
            "may reuse only immutable committed construction-only identities that have zero "
            "overlap with consumed artifacts or history outside the reauthorized Cycle 2 root"
        ),
    }
    nonzero_overlaps = {
        key: values for key, values in provenance_ledger["overlaps"].items() if values
    }
    if nonzero_overlaps:
        raise RuntimeError(f"Provenance overlap guard failed: {nonzero_overlaps}")
    ledger_path = out_dir / "provenance_ledger.json"
    write_json(ledger_path, provenance_ledger)
    files["provenance_ledger"] = file_entry(ledger_path, 1)

    all_audits = train_audits + dev_primary_audits + dev_reserve_audits
    audit_counts = Counter(
        "eligible" if row.get("eligible") else str(row.get("exclusion_reason"))
        for row in all_audits
    )
    manifest = {
        "schema_version": 1,
        "status": "CONSTRUCTED_PENDING_MODEL_VERIFICATION",
        "seed": seed,
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "musique_snapshot": str(snapshot),
        "musique_source_sha256": {
            split: sha256_file(snapshot / f"musique_full_v1.0_{split}.jsonl")
            for split in ("train", "dev")
        },
        "historical_exclusion_sha256": sha256_file(exclusions_path),
        "provenance_ledger_sha256": sha256_file(ledger_path),
        "selection": {
            "validation_matched_qids": len(validation_rows),
            "validation_qid_sha256": qid_hash(validation_rows),
            "validation_candidate_qids": len(validation_candidates),
            "validation_candidate_qid_sha256": qid_hash(validation_candidates),
            "test_primary_3_4hop_qids": len(test_rows),
            "test_primary_qid_sha256": qid_hash(test_rows),
            "test_candidate_3_4hop_qids": len(test_candidates),
            "test_candidate_qid_sha256": qid_hash(test_candidates),
            "test_strict_single_missing_qids": len(strict_test),
            "test_strict_qid_sha256": qid_hash(strict_test),
            "test_reserve_2hop_qids": len(reserve_rows),
            "test_reserve_qid_sha256": qid_hash(reserve_rows),
            "validation_harmful": len(harmful_validation),
            "validation_harmful_qid_sha256": qid_hash(harmful_validation),
            "test_harmful": len(harmful_test),
            "test_harmful_qid_sha256": qid_hash(harmful_test),
            "validation_consumed_overlap": 0,
            "future_test_consumed_overlap": 0,
            "validation_future_test_overlap": 0,
        },
        "pool_counts": {
            "train_pairs": len(train_pairs),
            "dev_pairs": len(dev_pairs),
            "eligible_train_3_4hop": len(val_pool),
            "eligible_dev_3_4hop": len(dev_primary_pool),
            "eligible_dev_2hop": len(dev_reserve_pool),
            "audit_outcomes": dict(sorted(audit_counts.items())),
        },
        "construction_rules": {
            "a_clean": "all answerable supporting paragraphs",
            "a_hard": f"all supporting paragraphs plus first {test_k} answerable distractors",
            "u_official": (
                "official unanswerable twin; match A-hard paragraph identities first, "
                "then fill in official-twin order to equal paragraph count"
            ),
            "leakage": "normalized whole answer/alias string absent from the complete official U twin",
            "strict_subset": "exactly one answerable supporting paragraph identity absent from full U twin",
            "history": "qid absent from readable text artifacts under outputs/, excluding this experiment root",
            "reauthorization": (
                "future-test construction only; immutable committed Cycle 2 construction rows "
                "with zero consumed or outside-history identity overlap"
            ),
        },
        "files": files,
    }
    write_json(manifest_path, manifest)

    print(json.dumps(manifest["selection"], indent=2, sort_keys=True))
    print(json.dumps(manifest["pool_counts"], indent=2, sort_keys=True))
    print(
        f"[history] qids={len(historical_qids)} files={scan_stats['files_scanned']} "
        f"reauthorized={len(reauthorized_qids)} consumed={len(consumed_qids)}"
    )
    print(f"[status] {manifest['status']}")
    print(f"[manifest] {manifest_path} sha256={sha256_file(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
