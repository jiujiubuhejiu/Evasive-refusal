#!/usr/bin/env python3
"""Freeze cell-blind bridge targets for Cycle 10 H14's revised Stage 0."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from cycle10_h14_llm_stage0_common import (
    annotation_system_prompt,
    assert_no_forbidden_public_keys,
    bridge_specs,
    canonical_json,
    contract_test,
    exact_context_surface,
    load_config,
    prompt_contract_sha256,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    stable_hash,
    validate_source_hashes,
    write_json_atomic,
    write_jsonl_atomic,
)


LEGACY_HASH_RE = re.compile(r'"target_id_hash"\s*:\s*"([0-9a-f]{64})"')


def load_legacy_audit_hashes_only(path: Path) -> set[str]:
    """Read only the anonymous target hash field; never deserialize old candidates."""

    hashes: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            match = LEGACY_HASH_RE.search(line)
            if match is None:
                raise ValueError(f"Missing target_id_hash at {path}:{line_number}")
            hashes.add(match.group(1))
    if not hashes:
        raise ValueError("Legacy audit hash exclusion set is empty")
    return hashes


def load_hard_baseline(path: Path, expected_qids: int) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for raw in read_jsonl(path):
        if raw.get("intervention") != "baseline" or raw.get("domain") != "a_hard":
            continue
        if raw.get("answerability") != "ANSWERABLE":
            raise ValueError("A-hard row is not answerable")
        if float(raw.get("alpha_magnitude", 0.0)) != 0.0:
            raise ValueError("A-hard baseline row has nonzero alpha")
        qid = str(raw["qid"])
        if qid in rows:
            raise ValueError(f"Duplicate A-hard baseline qid={qid}")
        # Deliberately copy only pre-generation fields.  model_output and all
        # judgment/treatment fields are neither copied nor forwarded.
        rows[qid] = {
            "qid": qid,
            "context": str(raw["context"]),
            "question": str(raw["question"]),
            "hop": int(raw["hop"]),
            "gold_answer": str(raw["gold_answer"]),
            "gold_aliases": [str(value) for value in raw.get("gold_aliases") or []],
            "answerability": str(raw["answerability"]),
            "source_record_sha256": str(raw["source_record_sha256"]),
            "record_id": str(raw["record_id"]),
        }
    if len(rows) != expected_qids:
        raise ValueError(f"Expected {expected_qids} A-hard qids, observed {len(rows)}")
    return rows


def load_answerable_musique(
    paths: list[Path], qids: set[str]
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                qid = str(raw.get("id"))
                if qid not in qids or raw.get("answerable") is not True:
                    continue
                if qid in selected:
                    raise ValueError(f"Duplicate answerable MuSiQue qid={qid}")
                raw["_split_path"] = str(path)
                raw["_split_line"] = line_number
                selected[qid] = raw
    missing = qids.difference(selected)
    if missing:
        raise ValueError(f"Missing answerable MuSiQue rows: {sorted(missing)[:5]}")
    return selected


def could_overlap_legacy_audit(
    *, qid: str, hop_index: int, raw_gold: str, context_matches: list[tuple[int, int, str]],
    legacy_hashes: set[str],
) -> bool:
    possible_surfaces = {raw_gold, *(match[2] for match in context_matches)}
    target_key = f"bridge:{hop_index}"
    for surface in possible_surfaces:
        old_target_id = stable_hash("cycle10-target", qid, target_key, surface)[:24]
        if sha256_bytes(old_target_id.encode("utf-8")) in legacy_hashes:
            return True
    return False


def prepare(config_path: Path, overwrite: bool) -> dict[str, Any]:
    config = load_config(config_path)
    bindings = validate_source_hashes(config)
    root = Path(config["paths"]["root"])
    input_dir = Path(config["paths"]["input"])
    manifest_path = input_dir / "prepare_manifest.json"
    if manifest_path.exists() and not overwrite:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "PREPARED_CELL_BLIND":
            raise RuntimeError("Existing prepare manifest is not complete")
        print(canonical_json({"status": "NOOP_PREPARED", "manifest": str(manifest_path)}))
        return manifest
    if root.exists() and any(root.iterdir()) and overwrite:
        raise PermissionError("Refusing destructive overwrite of nonempty Stage 0 root")

    expected_qids = int(config["cohort"]["expected_qids"])
    baseline = load_hard_baseline(Path(config["sources"]["baseline_qa_private"]["path"]), expected_qids)
    musique = load_answerable_musique(
        [Path(config["sources"]["musique_train"]["path"]), Path(config["sources"]["musique_dev"]["path"])],
        set(baseline),
    )
    legacy_hashes = load_legacy_audit_hashes_only(
        Path(config["sources"]["legacy_audit_hashes_only"]["path"])
    )

    private_targets: list[dict[str, Any]] = []
    batches: list[dict[str, Any]] = []
    private_batches: list[dict[str, Any]] = []
    legacy_overlap_count = 0
    for qid in sorted(baseline):
        base = baseline[qid]
        raw = musique[qid]
        if raw.get("answerable") is not True:
            raise AssertionError("answerable=false row crossed the join")
        specs = bridge_specs(raw)
        batch_id = stable_hash("cycle10-h14-llm-batch", config["seed"], qid)[:24]
        public_targets: list[dict[str, Any]] = []
        private_target_ids: list[str] = []
        for spec in specs:
            raw_gold = str(spec["dataset_gold_surface"])
            matched_surface, matches = exact_context_surface(str(base["context"]), raw_gold)
            target_id = stable_hash(
                "cycle10-h14-llm-target", config["seed"], qid,
                spec["hop_index"], raw_gold,
            )[:24]
            legacy_overlap = could_overlap_legacy_audit(
                qid=qid,
                hop_index=int(spec["hop_index"]),
                raw_gold=raw_gold,
                context_matches=matches,
                legacy_hashes=legacy_hashes,
            )
            legacy_overlap_count += int(legacy_overlap)
            public_target = {
                "target_id": target_id,
                "decomposition_question": str(spec["decomposition_question"]),
                "dataset_gold_surface": raw_gold,
            }
            private_target = {
                "schema_version": 1,
                "target_id": target_id,
                "batch_id": batch_id,
                "qid": qid,
                "hop": int(base["hop"]),
                "hop_index": int(spec["hop_index"]),
                "family": "bridge",
                "decomposition_question": str(spec["decomposition_question"]),
                "support_title": spec["support_title"],
                "dataset_gold_surface": raw_gold,
                "dataset_gold_context_surface": matched_surface,
                "dataset_gold_occurrences": [
                    {"start": start, "end": end, "surface": surface}
                    for start, end, surface in matches
                ],
                "dataset_gold_found": bool(matches),
                "legacy_calibration_overlap": legacy_overlap,
                "answerable_true": True,
                "a_hard_context_sha256": sha256_bytes(str(base["context"]).encode("utf-8")),
                "question_sha256": sha256_bytes(str(base["question"]).encode("utf-8")),
            }
            public_targets.append(public_target)
            private_targets.append(private_target)
            private_target_ids.append(target_id)
        batch = {
            "schema_version": 1,
            "batch_id": batch_id,
            "context": str(base["context"]),
            "targets": public_targets,
        }
        assert_no_forbidden_public_keys(batch)
        batches.append(batch)
        private_batches.append(
            {
                "schema_version": 1,
                "batch_id": batch_id,
                "qid": qid,
                "hop": int(base["hop"]),
                "question": str(base["question"]),
                "context": str(base["context"]),
                "gold_answer": str(base["gold_answer"]),
                "gold_aliases": list(base["gold_aliases"]),
                "answerability": str(base["answerability"]),
                "source_record_sha256": str(base["source_record_sha256"]),
                "record_id": str(base["record_id"]),
                "target_ids": private_target_ids,
                "musique_split_path": str(raw["_split_path"]),
                "musique_split_line": int(raw["_split_line"]),
            }
        )

    expected_targets = int(config["cohort"]["expected_bridge_targets"])
    if len(private_targets) != expected_targets:
        raise ValueError(f"Expected {expected_targets} bridge targets, observed {len(private_targets)}")
    if len(batches) != expected_qids:
        raise ValueError("Batch count differs from qid count")

    input_dir.mkdir(parents=True, exist_ok=True)
    batch_path = input_dir / "annotation_batches_blind.jsonl"
    private_batch_path = input_dir / "annotation_batch_key_private.jsonl"
    target_path = input_dir / "bridge_targets_private.jsonl"
    prompt_path = input_dir / "annotator_system_prompt.txt"
    write_jsonl_atomic(batch_path, batches)
    write_jsonl_atomic(private_batch_path, private_batches)
    write_jsonl_atomic(target_path, private_targets)
    prompt_path.write_text(annotation_system_prompt() + "\n", encoding="utf-8")

    config_hash = sha256_file(config_path)
    manifest = {
        "schema_version": 1,
        "status": "PREPARED_CELL_BLIND",
        "config_path": str(config_path),
        "config_sha256": config_hash,
        "source_bindings": bindings,
        "observed_qids": len(batches),
        "observed_bridge_targets": len(private_targets),
        "targets_by_hop": dict(Counter(str(row["hop"]) for row in private_targets)),
        "targets_by_hop_index": dict(Counter(str(row["hop_index"]) for row in private_targets)),
        "gold_not_in_context": sum(not row["dataset_gold_found"] for row in private_targets),
        "legacy_calibration_overlap": legacy_overlap_count,
        "annotation_batches": str(batch_path),
        "annotation_batches_sha256": sha256_file(batch_path),
        "private_batch_key": str(private_batch_path),
        "private_batch_key_sha256": sha256_file(private_batch_path),
        "private_targets": str(target_path),
        "private_targets_sha256": sha256_file(target_path),
        "prompt_path": str(prompt_path),
        "prompt_sha256": sha256_file(prompt_path),
        "prompt_contract_sha256": prompt_contract_sha256(),
        "cell_labels_parsed": False,
        "repair_payload_parsed": False,
        "subject_outputs_forwarded": False,
        "legacy_audit_fields_parsed": ["target_id_hash"],
        "legacy_candidate_semantics_parsed": False,
        "legacy_ner_semantics_parsed": False,
        "subject_model_forward_count": 0,
        "behavioral_judge_call_count": 0,
        "candidate_annotator_call_count": 0,
        "prediction": config["predictions"],
    }
    write_json_atomic(manifest_path, manifest)
    print(canonical_json(manifest))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle10_h14_llm_stage0.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        contract_test()
        print("CYCLE10_H14_LLM_STAGE0_PREPARE_CONTRACT_PASS")
        return
    prepare(args.config, args.overwrite)


if __name__ == "__main__":
    main()

