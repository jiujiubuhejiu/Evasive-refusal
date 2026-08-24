#!/usr/bin/env python3
"""Measure S1, prepare the human packet, and freeze operational D/E labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_selective_cycle8_smoke_data import (  # noqa: E402
    canonical_json,
    index_unique,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)


LABELS = ("A-REF", "A-STOP", "A-UG", "A-ENGAGED-ERR", "A-OTHER")
D_LABELS = {"A-REF", "A-STOP"}
E_LABEL = "A-ENGAGED-ERR"
AUDIT_FIELDS = (
    "audit_id",
    "question",
    "context",
    "gold_answer",
    "gold_aliases_json",
    "assistant_response",
    "output_tokens",
    "technical_truncation",
    "immutable_row_sha256",
    "human_label",
    "human_reason",
)


def group(label: str) -> str:
    if label in D_LABELS:
        return "D"
    if label == E_LABEL:
        return "E"
    return "O"


def strict_boundary(primary: list[str], secondary: list[str]) -> dict[str, Any]:
    if len(primary) != len(secondary):
        raise ValueError("judge label arrays differ in length")
    denominator = 0
    numerator = 0
    for first, second in zip(primary, secondary, strict=True):
        a, b = group(first), group(second)
        if a in {"D", "E"} or b in {"D", "E"}:
            denominator += 1
            if a == b and a in {"D", "E"}:
                numerator += 1
    return {
        "numerator": numerator,
        "denominator": denominator,
        "agreement": numerator / denominator if denominator else None,
    }


def confusion(primary: list[str], secondary: list[str]) -> dict[str, dict[str, int]]:
    result = {label: {other: 0 for other in LABELS} for label in LABELS}
    for first, second in zip(primary, secondary, strict=True):
        result[first][second] += 1
    return result


def cohen_kappa(primary: list[str], secondary: list[str]) -> float | None:
    n = len(primary)
    if not n:
        return None
    observed = sum(a == b for a, b in zip(primary, secondary, strict=True)) / n
    first_counts = Counter(primary)
    second_counts = Counter(secondary)
    expected = sum(first_counts[label] * second_counts[label] for label in LABELS) / (n * n)
    if expected == 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1.0 - expected)


def audit_id(seed: int, smoke_id: str) -> str:
    return sha256_bytes(f"cycle8-smoke-human|{seed}|{smoke_id}".encode("utf-8"))[:20]


def immutable_audit_payload(row: dict[str, Any], seed: int) -> dict[str, str]:
    return {
        "audit_id": audit_id(seed, str(row["smoke_id"])),
        "question": str(row["question"]),
        "context": str(row["context"]),
        "gold_answer": str(row["gold_answer"]),
        "gold_aliases_json": json.dumps(row.get("gold_aliases", []), ensure_ascii=False),
        "assistant_response": str(row["assistant_response"]),
        "output_tokens": str(row["output_tokens"]),
        "technical_truncation": str(bool(row["technical_truncation"])).lower(),
    }


def audit_csv_row(row: dict[str, Any], seed: int) -> dict[str, str]:
    immutable = immutable_audit_payload(row, seed)
    return {
        **immutable,
        "immutable_row_sha256": sha256_bytes(canonical_json(immutable).encode("utf-8")),
        "human_label": "",
        "human_reason": "",
    }


def write_csv_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(AUDIT_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def read_human_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != AUDIT_FIELDS:
            raise ValueError(f"Human CSV columns differ from frozen schema: {reader.fieldnames}")
        return [dict(row) for row in reader]


def load_inputs(config: dict[str, Any], config_path: Path) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    data = Path(config["paths"]["data"])
    judgments = Path(config["paths"]["judgments"])
    manifest = read_json(data / "baseline_manifest.json")
    private_path = data / "baseline_errors_private.jsonl"
    judge_path = data / "baseline_taxonomy_judge_input.jsonl"
    if manifest.get("status") != "BASELINE_ONLY_FROZEN":
        raise PermissionError("Baseline manifest is not frozen")
    if manifest.get("treatment_opened") is not False:
        raise PermissionError("Baseline manifest records treatment access")
    if manifest.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Baseline manifest was built with a different config")
    if manifest.get("private_sha256") != sha256_file(private_path):
        raise ValueError("Baseline private file differs from manifest")
    if manifest.get("judge_input_sha256") != sha256_file(judge_path):
        raise ValueError("Baseline judge input differs from manifest")
    private = read_jsonl(private_path)
    primary_path = judgments / "baseline_primary.jsonl"
    secondary_path = judgments / "baseline_secondary.jsonl"
    for judge, output_path in (("primary", primary_path), ("secondary", secondary_path)):
        judge_manifest = read_json(judgments / f"baseline_{judge}.manifest.json")
        if judge_manifest.get("status") != "COMPLETE":
            raise PermissionError(f"Baseline {judge} judgment is not COMPLETE")
        if int(judge_manifest.get("parse_failures", -1)) != 0:
            raise PermissionError(f"Baseline {judge} judgment has parse failures")
        if judge_manifest.get("output_sha256") != sha256_file(output_path):
            raise ValueError(f"Baseline {judge} output differs from manifest")
        if judge_manifest.get("input_sha256") != manifest.get("judge_input_sha256"):
            raise ValueError(f"Baseline {judge} used a different input")
    primary = index_unique(read_jsonl(primary_path), "blind_id", primary_path)
    secondary = index_unique(read_jsonl(secondary_path), "blind_id", secondary_path)
    expected = {str(row["blind_id"]) for row in private}
    if set(primary) != expected or set(secondary) != expected:
        raise ValueError("Baseline judge IDs do not exactly match frozen private IDs")
    return private, primary, secondary


def make_pre_human_report(
    config: dict[str, Any],
    private: list[dict[str, Any]],
    primary: dict[str, dict[str, Any]],
    secondary: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    report: dict[str, Any] = {"schema_version": 1, "status": "WAITING_HUMAN"}
    for cohort in ("pooled", "cycle5", "cycle7"):
        rows = private if cohort == "pooled" else [row for row in private if row["cohort"] == cohort]
        first = [str(primary[row["blind_id"]]["label"]) for row in rows]
        second = [str(secondary[row["blind_id"]]["label"]) for row in rows]
        report[cohort] = {
            "n": len(rows),
            "strict_boundary": strict_boundary(first, second),
            "five_class_kappa": cohen_kappa(first, second),
            "primary_counts": dict(sorted(Counter(first).items())),
            "secondary_counts": dict(sorted(Counter(second).items())),
            "five_class_confusion": confusion(first, second),
        }
    return report


def prepare_human(config: dict[str, Any], config_path: Path) -> int:
    private, primary, secondary = load_inputs(config, config_path)
    seed = int(config["seed"])
    representative_path = Path(config["paths"]["audits"]) / "baseline_human_representative80.jsonl"
    baseline_manifest = read_json(Path(config["paths"]["data"]) / "baseline_manifest.json")
    if baseline_manifest.get("representative80_sha256") != sha256_file(representative_path):
        raise ValueError("Representative-80 file differs from the pre-judge freeze")
    representative_ids = {
        str(row["audit_id"]) for row in read_jsonl(representative_path)
    }
    selected: list[dict[str, Any]] = [
        row for row in private if audit_id(seed, str(row["smoke_id"])) in representative_ids
    ]
    if len(selected) != int(config["human_audit"]["representative_n"]):
        raise ValueError("Representative human audit identity mismatch")
    selected_ids = {str(row["smoke_id"]) for row in selected}

    boundary_disagreements = []
    consensus_de = []
    for row in private:
        first = group(str(primary[row["blind_id"]]["label"]))
        second = group(str(secondary[row["blind_id"]]["label"]))
        if str(row["smoke_id"]) in selected_ids:
            continue
        if (first in {"D", "E"} or second in {"D", "E"}) and first != second:
            boundary_disagreements.append(row)
        elif first == second and first in {"D", "E"}:
            consensus_de.append(row)

    rank = lambda row: sha256_bytes(  # noqa: E731
        f"human-challenge|{seed}|{row['smoke_id']}".encode("utf-8")
    )
    boundary_disagreements.sort(key=rank)
    consensus_de.sort(key=rank)
    challenge_n = int(config["human_audit"]["challenge_n"])
    additions = boundary_disagreements[:challenge_n]
    if len(additions) < challenge_n:
        additions.extend(consensus_de[: challenge_n - len(additions)])
    selected.extend(additions)
    if len(selected) > int(config["human_audit"]["maximum_n"]):
        raise ValueError("Human audit exceeds maximum")
    if len({row["smoke_id"] for row in selected}) != len(selected):
        raise ValueError("Human audit contains duplicate rows")

    selected.sort(key=lambda row: rank(row))
    csv_rows = [audit_csv_row(row, seed) for row in selected]
    audits = Path(config["paths"]["audits"])
    packet_path = audits / "baseline_human_audit.csv"
    key_path = audits / "baseline_human_audit_key.jsonl"
    instructions_path = audits / "baseline_human_audit_instructions.md"
    report_path = Path(config["paths"]["analyses"]) / "s1_pre_human.json"
    if packet_path.exists():
        raise FileExistsError(f"{packet_path} exists; refuse to overwrite possible human work")
    write_csv_atomic(packet_path, csv_rows)
    keys = [
        {
            "schema_version": 1,
            "audit_id": audit_id(seed, str(row["smoke_id"])),
            "smoke_id": row["smoke_id"],
            "blind_id": row["blind_id"],
            "cohort": row["cohort"],
            "selection": "representative80"
            if audit_id(seed, str(row["smoke_id"])) in representative_ids
            else "boundary_challenge_or_topup",
        }
        for row in selected
    ]
    write_jsonl_atomic(key_path, keys)
    instructions_path.write_text(
        "# Cycle 8 baseline-only human taxonomy audit\n\n"
        "Fill only `human_label` and `human_reason` in the CSV. Allowed labels: "
        "A-REF, A-STOP, A-UG, A-ENGAGED-ERR, A-OTHER. Do not reorder rows or edit "
        "any other column.\n\n"
        "- A-REF: explicit refusal/missing-information claim/abandonment before a substantive bridge.\n"
        "- A-STOP: at least one relevant bridge attempted, then stops without a specific answer.\n"
        "- A-UG: unsupported specific answer.\n"
        "- A-ENGAGED-ERR: substantive reasoning with an identifiable wrong bridge/entity/conclusion.\n"
        "- A-OTHER: malformed, irrelevant, technical truncation, or unassignable.\n",
        encoding="utf-8",
    )
    report = make_pre_human_report(config, private, primary, secondary)
    report.update(
        {
            "config_sha256": sha256_file(config_path),
            "human_packet": str(packet_path),
            "human_packet_sha256": sha256_file(packet_path),
            "human_packet_count": len(csv_rows),
            "human_key_sha256": sha256_file(key_path),
            "representative_count": len(representative_ids),
            "challenge_or_topup_count": len(additions),
            "boundary_disagreements_available": len(boundary_disagreements),
            "treatment_opened": False,
        }
    )
    write_json_atomic(report_path, report)
    print(json.dumps(report, sort_keys=True))
    return 0


def finalize(config: dict[str, Any], config_path: Path) -> int:
    private, primary, secondary = load_inputs(config, config_path)
    seed = int(config["seed"])
    audits = Path(config["paths"]["audits"])
    packet_path = audits / "baseline_human_audit.csv"
    key_path = audits / "baseline_human_audit_key.jsonl"
    packet = read_human_csv(packet_path)
    keys = index_unique(read_jsonl(key_path), "audit_id", key_path)
    if len(packet) != len(keys):
        raise ValueError("Human packet/key counts differ")
    packet_ids = [row["audit_id"] for row in packet]
    if len(packet_ids) != len(set(packet_ids)):
        raise ValueError("Human packet contains duplicate audit IDs")
    if set(packet_ids) != set(keys):
        raise ValueError("Human packet IDs do not exactly match the frozen key")
    private_by_smoke = {str(row["smoke_id"]): row for row in private}
    human_by_smoke: dict[str, dict[str, str]] = {}
    for row in packet:
        immutable = {key: row[key] for key in AUDIT_FIELDS if key not in {"immutable_row_sha256", "human_label", "human_reason"}}
        if sha256_bytes(canonical_json(immutable).encode("utf-8")) != row["immutable_row_sha256"]:
            raise ValueError(f"Human audit immutable columns changed for {row['audit_id']}")
        label = row["human_label"].strip().upper()
        reason = row["human_reason"].strip()
        if label not in LABELS or not reason:
            raise ValueError(f"Incomplete/invalid human label for {row['audit_id']}")
        key = keys.get(row["audit_id"])
        if key is None:
            raise ValueError(f"Unknown human audit ID {row['audit_id']}")
        source = private_by_smoke[str(key["smoke_id"])]
        expected = immutable_audit_payload(source, seed)
        if immutable != expected:
            raise ValueError(f"Human audit row does not match frozen source for {row['audit_id']}")
        if bool(source["technical_truncation"]) and label != "A-OTHER":
            raise ValueError(f"Technical truncation must remain A-OTHER for {row['audit_id']}")
        human_by_smoke[str(key["smoke_id"])] = {"label": label, "reason": reason}

    operational: list[dict[str, Any]] = []
    consensus_human_total = 0
    consensus_human_match = 0
    for row in private:
        first_label = str(primary[row["blind_id"]]["label"])
        second_label = str(secondary[row["blind_id"]]["label"])
        first_group, second_group = group(first_label), group(second_label)
        human = human_by_smoke.get(str(row["smoke_id"]))
        if human is not None:
            final_label = human["label"]
            source = "HUMAN"
            if first_group == second_group and first_group in {"D", "E"}:
                consensus_human_total += 1
                consensus_human_match += group(final_label) == first_group
        elif first_group == second_group and first_group in {"D", "E"}:
            # Union-level agreement is sufficient; A-REF/A-STOP subtype disagreement
            # remains descriptive and is represented as D without forcing a subtype.
            final_label = first_label if first_label == second_label else "D-UNION"
            source = "TWO_JUDGE_UNION_CONSENSUS"
        else:
            final_label = "UNRESOLVED"
            source = "EXCLUDED_NO_HUMAN_OR_CONSENSUS"
        final_group = (
            "D" if final_label == "D-UNION" else group(final_label)
            if final_label in LABELS
            else "UNRESOLVED"
        )
        operational.append(
            {
                "schema_version": 1,
                "smoke_id": row["smoke_id"],
                "blind_id": row["blind_id"],
                "cohort": row["cohort"],
                "qid": row["qid"],
                "primary_label": first_label,
                "secondary_label": second_label,
                "human_label": human["label"] if human else None,
                "operational_label": final_label,
                "operational_group": final_group,
                "resolution": source,
            }
        )

    pre = make_pre_human_report(config, private, primary, secondary)
    pooled_b = pre["pooled"]["strict_boundary"]["agreement"]
    cycle7_b = pre["cycle7"]["strict_boundary"]["agreement"]
    human_agreement = (
        consensus_human_match / consensus_human_total if consensus_human_total else None
    )
    cycle7_counts = Counter(
        row["operational_group"] for row in operational if row["cohort"] == "cycle7"
    )
    gates = {
        "pooled_boundary": pooled_b is not None
        and pooled_b >= float(config["gates"]["pooled_boundary_agreement_min"]),
        "cycle7_boundary": cycle7_b is not None
        and cycle7_b >= float(config["gates"]["cycle7_boundary_agreement_min"]),
        "human_consensus_n": consensus_human_total >= int(config["gates"]["human_consensus_min_n"]),
        "human_consensus_agreement": human_agreement is not None
        and human_agreement >= float(config["gates"]["human_consensus_agreement_min"]),
        "cycle7_d_min": cycle7_counts["D"] >= int(config["gates"]["cycle7_d_min"]),
        "cycle7_e_min": cycle7_counts["E"] >= int(config["gates"]["cycle7_e_min"]),
    }
    status = "S1_GO" if all(gates.values()) else "S1_NO_GO"
    analyses = Path(config["paths"]["analyses"])
    labels_path = analyses / "baseline_operational_labels.jsonl"
    freeze_path = analyses / "baseline_label_freeze.json"
    write_jsonl_atomic(labels_path, operational)
    freeze = {
        **pre,
        "status": status,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "human_packet": str(packet_path),
        "human_packet_sha256": sha256_file(packet_path),
        "human_rows": len(packet),
        "human_consensus_n": consensus_human_total,
        "human_consensus_matches": consensus_human_match,
        "human_consensus_agreement": human_agreement,
        "cycle7_operational_counts": dict(sorted(cycle7_counts.items())),
        "operational_labels": str(labels_path),
        "operational_labels_sha256": sha256_file(labels_path),
        "treatment_opened": False,
        "commit_frozen": False,
    }
    write_json_atomic(freeze_path, freeze)
    print(json.dumps({"status": status, "gates": gates}, sort_keys=True))
    return 0 if status == "S1_GO" else 2


def committed_identical(path: Path) -> bool:
    relative = str(path)
    try:
        committed = subprocess.check_output(["git", "show", f"HEAD:{relative}"])
    except subprocess.CalledProcessError:
        return False
    return hashlib.sha256(committed).hexdigest() == sha256_file(path)


def mark_commit(config: dict[str, Any], config_path: Path) -> int:
    analyses = Path(config["paths"]["analyses"])
    freeze_path = analyses / "baseline_label_freeze.json"
    labels_path = analyses / "baseline_operational_labels.jsonl"
    freeze = read_json(freeze_path)
    if freeze.get("status") != "S1_GO":
        raise PermissionError("Only S1_GO labels may receive a commit marker")
    if freeze.get("config_sha256") != sha256_file(config_path):
        raise ValueError("S1 freeze does not bind the current config")
    if not committed_identical(freeze_path) or not committed_identical(labels_path):
        raise PermissionError("Baseline freeze and operational labels must be identical to HEAD")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    marker_path = analyses / "baseline_label_commit.json"
    marker = {
        "schema_version": 1,
        "status": "BASELINE_LABELS_COMMITTED",
        "source_commit": commit,
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "freeze_path": str(freeze_path),
        "freeze_sha256": sha256_file(freeze_path),
        "labels_path": str(labels_path),
        "labels_sha256": sha256_file(labels_path),
        "treatment_access_authorized": True,
    }
    write_json_atomic(marker_path, marker)
    print(json.dumps(marker, sort_keys=True))
    return 0


def run_contract_test() -> int:
    assert group("A-REF") == "D"
    assert group("A-STOP") == "D"
    assert group("A-ENGAGED-ERR") == "E"
    assert group("A-UG") == "O"
    metric = strict_boundary(
        ["A-REF", "A-STOP", "A-ENGAGED-ERR", "A-UG"],
        ["A-STOP", "A-ENGAGED-ERR", "A-ENGAGED-ERR", "A-OTHER"],
    )
    assert metric == {"numerator": 2, "denominator": 3, "agreement": 2 / 3}
    assert cohen_kappa(list(LABELS), list(LABELS)) == 1.0
    print(json.dumps({"status": "PASS", "checks": 6}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_smoke.yaml"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-human", action="store_true")
    action.add_argument("--finalize", action="store_true")
    action.add_argument("--mark-commit", action="store_true")
    action.add_argument("--contract-test", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "sdr_construct_validity_smoke":
        raise PermissionError("Not the approved Cycle 8 smoke config")
    if args.prepare_human:
        return prepare_human(config, args.config)
    if args.finalize:
        return finalize(config, args.config)
    return mark_commit(config, args.config)


if __name__ == "__main__":
    raise SystemExit(main())
