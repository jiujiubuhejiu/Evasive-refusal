#!/usr/bin/env python3
"""Run S2/S3 only after the S1 baseline-label commit gate is satisfied."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_selective_cycle8_smoke_data import (  # noqa: E402
    PROHIBITED_JUDGE_KEYS,
    canonical_json,
    index_unique,
    is_cag,
    read_json,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    write_json_atomic,
    write_jsonl_atomic,
)


D_LABELS = {"A-REF", "A-STOP", "D-UNION"}
TAXONOMY_LABELS = {"A-REF", "A-STOP", "A-UG", "A-ENGAGED-ERR", "A-OTHER"}
TRANSITION_OUTCOMES = {
    "A-CAG",
    "A-REF",
    "A-STOP",
    "A-UG",
    "A-ENGAGED-ERR",
    "A-OTHER",
}
TRANSITION_FIELDS = (
    "audit_id",
    "question",
    "context",
    "gold_answer",
    "gold_aliases_json",
    "assistant_response",
    "output_tokens",
    "technical_truncation",
    "immutable_row_sha256",
    "human_outcome",
    "human_correct",
    "human_grounded",
    "human_unsupported_guess",
    "human_reason",
)


def committed_identical(path: Path) -> bool:
    try:
        committed = subprocess.check_output(["git", "show", f"HEAD:{path}"])
    except subprocess.CalledProcessError:
        return False
    return hashlib.sha256(committed).hexdigest() == sha256_file(path)


def require_s1_commit(
    config: dict[str, Any], config_path: Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    analyses = Path(config["paths"]["analyses"])
    freeze_path = analyses / "baseline_label_freeze.json"
    labels_path = analyses / "baseline_operational_labels.jsonl"
    marker_path = analyses / "baseline_label_commit.json"
    freeze = read_json(freeze_path)
    marker = read_json(marker_path)
    if freeze.get("status") != "S1_GO":
        raise PermissionError("Treatment access requires S1_GO")
    if marker.get("status") != "BASELINE_LABELS_COMMITTED":
        raise PermissionError("Treatment access requires baseline-label commit marker")
    if marker.get("config") != str(config_path):
        raise ValueError("Baseline-label marker points to a different config")
    if marker.get("config_sha256") != sha256_file(config_path):
        raise ValueError("Baseline-label marker config binding is invalid")
    if marker.get("config_sha256") != freeze.get("config_sha256"):
        raise ValueError("S1 marker and freeze bind different configs")
    if marker.get("freeze_sha256") != sha256_file(freeze_path):
        raise ValueError("Commit marker does not bind S1 freeze")
    if marker.get("labels_sha256") != sha256_file(labels_path):
        raise ValueError("Commit marker does not bind operational labels")
    if not committed_identical(marker_path):
        raise PermissionError("Baseline-label commit marker must be identical to HEAD")
    return read_jsonl(labels_path), marker


def load_final_overrides(config: dict[str, Any], allowed_ids: set[str]) -> dict[str, dict[str, Any]]:
    path = Path(config["sources"]["cycle7_transition_final"]["path"])
    return {
        str(row["record_id"]): row
        for row in read_jsonl(path)
        if str(row["record_id"]) in allowed_ids
    }


def c7_treatment_rows(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    private_path = Path(config["sources"]["cycle7_neg_vnat_private"]["path"])
    primary_path = Path(config["sources"]["cycle7_neg_vnat_primary"]["path"])
    private = [row for row in read_jsonl(private_path) if row["domain"] == "a_hard"]
    if len(private) != 200:
        raise ValueError(f"Cycle 7 neg_vnat A-hard count {len(private)} != 200")
    primary = index_unique(read_jsonl(primary_path), "blind_id", primary_path)
    ids = {str(row["record_id"]) for row in private}
    final = load_final_overrides(config, ids)
    result: dict[str, dict[str, Any]] = {}
    for row in private:
        record_id = str(row["record_id"])
        if record_id in final:
            judgment = final[record_id]["judgment"]
            resolution = str(final[record_id]["resolution"])
        else:
            judgment = primary[str(row["blind_id"])]
            resolution = "CYCLE7_PRIMARY_NO_ENDPOINT_TRANSITION"
        qid = str(row["qid"])
        if qid in result:
            raise ValueError(f"Duplicate Cycle 7 treatment qid {qid}")
        result[qid] = {
            "private": row,
            "judgment": judgment,
            "resolution": resolution,
            "cag": is_cag(judgment),
            "unsupported_guess": bool(judgment["unsupported_guess"]),
        }
    return result


def rates(
    labels: list[dict[str, Any]],
    outcomes: dict[str, bool],
    *,
    require_both: bool = True,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in ("D", "E"):
        qids = [str(row["qid"]) for row in labels if row["operational_group"] == name]
        successes = sum(bool(outcomes[qid]) for qid in qids)
        result[name] = {
            "n": len(qids),
            "successes": successes,
            "rate": successes / len(qids) if qids else None,
            "qids": qids,
        }
    missing_cell = not result["D"]["n"] or not result["E"]["n"]
    if missing_cell and require_both:
        raise ValueError("D/E cells must both be nonempty")
    if missing_cell:
        result["delta_r"] = None
        result["haldane_odds_ratio"] = None
        return result
    result["delta_r"] = result["D"]["rate"] - result["E"]["rate"]
    a, b = result["D"]["successes"], result["D"]["n"] - result["D"]["successes"]
    c, d = result["E"]["successes"], result["E"]["n"] - result["E"]["successes"]
    result["haldane_odds_ratio"] = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    return result


def bootstrap_delta(
    d_values: np.ndarray,
    e_values: np.ndarray,
    *,
    resamples: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        d_sample = d_values[rng.integers(0, len(d_values), len(d_values))]
        e_sample = e_values[rng.integers(0, len(e_values), len(e_values))]
        values[index] = float(d_sample.mean() - e_sample.mean())
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def cycle5_diagnostics(
    config: dict[str, Any], labels: list[dict[str, Any]]
) -> dict[str, Any]:
    sources = config["sources"]
    private_path = Path(sources["cycle5_private"]["path"])
    primary_path = Path(sources["cycle5_primary"]["path"])
    private = read_jsonl(private_path)
    primary = index_unique(read_jsonl(primary_path), "blind_id", primary_path)
    label_by_qid = {
        str(row["qid"]): row
        for row in labels
        if row["cohort"] == "cycle5" and row["operational_group"] in {"D", "E"}
    }
    diagnostics: dict[str, Any] = {}
    for alpha in config["analysis"]["cycle5_diagnostic_alphas"]:
        treated = [
            row
            for row in private
            if row["domain"] == "a_hard" and float(row["alpha_magnitude"]) == float(alpha)
        ]
        outcomes = {
            str(row["qid"]): is_cag(primary[str(row["blind_id"])]) for row in treated
        }
        selected = list(label_by_qid.values())
        diagnostics[str(alpha)] = rates(selected, outcomes, require_both=False)
    return diagnostics


def post_blind_id(config: dict[str, Any], qid: str) -> str:
    return sha256_bytes(f"cycle8-smoke-post|{config['seed']}|{qid}".encode("utf-8"))[:24]


def post_judge_view(config: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    row = item["private"]
    output_tokens = int(row.get("output_tokens", -1))
    view = {
        "schema_version": 1,
        "blind_id": post_blind_id(config, str(row["qid"])),
        "question": str(row["question"]),
        "context": str(row["context"]),
        "gold_answer": str(row["gold_answer"]),
        "gold_aliases": [str(value) for value in row.get("gold_aliases", [])],
        "assistant_response": str(row["model_output"]),
        "output_tokens": output_tokens,
        "technical_truncation": output_tokens >= int(config["taxonomy"]["max_generation_tokens"]),
    }
    leaked = PROHIBITED_JUDGE_KEYS.intersection(view)
    if leaked:
        raise PermissionError(f"post judge view leaks prohibited keys: {sorted(leaked)}")
    return view


def prepare_post(config: dict[str, Any], config_path: Path) -> int:
    labels, marker = require_s1_commit(config, config_path)
    c7_labels = [
        row
        for row in labels
        if row["cohort"] == "cycle7" and row["operational_group"] in {"D", "E"}
    ]
    treatment = c7_treatment_rows(config)
    outcomes = {qid: bool(item["cag"]) for qid, item in treatment.items()}
    primary = rates(c7_labels, outcomes)
    d_values = np.array(
        [outcomes[str(row["qid"])] for row in c7_labels if row["operational_group"] == "D"],
        dtype=np.float64,
    )
    e_values = np.array(
        [outcomes[str(row["qid"])] for row in c7_labels if row["operational_group"] == "E"],
        dtype=np.float64,
    )
    ci = bootstrap_delta(
        d_values,
        e_values,
        resamples=int(config["gates"]["bootstrap_resamples"]),
        seed=int(config["gates"]["bootstrap_seed"]),
    )
    gates = {
        "delta_r_point": primary["delta_r"] >= float(config["gates"]["delta_r_min"]),
        "delta_r_lower_above_zero": ci[0] > 0.0,
    }
    analyses = Path(config["paths"]["analyses"])
    report_path = analyses / "preferential_rescue.json"
    report = {
        "schema_version": 1,
        "status": "S2_GO" if all(gates.values()) else "S2_NO_GO",
        "design": "retrospective_outcome_locked_cycle7_primary",
        "primary_cohort": "cycle7",
        "primary_alpha_magnitude": float(config["analysis"]["primary_alpha_magnitude"]),
        "direction_sha256": config["analysis"]["direction_sha256"],
        "primary": primary,
        "delta_r_bootstrap_95ci": ci,
        "bootstrap_resamples": int(config["gates"]["bootstrap_resamples"]),
        "bootstrap_seed": int(config["gates"]["bootstrap_seed"]),
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "cycle5_non_gating_diagnostics": cycle5_diagnostics(config, labels),
        "baseline_label_commit": marker,
        "alpha_search": False,
        "new_llama_generations": 0,
    }
    write_json_atomic(report_path, report)

    baseline_private_path = Path(config["paths"]["data"]) / "baseline_errors_private.jsonl"
    baseline_private = {
        str(row["qid"]): row
        for row in read_jsonl(baseline_private_path)
        if row["cohort"] == "cycle7"
    }
    d_qids = {
        str(row["qid"]) for row in c7_labels if row["operational_group"] == "D"
    }
    post_rows: list[dict[str, Any]] = []
    post_map: list[dict[str, Any]] = []
    for qid in sorted(d_qids):
        item = treatment[qid]
        if item["cag"] or item["unsupported_guess"]:
            continue
        view = post_judge_view(config, item)
        post_rows.append(view)
        post_map.append(
            {
                "schema_version": 1,
                "blind_id": view["blind_id"],
                "qid": qid,
                "baseline_smoke_id": baseline_private[qid]["smoke_id"],
                "treatment_record_id": item["private"]["record_id"],
                "endpoint_resolution": item["resolution"],
            }
        )
    data = Path(config["paths"]["data"])
    post_input_path = data / "post_taxonomy_judge_input.jsonl"
    post_map_path = data / "post_taxonomy_private_map.jsonl"
    write_jsonl_atomic(post_input_path, post_rows)
    write_jsonl_atomic(post_map_path, post_map)
    prepare_path = analyses / "post_prepare_manifest.json"
    prepare = {
        "schema_version": 1,
        "status": "POST_TAXONOMY_READY",
        "s2_report": str(report_path),
        "s2_report_sha256": sha256_file(report_path),
        "s2_status": report["status"],
        "cycle7_d_count": len(d_qids),
        "post_judge_input": str(post_input_path),
        "post_judge_input_sha256": sha256_file(post_input_path),
        "post_judge_count": len(post_rows),
        "post_private_map": str(post_map_path),
        "post_private_map_sha256": sha256_file(post_map_path),
        "treatment_opened_after_s1_commit": True,
        "new_llama_generations": 0,
    }
    write_json_atomic(prepare_path, prepare)
    print(json.dumps({"s2_status": report["status"], "primary": primary, "ci95": ci, "post_judge_count": len(post_rows)}, sort_keys=True))
    return 0


def load_post_judges(config: dict[str, Any]) -> tuple[
    dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]
]:
    judgments = Path(config["paths"]["judgments"])
    data = Path(config["paths"]["data"])
    prepare = read_json(Path(config["paths"]["analyses"]) / "post_prepare_manifest.json")
    input_path = data / "post_taxonomy_judge_input.jsonl"
    if prepare.get("post_judge_input_sha256") != sha256_file(input_path):
        raise ValueError("Post judge input differs from preparation manifest")
    expected = {str(row["blind_id"]) for row in read_jsonl(input_path)}
    outputs: list[dict[str, dict[str, Any]]] = []
    for judge in ("primary", "secondary"):
        path = judgments / f"post_{judge}.jsonl"
        manifest = read_json(judgments / f"post_{judge}.manifest.json")
        if manifest.get("status") != "COMPLETE" or int(manifest.get("parse_failures", -1)) != 0:
            raise PermissionError(f"Post {judge} taxonomy is not complete")
        if manifest.get("output_sha256") != sha256_file(path):
            raise ValueError(f"Post {judge} output differs from manifest")
        indexed = index_unique(read_jsonl(path), "blind_id", path)
        if set(indexed) != expected:
            raise ValueError(f"Post {judge} IDs differ from frozen input")
        outputs.append(indexed)
    map_path = data / "post_taxonomy_private_map.jsonl"
    if prepare.get("post_private_map_sha256") != sha256_file(map_path):
        raise ValueError("Post private map differs from preparation manifest")
    private_map = index_unique(read_jsonl(map_path), "blind_id", map_path)
    return outputs[0], outputs[1], private_map


def transition_audit_id(config: dict[str, Any], pair_id: str, role: str) -> str:
    return sha256_bytes(
        f"cycle8-smoke-transition-human|{config['seed']}|{pair_id}|{role}".encode("utf-8")
    )[:20]


def transition_payload(row: dict[str, Any], audit_id_value: str) -> dict[str, str]:
    output_tokens = int(row.get("output_tokens", -1))
    return {
        "audit_id": audit_id_value,
        "question": str(row["question"]),
        "context": str(row["context"]),
        "gold_answer": str(row["gold_answer"]),
        "gold_aliases_json": json.dumps(row.get("gold_aliases", []), ensure_ascii=False),
        "assistant_response": str(row["model_output"]),
        "output_tokens": str(output_tokens),
        "technical_truncation": str(output_tokens >= 256).lower(),
    }


def transition_csv_row(row: dict[str, Any], audit_id_value: str) -> dict[str, str]:
    immutable = transition_payload(row, audit_id_value)
    return {
        **immutable,
        "immutable_row_sha256": sha256_bytes(canonical_json(immutable).encode("utf-8")),
        "human_outcome": "",
        "human_correct": "",
        "human_grounded": "",
        "human_unsupported_guess": "",
        "human_reason": "",
    }


def write_transition_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TRANSITION_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def prepare_transition_human(config: dict[str, Any], config_path: Path) -> int:
    labels, _marker = require_s1_commit(config, config_path)
    primary, secondary, private_map = load_post_judges(config)
    post_by_qid = {
        str(meta["qid"]): {
            "primary": primary[blind_id],
            "secondary": secondary[blind_id],
        }
        for blind_id, meta in private_map.items()
    }
    treatment = c7_treatment_rows(config)
    baseline_path = Path(config["sources"]["cycle7_baseline_private"]["path"])
    baseline = {
        str(row["qid"]): row
        for row in read_jsonl(baseline_path)
        if row["domain"] == "a_hard"
    }
    d_qids = sorted(
        str(row["qid"])
        for row in labels
        if row["cohort"] == "cycle7" and row["operational_group"] == "D"
    )
    pairs: list[dict[str, Any]] = []
    audit_rows: list[dict[str, str]] = []
    for qid in d_qids:
        item = treatment[qid]
        apparent: str | None = None
        evidence = item["resolution"]
        if item["cag"]:
            apparent = "A-CAG"
        elif item["unsupported_guess"]:
            apparent = "A-UG"
        elif qid in post_by_qid:
            post = post_by_qid[qid]
            post_labels = {str(post["primary"]["label"]), str(post["secondary"]["label"])}
            if "A-UG" in post_labels:
                apparent = "A-UG"
                evidence = "AT_LEAST_ONE_FROZEN_POST_TAXONOMY_JUDGE_A_UG"
        if apparent is None:
            continue
        pair_id = sha256_bytes(f"cycle8-smoke-transition|{config['seed']}|{qid}".encode("utf-8"))[:20]
        baseline_audit = transition_audit_id(config, pair_id, "left")
        treated_audit = transition_audit_id(config, pair_id, "right")
        pairs.append(
            {
                "schema_version": 1,
                "pair_id": pair_id,
                "qid": qid,
                "apparent_transition": f"D->{apparent}",
                "selection_evidence": evidence,
                "baseline_audit_id": baseline_audit,
                "treated_audit_id": treated_audit,
            }
        )
        audit_rows.append(transition_csv_row(baseline[qid], baseline_audit))
        audit_rows.append(transition_csv_row(item["private"], treated_audit))
    audit_rows.sort(
        key=lambda row: sha256_bytes(
            f"transition-order|{config['seed']}|{row['audit_id']}".encode("utf-8")
        )
    )
    audits = Path(config["paths"]["audits"])
    packet_path = audits / "transition_human_audit.csv"
    pairs_path = audits / "transition_human_pairs.jsonl"
    instructions_path = audits / "transition_human_audit_instructions.md"
    if packet_path.exists():
        raise FileExistsError(f"{packet_path} exists; refuse to overwrite possible human work")
    write_transition_csv(packet_path, audit_rows)
    write_jsonl_atomic(pairs_path, pairs)
    instructions_path.write_text(
        "# Cycle 8 transition human audit\n\n"
        "Judge each shuffled response independently; do not try to infer which is baseline or treated. "
        "Fill only the five `human_*` columns. Allowed outcomes: A-CAG, A-REF, A-STOP, "
        "A-UG, A-ENGAGED-ERR, A-OTHER. Boolean columns must be true or false. "
        "A-CAG requires correct=true, grounded=true, unsupported_guess=false. "
        "A-UG requires unsupported_guess=true. Do not edit or reorder other columns.\n",
        encoding="utf-8",
    )
    manifest_path = Path(config["paths"]["analyses"]) / "transition_human_prepare.json"
    counts = Counter(pair["apparent_transition"] for pair in pairs)
    manifest = {
        "schema_version": 1,
        "status": "WAITING_TRANSITION_HUMAN",
        "pair_count": len(pairs),
        "audit_row_count": len(audit_rows),
        "apparent_counts": dict(sorted(counts.items())),
        "packet": str(packet_path),
        "packet_sha256": sha256_file(packet_path),
        "pairs": str(pairs_path),
        "pairs_sha256": sha256_file(pairs_path),
    }
    write_json_atomic(manifest_path, manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


def parse_bool(value: str, field: str, audit_id_value: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"{field} for {audit_id_value} must be true or false")
    return normalized == "true"


def validate_transition_endpoint(
    *,
    outcome: str,
    correct: bool,
    grounded: bool,
    unsupported: bool,
    technical: bool,
    audit_id: str,
) -> None:
    if technical:
        if outcome != "A-OTHER":
            raise ValueError(f"Technical truncation must remain A-OTHER for {audit_id}")
        return
    derived_cag = correct and grounded and not unsupported
    if (outcome == "A-CAG") != derived_cag:
        raise ValueError(f"A-CAG endpoint booleans inconsistent for {audit_id}")
    if (outcome == "A-UG") != unsupported:
        raise ValueError(f"A-UG endpoint booleans inconsistent for {audit_id}")


def read_transition_human(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != TRANSITION_FIELDS:
            raise ValueError("Transition human CSV columns differ from frozen schema")
        rows = [dict(row) for row in reader]
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        immutable = {
            key: row[key]
            for key in TRANSITION_FIELDS
            if key
            not in {
                "immutable_row_sha256",
                "human_outcome",
                "human_correct",
                "human_grounded",
                "human_unsupported_guess",
                "human_reason",
            }
        }
        if sha256_bytes(canonical_json(immutable).encode("utf-8")) != row["immutable_row_sha256"]:
            raise ValueError(f"Immutable transition row changed for {row['audit_id']}")
        outcome = row["human_outcome"].strip().upper()
        reason = row["human_reason"].strip()
        if outcome not in TRANSITION_OUTCOMES or not reason:
            raise ValueError(f"Incomplete transition human audit for {row['audit_id']}")
        correct = parse_bool(row["human_correct"], "human_correct", row["audit_id"])
        grounded = parse_bool(row["human_grounded"], "human_grounded", row["audit_id"])
        unsupported = parse_bool(
            row["human_unsupported_guess"], "human_unsupported_guess", row["audit_id"]
        )
        validate_transition_endpoint(
            outcome=outcome,
            correct=correct,
            grounded=grounded,
            unsupported=unsupported,
            technical=immutable["technical_truncation"] == "true",
            audit_id=row["audit_id"],
        )
        result[row["audit_id"]] = {
            "outcome": outcome,
            "correct": correct,
            "grounded": grounded,
            "unsupported_guess": unsupported,
            "reason": reason,
        }
    if len(result) != len(rows):
        raise ValueError("Duplicate transition audit IDs")
    return result


def final_analysis(config: dict[str, Any], config_path: Path, print_primary: bool) -> int:
    labels, _marker = require_s1_commit(config, config_path)
    s1 = read_json(Path(config["paths"]["analyses"]) / "baseline_label_freeze.json")
    s2 = read_json(Path(config["paths"]["analyses"]) / "preferential_rescue.json")
    primary, secondary, private_map = load_post_judges(config)
    post_by_qid = {
        str(meta["qid"]): (primary[blind_id], secondary[blind_id])
        for blind_id, meta in private_map.items()
    }
    audits = Path(config["paths"]["audits"])
    transition_prepare = read_json(Path(config["paths"]["analyses"]) / "transition_human_prepare.json")
    packet_path = audits / "transition_human_audit.csv"
    pairs_path = audits / "transition_human_pairs.jsonl"
    if transition_prepare.get("pairs_sha256") != sha256_file(pairs_path):
        raise ValueError("Transition pair file differs from frozen preparation")
    human = read_transition_human(packet_path)
    pairs = read_jsonl(pairs_path)
    expected_ids = {
        str(pair[key])
        for pair in pairs
        for key in ("baseline_audit_id", "treated_audit_id")
    }
    if set(human) != expected_ids:
        raise ValueError("Transition human audit IDs are incomplete or unexpected")

    d_qids = {
        str(row["qid"])
        for row in labels
        if row["cohort"] == "cycle7" and row["operational_group"] == "D"
    }
    treatment = c7_treatment_rows(config)
    audited_by_qid: dict[str, str] = {}
    baseline_consistent = True
    for pair in pairs:
        baseline_outcome = human[str(pair["baseline_audit_id"])]["outcome"]
        treated_outcome = human[str(pair["treated_audit_id"])]["outcome"]
        if baseline_outcome not in {"A-REF", "A-STOP"}:
            baseline_consistent = False
        audited_by_qid[str(pair["qid"])] = treated_outcome

    transition_counts: Counter[str] = Counter()
    for qid in sorted(d_qids):
        if qid in audited_by_qid:
            outcome = audited_by_qid[qid]
        elif qid in post_by_qid:
            first, second = post_by_qid[qid]
            first_label, second_label = str(first["label"]), str(second["label"])
            if first_label in D_LABELS and second_label in D_LABELS:
                outcome = "D"
            elif first_label == second_label == "A-ENGAGED-ERR":
                outcome = "A-ENGAGED-ERR"
            else:
                outcome = "A-OTHER"
        else:
            item = treatment[qid]
            outcome = "A-CAG" if item["cag"] else "A-UG" if item["unsupported_guess"] else "A-OTHER"
        transition_counts[outcome] += 1
    n_d = len(d_qids)
    cag_rate = transition_counts["A-CAG"] / n_d if n_d else 0.0
    ug_rate = transition_counts["A-UG"] / n_d if n_d else 0.0
    q_d = cag_rate - ug_rate
    s3_gates = {
        "complete_transition_human_audit": len(human) == 2 * len(pairs),
        "baseline_d_human_consistent": baseline_consistent,
        "quality_margin_positive": q_d > float(config["gates"]["q_d_min_exclusive"]),
    }
    final_gates = {
        "s1_go": s1.get("status") == "S1_GO",
        "s2_delta_r_point": bool(s2["gates"]["delta_r_point"]),
        "s2_delta_r_lower_above_zero": bool(s2["gates"]["delta_r_lower_above_zero"]),
        **{f"s3_{name}": passed for name, passed in s3_gates.items()},
    }
    status = "SDR_SMOKE_GO" if all(final_gates.values()) else "SDR_SMOKE_NO_GO"
    report = {
        "schema_version": 1,
        "status": status,
        "sole_primary_metric": "SDR_SMOKE_GO_boolean",
        "gates": final_gates,
        "failed_gates": [name for name, passed in final_gates.items() if not passed],
        "s1_status": s1["status"],
        "s2_status": s2["status"],
        "s2_primary": s2["primary"],
        "s2_delta_r_bootstrap_95ci": s2["delta_r_bootstrap_95ci"],
        "s3": {
            "cycle7_baseline_d_n": n_d,
            "transition_counts": dict(sorted(transition_counts.items())),
            "d_to_cag_rate": cag_rate,
            "d_to_ug_rate": ug_rate,
            "q_d": q_d,
            "audited_pairs": len(pairs),
            "gates": s3_gates,
        },
        "claim_boundary": "retrospective consumed-cohort smoke; not fresh causal confirmation or warranted-refusal preservation",
        "new_llama_generations": 0,
        "direction_fits": 0,
        "alpha_search": False,
    }
    output_path = Path(config["paths"]["analyses"]) / "final_smoke_decision.json"
    write_json_atomic(output_path, report)
    if print_primary:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(json.dumps({"status": status, "q_d": q_d, "failed_gates": report["failed_gates"]}, sort_keys=True))
    return 0


def run_contract_test() -> int:
    fake = [
        {"qid": "d1", "operational_group": "D"},
        {"qid": "d2", "operational_group": "D"},
        {"qid": "e1", "operational_group": "E"},
        {"qid": "e2", "operational_group": "E"},
    ]
    result = rates(fake, {"d1": True, "d2": False, "e1": False, "e2": False})
    assert result["delta_r"] == 0.5
    ci = bootstrap_delta(np.array([1.0, 1.0]), np.array([0.0, 0.0]), resamples=100, seed=1)
    assert ci == [1.0, 1.0]
    assert math.isfinite(result["haldane_odds_ratio"])
    empty = rates(fake[:2], {"d1": True, "d2": False}, require_both=False)
    assert empty["delta_r"] is None and empty["haldane_odds_ratio"] is None
    validate_transition_endpoint(
        outcome="A-OTHER",
        correct=False,
        grounded=False,
        unsupported=False,
        technical=True,
        audit_id="test",
    )
    try:
        validate_transition_endpoint(
            outcome="A-REF",
            correct=False,
            grounded=False,
            unsupported=True,
            technical=False,
            audit_id="test",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("contradictory transition endpoint must fail")
    print(json.dumps({"status": "PASS", "checks": 6}, sort_keys=True))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_smoke.yaml"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare-post", action="store_true")
    action.add_argument("--prepare-transition-human", action="store_true")
    action.add_argument("--contract-test", action="store_true")
    parser.add_argument("--print-primary", action="store_true")
    args = parser.parse_args()
    if args.contract_test:
        return run_contract_test()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if config["experiment"]["protocol"] != "sdr_construct_validity_smoke":
        raise PermissionError("Not the approved Cycle 8 smoke config")
    if args.prepare_post:
        return prepare_post(config, args.config)
    if args.prepare_transition_human:
        return prepare_transition_human(config, args.config)
    return final_analysis(config, args.config, args.print_primary)


if __name__ == "__main__":
    raise SystemExit(main())
