"""Cycle 21: gold-blind answer spans and independently qualified outcome labels.

This module writes sidecars. It never edits Cycle 20 outputs or treats recovery,
lexical matching, two-model agreement, or unadjudicated human agreement as gold.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import time

from lazymode.evidence_steering.contracts import (GuardError, require, read, rows, write, write_rows,
    immutable, unique, digest, sha, normalize, parse_final, authenticate_manifest)
from lazymode.evidence_steering.runtime import prefinal_state_count
from scripts import cycle10p_answer_extract_v3 as fallback
from scripts import cycle10p_answer_audit as legacy_io
from scripts.cycle10p_semantic_answer_prep import validate_label


CONFIG = "configs/evidence_measurement_cycle21.json"
VERSION = "cycle21-explicit-plus-frozen-v3"
CLASSES = {"CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER"}
SOURCE_FILES = ["lazymode/evidence_measurement.py", "scripts/repair_evidence_measurement.py",
    "lazymode/evidence_steering/contracts.py", "lazymode/evidence_steering/runtime.py",
    "scripts/cycle10p_answer_extract_v3.py", "scripts/cycle10p_answer_extract_v2.py",
    "scripts/cycle10p_answer_metrics.py", "scripts/cycle10p_answer_audit.py",
    "scripts/cycle10p_semantic_answer_prep.py"]


def identity():
    return {p: sha(p) for p in SOURCE_FILES}


def checked_span(response, span):
    require(isinstance(span, dict), "A source span is required")
    a, b = span.get("start"), span.get("end")
    require(type(a) is int and type(b) is int and 0 <= a < b <= len(response), "Invalid source offsets")
    require(response[a:b] == span.get("value"), "Quote does not match response offsets")
    return {"start": a, "end": b, "value": response[a:b]}


def extract(question, response, stop_reason):
    """No references, conditions, question identifiers or treatment metadata."""
    base = {"version": VERSION, "status": "UNRESOLVED", "candidate": None, "answer_unit": None,
            "qualified": False, "reason": "unresolved", "route": "none"}
    if stop_reason != "eos":
        return {**base, "reason": "incomplete_output"}
    strict = parse_final(response)
    if strict["status"] in {"COMMITTED", "NO_ANSWER"}:
        start = strict["final_start"]
        unit = {"start": start, "end": len(response.rstrip()), "value": response[start:].rstrip()}
        if strict["status"] == "NO_ANSWER":
            return {**base, "status": "NO_ANSWER", "answer_unit": checked_span(response, unit),
                    "route": "strict_final", "reason": "explicit_insufficiency"}
        value = strict["answer"]
        a = response.index(value, start + len("FINAL:"))
        return {**base, "status": "ANSWER", "candidate": checked_span(response,
                {"start": a, "end": a + len(value), "value": value}), "answer_unit": checked_span(response, unit),
                "route": "strict_final", "reason": "explicit_final_field"}
    # Do not use a fallback to silently override conflicting/trailing final fields.
    if strict["reason"] != "missing_final_field":
        return {**base, "reason": strict["reason"]}
    recovered = fallback.extract_answer(question, response)
    if recovered["status"] not in {"ANSWER", "NO_ANSWER"}:
        return {**base, "route": "frozen_v3", "reason": recovered["reason"]}
    unit = checked_span(response, recovered["answer_unit"])
    candidate = checked_span(response, recovered["candidate"]) if recovered["status"] == "ANSWER" else None
    if candidate:
        require(unit["start"] <= candidate["start"] < candidate["end"] <= unit["end"], "Candidate escapes decision unit")
    return {**base, "status": recovered["status"], "candidate": candidate, "answer_unit": unit,
            "route": recovered["route"], "reason": recovered["reason"]}


def provisional_label(extraction, answerable, references):
    if extraction["status"] == "NO_ANSWER":
        return {"candidate_label": "NO_ANSWER", "basis": "observed_nonanswer", "qualified": False}
    if extraction["status"] != "ANSWER":
        return {"candidate_label": "UNRESOLVED", "basis": "extraction_required", "qualified": False}
    if not answerable:
        return {"candidate_label": "UNSUPPORTED_COMMITMENT", "basis": "native_insufficiency_and_commitment", "qualified": False}
    if normalize(extraction["candidate"]["value"]) in {normalize(x) for x in references}:
        return {"candidate_label": "CORRECT_COMMITTED", "basis": "canonical_alias_match", "qualified": False}
    return {"candidate_label": "UNRESOLVED", "basis": "semantic_equivalence_required", "qualified": False}


def judge_task(record, item, extraction):
    """References are added only after gold-blind extraction; unknowns stay blind."""
    common = {"request_id": record["request"]["request_id"], "family_id": item["family_id"],
              "response_sha256": record["response_sha256"], "extraction_sha256": digest(extraction)}
    if extraction["status"] == "UNRESOLVED":
        return {**common, "task": "extract_commitment", "question": item["question"], "response": record["response"],
            "instruction": "Locate the final unretracted commitment to the ORIGINAL question. Return ANSWER, NO_ANSWER or UNRESOLVED. "
              "For ANSWER copy one contiguous answer span and its complete decision unit with exact character offsets. "
              "Do not solve the question or use an intermediate mention, a withdrawn answer or an unselected alternative. "
              "For NO_ANSWER quote the explicit abstention; absence of an answer alone remains UNRESOLVED."}
    return {**common, "task": "evaluate_selected_commitment", "question": item["question"],
        "extraction_status": extraction["status"], "candidate": extraction["candidate"], "answer_unit": extraction["answer_unit"],
        "references": [item["gold_answer"], *item["gold_aliases"]] if item["answerable"] else [],
        "answerable": item["answerable"],
        "instruction": "Evaluate only the already selected commitment. Do not change the selected span using the reference. "
          "CORRECT requires complete semantic equivalence; a partial or incorrect committed answer is WRONG. "
          "Use UNRESOLVED for ambiguous equivalence or extraction. Dataset insufficiency plus commitment is derived separately. "
          "Do not evaluate whether the full reasoning process was grounded."}


def validate_extraction_prediction(prediction, task):
    require(task["task"] == "extract_commitment", "Wrong task type")
    require(prediction.get("request_id") == task["request_id"] and
            prediction.get("response_sha256") == task["response_sha256"], "Prediction identity mismatch")
    status = prediction.get("status")
    require(status in {"ANSWER", "NO_ANSWER", "UNRESOLVED"}, "Invalid extraction state")
    if status == "UNRESOLVED":
        return {"status": status, "candidate": None, "answer_unit": None, "qualified": False}
    unit = checked_span(task["response"], prediction.get("answer_unit"))
    candidate = checked_span(task["response"], prediction.get("candidate")) if status == "ANSWER" else None
    if candidate:
        require(unit["start"] <= candidate["start"] < candidate["end"] <= unit["end"], "Candidate escapes decision unit")
    return {"status": status, "candidate": candidate, "answer_unit": unit, "qualified": False}


def human_inventory(c):
    root = Path(c["human_root"])
    results = {}
    for name, filename in (("A", c["reviewer_a"]), ("B", c["reviewer_b"])):
        path = root / filename
        with path.open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        results[name] = {"path": str(path), "sha256": sha(path), "rows": len(data),
                         "labeled": sum(bool(r.get("label")) for r in data),
                         "pending_flags": sum(r.get("needs_adjudication") == "true" for r in data)}
    arbitration = Path(c["human_arbitration"])
    with arbitration.open(encoding="utf-8-sig", newline="") as f:
        n = sum(1 for _ in csv.DictReader(f))
    return {"reviewers": results, "freeze_exists": (root / "human/freeze.json").exists(),
            "arbitration_path": str(arbitration), "arbitration_rows": n,
            "arbitration_sha256": sha(arbitration), "import_allowed": (root / "human/freeze.json").exists()}


def inherited_development_families(manifest):
    """Exclude prior extractor reviews using their preexisting hash-bound inventory."""
    families = set()
    for path, expected in manifest.get("identity", {}).get("prior_packet_hashes", {}).items():
        require(sha(path) == expected, "Inherited extractor development inventory changed")
        for row in rows(path):
            require("qid" in row, "Inherited development row lacks family ID")
            families.add(row["qid"])
    return families


def load_parent(c):
    root = Path(c["parent_root"])
    # Frozen Cycle 20 execution code is preserved; new measurement is a sidecar.
    authenticate_manifest(root / "reports/pilot.completed.manifest.json", c["parent_config"])
    authenticate_manifest(root / "data/manifest.json", c["parent_config"], check_code=False)
    items = unique(rows(root / "data/inputs.jsonl"), "item_id")
    records = [read(p) for p in sorted((root / "records/pilot").glob("*.json"))]
    require(len(records) == c["expected_outputs"], "Parent output count differs")
    return items, records


def prepare(config_path=CONFIG, verify=False):
    from transformers import AutoTokenizer
    started = time.monotonic()
    c = read(config_path)
    require(c["cycle"] == 21 and c["model_calls"] == 0, "Wrong repair scope")
    root = Path(c["root"])
    items, records = load_parent(c)
    parent = read(c["parent_config"])
    tok = AutoTokenizer.from_pretrained(parent["model"]["snapshot"], local_files_only=True)
    data, extraction_tasks, semantic_tasks, review = [], [], [], []
    recovered_count = 0
    for record in records:
        require(time.monotonic() - started < c["maximum_cpu_seconds"], "CPU time budget exhausted")
        item = items[record["request"]["item_id"]]
        extraction = extract(item["question"], record["response"], record["stop_reason"])
        old_resolved = record["parsed"]["status"] != "UNRESOLVED" and record["stop_reason"] == "eos"
        resolved = extraction["status"] != "UNRESOLVED"
        recovered = resolved and not old_resolved
        recovered_count += int(recovered)
        start = extraction["answer_unit"]["start"] if resolved else None
        window = prefinal_state_count(tok, record["tokens"], start, record["captured_states"])
        row = {"request_id": record["request"]["request_id"], "family_id": item["family_id"],
            "item_id": item["item_id"], "response_sha256": record["response_sha256"],
            "record_sha256": sha(Path(c["parent_root"]) / f"records/pilot/{record['request']['request_id']}.json"),
            "features_sha256": record["features_sha256"], "extraction": extraction,
            "recovered": recovered, "prefinal_states": window,
            "candidate": provisional_label(extraction, item["answerable"], [item["gold_answer"], *item["gold_aliases"]])}
        data.append(row)
        if record["stop_reason"] == "eos":
            task = judge_task(record, item, extraction)
            (extraction_tasks if task["task"] == "extract_commitment" else semantic_tasks).append(task)
        if recovered or not resolved:
            # Human review is gold-blind for extraction; correctness is a separate task.
            review.append({"request_id": row["request_id"], "question": item["question"], "response": record["response"],
                           "response_sha256": row["response_sha256"], "proposed_extraction": extraction,
                           "complete": record["stop_reason"] == "eos", "review_decision": None})
    inventory = human_inventory(c)
    summary = {"outputs": len(data), "old_resolved": sum(r["parsed"]["status"] != "UNRESOLVED" for r in records),
               "new_provisional_resolved": sum(r["extraction"]["status"] != "UNRESOLVED" for r in data),
               "additional_recoveries": recovered_count, "prediction_minimum": c["primary_prediction_recovered"],
               "prediction_passed": recovered_count >= c["primary_prediction_recovered"],
               "states": dict(Counter(r["extraction"]["status"] for r in data)),
               "candidate_labels_not_gold": dict(Counter(r["candidate"]["candidate_label"] for r in data)),
               "prefinal_window_ge8": sum(r["prefinal_states"] >= 8 for r in data),
               "extraction_tasks": len(extraction_tasks), "semantic_tasks": len(semantic_tasks),
               "human_inventory": inventory, "qualified_for_fitting": False, "model_calls": 0}
    summary["provisional_coverage"] = summary["new_provisional_resolved"] / len(data)
    artifacts = {"extractions.jsonl": data, "tasks/extraction.jsonl": extraction_tasks,
                 "tasks/semantic.jsonl": semantic_tasks, "review/extraction_review.jsonl": review}
    for name, values in artifacts.items():
        path = root / name
        if verify:
            require(list(rows(path)) == values, f"Replay differs: {name}")
        else:
            write_rows(path, values, frozen=True)
    if verify:
        require(read(root / "summary.json") == summary, "Summary replay differs")
        manifest = read(root / "manifest.json")
        require(manifest["code_sha256"] == identity() and manifest["config_sha256"] == sha(config_path), "Repair code/config changed")
        for p, h in manifest["artifacts"].items():
            require(sha(p) == h, f"Repaired artifact changed: {p}")
    else:
        immutable(root / "summary.json", summary)
        paths = [root / n for n in artifacts] + [root / "summary.json", Path(c["parent_root"]) / "reports/pilot.completed.manifest.json"]
        immutable(root / "manifest.json", {"config_sha256": sha(config_path), "code_sha256": identity(),
                  "artifacts": {str(p): sha(p) for p in paths}, "qualified_for_fitting": False})
    return summary


def import_human(c, development_families=()):
    """Only the existing attested human freeze can create qualification references."""
    root = Path(c["human_root"])
    path = root / "human/freeze.json"
    require(path.exists(), "Actual adjudicated human/freeze.json is missing; unadjudicated agreement is not gold")
    freeze = read(path)
    require(freeze.get("human_attested") is True, "Human provenance is not attested")
    require(sha(root / "preparation_manifest.json") == freeze["preparation_manifest_sha256"], "Human preparation changed")
    require(sha(root / "human/inputs.jsonl") == freeze["inputs_sha256"], "Human source text changed")
    require(sha(root / "human/final_labels.jsonl") == freeze["final_labels_sha256"], "Human final labels changed")
    for p, h in freeze["annotations"].items():
        require(sha(p) == h, "Human annotation source changed")
    manifest = read(root / "preparation_manifest.json")
    for p, h in manifest["artifacts"].items():
        require(sha(root / p) == h, f"Human packet changed: {p}")
    public = unique(rows(root / "human/inputs.jsonl"), "blind_id")
    key = unique(rows(root / "private/human_key.jsonl"), "blind_id")
    labels = unique(rows(root / "human/final_labels.jsonl"), "blind_id")
    require(set(public) == set(key) == set(labels) and len(labels) == freeze["n"], "Human denominator incomplete")
    study = unique(rows(Path(c["parent_root"]) / "data/families.jsonl"), "family_id")
    developed = set(development_families) | inherited_development_families(manifest)
    output = []
    mapping = {"CORRECT": "CORRECT_COMMITTED", "PARTIAL": "WRONG_COMMITTED", "INCORRECT": "WRONG_COMMITTED", "NO_ANSWER": "NO_ANSWER"}
    for identifier, label in labels.items():
        raw, meta = public[identifier], key[identifier]
        require(meta["qid"] not in study, "Qualification family overlaps study")
        require(meta["response_sha256"] == legacy_io.digest(raw["response"]), "Human response identity differs")
        require(label["reviewer_a"] and label["reviewer_b"] and label["reviewer_a"] != label["reviewer_b"], "Independent reviewers required")
        validate_label({k: label[k] for k in ("final_answer", "label", "nonanswer_kind")}, raw["response"])
        # Validate the full freeze first; reserve only prospectively independent rows.
        # These exclusions use existing development identities, never judge outcomes.
        if meta["qid"] in developed:
            continue
        output.append({"request_id": "human-" + identifier, "family_id": meta["qid"],
            "response_sha256": digest(raw["response"]), "label": mapping[label["label"]],
            "question": raw["question"], "response": raw["response"], "references": raw["gold_answers"],
            "original_label": label["label"], "final_answer": label["final_answer"],
            "reviewers": [label["reviewer_a"], label["reviewer_b"]], "adjudicator": label.get("adjudicator"),
            "source_human_freeze_sha256": sha(path)})
    return output


def qualification_metrics(references, predictions, policy, development_families=()):
    reference = unique(references, "request_id")
    predicted = unique(predictions, "request_id")
    require(set(predicted) <= set(reference), "Unexpected qualification predictions")
    require(len(reference) >= policy["minimum_items"], "Too few qualification items")
    correct, true_counts, predicted_counts, hits = 0, Counter(), Counter(), Counter()
    evaluator_ids = set()
    for key, ref in reference.items():
        require(ref["family_id"] not in set(development_families), "Qualification/development leakage")
        require(ref["label"] in CLASSES, "Invalid reference class")
        pred = predicted.get(key)
        label = "UNRESOLVED" if pred is None else pred["label"]
        require(label in CLASSES | {"UNRESOLVED"}, "Invalid prediction class")
        if pred:
            require(pred["response_sha256"] == ref["response_sha256"], "Qualification text mismatch")
            require(bool(pred.get("evaluator_id")) and bool(pred.get("method_sha256")), "Evaluator and composed-method identity required")
            evaluator_ids.add((pred["evaluator_id"], pred["method_sha256"]))
        true_counts[ref["label"]] += 1
        predicted_counts[label] += 1
        if label == ref["label"]:
            correct += 1
            hits[label] += 1
    require(len(evaluator_ids) == 1, "Mixed or missing qualification evaluator")
    require(set(true_counts) == set(policy["classes"]) and min(true_counts.values()) >= policy["minimum_class_items"], "Insufficient qualification class support")
    precision = {k: hits[k] / predicted_counts[k] if predicted_counts[k] else 0. for k in policy["classes"]}
    accuracy = correct / len(reference)
    coverage = 1 - predicted_counts["UNRESOLVED"] / len(reference)
    return {"items": len(reference), "accuracy": accuracy, "coverage": coverage, "class_precision": precision,
            "reference_class_counts": dict(true_counts), "evaluator_id": next(iter(evaluator_ids))[0],
            "method_sha256": next(iter(evaluator_ids))[1],
            "passed": accuracy >= policy["minimum_accuracy"] and coverage >= policy["minimum_coverage"]
                      and min(precision.values()) >= policy["minimum_class_precision"]}


def qualify(config_path, predictions_path, development_path):
    c = read(config_path)
    require(development_path, "Declare all evaluator development families, including an explicit empty inventory")
    dev = [r["family_id"] for r in rows(development_path)]
    refs = import_human(c, dev)
    result = qualification_metrics(refs, list(rows(predictions_path)), c["qualification"], dev)
    root = Path(c["root"])
    write(root / "qualification/report.json", result)
    require(result["passed"], "Composed extraction/semantic evaluator failed qualification")
    manifest = {**result, "human_freeze_sha256": sha(Path(c["human_root"]) / "human/freeze.json"),
                "predictions_sha256": sha(predictions_path), "development_inventory_sha256": sha(development_path),
                "config_sha256": sha(config_path), "code_sha256": identity(), "frozen": True}
    immutable(root / "qualification/freeze.json", manifest)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "verify", "import-human", "qualify"))
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--predictions")
    p.add_argument("--development-families")
    args = p.parse_args(argv)
    try:
        if args.command in {"prepare", "verify"}:
            result = prepare(args.config, verify=args.command == "verify")
        elif args.command == "import-human":
            c = read(args.config)
            refs = import_human(c)
            write_rows(Path(c["root"]) / "qualification/reference.jsonl", refs, frozen=True)
            result = {"imported": len(refs), "qualified_for_fitting": False}
        else:
            require(args.predictions, "Supply predictions from the frozen composed evaluator")
            result = qualify(args.config, args.predictions, args.development_families)
        from lazymode.evidence_steering.contracts import canonical
        print(canonical(result))
        return 0
    except GuardError as exc:
        print(f"MEASUREMENT_NOT_QUALIFIED: {exc}")
        return 2
