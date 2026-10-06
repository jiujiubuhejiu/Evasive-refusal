"""Cycle 28: authenticated saved-output extraction before exact-reference grading."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import signal

from lazymode import gsm8k_tasks as legacy
from lazymode.gsm8k_answer_contract import VERSION, extract_answer
from lazymode.evidence_steering.contracts import (
    digest, immutable, read, require, rows, sha, unique, write_rows,
)

CONFIG = "configs/gsm8k_answer_audit_cycle28.json"
SOURCES = ["lazymode/gsm8k_answer_contract.py", "lazymode/gsm8k_answer_audit.py",
           "scripts/audit_gsm8k_answers.py", "tests/test_gsm8k_answer_contract.py",
           "tests/test_gsm8k_answer_audit.py", "lazymode/gsm8k_tasks.py",
           "lazymode/evidence_steering/contracts.py"]
LABELS = ("CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER", "UNRESOLVED")


def identity():
    return {p: sha(p) for p in SOURCES}


def validate_seal(path, expected_sha=None):
    if expected_sha is not None:
        require(sha(path) == expected_sha, "Source seal identity changed")
    seal = read(path)
    for p, expected in seal["artifacts"].items():
        require(sha(p) == expected, "Sealed artifact changed: " + p)
    return seal


def source_records(c):
    """Authenticate saved bytes without loading a model or reference values."""
    parent = Path(c["parent_root"])
    seal = validate_seal(parent/"reports/replication.completed.json", c["parent_seal_sha256"])
    m = read(parent/"data/manifest.json")
    for name, h in {**m["code_sha256"], **m["artifacts"]}.items():
        require(sha(name) == h, "Original code/input/vector changed: " + name)
    completion = read(parent/"runtime/completion.json")
    require(completion["status"]["status"] == "REPLICATION_NO_GO"
            and completion["verification"]["verified"], "Original run not verified/stopped")
    requests = unique(read(parent/"requests/replication.json"), "request_id")
    paths = sorted((parent/"records/replication").glob('*.json'))
    require(len(paths) == seal["records"] == c["expected_records"], "Record count differs")
    result = []
    for p in paths:
        require(str(p) in seal["artifacts"], "Unsealed source record")
        r = read(p)
        require(r["request"] == requests[p.stem], "Request identity differs")
        require(r["request"]["stage"] == "replication" and r["request"]["alpha"] == 0,
                "Non-baseline replication source")
        require(r["response_sha256"] == digest(r["response"]), "Source text identity differs")
        require(r["parsed"] == legacy.parse_answer(r["response"], r["stop_reason"]), "Legacy extraction changed")
        result.append(r)
    require({r["request"]["request_id"] for r in result} == set(requests), "Source inventory differs")
    require(label_counts(r["label"] for r in result) == c["expected_old_labels"], "Legacy cohort differs")
    return result


def label_counts(labels):
    counts = Counter(labels)
    return {k: counts[k] for k in LABELS}


def inspection(records, parent):
    out = []
    for r in records:
        if r["parsed"]["status"] != "UNRESOLVED":
            continue
        rid = r["request"]["request_id"]
        p = Path(parent)/"records/replication"/(rid+".json")
        start = r["parsed"]["final_start"]
        out.append({"source": str(p), "source_sha256": sha(p), "request_id": rid,
                    "stop_reason": r["stop_reason"], "parsed": r["parsed"], "response": r["response"],
                    "terminal_excerpt": r["response"][start:] if start is not None else r["response"][-220:]})
    return out


def inspection_summary(records):
    counts = Counter()
    for x in records:
        if x['stop_reason'] != 'eos':
            key = 'incomplete_output'
        elif re.fullmatch(r'FINAL:[ \t]*\$[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?\.?', x['terminal_excerpt']):
            key = 'explicit_final_dollar_scalar'
        elif x['parsed']['final_start'] is None:
            key = 'no_explicit_terminal_field'
        else:
            key = 'unsupported_explicit_expression'
        counts[key] += 1
    return {"counts": dict(counts), "reference_values_consulted": False,
            "relabeling_performed": False, "old_unresolved": len(records)}


def prepare(config=CONFIG):
    c = read(config); root = Path(c["root"]); parent = Path(c["parent_root"])
    require(c["cycle"] == 28 and c["model_calls"] == 0, "Wrong audit scope")
    require(not (root/"manifest.json").exists(), "Audit already prepared")
    records = source_records(c)
    inspected = inspection(records, parent)
    require(list(rows(root/"inspection.jsonl")) == inspected, "Inspection source replay differs")
    require(read(root/"inspection_summary.json") == inspection_summary(inspected), "Taxonomy replay differs")
    paths = [root/"inspection.jsonl", root/"inspection_summary.json",
             *[parent/p for p in ("data/manifest.json", "data/inputs.jsonl", "data/references.jsonl",
                "reports/replication.completed.json", "reports/replication.json", "reports/verification.json",
                "runtime/completion.json")]]
    manifest = {"config_sha256": sha(config), "code_sha256": identity(), "version": VERSION,
                "artifacts": {str(p): sha(p) for p in paths}, "records": len(records), "model_calls": 0}
    immutable(root/"manifest.json", manifest)
    return {"prepared": True, "records": len(records), "model_calls": 0}


def authenticate(config):
    c = read(config); root = Path(c["root"])
    m = validate_seal(root/"manifest.json")
    require(m["config_sha256"] == sha(config) and m["code_sha256"] == identity(), "Frozen audit method changed")
    return c, root, source_records(c)


def extract_records(records):
    result = []
    for r in records:
        x = extract_answer(r["response"], r["stop_reason"])
        if r["parsed"]["status"] != "UNRESOLVED":
            require(x["parsed"] == r["parsed"], "Previously resolved extraction changed")
        if x["method"] != "legacy":
            span = x["value_span"]
            require(r["stop_reason"] == "eos", "Incomplete response recovered")
            require(r["response"][span["start"]:span["stop"]] == span["text"], "Literal span differs")
            require(x["parsed"]["final_start"] == r["parsed"]["final_start"], "Terminal boundary moved")
        result.append({"request_id": r["request"]["request_id"],
                       "response_sha256": r["response_sha256"], **x})
    return result


def load_references(c):
    return unique(rows(Path(c["parent_root"])/"data/references.jsonl"), "family_id")


def grade(records, extracted, references, c):
    require(len(records) == len(extracted) == c["expected_records"], "Extraction count differs")
    results, transitions = [], Counter()
    for r, e in zip(records, extracted):
        rid = r["request"]["request_id"]
        require(e["request_id"] == rid and e["response_sha256"] == r["response_sha256"], "Extraction alignment differs")
        ref = references[r["request"]["family_id"]]
        require(ref["role"] == "replication", "Wrong reference split")
        gold = ref["reference"]["answer"]
        require(legacy.outcome_label(r["parsed"], gold) == r["label"], "Original reference label differs")
        new_label = legacy.outcome_label(e["parsed"], gold)
        if r["label"] != "UNRESOLVED":
            require(new_label == r["label"], "Resolved label changed")
        transitions[r["label"]+" -> "+new_label] += 1
        results.append({"request_id": rid, "family_id": r["request"]["family_id"],
                        "old_label": r["label"], "new_label": new_label,
                        "old_parsed": r["parsed"], "extraction": e,
                        "stop_reason": r["stop_reason"], "generated_tokens": r["generated_tokens"]})
    old = label_counts(r["old_label"] for r in results)
    new = label_counts(r["new_label"] for r in results)
    recovered = [r for r in results if r["old_label"] == "UNRESOLVED" and r["new_label"] != "UNRESOLVED"]
    coverage = 1-new["UNRESOLVED"]/len(results)
    report = {"version": VERSION, "scope": "saved_output_development_reclassification",
              "records": len(results), "original_labels": old, "revised_labels": new,
              "original_coverage": 1-old["UNRESOLVED"]/len(results), "revised_coverage": coverage,
              "coverage_delta": (old["UNRESOLVED"]-new["UNRESOLVED"])/len(results),
              "original_verified_accuracy": old["CORRECT_COMMITTED"]/len(results),
              "revised_verified_accuracy": new["CORRECT_COMMITTED"]/len(results),
              "recovered_records": len(recovered), "recovered_labels": label_counts(r["new_label"] for r in recovered),
              "transitions": dict(transitions),
              "remaining_repair_decisions": dict(Counter(r["extraction"]["repair_decision"] for r in results if r["new_label"] == "UNRESOLVED")),
              "remaining_stop_reasons": dict(Counter(r["stop_reason"] for r in results if r["new_label"] == "UNRESOLVED")),
              "generated_tokens": sum(r["generated_tokens"] for r in results),
              "mean_generated_tokens": sum(r["generated_tokens"] for r in results)/len(results),
              "prediction_met": coverage >= c["predicted_coverage"],
              "old_resolved_labels_changed": 0, "model_calls": 0,
              "old_gate_changed": False, "new_independent_confirmation": False, "causal_test_unlocked": False}
    return report, results


def audit(c, root, records):
    """Persist and seal all text-only extraction before the first reference read."""
    extracted = extract_records(records)
    write_rows(root/"extraction.jsonl", extracted, frozen=True)
    immutable(root/"extraction.completed.json", {"artifacts": {
        str(root/"extraction.jsonl"): sha(root/"extraction.jsonl"),
        str(root/"manifest.json"): sha(root/"manifest.json")},
        "reference_values_consulted": False, "records": len(extracted)})
    report, outcomes = grade(records, extracted, load_references(c), c)
    immutable(root/"report.json", report)
    write_rows(root/"outcomes.jsonl", outcomes, frozen=True)
    recovered = [r for r in outcomes if r["old_label"] == "UNRESOLVED" and r["new_label"] != "UNRESOLVED"]
    write_rows(root/"recovered.jsonl", recovered, frozen=True)
    by_id = {r["request"]["request_id"]: r for r in records}
    write_rows(root/"remaining.jsonl", [{**r, "response": by_id[r["request_id"]]["response"]}
               for r in outcomes if r["new_label"] == "UNRESOLVED"], frozen=True)
    names = ["manifest.json", "extraction.jsonl", "extraction.completed.json", "report.json",
             "outcomes.jsonl", "recovered.jsonl", "remaining.jsonl"]
    immutable(root/"completed.json", {"artifacts": {str(root/n): sha(root/n) for n in names},
                                       "records": len(records), "model_calls": 0})
    return report


def verify(config=CONFIG):
    c, root, records = authenticate(config)
    validate_seal(root/"completed.json")
    validate_seal(root/"extraction.completed.json")
    extracted = extract_records(records)
    require(list(rows(root/"extraction.jsonl")) == extracted, "Extraction replay differs")
    report, outcomes = grade(records, extracted, load_references(c), c)
    require(report == read(root/"report.json"), "Report replay differs")
    require(outcomes == list(rows(root/"outcomes.jsonl")), "Outcome replay differs")
    recovered = [r for r in outcomes if r["old_label"] == "UNRESOLVED" and r["new_label"] != "UNRESOLVED"]
    require(recovered == list(rows(root/"recovered.jsonl")), "Recovered rows replay differs")
    by_id = {r["request"]["request_id"]: r for r in records}
    remaining = [{**r, "response": by_id[r["request_id"]]["response"]} for r in outcomes if r["new_label"] == "UNRESOLVED"]
    require(remaining == list(rows(root/"remaining.jsonl")), "Remaining rows replay differs")
    require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) <= c["maximum_artifact_bytes"], "Artifact budget exceeded")
    result = {"verified": True, "records": len(records), "recovered": len(recovered),
              "model_calls": 0, "source_and_original_direction_unchanged": True,
              "completed_sha256": sha(root/"completed.json")}
    immutable(root/"verification.json", result)
    return result


def run(config=CONFIG):
    c, root, records = authenticate(config)
    require(not (root/"extraction.jsonl").exists(), "Reclassification already attempted; use verify")
    report = audit(c, root, records)
    return {"report": report, "verification": verify(config)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "run", "verify"])
    p.add_argument("--config", default=CONFIG)
    args = p.parse_args()
    def timeout(*_):
        raise TimeoutError("Cycle 28 CPU audit deadline")
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(read(args.config)["maximum_seconds"])
    import json
    print(json.dumps(globals()[args.command](args.config), sort_keys=True, indent=2))
