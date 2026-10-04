"""Versioned, gold-blind development audit; never rewrites the v1 result."""
from __future__ import annotations
import argparse
import collections
from pathlib import Path
import platform
import random
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_answer_audit as io

CONFIG = Path("configs/cycle10p_answer_extractor_v2.json")
CODE = ["scripts/cycle10p_answer_extract_v2.py", "scripts/cycle10p_answer_v2_audit.py",
        "tests/test_cycle10p_answer_extract_v2.py"]


def load_config(path=CONFIG):
    c = io.read(path)
    io.authenticate(c["source_rows"], c["source_sha256"])
    for p, expected in {**c["exclude_qid_files"], **c["old_code_sha256"]}.items():
        io.authenticate(p, expected)
    if c.get("old_root"):
        io.validate_manifest(Path(c["old_root"]))
    return c


def build_sample(c):
    excluded = {r["qid"] for p in c["exclude_qid_files"] for r in io.rows(p)}
    pool = []
    total = unknown = 0
    for line, row in enumerate(io.rows(c["source_rows"]), 1):
        total += 1
        if row["extraction"]["status"] in ("UNCERTAIN", "UNRESOLVED"):
            unknown += 1
            if row["qid"] not in excluded:
                pool.append((line, row))
    io.require(total == c["expected_source_rows"], "source row count mismatch")
    pool.sort(key=lambda item: (item[1]["qid"], item[1]["arm"]))
    chosen = random.Random(c["seed"]).sample(pool, c["sample_size"])
    public, private = [], []
    for i, (line, row) in enumerate(chosen, 1):
        ident = f"dev{i:03d}"
        public.append({"id": ident, "question": row["question"], "response": row["response"]})
        private.append({"id": ident, "qid": row["qid"], "arm": row["arm"],
                        "source_line": line, "old_extraction": row["extraction"],
                        "output_tokens": row["output_tokens"], "gold_answer": row["gold_answer"],
                        "gold_aliases": row["gold_aliases"],
                        "inclusion_probability": c["sample_size"] / len(pool)})
    meta = {"seed": c["seed"], "source_rows": total, "old_unknown_rows": unknown,
            "eligible_pool": len(pool), "excluded_question_ids": len(excluded),
            "sample_rows": len(chosen), "independent_human_labels": False,
            "sampling": "simple random sample without replacement of eligible response records",
            "source_sha256": c["source_sha256"]}
    return public, private, meta


def sample(path=CONFIG):
    c = load_config(path)
    root = Path(c["root"])
    public, private, meta = build_sample(c)
    io.write_rows(root / "development/inputs.jsonl", public)
    io.write_rows(root / "development/private_key.jsonl", private)
    lines = []
    for row in public:
        lines.extend([row["id"], "Question: " + row["question"], "Response:",
                      row["response"], ""])
    io.immutable_text(root / "development/inputs.txt", "\n".join(lines))
    meta["artifacts"] = {p: io.sha(root / p) for p in
                         ["development/inputs.jsonl", "development/private_key.jsonl",
                          "development/inputs.txt"]}
    io.write(root / "development/sample_manifest.json", meta)
    print(io.serialize(meta))


def load_review(c):
    root = Path(c["root"]) / "development"
    sample_manifest = io.read(root / "sample_manifest.json")
    for path, expected in sample_manifest["artifacts"].items():
        io.authenticate(Path(c["root"]) / path, expected)
    manifest = io.read(root / "ai_review_manifest.json")
    for path, key in [("inputs.jsonl", "input_sha256"), ("ai_review.jsonl", "review_sha256"),
                      ("ai_review_spec.json", "spec_sha256")]:
        io.authenticate(root / path, manifest[key])
    inputs = io.index(io.rows(root / "inputs.jsonl"), "id")
    reviews = io.index(io.rows(root / "ai_review.jsonl"), "id")
    io.require(set(inputs) == set(reviews) and len(inputs) == c["sample_size"], "review coverage")
    for ident, review in reviews.items():
        text = inputs[ident]["response"]
        io.require(io.digest(text) == review["response_sha256"], "review response identity")
        for a in review["accepted_answers"]:
            io.require(text[a["start"]:a["end"]] == a["value"], "review reference span")
    return inputs, reviews


def compare_records(inputs, reviews):
    from scripts.cycle10p_answer_extract_v2 import extract_answer
    from scripts.cycle10p_answer_metrics import normalize_answer
    outputs = []
    for ident, row in inputs.items():
        prediction = extract_answer(row["question"], row["response"])
        review = reviews[ident]
        for key in ("candidate", "answer_unit"):
            s = prediction[key]
            if s is not None:
                io.require(row["response"][s["start"]:s["end"]] == s["value"], "v2 source span")
        status_ok = prediction["status"] == review["reference_status"]
        value_ok = (prediction["status"] != "ANSWER" or (
            prediction["candidate"] is not None and
            normalize_answer(prediction["candidate"]["value"]) in
            {normalize_answer(a["value"]) for a in review["accepted_answers"]}))
        outputs.append({"id": ident, "prediction": prediction, "reference_status": review["reference_status"],
                        "reference_values": [a["value"] for a in review["accepted_answers"]],
                        "status_match": status_ok, "status_value_match": status_ok and value_ok,
                        "features": review["features"]})
    summary = {
        "n": len(outputs), "reference_provenance": "AI developer review; not independent human gold",
        "scientific_answer_conclusion_allowed": False,
        "matched_new_resolved": sum(r["status_value_match"] and
                                  r["prediction"]["status"] in ("ANSWER", "NO_ANSWER") for r in outputs),
        "status_value_matches": sum(r["status_value_match"] for r in outputs),
        "status_matches": sum(r["status_match"] for r in outputs),
        "v2_statuses": dict(collections.Counter(r["prediction"]["status"] for r in outputs)),
        "reference_statuses": dict(collections.Counter(r["reference_status"] for r in outputs)),
        "false_resolved_against_development_review": sum(
            r["prediction"]["status"] in ("ANSWER", "NO_ANSWER") and
            r["reference_status"] in ("UNRESOLVED", "UNCERTAIN") for r in outputs),
        "source_spans_valid": True}
    return outputs, summary


def compare(path=CONFIG, destination=None):
    c = load_config(path)
    outputs, summary = compare_records(*load_review(c))
    if destination:
        dest = Path(destination)
        io.write_rows(dest / "cases.jsonl", outputs)
        io.write(dest / "summary.json", summary)
    print(io.serialize(summary))
    for r in outputs:
        if not r["status_value_match"]:
            print(io.serialize(r))
    return outputs, summary


def identity(path):
    c = load_config(path)
    root = Path(c["root"])
    return {"config_sha256": io.sha(path), "python": platform.python_version(),
            "code_sha256": {p: io.sha(p) for p in CODE},
            "old_code_sha256": c["old_code_sha256"], "source_sha256": c["source_sha256"],
            "sample_manifest_sha256": io.sha(root / "development/sample_manifest.json"),
            "review_manifest_sha256": io.sha(root / "development/ai_review_manifest.json")}


def freeze(path=CONFIG):
    c = load_config(path)
    root = Path(c["root"])
    current = identity(path)
    dest = root / "runtime/freeze.json"
    if dest.exists():
        frozen = io.read(dest)
        io.require(frozen["identity"] == current, "v2 runtime changed after freeze")
        return frozen
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for p in [*CODE, str(path)]:
        committed = subprocess.check_output(["git", "show", commit + ":" + p])
        io.require(io.digest(committed.decode("utf-8")) == io.sha(p), "uncommitted runtime: " + p)
    inputs, reviews = load_review(c)
    outputs, summary = compare_records(inputs, reviews)
    io.write_rows(root / "development/final/cases.jsonl", outputs)
    io.write(root / "development/final/summary.json", summary)
    lines = ["AI developer review / extraction comparison; NOT human validation.",
             "All 100 cases were inspected before v2 comparison.", ""]
    for out in outputs:
        review = reviews[out["id"]]
        lines.extend([out["id"] + " | " + ", ".join(review["features"]),
                      "Question: " + inputs[out["id"]]["question"],
                      "Original response:", inputs[out["id"]]["response"],
                      "Developer note: " + review["note"],
                      "Reference status: " + review["reference_status"],
                      "Reference values: " + io.serialize(out["reference_values"]),
                      "v2: " + io.serialize(out["prediction"]),
                      "Status/value matches: " + str(out["status_value_match"]), ""])
    io.immutable_text(root / "development/final/review.txt", "\n".join(lines))
    frozen = {"identity": current, "code_commit": commit, "model_calls": 0,
              "scientific_answer_conclusion_allowed": False,
              "comparison_sha256": io.sha(root / "development/final/summary.json")}
    io.write(dest, frozen)
    return frozen


def check_frozen(path):
    c = load_config(path)
    frozen = io.read(Path(c["root"]) / "runtime/freeze.json")
    io.require(frozen["identity"] == identity(path), "frozen v2 runtime mismatch")
    load_review(c)
    return c, frozen


def cohort_extractions(c, verbose=False):
    from scripts.cycle10p_answer_extract_v2 import extract_answer
    private = list(io.rows(Path(c["root"]) / "development/private_key.jsonl"))
    dev_keys = {(r["qid"], r["arm"]) for r in private}
    dev_qids = {r["qid"] for r in private}
    records, seen = [], set()
    for line, old in enumerate(io.rows(c["source_rows"]), 1):
        key = old["qid"], old["arm"]
        io.require(key not in seen and old["arm"] in io.ARMS, "duplicate/unexpected cohort key")
        seen.add(key)
        prediction = extract_answer(old["question"], old["response"])
        io.require(prediction["status"] in io.STATUSES, "invalid extraction status")
        for field in ("candidate", "answer_unit"):
            candidate = prediction[field]
            if candidate:
                a, b = candidate["start"], candidate["end"]
                io.require(type(a) is int and type(b) is int and 0 <= a <= b <= len(old["response"]),
                           "candidate offset bounds")
                io.require(old["response"][a:b] == candidate["value"], "candidate span mismatch")
        if prediction["status"] == "ANSWER":
            io.require(prediction["candidate"] and prediction["candidate"]["value"], "empty answer")
        records.append({"qid": old["qid"], "arm": old["arm"], "source_line": line,
                        "response_sha256": io.digest(old["response"]), "old_status": old["extraction"]["status"],
                        "old_candidate": old["extraction"]["candidate"], "extraction": prediction,
                        "output_tokens": old["output_tokens"],
                        "development_response": key in dev_keys, "development_question": old["qid"] in dev_qids})
        if verbose and line % 10000 == 0:
            print("extracted", line, flush=True)
    io.require(len(records) == c["expected_source_rows"], "incomplete cohort")
    qids = {r["qid"] for r in records}
    io.require(all((qid, arm) in seen for qid in qids for arm in io.ARMS), "incomplete three-arm pairing")
    return records


def coverage_summary(records):
    def group_summary(group):
        n = len(group)
        old = collections.Counter(r["old_status"] for r in group)
        new = collections.Counter(r["extraction"]["status"] for r in group)
        transition = {a: {b: 0 for b in io.STATUSES} for a in io.STATUSES}
        for row in group:
            transition[row["old_status"]][row["extraction"]["status"]] += 1
        rate = lambda count: count / n if n else None
        return {"n": n, "old_statuses": dict(old), "v2_statuses": dict(new),
                "old_answer_only": old["ANSWER"], "v2_answer_only": new["ANSWER"],
                "old_answer_coverage": rate(old["ANSWER"]), "v2_answer_coverage": rate(new["ANSWER"]),
                "old_endpoint_resolved": old["ANSWER"] + old["NO_ANSWER"],
                "v2_endpoint_resolved": new["ANSWER"] + new["NO_ANSWER"],
                "old_endpoint_coverage": rate(old["ANSWER"] + old["NO_ANSWER"]),
                "v2_endpoint_coverage": rate(new["ANSWER"] + new["NO_ANSWER"]),
                "old_to_v2_status_transitions": transition,
                "routes": dict(collections.Counter(r["extraction"]["route"] for r in group))}
    return {"scientific_answer_conclusion_allowed": False,
            "meaning": "operational extraction coverage only; not final-answer accuracy",
            "all": group_summary(records),
            "arms": {arm: group_summary([r for r in records if r["arm"] == arm]) for arm in io.ARMS},
            "development_100": group_summary([r for r in records if r["development_response"]]),
            "outside_development_questions": group_summary([r for r in records if not r["development_question"]]),
            "development_question_ids": len({r["qid"] for r in records if r["development_question"]})}


def coverage_report(summary, comparison):
    lines = ["Extractor v2: sentence coverage development and full-cohort extraction",
             "NOT an independently validated correctness estimate.", "",
             "Development sample: 100 old-unknown responses; gold/treatment-blind AI review.",
             "Matched newly resolved development cases: " + str(comparison["matched_new_resolved"]),
             "Development status/value agreement: " + str(comparison["status_value_matches"]) +
             "/" + str(comparison["n"]),
             "Development predictions: " + io.serialize(comparison["v2_statuses"]),
             "These same cases were used for development and cannot measure generalization.", "",
             "arm,n,v1_answer_count,v2_answer_count,v1_answer_coverage,v2_answer_coverage,"
             "v1_answer_or_noanswer_coverage,v2_answer_or_noanswer_coverage"]
    for arm, d in [("ALL", summary["all"]), *summary["arms"].items()]:
        lines.append(",".join([arm, str(d["n"]), str(d["old_answer_only"]), str(d["v2_answer_only"]),
                               f'{d["old_answer_coverage"]:.6f}', f'{d["v2_answer_coverage"]:.6f}',
                               f'{d["old_endpoint_coverage"]:.6f}', f'{d["v2_endpoint_coverage"]:.6f}']))
    lines.extend(["", "The extractor sees only the question and response.",
                  "Every returned value and answer unit is linked to original character offsets.",
                  "No new treatment EM/F1 effects or human accuracy claims were computed.",
                  "Uncertainty, unanswered cases and wrong committed answers remain distinct.",
                  "Original v1 outputs and independent 100-response human packet are unchanged.",
                  "Complete developer review: development/final/review.txt",
                  "Remaining developer disagreements: development/final/cases.jsonl"])
    return "\n".join(lines) + "\n"


def coverage(path=CONFIG):
    c, frozen = check_frozen(path)
    root = Path(c["root"])
    manifest_path = root / "coverage/manifest.json"
    if manifest_path.exists():
        validate_outputs(c, frozen)
        print("Frozen coverage artifacts verified; no rerun.")
        return
    records = cohort_extractions(c, verbose=True)
    summary = coverage_summary(records)
    comparison = io.read(root / "development/final/summary.json")
    io.write_rows(root / "coverage/extractions.jsonl", records)
    io.write(root / "coverage/summary.json", summary)
    io.immutable_text(root / "report.txt", coverage_report(summary, comparison))
    paths = ["coverage/extractions.jsonl", "coverage/summary.json", "report.txt",
             "development/final/cases.jsonl", "development/final/summary.json",
             "development/final/review.txt", "runtime/freeze.json"]
    io.write(manifest_path, {"runtime": frozen, "artifacts": {
        p: {"sha256": io.sha(root / p), "bytes": (root / p).stat().st_size} for p in paths}})
    print(coverage_report(summary, comparison), flush=True)


def validate_outputs(c, frozen):
    root = Path(c["root"])
    manifest = io.read(root / "coverage/manifest.json")
    io.require(manifest["runtime"] == frozen, "coverage runtime mismatch")
    for name, expected in manifest["artifacts"].items():
        io.authenticate(root / name, expected["sha256"])
        io.require((root / name).stat().st_size == expected["bytes"], "artifact size mismatch")


def guard(path=CONFIG):
    c, frozen = check_frozen(path)
    root = Path(c["root"])
    validate_outputs(c, frozen)
    public, private, meta = build_sample(c)
    io.require(list(io.rows(root / "development/inputs.jsonl")) == public, "sample public replay")
    io.require(list(io.rows(root / "development/private_key.jsonl")) == private, "sample private replay")
    for k, v in meta.items():
        io.require(io.read(root / "development/sample_manifest.json")[k] == v, "sampling metadata replay")
    outcomes, comparison = compare_records(*load_review(c))
    io.require(outcomes == list(io.rows(root / "development/final/cases.jsonl")), "development replay")
    io.require(comparison == io.read(root / "development/final/summary.json"), "development summary replay")
    replay = cohort_extractions(c, verbose=True)
    io.require(replay == list(io.rows(root / "coverage/extractions.jsonl")), "cohort extraction replay")
    io.require(coverage_summary(replay) == io.read(root / "coverage/summary.json"), "coverage summary replay")
    result = {"passed": True, "replayed_rows": len(replay), "sample_rows": len(public),
              "runtime": frozen, "independent_semantic_validation": False,
              "scientific_answer_conclusion_allowed": False}
    io.write(root / "guard.json", result)
    print(io.serialize(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sample", "compare", "freeze", "coverage", "guard"])
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.config)
    elif args.command == "compare":
        compare(args.config, args.destination)
    elif args.command == "freeze":
        print(io.serialize(freeze(args.config)))
    elif args.command == "coverage":
        coverage(args.config)
    else:
        guard(args.config)


if __name__ == "__main__":
    main()
