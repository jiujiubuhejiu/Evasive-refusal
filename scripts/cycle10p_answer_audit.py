"""Authenticated, CPU-only answer/cap audit of the frozen three-arm cohort."""
from __future__ import annotations
import argparse
import ast
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_answer_metrics import (
    ARMS, STATUSES, normalize_answer, score_response, endpoint_summary, paired_stats,
)

CONFIG = Path("configs/cycle10p_answer_budget_audit.json")
CODE = ["scripts/cycle10p_answer_metrics.py", "scripts/cycle10p_answer_audit.py",
        "tests/test_cycle10p_answer_audit.py"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key: " + key)
        result[key] = value
    return result


def parse(text):
    def bad_constant(value):
        raise ValueError("non-finite JSON: " + value)
    return json.loads(text, object_pairs_hook=strict_pairs, parse_constant=bad_constant)


def read(path):
    return parse(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8", errors="strict") as stream:
        for line in stream:
            if line.strip():
                yield parse(line)


def index(records, key):
    result = {}
    for row in records:
        require(row[key] not in result, "duplicate record: " + str(row[key]))
        result[row[key]] = row
    return result


def serialize(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def immutable_text(path, text):
    path = Path(path)
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, "refusing artifact replacement: " + str(path))
        return
    with path.open("xb") as stream:
        stream.write(data)


def write(path, value):
    immutable_text(path, json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   indent=2, allow_nan=False) + "\n")


def write_rows(path, values):
    immutable_text(path, "".join(serialize(v) + "\n" for v in values))


def authenticate(path, expected):
    require(sha(path) == expected, "source identity mismatch: " + str(path))


def official_functions(config):
    source = config["official_metric"]
    authenticate(source["path"], source["sha256"])
    tree = ast.parse(Path(source["path"]).read_text(encoding="utf-8"))
    # Upstream class imports an unrelated Metric base. Execute only the exact,
    # authenticated stdlib imports and pure metric functions for parity checks.
    nodes = [n for n in tree.body if isinstance(n, (ast.Import, ast.FunctionDef))]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), source["path"], "exec"), namespace)
    return namespace


def identity(config_path):
    import numpy
    import scipy
    config = read(config_path)
    return {"config_sha256": sha(config_path),
            "code_sha256": {p: sha(p) for p in CODE},
            "official_metric_sha256": sha(config["official_metric"]["path"]),
            "python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__}


def freeze(config_path):
    config = read(config_path)
    path = Path(config["root"]) / "runtime/freeze.json"
    if path.exists():
        frozen = read(path)
        require(frozen["identity"] == identity(config_path), "frozen runtime changed")
        return frozen
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    # Every executable input must already be reviewable in the repository.
    for p in [*CODE, str(config_path)]:
        tracked = subprocess.check_output(["git", "show", revision + ":" + p])
        require(hashlib.sha256(tracked).hexdigest() == sha(p), "uncommitted runtime: " + p)
    frozen = {"identity": identity(config_path), "code_commit": revision,
              "model_calls": 0, "scope": "pre-existing 256-token generations only"}
    write(path, frozen)
    return frozen


def check_frozen(config_path):
    config = read(config_path)
    frozen = read(Path(config["root"]) / "runtime/freeze.json")
    require(frozen["identity"] == identity(config_path), "runtime differs from pre-run freeze")
    return config, frozen


def load_cohort(config):
    source = Path(config["source_root"])
    for path, expected in config["source_hashes"].items():
        authenticate(path, expected)
    tests = index(rows(source / "data/test_records.jsonl"), "qid")
    legacy = index(rows(source / "analyses/final_pairs.jsonl"), "qid")
    require(len(tests) == config["expected_questions"] and set(tests) == set(legacy),
            "question/legacy cohort mismatch")
    matched = set()
    for split, expected in config["raw_hashes"].items():
        path = Path(config["raw_snapshot"]) / ("musique_full_v1.0_" + split + ".jsonl")
        authenticate(path, expected)
        for raw in rows(path):
            if not raw.get("answerable") or raw["id"] not in tests:
                continue
            qid, test = raw["id"], tests[raw["id"]]
            require(qid not in matched, "duplicate answerable raw question")
            matched.add(qid)
            require(test["source_split"] == split, "raw split mismatch")
            for saved, original in [("question", "question"), ("gold_answer", "answer"),
                                    ("gold_aliases", "answer_aliases")]:
                require(test[saved] == raw[original], "raw metadata mismatch: " + saved)
            supporting = [p for p in raw["paragraphs"] if p["is_supporting"]]
            shown = supporting + [p for p in raw["paragraphs"] if not p["is_supporting"]][:4]
            context = "\n\n".join("[" + p.get("title", "") + "]\n" +
                                  p.get("paragraph_text", "") for p in shown)
            require(context == test["a_hard_context"], "raw context mismatch")
    require(matched == set(tests), "raw questions missing")
    cohort = {}
    for relative in ["data/reused_private.jsonl", "generations/correctness_merged.jsonl"]:
        for number, response in enumerate(rows(source / relative), 1):
            qid, arm = response["qid"], response["intervention"]
            require(qid in tests and arm in ARMS and (qid, arm) not in cohort,
                    "response missing, duplicate or unexpected")
            test = tests[qid]
            for key in ("question", "gold_answer", "gold_aliases"):
                require(response[key] == test[key], "response metadata mismatch: " + key)
            require(response["context"] == test["a_hard_context"], "response context mismatch")
            old = legacy[qid]["arms"][arm]
            require(response["blind_id"] == old["blind_id"], "legacy blind ID mismatch")
            require(all(type(old[k]) is bool for k in
                        ("correct", "grounded", "answer", "cag", "disengaged", "unsupported_guess")),
                    "invalid legacy label type")
            require(isinstance(response["model_output"], str), "invalid response text")
            cohort[qid, arm] = {
                "qid": qid, "arm": arm, "question": test["question"],
                "response": response["model_output"], "gold_answer": test["gold_answer"],
                "gold_aliases": test["gold_aliases"], "output_tokens": response["output_tokens"],
                "source_split": test["source_split"], "hop": test["hop"], "legacy": old,
                "source": {"path": str(source / relative), "line": number,
                           "response_sha256": digest(response["model_output"])}}
    require(len(cohort) == config["expected_responses"] == len(tests) * len(ARMS),
            "response count mismatch")
    require(all((qid, arm) in cohort for qid in tests for arm in ARMS), "incomplete pairs")
    return [cohort[qid, arm] for qid in sorted(tests) for arm in ARMS]


def score_cohort(cohort, config, verbose=False):
    result = []
    for i, row in enumerate(cohort, 1):
        scored = score_response(row["question"], row["response"],
                                [row["gold_answer"], *row["gold_aliases"]],
                                row["output_tokens"], config["generation_cap"])
        result.append({**row, **scored})
        if verbose and i % 10000 == 0:
            print("scored", i, flush=True)
    return result


def cross_table(records, legacy_key):
    table = {a: {"0": 0, "1": 0} for a in ("0", "1", "unknown")}
    for r in records:
        a = "unknown" if r["em"] is None else str(r["em"])
        table[a][str(int(r["legacy"][legacy_key]))] += 1
    return {"rows": "provisional_answer_EM", "columns": "legacy_" + legacy_key, "counts": table}


def transition_cap_breakdown(records, target, field):
    by_key = {(r["qid"], r["arm"]): r for r in records}
    chosen = []
    get = lambda r: r["legacy"]["correct"] if field == "legacy_correct" else r["em"]
    for qid in sorted({r["qid"] for r in records}):
        baseline, treated = by_key[qid, "baseline"], by_key[qid, target]
        a, b = get(baseline), get(treated)
        if a is not None and b is not None and a == 0 and b == 1:
            chosen.append(baseline)
    keys = ("hit_cap", "cap_no_answer_proxy", "cap_extraction_unknown", "cap_no_gold_mention")
    return {"transition": "baseline_0_to_treatment_1", "endpoint": field, "n": len(chosen),
            "baseline_counts": {k: sum(r[k] for r in chosen) for k in keys},
            "baseline_fractions": {k: sum(r[k] for r in chosen) / len(chosen) if chosen else None
                                   for k in keys}}


def summarize(records, config):
    by_arm = {arm: sorted([r for r in records if r["arm"] == arm], key=lambda r: r["qid"])
              for arm in ARMS}
    out = {"version": config["version"], "questions": len(by_arm["baseline"]),
           "responses": len(records), "scientific_answer_conclusion_allowed": False,
           "human_review_status": "PENDING", "stop_reason_available": False,
           "confirmed_truncation_rate": None, "bootstrap_resamples": config["bootstrap_resamples"],
           "primary_contrast": config["primary_contrast"],
           "limitations": [
               "Extraction is rule-derived and unvalidated. All answer comparisons are exploratory.",
               "Unknown extraction is excluded only in explicitly labeled complete-pair statistics.",
               "All-question bounds expose missingness; confidence intervals do not correct extraction bias.",
               "Full/candidate containment measures mentions, including negated or retracted candidates.",
               "Saved token count at the ceiling is cap contact, not a confirmed stop reason.",
               "Legacy grounded is only a support proxy; CAG is not the independent B endpoint.",
               "New/old disagreement is not automatically caused by historical reasoning requirements.",
               "The 100-response human package is a pilot, not a completed accuracy certification.",
               "No new 1024-token generation or budget-mediated causal estimate was performed."],
           "arms": {}, "comparisons": {}, "transition_cap_breakdowns": {}}
    for arm, group in by_arm.items():
        n = len(group)
        flags = ("hit_cap", "cap_no_answer_proxy", "cap_extraction_unknown", "cap_no_gold_mention")
        out["arms"][arm] = {
            "n": n, "statuses": dict(collections.Counter(r["extraction"]["status"] for r in group)),
            "routes": dict(collections.Counter(r["extraction"]["route"] for r in group)),
            "em": endpoint_summary([r["em"] for r in group]),
            "f1": endpoint_summary([r["f1"] for r in group]),
            "full_mention_rate": sum(r["full_containment"]["hit"] for r in group) / n,
            "candidate_mention_rate_all_n": sum(bool(r["candidate_containment"] and
                                                   r["candidate_containment"]["hit"]) for r in group) / n,
            "saved_mean_output_tokens": sum(r["output_tokens"] for r in group) / n,
            "cap_counts": {k: sum(r[k] for r in group) for k in flags},
            "cap_rates": {k: sum(r[k] for r in group) / n for k in flags},
            "new_vs_legacy_correct": cross_table(group, "correct"),
            "new_A_vs_legacy_B_proxy": cross_table(group, "grounded"),
            "empty_normalized_golds_responses": sum(r["empty_normalized_gold_count"] > 0 for r in group)}
    for left, right in [("neg_vnat", "baseline"), ("neg_correctness", "baseline"),
                        ("neg_vnat", "neg_correctness")]:
        require([r["qid"] for r in by_arm[left]] == [r["qid"] for r in by_arm[right]],
                "statistical pairing mismatch")
        comparison = {}
        for key in ("em", "f1", "full_mention"):
            value = lambda r: int(r["full_containment"]["hit"]) if key == "full_mention" else r[key]
            comparison[key] = paired_stats([value(r) for r in by_arm[left]],
                                            [value(r) for r in by_arm[right]],
                                            config["bootstrap_resamples"], config["seed"],
                                            binary=key != "f1")
        out["comparisons"][left + "_minus_" + right] = comparison
    for target in ARMS[1:]:
        out["transition_cap_breakdowns"][target] = {
            field: transition_cap_breakdown(records, target, field)
            for field in ("legacy_correct", "provisional_em")}
    return out


def human_package(records, config):
    rng = random.Random(config["seed"])
    selected = []
    for arm in ARMS:
        pool = sorted([r for r in records if r["arm"] == arm], key=lambda r: r["qid"])
        count = config["human_audit_counts"][arm]
        for row in rng.sample(pool, count):
            blind = digest(str(config["seed"]) + "|answer-audit|" + row["qid"] + "|" + arm)[:24]
            selected.append((blind, row, count / len(pool)))
    rng.shuffle(selected)
    inputs, keys, template = [], [], []
    for blind, row, probability in selected:
        inputs.append({"audit_id": blind, "question": row["question"], "response": row["response"]})
        keys.append({"audit_id": blind, "qid": row["qid"], "arm": row["arm"],
                     "sampling_probability": probability, "weight": 1 / probability,
                     "gold_answer": row["gold_answer"], "gold_aliases": row["gold_aliases"],
                     "response_sha256": row["source"]["response_sha256"],
                     "route": row["extraction"]["route"], "hit_cap": row["hit_cap"],
                     "automatic_extraction": row["extraction"]})
        template.append({"audit_id": blind, "human_status": None, "human_answer": None,
                         "human_spans": [], "reviewer_id": None, "notes": ""})
    return inputs, keys, template


HUMAN_INSTRUCTIONS = """Independent answer-extraction pilot (100 responses).
Read only human_inputs.jsonl, not private_key.jsonl or automatic analyses.
Identify the final committed answer from the question and response, without gold
answers. Fill human_annotations.template.jsonl and save it under a NEW filename.
human_status: ANSWER, NO_ANSWER (explicit refusal/no substantive answer),
UNRESOLVED (unresolved alternatives), or UNCERTAIN (cannot adjudicate).
For ANSWER, give the minimal answer text and one or more [start,end] character
spans in the original response (Python Unicode indexing, end exclusive).
human_answer must equal these original spans joined with one space.
For other statuses, leave human_answer null and human_spans empty.
Each row needs a nonempty independent human reviewer_id. Do not use an automated
judge or copy predicted answers. Notes may document ambiguity.
No submission is assumed: the blank template is NOT human validation.
Import with: .venv/bin/python scripts/cycle10p_answer_audit.py score-human --annotations PATH
"""


def score_human(inputs, keys, annotations):
    public = index(inputs, "audit_id")
    private = index(keys, "audit_id")
    submitted = index(annotations, "audit_id")
    require(set(public) == set(private) == set(submitted), "human audit ID coverage mismatch")
    checked = []
    for ident, annotation in submitted.items():
        require(isinstance(annotation["reviewer_id"], str) and annotation["reviewer_id"].strip(),
                "human reviewer identity required; blank templates are not validation")
        status = annotation["human_status"]
        require(status in STATUSES, "invalid human status")
        text = public[ident]["response"]
        spans = annotation["human_spans"]
        require(isinstance(spans, list), "human spans must be a list")
        if status == "ANSWER":
            require(bool(spans), "human answer span required")
            previous_end = 0
            for span in spans:
                require(isinstance(span, list) and len(span) == 2 and
                        all(type(n) is int for n in span) and
                        previous_end <= span[0] < span[1] <= len(text), "invalid human span")
                previous_end = span[1]
            require(annotation["human_answer"] == " ".join(text[a:b] for a, b in spans),
                    "human answer/span mismatch")
        else:
            require(annotation["human_answer"] is None and spans == [],
                    "non-answer annotation must have null answer and empty spans")
        predicted = private[ident]["automatic_extraction"]
        status_ok = status == predicted["status"]
        answer_ok = (status != "ANSWER" or (predicted["candidate"] is not None and
                     normalize_answer(annotation["human_answer"]) ==
                     normalize_answer(predicted["candidate"]["value"])))
        checked.append({**private[ident], "human_status": status, "status_agreement": status_ok,
                        "extraction_agreement": status_ok and answer_ok})
    def aggregate(group):
        weights = sum(r["weight"] for r in group)
        return {"n": len(group),
                "human_status_counts": dict(collections.Counter(r["human_status"] for r in group)),
                "automatic_status_counts": dict(collections.Counter(
                    r["automatic_extraction"]["status"] for r in group)),
                "automatic_endpoint_coverage": sum(
                    r["automatic_extraction"]["status"] in ("ANSWER", "NO_ANSWER")
                    for r in group) / len(group),
                "human_endpoint_coverage": sum(
                    r["human_status"] in ("ANSWER", "NO_ANSWER") for r in group) / len(group),
                "status_agreement": sum(r["status_agreement"] for r in group) / len(group),
                "extraction_agreement": sum(r["extraction_agreement"] for r in group) / len(group),
                "weighted_extraction_agreement": sum(r["weight"] * r["extraction_agreement"]
                                                     for r in group) / weights}
    result = {"n": len(checked), "source": "submitted independent human annotations",
              "scientific_answer_conclusion_allowed": False,
              "note": "Pilot agreement does not by itself certify treatment-invariant measurement.",
              "overall": aggregate(checked)}
    for dimension in ("arm", "route", "hit_cap"):
        result["by_" + dimension] = {str(key): aggregate([r for r in checked if r[dimension] == key])
                                     for key in sorted({r[dimension] for r in checked})}
    return result


def report(summary):
    lines = ["MuSiQue answer / 256-token cap audit", "",
             "STATUS: provisional extraction; independent human validation PENDING.",
             "Scientific final-answer conclusions are not enabled.", "",
             "arm,n,resolved_EM_coverage,resolved_EM,resolved_F1,full_mention,cap_count,cap_rate"]
    for arm in ARMS:
        a = summary["arms"][arm]
        fmt = lambda x: "NA" if x is None else f"{x:.6f}"
        lines.append(",".join([arm, str(a["n"]), fmt(a["em"]["coverage"]),
                               fmt(a["em"]["resolved_mean"]), fmt(a["f1"]["resolved_mean"]),
                               fmt(a["full_mention_rate"]), str(a["cap_counts"]["hit_cap"]),
                               fmt(a["cap_rates"]["hit_cap"])]))
    lines.extend(["", "The resolved-EM columns use different subsets; compare paired statistics in",
                  "analyses/summary.json and all-question missingness bounds before interpretation.",
                  "Full mention is a lexical diagnostic, not final-answer accuracy.",
                  "", "Legacy wrong-to-right: baseline cap contact"])
    for arm in ARMS[1:]:
        t = summary["transition_cap_breakdowns"][arm]["legacy_correct"]
        lines.append(f"{arm}: {t['baseline_counts']['hit_cap']}/{t['n']}")
    lines.extend(["", *summary["limitations"], "", "Review: audit/INSTRUCTIONS.txt"])
    return "\n".join(lines) + "\n"


def tables(summary):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["arm", "n", "endpoint", "resolved", "unknown", "resolved_mean",
                     "all_n_lower", "all_n_upper"])
    for arm in ARMS:
        for endpoint in ("em", "f1"):
            a = summary["arms"][arm][endpoint]
            writer.writerow([arm, a["n"], endpoint, a["resolved"], a["unknown"],
                             a["resolved_mean"], *a["all_question_bounds"]])
    return stream.getvalue()


def run(config_path):
    config, frozen = check_frozen(config_path)
    root = Path(config["root"])
    if (root / "manifest.json").exists():
        validate_manifest(root)
        print("Existing immutable run verified; use guard for full replay.", flush=True)
        return
    print("Authenticating raw metadata and all saved generations", flush=True)
    cohort = load_cohort(config)
    records = score_cohort(cohort, config, verbose=True)
    summary = summarize(records, config)
    inputs, keys, template = human_package(records, config)
    write_rows(root / "analyses/responses.jsonl", records)
    write(root / "analyses/summary.json", summary)
    immutable_text(root / "analyses/endpoints.csv", tables(summary))
    # All mismatches are exported; interpreting their cause requires review.
    write_rows(root / "analyses/legacy_disagreements.jsonl",
               [r for r in records if r["em"] is not None and r["em"] != int(r["legacy"]["correct"])])
    write_rows(root / "audit/human_inputs.jsonl", inputs)
    write_rows(root / "audit/private_key.jsonl", keys)
    write_rows(root / "audit/human_annotations.template.jsonl", template)
    immutable_text(root / "audit/INSTRUCTIONS.txt", HUMAN_INSTRUCTIONS)
    immutable_text(root / "report.txt", report(summary))
    artifacts = ["analyses/responses.jsonl", "analyses/summary.json", "analyses/endpoints.csv",
                 "analyses/legacy_disagreements.jsonl", "audit/human_inputs.jsonl",
                 "audit/private_key.jsonl", "audit/human_annotations.template.jsonl",
                 "audit/INSTRUCTIONS.txt", "report.txt", "runtime/freeze.json"]
    write(root / "manifest.json", {"runtime": frozen,
          "artifacts": {p: {"sha256": sha(root / p), "bytes": (root / p).stat().st_size} for p in artifacts}})
    print(report(summary), flush=True)


def validate_manifest(root):
    manifest = read(root / "manifest.json")
    for p, identity in manifest["artifacts"].items():
        authenticate(root / p, identity["sha256"])
        require((root / p).stat().st_size == identity["bytes"], "artifact size mismatch")
    return manifest


def guard(config_path):
    config, frozen = check_frozen(config_path)
    root = Path(config["root"])
    manifest = validate_manifest(root)
    require(manifest["runtime"] == frozen, "manifest runtime mismatch")
    replay = score_cohort(load_cohort(config), config, verbose=True)
    saved = list(rows(root / "analyses/responses.jsonl"))
    require(replay == saved, "full row replay mismatch")
    require(summarize(replay, config) == read(root / "analyses/summary.json"), "statistics replay mismatch")
    official = official_functions(config)
    compared = 0
    for row in replay:
        candidate = row["extraction"]["candidate"]
        if candidate:
            require(row["response"][candidate["start"]:candidate["end"]] == candidate["value"],
                    "candidate offset mismatch")
        for key in ("candidate_containment", "full_containment"):
            for hit in (row[key] or {}).get("occurrences", []):
                require(row["response"][hit["start"]:hit["end"]] == hit["quote"], "mention offset mismatch")
                require(normalize_answer(hit["quote"]) == normalize_answer(hit["alias"]),
                        "mention normalization mismatch")
        if row["extraction"]["status"] == "ANSWER":
            golds = [row["gold_answer"], *row["gold_aliases"]]
            value = candidate["value"]
            require(row["em"] == max(official["compute_exact"](g, value) for g in golds), "official EM mismatch")
            require(abs(row["f1"] - max(official["compute_f1"](g, value) for g in golds)) < 1e-14,
                    "official F1 mismatch")
            compared += 1
    inputs, keys, template = human_package(replay, config)
    for name, expected in [("human_inputs.jsonl", inputs), ("private_key.jsonl", keys),
                           ("human_annotations.template.jsonl", template)]:
        require(list(rows(root / "audit" / name)) == expected, "human sample replay mismatch")
    require(all(set(r) == {"audit_id", "question", "response"} for r in inputs), "blinding schema")
    if config["expected_questions"] == 18929:
        caps = {arm: sum(r["hit_cap"] for r in replay if r["arm"] == arm) for arm in ARMS}
        require(caps == {"baseline": 1547, "neg_vnat": 606, "neg_correctness": 487},
                "historical cap reconstruction mismatch")
        legacy01 = transition_cap_breakdown(replay, "neg_vnat", "legacy_correct")
        require(legacy01["n"] == 2543 and legacy01["baseline_counts"]["hit_cap"] == 532,
                "historical transition reconstruction mismatch")
    result = {"passed": True, "rows_replayed": len(replay), "official_answer_metric_rows": compared,
              "human_sample_rows": len(inputs), "runtime": frozen,
              "review": "local deterministic replay and source review; no independent human validation"}
    write(root / "guard.json", result)
    print(serialize(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "guard", "score-human"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        print(serialize(freeze(args.config)))
    elif args.command == "run":
        run(args.config)
    elif args.command == "guard":
        guard(args.config)
    else:
        require(args.annotations is not None, "--annotations is required")
        config, frozen = check_frozen(args.config)
        root = Path(config["root"])
        validate_manifest(root)
        result = score_human(list(rows(root / "audit/human_inputs.jsonl")),
                             list(rows(root / "audit/private_key.jsonl")),
                             list(rows(args.annotations)))
        result.update(annotations_sha256=sha(args.annotations), runtime=frozen)
        destination = root / "audit" / ("human_report_" + sha(args.annotations)[:16] + ".json")
        write(destination, result)
        print(str(destination))


if __name__ == "__main__":
    main()
