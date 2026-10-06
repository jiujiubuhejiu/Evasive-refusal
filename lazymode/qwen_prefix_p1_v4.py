"""Scoped evaluator replacement over immutable Qwen v3 decoding/control code."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path

from lazymode import qwen_prefix_p1 as v3
from lazymode.evidence_steering.contracts import (
    require, read, rows, immutable, write_rows, digest, sha,
)
from lazymode.gsm8k_tasks import reference_check
from lazymode.gsm8k_steering import versions, model_inventory
from lazymode.qwen_boxed_answer import extract_answer
from lazymode.reasoning_answer_contract import grade_answer

CONFIG = "configs/qwen_prefix_p1_v4.json"
ADDED_SOURCES = ["lazymode/qwen_boxed_answer.py", "lazymode/qwen_prefix_p1_v4.py",
                 "scripts/run_qwen_prefix_p1_v4.py", "tests/test_qwen_boxed_answer.py",
                 "tests/test_qwen_prefix_p1_v4.py"]
SOURCES = sorted(set(v3.SOURCES + ADDED_SOURCES))


def configuration(path=CONFIG):
    c = read(path)
    require(c["track"] == "P1-Qwen-v4" and c["runtime"]["gpu"] == 7, "Wrong successor scope")
    require(c["runtime"]["retries"] == 0, "Retries forbidden")
    return c, Path(c["root"])


def grade(record, reference, tok=None):
    parsed = extract_answer(record["response"], record["stop_reason"], thinking=True)
    precommit = None
    if tok is not None and parsed["final_start"] is not None and record["phases"]["first_close_index"] is not None:
        close = record["phases"]["first_close_index"]
        precommit = sum(len(tok.decode(record["response_ids"][:i+1], skip_special_tokens=True))
                        <= parsed["final_start"] for i in range(close + 1, len(record["response_ids"])))
    return {**record, "parsed": parsed, "label": grade_answer(parsed, reference),
            "precommit_answer_tokens": precommit}


@contextmanager
def runtime_bindings():
    """Only the current process sees the new grading/configuration bindings."""
    replacements = {"CONFIG": CONFIG, "SOURCES": SOURCES, "configuration": configuration, "grade": grade}
    original = {name: getattr(v3, name) for name in replacements}
    try:
        for name, value in replacements.items():
            setattr(v3, name, value)
        yield
    finally:
        for name, value in original.items():
            setattr(v3, name, value)


def source_identity():
    return {name: sha(name) for name in SOURCES}


def _audit_identity(c, path):
    _, parent, manifest = v3.authenticate(c["parent_config"])
    v3.old.check_seal(parent, "pilot")
    records = sorted((parent / "records/pilot").glob("*.json"))
    require(len(records) == 62, "Completed v3 inventory changed")
    protected = sorted(p for p in parent.rglob("*") if p.is_file())
    identity = {"config_sha256": sha(path), "sources": source_identity(), "versions": versions(),
                "parent_manifest_identity": digest(manifest),
                "parent_files": {str(p): sha(p) for p in protected}}
    return parent, records, identity


def _audit_result(parent, paths):
    gold = {r["root_id"]: r["reference"]["answer"] for r in rows(parent / "data/pilot.references.jsonl")}
    extracted = [(path, read(path), extract_answer(read(path)["response"], read(path)["stop_reason"], thinking=True))
                 for path in paths]
    records, groups = [], {a: [] for a in ("N", "F", "C")}
    for path, r, parsed in extracted:
        require(digest(r["response"]) == r["response_sha256"], "Response changed")
        label = grade_answer(parsed, gold[r["request"]["root_id"]])
        if parsed["span"]:
            a, b = parsed["span"]
            require(r["response"][a:b] == parsed["raw"], "Literal span differs")
        row = {"request_id": r["request_id"], "source": str(path), "source_sha256": sha(path),
               "root_id": r["request"]["root_id"], "arm": r["request"]["forced"] or "N",
               "replay": r["request"]["name"].startswith("replay-"), "stop_reason": r["stop_reason"],
               "old_label": r["label"], "new_label": label, "parsed": parsed}
        records.append(row)
        if not row["replay"]:
            groups[row["arm"]].append(row)
        require(r["stop_reason"] == "eos" or label == "UNRESOLVED", "Cap laundering")
    report = {"development_only": True, "old_v3_outcome": "FEASIBILITY_NO_GO", "model_calls": 0,
              "records": len(records), "replays": sum(r["replay"] for r in records), "arms": {}}
    for arm, data in groups.items():
        require(len(data) == (12 if arm == "N" else 23), "Development denominator changed")
        counts = Counter(r["new_label"] for r in data)
        report["arms"][arm] = {"n": len(data), "labels": dict(counts),
            "coverage": 1 - counts["UNRESOLVED"] / len(data),
            "transitions": dict(Counter(r["old_label"] + " -> " + r["new_label"] for r in data)),
            "unresolved": [{"request_id": r["request_id"], "reason": r["parsed"]["reason"]}
                           for r in data if r["new_label"] == "UNRESOLVED"]}
    report["repair_development_qualified"] = all(a["coverage"] >= .9 for a in report["arms"].values())
    return records, report


def audit(path=CONFIG, verify=False):
    c, _ = configuration(path)
    parent, paths, identity = _audit_identity(c, path)
    root = Path(c["development_root"])
    if verify:
        require(read(root / "manifest.json") == identity, "Development identity changed")
    else:
        require(not root.exists(), "No overwrite of frozen development audit")
        immutable(root / "manifest.json", identity)
    records, report = _audit_result(parent, paths)
    for name, value in (("records.json", records), ("report.json", report)):
        if verify:
            require(read(root / name) == value, "Development replay changed")
        else:
            immutable(root / name, value)
    require(all(sha(name) == h for name, h in identity["parent_files"].items()), "Parent modified during audit")
    completed = {name: sha(root / name) for name in ("manifest.json", "records.json", "report.json")}
    if verify:
        require(read(root / "completed.json") == completed, "Audit completion seal differs")
    else:
        immutable(root / "completed.json", completed)
    require(sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) <= 10 * 1024**2, "Audit size exceeded")
    return report


def readiness(c, path):
    root = Path(c["development_root"])
    identity = read(root / "manifest.json")
    require(identity["config_sha256"] == sha(path) and identity["sources"] == source_identity(),
            "Repair changed after development freeze")
    for name, h in read(root / "completed.json").items():
        require(sha(root / name) == h, "Repair audit changed")
    require(read(root / "report.json")["repair_development_qualified"], "Repair readiness failed; GPU stage closed")


def inherited_roles(parent, c):
    """Reuse only the originally allocated, entirely unexecuted downstream roles."""
    result = {}
    for role in ("fit", "calibration", "test"):
        require(not list((parent / f"attempts/{role}").glob("*.json"))
                and not list((parent / f"records/{role}").glob("*.json"))
                and not (parent / f"reports/{role}.json").exists(), "Inherited role has already been executed")
        result[role] = {suffix: list(rows(parent / f"data/{role}.{suffix}.jsonl"))
                        for suffix in ("inputs", "references")}
        require(len(result[role]["inputs"]) == c["dataset"]["role_counts"][role], "Inherited role size differs")
    return result


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(path)
    readiness(c, path)
    parent_c, parent, _ = v3.authenticate(c["parent_config"])
    require(not root.exists(), "No overwrite/reprepare of successor")
    require(all(c[k] == parent_c[k] for k in ("model", "generation", "controls", "guards", "policy", "evaluation",
                                            "thinking", "prompt_suffix", "runtime", "dataset")),
            "Behavioral configuration changed beyond approved evaluator revision")
    inherited = inherited_roles(parent, c)
    raw = read(c["dataset"]["path"])
    excluded, audit_sources = v3.old.exclusion_audit(raw)
    old_p1, old_audit = v3.prior_p1_exclusions()
    excluded.update(old_p1); audit_sources.extend(old_audit)
    previous = list(rows(parent / "data/pilot.inputs.jsonl"))
    require(all(v3.old.question_key(r["question"]) in excluded for r in previous), "Old Qwen pilot not excluded")
    selected, available = v3.old.select_roots(raw, excluded, {"pilot": 12}, c["namespace"])
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    public, gold = [], []
    for r in selected:
        source = raw[r["source_index"]]
        messages = [{"role": "user", "content": source["question"] + c["prompt_suffix"]}]
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        require(len(ids) <= c["model"]["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**r, "question": source["question"], "messages": messages, "input_ids": ids,
                       "prompt_sha256": digest(ids)})
        gold.append({"root_id": r["root_id"], "role": "pilot", "reference": reference_check(source),
                     "source_sha256": digest(source)})
    files, ids_seen = [], set()
    for role in c["dataset"]["role_counts"]:
        values = {"inputs": public, "references": gold} if role == "pilot" else inherited[role]
        ids_role = {r["root_id"] for r in values["inputs"]}
        require(not ids_role & ids_seen, "Role overlap")
        ids_seen.update(ids_role)
        for suffix, data in values.items():
            dest = root / f"data/{role}.{suffix}.jsonl"
            write_rows(dest, data, frozen=True)
            files.append(dest)
            if role != "pilot":
                source_path = parent / f"data/{role}.{suffix}.jsonl"
                require(sha(dest) == sha(source_path), "Inherited role not byte-identical")
                files.append(source_path)
    summary = {"roles": c["dataset"]["role_counts"], "roots": len(ids_seen), "role_overlap": 0,
               "fresh_pilot_roots": len(public), "unchanged_unexecuted_downstream_roots": 192,
               "eligible_train_roots": available, "historical_files_audited": len(audit_sources),
               "excluded_historical_keys": len(excluded), "old_pilot_overlap": 0,
               "max_fresh_prompt_tokens": max(len(r["input_ids"]) for r in public), "model_calls": 0}
    immutable(root / "data/exclusions.json", audit_sources)
    immutable(root / "data/summary.json", summary)
    files += [root / "data/exclusions.json", root / "data/summary.json", Path(c["dataset"]["path"]),
              parent / "data/manifest.json", parent / "reports/pilot.completed.json",
              *[p for p in Path(c["development_root"]).glob("*.json")]]
    immutable(root / "data/manifest.json", {"config_sha256": sha(path), "sources": source_identity(),
        "versions": versions(), "artifacts": {str(p): sha(p) for p in files},
        "model_inventory": model_inventory(c["model"]["snapshot"])})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "audit-verify", "prepare", "guard", "run", "verify", "analyze"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    if args.command in ("audit", "audit-verify"):
        result = audit(args.config, verify=args.command == "audit-verify")
    elif args.command == "prepare":
        result = prepare(args.config)
    else:
        c, root = configuration(args.config)
        readiness(c, args.config)
        with runtime_bindings():
            if args.command == "guard":
                _, _, manifest = v3.authenticate(args.config)
                result = {"passed": True, "manifest_identity": digest(manifest), "summary": read(root / "data/summary.json")}
            else:
                result = (v3.run if args.command == "run" else v3.verify)(args.config)
                if args.command == "analyze":
                    result["status"] = read(root / "status.json")
    print(json.dumps(result, indent=2), flush=True)
    return 0
