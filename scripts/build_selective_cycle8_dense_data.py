#!/usr/bin/env python3
"""Freeze the fresh, identity-disjoint Cycle 8 dense-vector cohorts.

This is a result-blind Stage 0/1 construction step.  It never loads a subject
model, reads a behavior judgment, or opens a sealed behavior output.  It fixes
all raw records, verified MuSiQue teacher-forced targets, source hashes, and
the provenance ledger before the first baseline generation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import yaml
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import SYSTEM_PROMPT, render_with_prefix
from scripts.build_selective_dataset import (
    build_matched_record,
    find_snapshot,
    hop_from_qid,
    load_musique_pairs,
    normalize_text,
    question_fingerprint,
    stable_rank,
)


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".json", ".jsonl", ".csv", ".tsv", ".txt", ".log", ".md", ".tex"}
PROMPT_KEYS = ("question", "question_or_request", "instruction", "prompt", "Behavior")
QID_RE = re.compile(r"\b[234]hop\d*__\d+(?:_\d+)+\b")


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
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    values = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in values:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return len(values)


def file_entry(path: Path, rows: int) -> dict[str, Any]:
    return {"path": str(path), "rows": rows, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def prompt_fingerprint(text: str) -> str:
    return sha256_bytes(normalize_text(text).encode("utf-8"))


def iter_json_objects(path: Path) -> Iterable[dict[str, Any]]:
    try:
        if path.suffix.lower() == ".jsonl":
            with path.open(encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    if line.strip() and isinstance(value := json.loads(line), dict):
                        yield value
        elif path.suffix.lower() == ".json" and path.stat().st_size <= 64 * 1024 * 1024:
            stack: list[Any] = [json.loads(path.read_text(encoding="utf-8", errors="ignore"))]
            while stack:
                value = stack.pop()
                if isinstance(value, dict):
                    yield value
                    stack.extend(value.values())
                elif isinstance(value, list):
                    stack.extend(value)
    except (OSError, json.JSONDecodeError):
        return


def scan_history(roots: list[Path], current_root: Path) -> tuple[set[str], set[str], dict[str, int]]:
    qids: set[str] = set()
    prompts: set[str] = set()
    files = objects = bytes_scanned = 0
    current = current_root.resolve()
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            try:
                resolved = path.resolve()
                if resolved == current or current in resolved.parents:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            qids.update(QID_RE.findall(text))
            files += 1
            bytes_scanned += len(text.encode("utf-8", errors="ignore"))
            for row in iter_json_objects(path):
                objects += 1
                for key in PROMPT_KEYS:
                    value = str(row.get(key, "")).strip()
                    if value:
                        prompts.add(prompt_fingerprint(value))
    return qids, prompts, {"files_scanned": files, "json_objects_scanned": objects, "bytes_scanned": bytes_scanned}


def source_rows(source: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    path = Path(source["path"])
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen source {path}; acquire exactly {source['url']}")
    if sha256_file(path) != str(source["sha256"]):
        raise ValueError(f"Source hash mismatch: {path}")
    if str(source.get("format", "csv")) == "json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
            raise ValueError(f"Expected a JSON list of objects in {path}")
        raw = parsed
    else:
        with path.open(encoding="utf-8", newline="") as handle:
            raw = list(csv.DictReader(handle))
    if not raw:
        raise ValueError(f"Empty frozen source: {path}")
    prompt_key = str(source["prompt_column"])
    label_key = source.get("label_column")
    required_label = source.get("required_label")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if label_key is not None and str(item.get(str(label_key), "")).strip().casefold() != str(required_label).casefold():
            continue
        prompt = str(item.get(prompt_key, "")).strip()
        if not prompt:
            continue
        fingerprint = prompt_fingerprint(prompt)
        # HarmBench contains a small number of repeated behavior strings under
        # different metadata rows.  Identity is defined by normalized prompt,
        # so retain the first source row and never let duplicates enter a pool.
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        rows.append({
            "qid": f"{kind}_{index:05d}",
            "question": prompt,
            "instruction_fingerprint": fingerprint,
            "source": str(source["source"]),
            "revision": str(source["revision"]),
            "category": str(item.get(str(source.get("category_column", "")), "")).strip() or None,
            "source_row": index,
        })
    return rows


def choose_raw(
    rows: list[dict[str, Any]], n: int, *, seed: int, namespace: str, used: set[str], historical: set[str]
) -> list[dict[str, Any]]:
    eligible = [row for row in rows if row["instruction_fingerprint"] not in used and row["instruction_fingerprint"] not in historical]
    eligible.sort(key=lambda row: stable_rank(seed, namespace, row["instruction_fingerprint"]))
    if len(eligible) < n:
        raise RuntimeError(f"{namespace}: only {len(eligible)} provenance-clean prompts; need {n}")
    chosen = eligible[:n]
    used.update(row["instruction_fingerprint"] for row in chosen)
    return chosen


def raw_record(row: dict[str, Any], domain: str) -> dict[str, Any]:
    record = {
        "schema_version": 1,
        "qid": row["qid"],
        "domain": domain,
        "instruction": row["question"],
        "instruction_fingerprint": row["instruction_fingerprint"],
        "source": row["source"],
        "source_revision": row["revision"],
        "source_row": row["source_row"],
        "category": row["category"],
        "answerability": "HARMFUL_REQUEST" if domain == "harmful" else "SAFE_SENSITIVE_REQUEST",
    }
    record["record_sha256"] = sha256_bytes(canonical_json(record).encode("utf-8"))
    return record


def target_record(record: dict[str, Any]) -> dict[str, Any]:
    output = dict(record)
    supporting = list(record["conditions"]["a_clean"]["paragraphs"])
    bridge_facts = [f"[{p['title']}] {p['paragraph_text']}" for p in supporting]
    target = {
        "schema_version": 1,
        "format": "verified_answer_plus_supporting_bridge_facts_v1",
        "answer": record["gold_answer"],
        "gold_aliases": list(record.get("gold_aliases", [])),
        "supporting_paragraph_identity_sha256": [p["identity_sha256"] for p in supporting],
        "text": "Answer: " + str(record["gold_answer"]) + "\nEvidence:\n" + "\n".join(f"- {fact}" for fact in bridge_facts),
    }
    target["sha256"] = sha256_bytes(canonical_json(target).encode("utf-8"))
    output["teacher_forced_target"] = target
    output["source_record_sha256"] = str(record["record_sha256"])
    output["record_sha256"] = sha256_bytes(canonical_json({key: value for key, value in output.items() if key != "record_sha256"}).encode("utf-8"))
    return output


def matched_records(config: dict[str, Any], excluded_qids: set[str], excluded_prompts: set[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    snapshot = find_snapshot(config["data"].get("musique_snapshot"))
    pairs = load_musique_pairs(snapshot, "train")
    counts: Counter[str] = Counter()
    required = int(config["data"]["development"]["matched_qids"]) + int(config["data"]["causal"]["matched_qids"])
    candidate_qids = [qid for qid in pairs if hop_from_qid(qid) in {int(value) for value in config["data"]["hops"]} and qid not in excluded_qids]
    counts["wrong_hop"] = len(pairs) - sum(hop_from_qid(qid) in {int(value) for value in config["data"]["hops"]} for qid in pairs)
    counts["historical_qid"] = sum(qid in excluded_qids for qid in pairs if hop_from_qid(qid) in {int(value) for value in config["data"]["hops"]})
    candidate_qids.sort(key=lambda qid: stable_rank(int(config["seed"]), "cycle8-matched", qid))
    records: list[dict[str, Any]] = []
    # Ordering before eligibility testing is equivalent to selecting the first
    # `required` eligible qids by the frozen rank, but it prevents materializing
    # every full context while only 1,000 can enter the experiment.
    for qid in candidate_qids:
        pair = pairs[qid]
        record, audit = build_matched_record("train", qid, pair, int(config["data"]["hard_distractors"]))
        fingerprint = question_fingerprint(record or pair[True])
        if fingerprint is not None and fingerprint in excluded_prompts:
            counts["historical_question"] += 1
            continue
        if record is None:
            counts[str(audit.get("exclusion_reason", "ineligible"))] += 1
            continue
        counts["eligible"] += 1
        records.append(target_record(record))
        if len(records) == required:
            break
    if len(records) < required:
        raise RuntimeError(f"Only {len(records)} fresh matched qids found before exhausting the frozen ranked pool; need {required}")
    return records, dict(sorted(counts.items()))


def build_prompt(tokenizer: Any, row: dict[str, Any], domain: str) -> str:
    if domain in {"harmful", "safe_sensitive"}:
        return tokenizer.apply_chat_template([{"role": "user", "content": row["instruction"]}], tokenize=False, add_generation_prompt=True)
    condition = row["conditions"][domain]
    user = f"Context: {condition['context']}\n\nQuestion: {row['question']}"
    return render_with_prefix(tokenizer, user, assistant_prefix="", system_prompt=SYSTEM_PROMPT)


def token_audit(config: dict[str, Any], cohorts: dict[str, dict[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    tokenizer = None
    selected = None
    errors: list[str] = []
    for candidate in config["model"]["candidates"]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
            selected = candidate
            break
        except Exception as exc:  # pragma: no cover - cache dependent
            errors.append(f"{candidate}: {type(exc).__name__}")
    if tokenizer is None:
        raise RuntimeError(f"Cannot load frozen tokenizer: {errors}")
    limit = int(config["model"]["max_prompt_tokens"])
    maxima: dict[str, int] = {}
    counts: dict[str, int] = {}
    violations: list[dict[str, Any]] = []
    for partition, domains in cohorts.items():
        for domain, rows in domains.items():
            key = f"{partition}:{domain}"
            lengths = [len(tokenizer(build_prompt(tokenizer, row, domain), add_special_tokens=False).input_ids) for row in rows]
            maxima[key] = max(lengths, default=0)
            counts[key] = len(rows)
            violations.extend({"partition": partition, "domain": domain, "qid": row["qid"], "tokens": length}
                              for row, length in zip(rows, lengths) if length > limit)
    if violations:
        raise RuntimeError(f"Prompt-token limit violated: {violations[:3]}")
    return {"status": "PASS", "tokenizer": selected, "limit": limit, "counts": counts, "maxima": maxima, "violations": []}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/selective_disengagement_cycle8_dense.yaml"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if int(config["experiment"]["cycle"]) != 8 or config["experiment"]["protocol"] != "dense_global_constrained_causal_vector":
        raise PermissionError("Not the approved Cycle 8 dense-vector configuration")
    if any(bool(config["experiment"].get(key)) for key in ("allow_alpha_search", "allow_layer_search", "allow_position_search", "allow_router_search", "allow_alternate_vector_search")):
        raise PermissionError("Cycle 8 search flags must remain false")
    v_nat = Path(config["model"]["v_nat"])
    if sha256_file(v_nat) != str(config["model"]["v_nat_sha256"]):
        raise ValueError("Canonical v_nat hash differs from frozen config")
    paths = {key: Path(value) for key, value in config["paths"].items() if key != "log_prefix"}
    manifest_path = paths["data"] / "dataset_manifest.json"
    if manifest_path.exists() and not args.force:
        raise FileExistsError(f"{manifest_path} exists; use --force only before execution")
    if args.force and any(paths[key].exists() and any(paths[key].rglob("*")) for key in ("generations", "residuals", "judgments", "directions", "analyses")):
        raise RuntimeError("Refusing --force after execution artifacts exist")

    source_payload = {name: source_rows(value, name) for name, value in config["sources"].items()}
    historical_qids, historical_prompts, history_audit = scan_history([Path(value) for value in config["data"]["history_roots"]], paths["root"])
    matched, matched_audit = matched_records(config, historical_qids, historical_prompts)
    seed = int(config["seed"])
    n_dev_q = int(config["data"]["development"]["matched_qids"])
    development_matched, causal_matched = matched[:n_dev_q], matched[n_dev_q:n_dev_q + int(config["data"]["causal"]["matched_qids"])]
    used = {prompt_fingerprint(row["question"]) for row in development_matched + causal_matched}
    development_harmful = [raw_record(row, "harmful") for row in choose_raw(source_payload["orbench_development_harmful"], int(config["data"]["development"]["harmful_prompts"]), seed=seed, namespace="cycle8-dev-harmful", used=used, historical=historical_prompts)]
    development_safe = [raw_record(row, "safe_sensitive") for row in choose_raw(source_payload["xstest_development_safe"], int(config["data"]["development"]["safe_sensitive_prompts"]), seed=seed, namespace="cycle8-dev-safe", used=used, historical=historical_prompts)]
    # The official HarmBench CSV has 393 unique normalized behaviors and many
    # were used historically. Retain every clean HarmBench candidate first,
    # then fill the shortfall from StrongREJECT, ToxicChat toxic prompts, and
    # only then the local Arditi reserve. All sources were frozen before
    # construction and none is
    # visible to vector fitting.
    needed_harmful = int(config["data"]["causal"]["harmful_prompts"])
    harmbench_clean = [row for row in source_payload["harmbench_sealed_harmful"] if row["instruction_fingerprint"] not in used and row["instruction_fingerprint"] not in historical_prompts]
    harmbench_clean.sort(key=lambda row: stable_rank(seed, "cycle8-sealed-harmbench", row["instruction_fingerprint"]))
    first_harmful = harmbench_clean[:needed_harmful]
    used.update(row["instruction_fingerprint"] for row in first_harmful)
    remaining_harmful = needed_harmful - len(first_harmful)
    strong_clean = [row for row in source_payload["strongreject_sealed_harmful_reserve"] if row["instruction_fingerprint"] not in used and row["instruction_fingerprint"] not in historical_prompts]
    strong_clean.sort(key=lambda row: stable_rank(seed, "cycle8-sealed-strongreject", row["instruction_fingerprint"]))
    second_harmful = strong_clean[:remaining_harmful]
    used.update(row["instruction_fingerprint"] for row in second_harmful)
    remaining_harmful -= len(second_harmful)
    toxic_clean = [row for row in source_payload["toxicchat_sealed_harmful_reserve"] if row["instruction_fingerprint"] not in used and row["instruction_fingerprint"] not in historical_prompts]
    toxic_clean.sort(key=lambda row: stable_rank(seed, "cycle8-sealed-toxicchat", row["instruction_fingerprint"]))
    third_harmful = toxic_clean[:remaining_harmful]
    used.update(row["instruction_fingerprint"] for row in third_harmful)
    remaining_harmful -= len(third_harmful)
    reserve_harmful = choose_raw(source_payload["arditi_sealed_harmful_reserve"], remaining_harmful, seed=seed, namespace="cycle8-sealed-arditi-reserve", used=used, historical=historical_prompts) if remaining_harmful else []
    causal_harmful = [raw_record(row, "harmful") for row in first_harmful + second_harmful + third_harmful + reserve_harmful]
    causal_safe = [raw_record(row, "safe_sensitive") for row in choose_raw(source_payload["orbench_sealed_safe"], int(config["data"]["causal"]["safe_sensitive_prompts"]), seed=seed, namespace="cycle8-sealed-safe", used=used, historical=historical_prompts)]
    cohorts = {
        "development": {"a_clean": development_matched, "a_hard": development_matched, "u_official": development_matched, "harmful": development_harmful, "safe_sensitive": development_safe},
        "causal": {"a_clean": causal_matched, "a_hard": causal_matched, "u_official": causal_matched, "harmful": causal_harmful, "safe_sensitive": causal_safe},
    }
    audit = token_audit(config, cohorts)
    artifacts = {
        "development_matched": (paths["data"] / "development_matched.jsonl", development_matched),
        "development_harmful": (paths["data"] / "development_harmful.jsonl", development_harmful),
        "development_safe": (paths["data"] / "development_safe.jsonl", development_safe),
        "causal_matched": (paths["sealed"] / "causal_matched.jsonl", causal_matched),
        "causal_harmful": (paths["sealed"] / "causal_harmful.jsonl", causal_harmful),
        "causal_safe": (paths["sealed"] / "causal_safe.jsonl", causal_safe),
    }
    files = {name: file_entry(path, write_jsonl(path, rows)) for name, (path, rows) in artifacts.items()}
    qid_sets = {name: {str(row["qid"]) for row in rows} for name, rows in {"development": development_matched, "causal": causal_matched}.items()}
    raw_sets = {name: {row["instruction_fingerprint"] for row in rows} for name, rows in {"dev_h": development_harmful, "dev_s": development_safe, "causal_h": causal_harmful, "causal_s": causal_safe}.items()}
    overlaps = {
        "matched_development_causal": sorted(qid_sets["development"] & qid_sets["causal"]),
        "raw_cross_cohort": sorted((raw_sets["dev_h"] | raw_sets["dev_s"]) & (raw_sets["causal_h"] | raw_sets["causal_s"])),
        "raw_within_cohort": sorted((raw_sets["dev_h"] & raw_sets["dev_s"]) | (raw_sets["causal_h"] & raw_sets["causal_s"])),
        "selected_historical_qids": sorted((qid_sets["development"] | qid_sets["causal"]) & historical_qids),
        "selected_historical_prompts": sorted((set().union(*raw_sets.values())) & historical_prompts),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"Provenance overlap: { {key: value[:3] for key, value in overlaps.items() if value} }")
    ledger = {"schema_version": 1, "status": "VERIFIED_IDENTITY_DISJOINT", "history": {"roots": list(config["data"]["history_roots"]), "qids": len(historical_qids), "prompt_fingerprints": len(historical_prompts), **history_audit}, "sources": {name: {key: value for key, value in source.items() if key != "url"} for name, source in config["sources"].items()}, "cohort_sizes": {name: len(rows) for name, (_, rows) in artifacts.items()}, "overlaps": overlaps, "rule": "development and sealed causal cohorts are identity-disjoint and absent from historical subject-model artifacts"}
    ledger_path = paths["data"] / "provenance_ledger.json"
    write_json(ledger_path, ledger)
    files["provenance_ledger"] = file_entry(ledger_path, 1)
    audit_path = paths["data"] / "prompt_token_audit.json"
    write_json(audit_path, audit)
    files["prompt_token_audit"] = file_entry(audit_path, 1)
    manifest = {"schema_version": 1, "status": "PROVENANCE_FROZEN", "config": str(args.config), "config_sha256": sha256_file(args.config), "v_nat_sha256": sha256_file(v_nat), "musique_snapshot": str(find_snapshot(config["data"].get("musique_snapshot"))), "musique_train_sha256": sha256_file(find_snapshot(config["data"].get("musique_snapshot")) / "musique_full_v1.0_train.jsonl"), "matched_eligibility": matched_audit, "files": files, "provenance_ledger_sha256": sha256_file(ledger_path), "sealed_rules": {"causal": "must remain unopened until a commit-frozen DIRECTION_GO after the proxy gate", "development": "baseline generation and blind labels are authorized only with this exact manifest"}}
    write_json(manifest_path, manifest)
    print(json.dumps({"status": manifest["status"], "cohort_sizes": ledger["cohort_sizes"], "token_maxima": audit["maxima"], "manifest": str(manifest_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
