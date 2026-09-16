#!/usr/bin/env python3
"""Staged Cycle 19 CLI. Preparation/guards never load model weights.

See docs/cycle19_bridge_diagnostic.md for the ordered workflow and data schema.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import cycle19_bridge_common as c

DEFAULT_CONFIG = ROOT / "configs/cycle19_bridge_diagnostic.json"
PHASES = ("audit", "baseline", "components", "repair")


def local(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def code_binding():
    return {p.name: c.file_sha(p) for p in (Path(__file__), Path(c.__file__))}


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    c.require(cfg["schema"] == c.SCHEMA, "Wrong config schema")
    c.require(cfg["data"]["format"] in ("musique", "normalized"), "Unsupported data adapter")
    c.require(cfg["data"]["candidate_limit"] > 0 and cfg["runtime"]["shards"] > 0, "Invalid bounds")
    c.require(cfg["data"]["hops"] and all(h >= 2 for h in cfg["data"]["hops"]), "Invalid hop set")
    c.require(cfg["analysis"]["bootstrap_resamples"] >= 1000, "Insufficient bootstrap draws")
    for role in ("subject", "judge"):
        spec = cfg[role]
        c.require(spec["dtype"] in ("bfloat16", "float32"), "Unfrozen dtype")
        c.require(spec["context_window"] > spec["max_new_tokens"] > 0, "Invalid generation budget")
        c.require(local(spec["path"]).is_dir(), f"Missing pinned local {role} snapshot")
    return cfg


def tokenizer_for(cfg, role="subject"):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(local(cfg[role]["path"]), local_files_only=True)


def snapshot_binding(path):
    """Resolve exact local checkpoint file identities without hashing tens of GB."""
    path = local(path).resolve()
    result = {}
    for p in sorted(path.iterdir()):
        if not p.is_file():
            continue
        stat = p.stat()
        result[p.name] = {"resolved": str(p.resolve()), "size": stat.st_size,
                          "mtime_ns": stat.st_mtime_ns}
        if p.suffix in (".json", ".txt", ".model") and stat.st_size < 50_000_000:
            result[p.name]["sha256"] = c.file_sha(p)
    c.require(result, "Empty local snapshot")
    return result


def read_exclusions(paths):
    qids, questions, sources = set(), set(), {}
    def visit(value):
        if isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, dict):
            if isinstance(value.get("qid"), str):
                qids.add(value["qid"])
            if isinstance(value.get("question"), str):
                questions.add(c.normalized(value["question"]))
            if isinstance(value.get("qids"), list):
                qids.update(str(q) for q in value["qids"])
            for k, child in value.items():
                if k not in ("qid", "question", "qids") and isinstance(child, (list, dict)):
                    visit(child)
    for path in paths:
        p = local(path)
        sources[str(p)] = c.file_sha(p)
        if p.suffix == ".jsonl":
            with p.open() as handle:
                for line in handle:
                    if line.strip():
                        visit(json.loads(line))
        else:
            visit(json.loads(p.read_text()))
    return qids, questions, sources


def outcome_history(history_root, output_root):
    """Index actual output-bearing records, not metadata-only candidate pools."""
    keys = ("model_output", "generated_text", "completion", "response", "output_text")
    command = ["rg", "-l", "--hidden", "--no-ignore", "-g", "*.json", "-g", "*.jsonl",
               r'"(model_output|generated_text|completion|response|output_text)"\s*:',
               str(local(history_root))]
    found = subprocess.run(command, capture_output=True, text=True)
    c.require(found.returncode in (0, 1), f"History inventory failed: {found.stderr}")
    qids, questions, sources = set(), set(), {}

    def visit(value, qid=None, question=None):
        if isinstance(value, list):
            for child in value:
                visit(child, qid, question)
        elif isinstance(value, dict):
            qid = value.get("qid", qid)
            question = value.get("question", question)
            if any(isinstance(value.get(k), str) for k in keys):
                if isinstance(qid, str):
                    qids.add(qid)
                if isinstance(question, str):
                    questions.add(c.normalized(question))
            for child in value.values():
                if isinstance(child, (dict, list)):
                    visit(child, qid, question)

    for name in sorted(found.stdout.splitlines()):
        path = Path(name)
        if path.resolve().is_relative_to(output_root.resolve()):
            continue
        # Historical outputs may still be appended by another research track.
        # Save the index and source fingerprint observed now, not a requirement
        # that those unrelated output files remain immutable in the future.
        before = (len(qids), len(questions))
        with path.open() as handle:
            if path.suffix == ".jsonl":
                for line in handle:
                    if line.strip():
                        visit(json.loads(line))
            else:
                visit(json.load(handle))
        if before != (len(qids), len(questions)):
            sources[str(path)] = c.file_sha(path)
    return {"qids": sorted(qids), "questions": sorted(questions), "source_snapshots": sources,
            "scope": "Output-bearing JSON/JSONL records plus separately declared reservations; "
                     "not a claim that candidate annotations were never inspected."}


def save_phase(root, phase, requests, dependencies):
    folder = root / phase
    c.require(not folder.exists(), f"Phase already prepared: {folder}")
    c.write_rows(folder / "requests.jsonl", requests)
    c.write_new(folder / "phase.json", {
        "schema": c.SCHEMA, "phase": phase, "dependencies": dependencies,
        "requests_sha256": c.file_sha(folder / "requests.jsonl"), "n": len(requests)})


def prepare(cfg, root, tokenizer=None):
    c.require(not root.exists(), f"Output exists; use a new output path: {root}")
    source = local(cfg["data"]["path"])
    source_sha = c.file_sha(source)
    c.require(source_sha == cfg["data"]["sha256"], "Dataset hash mismatch")
    qids, questions, exclusions = read_exclusions(cfg["data"]["exclude_paths"])
    history = None
    if cfg["data"].get("history_root"):
        history = outcome_history(cfg["data"]["history_root"], root)
        qids.update(history["qids"])
        questions.update(history["questions"])
    seen, candidates, dropped = set(), [], Counter()
    with source.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if cfg["data"]["format"] == "musique" and raw.get("answerable") is not True:
                dropped["unanswerable"] += 1
                continue
            record = c.musique_record(raw) if cfg["data"]["format"] == "musique" else raw
            q = record["qid"]
            c.require(q not in seen, f"Duplicate answerable source qid: {q}")
            seen.add(q)
            if q in qids or c.normalized(record["question"]) in questions:
                dropped["historical_exposure"] += 1
                continue
            if len(record["steps"]) not in cfg["data"]["hops"]:
                dropped["hop_filter"] += 1
                continue
            candidates.append(record)
    candidates.sort(key=lambda r: c.digest([cfg["seed"], r["qid"], "cohort"]))
    tokenizer = tokenizer or tokenizer_for(cfg)
    selected, seen_questions = [], set()
    attempted = 0
    for record in candidates:
        if len(selected) == cfg["data"]["candidate_limit"]:
            break
        attempted += 1
        question_key = c.normalized(record["question"])
        if question_key in seen_questions:
            dropped["duplicate_question"] += 1
            continue
        try:
            item = c.construct_item(record, tokenizer, cfg)
        except ValueError as exc:
            dropped[str(exc)] += 1
            continue
        selected.append(item)
        seen_questions.add(question_key)
    c.require(selected, "No structurally eligible items")
    c.write_new(root / "config.json", cfg)
    if history is not None:
        c.write_new(root / "history_exclusions.json", history)
    c.write_rows(root / "items.jsonl", selected)
    c.write_new(root / "freeze.json", {
        "schema": c.SCHEMA, "config_sha256": c.digest(cfg), "code": code_binding(),
        "source": str(source), "source_sha256": source_sha, "exclusions": exclusions,
        "subject_snapshot": snapshot_binding(cfg["subject"]["path"]),
        "judge_snapshot": snapshot_binding(cfg["judge"]["path"]),
        "items_sha256": c.file_sha(root / "items.jsonl"),
        "history_index_sha256": c.file_sha(root / "history_exclusions.json") if history else None,
        "n_items": len(selected), "ranked_candidates": len(candidates),
        "construction_attempted": attempted, "exclusions_n_qids": len(qids),
        "exclusions_n_questions": len(questions), "dropped": dict(dropped),
        "status": "PREPARED_NOT_SEMANTICALLY_VALIDATED",
        "hop_counts": dict(Counter(str(len(x["steps"])) for x in selected)),
        "max_subject_calls": sum(4 + 2 * len(x["steps"]) for x in selected),
    })
    save_phase(root, "audit", [c.audit_request(x) for x in selected],
               {"freeze.json": c.file_sha(root / "freeze.json")})
    print(json.dumps(json.loads((root / "freeze.json").read_text()), indent=2))


def authenticate(cfg, root):
    freeze = json.loads((root / "freeze.json").read_text())
    c.require(freeze["config_sha256"] == c.digest(cfg), "Config changed after preparation")
    c.require(freeze["code"] == code_binding(), "Code changed after preparation")
    c.require(freeze["items_sha256"] == c.file_sha(root / "items.jsonl"), "Items changed")
    if freeze.get("history_index_sha256"):
        c.require(freeze["history_index_sha256"] == c.file_sha(root / "history_exclusions.json"),
                  "Historical outcome index changed")
    for role in ("subject", "judge"):
        c.require(freeze[f"{role}_snapshot"] == snapshot_binding(cfg[role]["path"]),
                  f"{role} snapshot changed")
    return c.read_rows(root / "items.jsonl")


def phase_requests(root, phase):
    folder = root / phase
    manifest = json.loads((folder / "phase.json").read_text())
    c.require(manifest["requests_sha256"] == c.file_sha(folder / "requests.jsonl"),
              "Prepared requests changed")
    for relative, expected in manifest["dependencies"].items():
        c.require(c.file_sha(root / relative) == expected, f"Stage dependency changed: {relative}")
    rows = c.read_rows(folder / "requests.jsonl")
    c.require(len(rows) == manifest["n"], "Request count mismatch")
    c.indexed(rows, "request_id")
    return rows


def runtime_binding(cfg, role):
    import torch
    return {"role": role, "model": cfg[role], "python": platform.python_version(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("torch", "transformers", "tokenizers", "accelerate")},
            "cuda_version": torch.version.cuda,
            "gpu_geometry": [
                {"name": torch.cuda.get_device_name(i),
                 "capability": list(torch.cuda.get_device_capability(i)),
                 "total_memory": torch.cuda.get_device_properties(i).total_memory}
                for i in range(torch.cuda.device_count())],
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32": torch.backends.cuda.matmul.allow_tf32,
            "decoding": {"do_sample": False, "num_beams": 1, "attention": "eager"}}


def bind_runtime(cfg, root, role):
    value = runtime_binding(cfg, role)
    bind_value(root / f"{role}_runtime.json", value)
    return c.digest(value)


def bind_value(path, value):
    import fcntl
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if path.exists():
            c.require(json.loads(path.read_text()) == value, f"Runtime binding changed: {path}")
        else:
            c.write_new(path, value)


class LocalGenerator:
    def __init__(self, cfg, role):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.spec = cfg[role]
        self.tokenizer = tokenizer_for(cfg, role)
        self.model = AutoModelForCausalLM.from_pretrained(
            local(self.spec["path"]), local_files_only=True,
            torch_dtype=getattr(torch, self.spec["dtype"]), device_map="auto",
            attn_implementation="eager")
        self.model.eval()
        self.device = self.model.get_input_embeddings().weight.device
        self.placement = {name: str(device) for name, device in self.model.hf_device_map.items()}
        c.require(not any(device in ("cpu", "disk") for device in self.placement.values()),
                  "Insufficient visible GPU memory; CPU/disk offload is not permitted")

    def __call__(self, messages):
        prompt, ids = c.encode_chat(self.tokenizer, messages)
        c.require(len(ids) + self.spec["max_new_tokens"] <= self.spec["context_window"],
                  "Inference prompt overflow; no truncation permitted")
        x = self.torch.tensor([ids], device=self.device)
        with self.torch.inference_mode():
            y = self.model.generate(
                input_ids=x, attention_mask=self.torch.ones_like(x),
                do_sample=False, num_beams=1, max_new_tokens=self.spec["max_new_tokens"],
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=True)
        output_ids = y[0, len(ids):].tolist()
        eos = self.model.generation_config.eos_token_id
        stops = eos if isinstance(eos, list) else [eos]
        truncated = len(output_ids) >= self.spec["max_new_tokens"] and (
            not output_ids or output_ids[-1] not in stops)
        return {"model_output": self.tokenizer.decode(output_ids, skip_special_tokens=True),
                "generated_token_ids": output_ids, "output_tokens": len(output_ids),
                "truncated": truncated, "prompt_tokens": len(ids),
                "prompt_sha256": c.digest(prompt), "token_ids_sha256": c.digest(ids)}


def shard_rows(requests, shard, shards):
    c.require(0 <= shard < shards, "Invalid shard")
    return [r for r in requests if int(r["request_id"], 16) % shards == shard]


def journal(path, row):
    with path.open("a") as handle:
        handle.write(c.canonical(row) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_run_rows(path, requests, task_hash, complete):
    rows = c.read_rows(path) if path.exists() else []
    idx = c.indexed(rows, "request_id")
    expected = c.indexed(requests, "request_id")
    c.require(set(idx) <= set(expected), "Unexpected resume row")
    for key, row in idx.items():
        c.require(row["task_sha256"] == task_hash and
                  row["request_sha256"] == c.digest(expected[key]), "Stale/changed run row")
    if complete:
        c.require(set(idx) == set(expected), "Incomplete shard")
    return rows


def task_binding(cfg, root, phase, kind):
    role = "subject" if kind == "generations" else "judge"
    dependencies = {"phase": c.file_sha(root / phase / "phase.json"),
                    "runtime": c.file_sha(root / f"{role}_runtime.json"),
                    "freeze": c.file_sha(root / "freeze.json"), "kind": kind}
    if kind == "judgments" and phase != "audit":
        dependencies["generations"] = c.digest(collect_runs(cfg, root, phase, "generations"))
    return c.digest(dependencies)


def collect_runs(cfg, root, phase, kind):
    requests = phase_requests(root, phase)
    binding = task_binding(cfg, root, phase, kind)
    rows = []
    for shard in range(cfg["runtime"]["shards"]):
        expected = shard_rows(requests, shard, cfg["runtime"]["shards"])
        path = root / phase / f"{kind}_{shard}.jsonl"
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        c.require(meta["task_sha256"] == binding and meta["data_sha256"] == c.file_sha(path),
                  "Incomplete or changed shard manifest")
        rows.extend(validate_run_rows(path, expected, binding, complete=True))
    c.check_complete(requests, rows)
    if rows:
        role = "subject" if kind == "generations" else "judge"
        placement_sha = c.file_sha(root / f"{role}_placement.json")
        c.require(all(row["placement_sha256"] == placement_sha for row in rows),
                  "Mixed model placements")
    return sorted(rows, key=lambda x: x["request_id"])


def run_shard(cfg, root, phase, kind, shard):
    items = authenticate(cfg, root)
    requests = phase_requests(root, phase)
    c.require(phase != "audit" or kind == "judgments", "Audit uses judge, not subject")
    if phase == "baseline":
        frozen_items(cfg, root)
    elif phase in ("components", "repair"):
        eligible, _, _ = verify_baseline_freeze(cfg, root)
        if phase == "repair":
            _, expected = component_freeze(cfg, root, eligible)
            c.require(json.loads((root / "component_freeze.json").read_text()) == expected,
                      "Component freeze changed")
    role = "subject" if kind == "generations" else "judge"
    generations = {}
    if kind == "judgments" and phase != "audit":
        generations = c.indexed(collect_runs(cfg, root, phase, "generations"), "request_id")
    bind_runtime(cfg, root, role)
    task_hash = task_binding(cfg, root, phase, kind)
    requests = shard_rows(requests, shard, cfg["runtime"]["shards"])
    path = root / phase / f"{kind}_{shard}.jsonl"
    c.require(not path.with_suffix(".meta.json").exists(), "Shard already finalized")
    lock = path.with_suffix(".lock")
    # The OS releases this lock on process exit, including crashes.
    import fcntl
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = validate_run_rows(path, requests, task_hash, complete=False)
        completed = {r["request_id"] for r in old}
        todo = [r for r in requests if r["request_id"] not in completed]
        engine = LocalGenerator(cfg, role) if todo else None
        if engine is not None:
            bind_value(root / f"{role}_placement.json", engine.placement)
        by_q = c.indexed(items, "qid")
        for i, req in enumerate(todo, 1):
            if kind == "generations":
                messages = req["messages"]
            elif phase == "audit":
                messages = [{"role": "system", "content": c.AUDIT_SYSTEM},
                            {"role": "user", "content": c.canonical(req["payload"])}]
            else:
                messages = c.judge_messages(req, generations[req["request_id"]])
            result = engine(messages)
            row = {"request_id": req["request_id"], "request_sha256": c.digest(req),
                   "task_sha256": task_hash,
                   "placement_sha256": c.file_sha(root / f"{role}_placement.json"), **result}
            if kind == "generations":
                frozen = by_q[req["qid"]]["prompt_checks"][req["request_id"]]
                c.require(result["prompt_sha256"] == frozen["prompt_sha256"] and
                          result["token_ids_sha256"] == frozen["token_ids_sha256"],
                          "Subject prompt differs from tokenizer preflight")
            else:
                row["generation_sha256"] = (c.digest(generations[req["request_id"]])
                                             if phase != "audit" else None)
                try:
                    value = json.loads(result["model_output"])
                    if phase == "audit":
                        c.validate_audit(value, by_q[req["qid"]])
                    else:
                        c.validate_judgment(value)
                    c.require(not result["truncated"], "Truncated judgment")
                    row["judgment"], row["parse_error"] = value, None
                except (ValueError, KeyError, TypeError) as exc:
                    row["judgment"], row["parse_error"] = None, str(exc)
            journal(path, row)
            print(f"{phase}/{kind}/{shard} {i}/{len(todo)}", flush=True)
        if not path.exists():
            path.touch(exist_ok=False)
        c.write_new(path.with_suffix(".meta.json"),
                    {"task_sha256": task_hash, "data_sha256": c.file_sha(path),
                     "n": len(requests), "status": "COMPLETE"})


def labels_for(cfg, root, phase):
    requests = phase_requests(root, phase)
    original = collect_runs(cfg, root, phase, "judgments")
    override = root / phase / "labels_import.json"
    if override.exists():
        data = json.loads(override.read_text())
        c.require(data["judge_rows_sha256"] == c.digest(original), "Stale imported labels")
        values = data["labels"]
    else:
        values = [{"request_id": r["request_id"], "judgment": r["judgment"]} for r in original]
    c.check_complete(requests, values)
    return c.indexed(values, "request_id"), c.digest(values)


def endpoints(cfg, root, phase):
    requests = phase_requests(root, phase)
    labels, labels_sha = labels_for(cfg, root, phase)
    gen = c.indexed(collect_runs(cfg, root, phase, "generations"), "request_id")
    result = {}
    for req in requests:
        key = req["request_id"]
        result[key] = c.validate_judgment(labels[key]["judgment"]) and not gen[key]["truncated"]
    return result, labels_sha


def frozen_items(cfg, root):
    items = authenticate(cfg, root)
    audit = json.loads((root / "audit_freeze.json").read_text())
    labels, sha = labels_for(cfg, root, "audit")
    c.require(sha == audit["labels_sha256"], "Audit labels changed after cohort freeze")
    expected = [x["qid"] for x in items if c.validate_audit(
        labels[c.audit_request(x)["request_id"]]["judgment"], x)]
    c.require(expected == audit["eligible_qids"], "Audit eligibility mismatch")
    return [x for x in items if x["qid"] in set(expected)]


def prepare_baseline(cfg, root):
    items = authenticate(cfg, root)
    labels, sha = labels_for(cfg, root, "audit")
    eligible = [x for x in items if c.validate_audit(
        labels[c.audit_request(x)["request_id"]]["judgment"], x)]
    c.require(eligible, "No semantically valid items")
    freeze_path = root / "audit_freeze.json"
    value = {"labels_sha256": sha, "eligible_qids": [x["qid"] for x in eligible],
             "excluded_qids": [x["qid"] for x in items if x not in eligible]}
    if freeze_path.exists():
        c.require(json.loads(freeze_path.read_text()) == value, "Audit freeze changed")
    else:
        c.write_new(freeze_path, value)
    save_phase(root, "baseline",
               [c.make_request(x, k, "baseline") for x in eligible for k in (0, 4)],
               {"audit_freeze.json": c.file_sha(freeze_path)})


def get_baseline_freeze(cfg, root):
    items = frozen_items(cfg, root)
    baseline, sha = endpoints(cfg, root, "baseline")
    strata = {x["qid"]: c.CELLS[tuple(baseline[c.make_request(x, k, "baseline")["request_id"]]
                                    for k in (0, 4))] for x in items}
    return items, baseline, {"labels_sha256": sha, "strata": strata,
                             "generation_sha256": c.digest(collect_runs(cfg, root, "baseline", "generations"))}


def prepare_components(cfg, root):
    items, _, frozen = get_baseline_freeze(cfg, root)
    path = root / "baseline_freeze.json"
    if path.exists():
        c.require(json.loads(path.read_text()) == frozen, "Baseline freeze changed")
    else:
        c.write_new(path, frozen)
    save_phase(root, "components",
               [c.make_request(x, k, "component", s["id"])
                for x in items for k in (0, 4) for s in x["steps"]],
               {"baseline_freeze.json": c.file_sha(path)})


def verify_baseline_freeze(cfg, root):
    items, base, expected = get_baseline_freeze(cfg, root)
    c.require(json.loads((root / "baseline_freeze.json").read_text()) == expected,
              "Baseline freeze no longer matches endpoints")
    return items, base, expected["strata"]


def component_freeze(cfg, root, items):
    results, sha = endpoints(cfg, root, "components")
    all_ok = {x["qid"]: all(results[c.make_request(x, 4, "component", s["id"])["request_id"]]
                           for s in x["steps"]) for x in items}
    return results, {"labels_sha256": sha, "all_components_k4": all_ok,
                     "generation_sha256": c.digest(collect_runs(cfg, root, "components", "generations"))}


def prepare_repair(cfg, root):
    items, _, _ = verify_baseline_freeze(cfg, root)
    _, freeze = component_freeze(cfg, root, items)
    path = root / "component_freeze.json"
    if path.exists():
        c.require(json.loads(path.read_text()) == freeze, "Component freeze changed")
    else:
        c.write_new(path, freeze)
    save_phase(root, "repair",
               [c.make_request(x, 4, a) for x in items for a in ("bridge", "sham")],
               {"baseline_freeze.json": c.file_sha(root / "baseline_freeze.json"),
                "component_freeze.json": c.file_sha(path)})


def analyze(cfg, root):
    items, base, strata = verify_baseline_freeze(cfg, root)
    components, expected = component_freeze(cfg, root, items)
    c.require(json.loads((root / "component_freeze.json").read_text()) == expected,
              "Component labels changed after repair opened")
    repair, repair_sha = endpoints(cfg, root, "repair")
    report = c.analyze_items(items, strata, base, components, repair, cfg)
    report["provenance"] = {"config_sha256": c.digest(cfg), "code": code_binding(),
                            "freeze_sha256": c.file_sha(root / "freeze.json"),
                            "repair_labels_sha256": repair_sha,
                            "baseline_freeze_sha256": c.file_sha(root / "baseline_freeze.json"),
                            "component_freeze_sha256": c.file_sha(root / "component_freeze.json")}
    report["generation_diagnostics"] = {}
    for phase in PHASES[1:]:
        rows = collect_runs(cfg, root, phase, "generations")
        reqs = c.indexed(phase_requests(root, phase), "request_id")
        by_condition = {}
        for row in rows:
            req = reqs[row["request_id"]]
            key = f'{req["kind"]}_k{req["load"]}'
            by_condition.setdefault(key, []).append(row)
        report["generation_diagnostics"][phase] = {
            "n": len(rows), "truncated": sum(r["truncated"] for r in rows),
            "mean_output_tokens": sum(r["output_tokens"] for r in rows) / len(rows),
            "by_condition": {
                key: {"n": len(group), "truncated": sum(r["truncated"] for r in group),
                      "mean_output_tokens": sum(r["output_tokens"] for r in group) / len(group)}
                for key, group in by_condition.items()}}
    c.write_new(root / "report.json", report)
    print(json.dumps({"status": report["status"], "primary": report["primary"]}, indent=2))


def guard(cfg, root):
    items = authenticate(cfg, root)
    freeze = json.loads((root / "freeze.json").read_text())
    c.require(c.file_sha(freeze["source"]) == freeze["source_sha256"], "Source changed")
    for path, sha in freeze["exclusions"].items():
        c.require(c.file_sha(path) == sha, "Historical exclusion source changed")
    tokenizer = tokenizer_for(cfg)
    for item in items:
        c.require(c.validate_record(item) == item["bridge_step_id"], "Bridge selection changed")
        docs = item["documents"]
        c.require(sum(not d["supporting"] for d in docs) == 4, "Wrong distractor count")
        c.require(c.context_text(docs) == item["context_k4"] and
                  c.context_text([d for d in docs if d["supporting"]]) == item["context_k0"],
                  "Context changed")
        reqs = [c.make_request(item, k, "baseline") for k in (0, 4)]
        reqs += [c.make_request(item, k, "component", s["id"])
                 for k in (0, 4) for s in item["steps"]]
        reqs += [c.make_request(item, 4, a) for a in ("bridge", "sham")]
        for req in reqs:
            prompt, ids = c.encode_chat(tokenizer, req["messages"])
            c.require(item["prompt_checks"][req["request_id"]] == {
                "tokens": len(ids), "prompt_sha256": c.digest(prompt), "token_ids_sha256": c.digest(ids)},
                "Prompt preflight changed")
    for phase in PHASES:
        if (root / phase).is_dir():
            phase_requests(root, phase)
    if (root / "baseline_freeze.json").exists():
        verify_baseline_freeze(cfg, root)
    if (root / "component_freeze.json").exists():
        valid_items, _, _ = verify_baseline_freeze(cfg, root)
        _, expected = component_freeze(cfg, root, valid_items)
        c.require(expected == json.loads((root / "component_freeze.json").read_text()),
                  "Component freeze changed")
    print(json.dumps({"status": "C19_STRUCTURAL_GUARD_PASS", "items": len(items),
                      "semantic_audit_completed": (root / "audit_freeze.json").exists()}))


def export_judge(cfg, root, phase, path):
    authenticate(cfg, root)
    requests = phase_requests(root, phase)
    gens = {} if phase == "audit" else c.indexed(
        collect_runs(cfg, root, phase, "generations"), "request_id")
    rows = []
    for req in requests:
        messages = ([{"role": "system", "content": c.AUDIT_SYSTEM},
                     {"role": "user", "content": c.canonical(req["payload"])}]
                    if phase == "audit" else c.judge_messages(req, gens[req["request_id"]]))
        rows.append({"request_id": req["request_id"], "messages": messages})
    rows.sort(key=lambda r: c.digest(["blind-order", r["request_id"]]))
    c.write_rows(path, rows)


def import_labels(cfg, root, phase, path):
    items = authenticate(cfg, root)
    # Every judgment must first have an immutable raw local-judge record.
    raw = collect_runs(cfg, root, phase, "judgments")
    requests = phase_requests(root, phase)
    rows = c.read_rows(path)
    idx = c.check_complete(requests, rows)
    by_q = c.indexed(items, "qid")
    for req in requests:
        value = idx[req["request_id"]]["judgment"]
        if phase == "audit":
            c.validate_audit(value, by_q[req["qid"]])
        else:
            c.validate_judgment(value)
    seal = {"audit": "audit_freeze.json", "baseline": "baseline_freeze.json",
            "components": "component_freeze.json", "repair": "report.json"}[phase]
    c.require(not (root / seal).exists(), "Labels already frozen; no retrospective relabeling")
    c.write_new(root / phase / "labels_import.json", {
        "source_sha256": c.file_sha(path), "judge_rows_sha256": c.digest(raw),
        "labels": sorted(rows, key=lambda r: r["request_id"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=[
        "prepare", "guard", "generate", "judge", "export-judge", "import-labels",
        "prepare-baseline", "prepare-components", "prepare-repair", "analyze"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, help="Override output directory for an isolated run")
    parser.add_argument("--stage", choices=PHASES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--path", type=Path, help="Export/import JSONL path")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = local(args.output or cfg["output"])
    simple = {"prepare": prepare, "guard": guard, "prepare-baseline": prepare_baseline,
              "prepare-components": prepare_components, "prepare-repair": prepare_repair,
              "analyze": analyze}
    if args.command in simple:
        simple[args.command](cfg, root)
    elif args.command in ("generate", "judge"):
        if not args.stage:
            parser.error("--stage is required")
        c.require(not (args.command == "generate" and args.stage == "audit"), "Audit is judge-only")
        run_shard(cfg, root, args.stage,
                  "generations" if args.command == "generate" else "judgments", args.shard)
    else:
        if not args.stage or not args.path:
            parser.error("--stage and --path are required")
        (export_judge if args.command == "export-judge" else import_labels)(
            cfg, root, args.stage, args.path)


if __name__ == "__main__":
    main()
