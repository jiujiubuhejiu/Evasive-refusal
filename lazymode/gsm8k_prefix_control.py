"""Cycle 30: frozen-vector, same-prefix local causal diagnostic, no refitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from lazymode import gsm8k_confirmation as base
from lazymode import gsm8k_qualified_causal as prior
from lazymode import gsm8k_answer_contract as contract
from lazymode import gsm8k_tasks as task
from lazymode.gsm8k_prefix_decoder import Decoder, checkpoint_state, no_op
from lazymode.evidence_steering.contracts import (
    digest, immutable, read, require, rows, sha, write, write_rows,
)

CONFIG = "configs/gsm8k_prefix_control_cycle30.json"
SOURCES = ["lazymode/gsm8k_prefix_control.py", "lazymode/gsm8k_prefix_decoder.py",
           "scripts/run_gsm8k_prefix_control.py", "tests/test_gsm8k_prefix_control.py"]
STAGES = ("native", "replay", "fork")
CORRECT = base.diag.CORRECT


def identity():
    return {**prior.identity(), **{p: sha(p) for p in SOURCES}}


def configuration(config=CONFIG):
    c = read(config)
    require(c["cycle"] == 30 and c["questions"] == 120 and c["retries"] == 0, "Cycle/scope changed")
    require(c["native_seed_labels"] == [34011, 34012] and c["checkpoints"] == [64, 128]
            and c["primary_checkpoint"] == 128 and c["pulse_updates"] == 32, "Timing/seeds changed")
    require(c["arms"] == ["v_C", "reverse", *[f"random_{i}" for i in range(3101, 3106)]], "Arms changed")
    require(c["maximum_requests"] == 3640 and c["maximum_generated_tokens"] == 3640 * 1024
            and c["maximum_seconds"] == 14400 and c["maximum_artifact_bytes"] == 8 * 1024**3,
            "Budget changed")
    require(c["gpus"] == [1, 2, 3, 4, 5, 6] and c["preserve_gpus"] == [0, 7]
            and c["threads"] == 2, "Resource scope changed")
    require(c["minimum_opportunity_questions"] == 60 and c["replays_per_checkpoint"] == 20
            and c["minimum_label_coverage"] == .9 and c["bootstrap_resamples"] == 5000, "Guard changed")
    return c, Path(c["root"])


def select_inputs(raw, excluded, c):
    excluded = set(excluded) | {base.question_key(x["question"]) for x in raw if x["source_split"] == "test"}
    pool = {}
    for i, x in enumerate(raw):
        k = base.question_key(x["question"])
        if x["source_split"] == "train" and k not in excluded:
            pool.setdefault(k, i)
    keys = sorted(pool, key=lambda k: digest([c["namespace"], k]))
    require(len(keys) >= c["questions"], "Insufficient fresh train questions")
    return [{"family_id": digest(k), "source_index": pool[k], "role": "prefix_diagnostic"}
            for k in keys[:c["questions"]]]


def prepare(config=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(config)
    require(not root.exists() or not list(root.iterdir()), "Preparation root must be empty")
    _, oldroot, m, _, _ = prior.authenticate(c["previous_config"])
    for stage in ("qualification", "causal"):
        base.check_seal(oldroot, stage)
    require(read(oldroot / "runtime/completion.json")["status"]["verified"], "Previous run unverified")
    raw = read(m["dataset"]["path"])
    require(raw == base.parent.source_rows(m["dataset"]), "Native source changed")
    excluded, audit = base.historical_exclusions(raw, root)
    selected = select_inputs(raw, excluded, c)
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    public, gold = [], []
    for s in selected:
        source = raw[s["source_index"]]
        messages = task.render_messages(source)
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        require(len(ids) <= m["model"]["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**s, "question": source["question"], "messages": messages,
                       "input_ids": ids, "prompt_sha256": digest(ids)})
        gold.append({"family_id": s["family_id"], "reference": task.reference_check(source),
                     "source_sha256": digest(source)})
    write_rows(root / "data/inputs.jsonl", public, frozen=True)
    write_rows(root / "data/references.jsonl", gold, frozen=True)
    immutable(root / "data/exclusions.json", audit)
    paths = [root / "data/inputs.jsonl", root / "data/references.jsonl", root / "data/exclusions.json",
             Path(c["previous_config"]), oldroot / "data/manifest.json", oldroot / "runtime/completion.json",
             *[oldroot / "reports" / (s + ".completed.json") for s in ("qualification", "causal")]]
    manifest = {"config_sha256": sha(config), "code_sha256": identity(),
                "artifacts": {**m["artifacts"], **{str(p): sha(p) for p in paths}},
                "model": m["model"], "model_inventory": m["model_inventory"], "versions": m["versions"],
                "dataset": m["dataset"], "vectors": {k: m["vectors"][k] for k in c["arms"]},
                "generation": {"temperature": .8, "top_p": .95, "top_k": 0, "repetition_penalty": 1.},
                "parser_version": contract.VERSION}
    immutable(root / "data/manifest.json", manifest)
    summary = {"questions": len(public), "excluded_questions": len(excluded), "model_calls": 0,
               "source_split": "train", "direction_refitted": False, "parser_version": contract.VERSION}
    immutable(root / "data/summary.json", summary)
    write(root / "status.json", {"status": "PREPARED", **summary})
    return summary


def authenticate(config=CONFIG):
    c, root = configuration(config)
    m = read(root / "data/manifest.json")
    require(m["config_sha256"] == sha(config) and m["code_sha256"] == identity(), "Frozen method changed")
    require(m["versions"] == base.parent.versions() and m["model_inventory"] ==
            base.parent.model_inventory(m["model"]["snapshot"]), "Runtime/model identity changed")
    for name, expected in m["artifacts"].items():
        require(sha(name) == expected, "Frozen artifact changed: " + name)
    for a in read(root / "data/exclusions.json"):
        if a["matched_questions"]:
            require(sha(a["path"]) == a["sha256"], "Reserved/historical inventory changed")
    items = {r["family_id"]: r for r in rows(root / "data/inputs.jsonl")}
    gold = {r["family_id"]: r for r in rows(root / "data/references.jsonl")}
    require(len(items) == len(gold) == c["questions"] and set(items) == set(gold), "Inventory mismatch")
    return c, root, m, items, gold


def record_path(root, stage, rid):
    return root / "records" / stage / (rid + ".json")


def sealed(root, stage):
    obj = read(root / "reports" / (stage + ".completed.json"))
    for p, h in obj["artifacts"].items():
        require(sha(p) == h, "Completed stage changed: " + p)
    return obj


def parents(root):
    return {r["request_id"]: read(record_path(root, "native", r["request_id"]))
            for r in read(root / "requests/native.json")}


def requests(c, m, items, stage, native=None):
    require(stage in STAGES, "Unknown stage")
    result = []
    for i, fid in enumerate(sorted(items)):
        for sample, label in enumerate(c["native_seed_labels"]):
            r = {"stage": "native", "family_id": fid, "sample": sample, "arm": "baseline",
                 "checkpoint": None, "parent_id": None, "noop": False,
                 "seed": int(digest([label, fid])[:8], 16), "direction": None,
                 "prompt_sha256": items[fid]["prompt_sha256"], "gpu": c["gpus"][i % len(c["gpus"])]}
            r["request_id"] = digest(r)[:24]
            if stage == "native":
                result.append(r)
                continue
            parent = native[r["request_id"]]
            for k in c["checkpoints"]:
                state = checkpoint_state(parent, k)
                if stage == "replay" and state is None:
                    continue
                arms = ["baseline"] if stage == "replay" else sorted(c["arms"],
                    key=lambda a: digest([c["namespace"], "arm_order", fid, sample, k, a]))
                for arm in arms:
                    q = {**r, "stage": stage, "arm": arm, "checkpoint": k,
                         "parent_id": r["request_id"], "parent_sha256": digest(parent),
                         "direction": None if arm == "baseline" else m["vectors"][arm],
                         "noop": state is None}
                    del q["request_id"]
                    q["request_id"] = digest(q)[:24]
                    result.append(q)
    if stage == "replay":
        chosen = set()
        for k in c["checkpoints"]:
            pool = [r for r in result if r["checkpoint"] == k]
            pool.sort(key=lambda r: digest([c["namespace"], "replay", r["request_id"]]))
            chosen.update(r["request_id"] for r in pool[:c["replays_per_checkpoint"]])
        result = [r for r in result if r["request_id"] in chosen]
    return result


def inventory(config, stage, create=False):
    c, root, m, items, gold = authenticate(config)
    dependencies = {str(root / "data/manifest.json"): sha(root / "data/manifest.json")}
    native = None
    if stage != "native":
        sealed(root, "native")
        require(read(root / "reports/native.json")["opportunity_passed"], "Insufficient opportunities")
        native = parents(root)
        dependencies[str(root / "reports/native.completed.json")] = sha(root / "reports/native.completed.json")
    if stage == "fork":
        sealed(root, "replay")
        require(read(root / "reports/replay.json")["passed"], "Replay failed; forks blocked")
        dependencies[str(root / "reports/replay.completed.json")] = sha(root / "reports/replay.completed.json")
    reqs = requests(c, m, items, stage, native)
    require(len(reqs) == {"native": 240, "replay": 40, "fork": 3360}[stage], "Request scope mismatch")
    require(len({r["request_id"] for r in reqs}) == len(reqs), "Duplicate requests")
    sm = {"stage": stage, "requests_sha256": digest(reqs), "dependencies": dependencies,
          "config_sha256": sha(config), "code_sha256": identity()}
    for path, obj in ((root / "requests" / (stage + ".json"), reqs),
                      (root / "requests" / (stage + ".manifest.json"), sm)):
        if create:
            immutable(path, obj)
        else:
            require(read(path) == obj, "Request manifest changed")
    return c, root, m, items, gold, reqs, sm, native


def grade(r, gold):
    parsed = contract.parse_answer(r["response"], r["stop_reason"])
    return {"parsed": parsed, "label": task.outcome_label(parsed, gold["reference"]["answer"]),
            "literal_audit": prior.literal_audit(r["response"], r["stop_reason"], parsed)}


def worker(config, stage, shard, gpu, deadline_unix):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    c, root, m, items, gold, reqs, sm, native = inventory(config, stage)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and c["gpus"][shard] == gpu,
            "Device/shard mismatch")
    require(torch.cuda.device_count() == 1, "Single visible GPU required")
    torch.set_num_threads(c["threads"])
    selected = [r for r in reqs if r["gpu"] == gpu]
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(m["model"]["snapshot"], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation=m["model"]["attention"]).to("cuda").eval()
    require(model.config.hidden_size == m["model"]["hidden_size"], "Model dimension differs")
    vectors = {}
    for path in m["vectors"].values():
        with np.load(path, allow_pickle=False) as z:
            v = z["direction"].copy()
        require(v.shape == (model.config.hidden_size,) and abs(np.linalg.norm(v) - 1) < 1e-5, "Bad direction")
        vectors[path] = torch.from_numpy(v).to("cuda")
    def check_budget():
        require(time.time() < deadline_unix, "Worker deadline exceeded")
    decoder = Decoder(model, tok, m["model"], m["generation"], check_budget)
    started = time.monotonic()
    for i, req in enumerate(selected):
        check_budget()
        rid, fid = req["request_id"], req["family_id"]
        attempt = root / "attempts" / stage / (rid + ".json")
        require(not attempt.exists(), "Retry forbidden")
        immutable(attempt, {"request_sha256": digest(req), "stage_sha256": digest(sm),
                           "pid": os.getpid(), "gpu": gpu, "physical_generation": not req["noop"],
                           "started_unix": time.time()})
        parent = None if stage == "native" else native[req["parent_id"]]
        if req["noop"]:
            r = no_op(parent)
        else:
            resume = None if stage == "native" else checkpoint_state(parent, req["checkpoint"])
            r = decoder.generate(items[fid]["input_ids"], req["seed"], c["checkpoints"],
                                 resume, vectors.get(req["direction"]), c["pulse_updates"])
        r.update({"request": req, "stage_sha256": digest(sm), "gpu": gpu})
        r.update(grade(r, gold[fid]))
        if stage == "replay":
            r["token_exact_replay"] = r["tokens"] == parent["tokens"]
        immutable(record_path(root, stage, rid), r)
        progress = {"stage": stage, "gpu": gpu, "pid": os.getpid(), "completed": i + 1,
                    "expected": len(selected), "seconds": time.monotonic() - started}
        write(root / "runtime" / (stage + f".worker{shard}.json"), progress)
        print(json.dumps(progress), flush=True)
    return progress


def collect(config, stage, deadline_unix):
    c, root, _, _, _, reqs, _, _ = inventory(config, stage, create=True)
    require(not list((root / "attempts" / stage).glob("*.json")), "Stage restart forbidden")
    children = []
    with ExitStack() as stack:
        for gpu in c["gpus"]:
            h = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock", "a"))
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                                            "--format=csv,noheader,nounits"], text=True)
        mem = {int(r.split(",")[0]): int(r.split(",")[1]) for r in gpu_text.splitlines()}
        require(all(mem.get(g, 999999) < c["idle_memory_mib"] for g in c["gpus"]), "Authorized GPU occupied")
        try:
            for shard, gpu in enumerate(c["gpus"]):
                out = stack.enter_context((root / "runtime" / (stage + f".worker{shard}.log")).open("a"))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
                children.append(subprocess.Popen([sys.executable, "scripts/run_gsm8k_prefix_control.py", "worker",
                    "--config", str(config), "--stage", stage, "--shard", str(shard), "--gpu", str(gpu),
                    "--deadline-unix", str(deadline_unix)], env=env, stdout=out, stderr=subprocess.STDOUT))
            immutable(root / "runtime" / (stage + ".launch.json"), {"controller_pid": os.getpid(),
                      "pids": [p.pid for p in children], "gpus": c["gpus"], "logical_requests": len(reqs),
                      "physical_requests": sum(not r["noop"] for r in reqs), "started_unix": time.time()})
            write(root / "status.json", {"status": "RUNNING", "stage": stage, "expected": len(reqs)})
            while any(p.poll() is None for p in children):
                require(time.time() < deadline_unix, "Controller deadline exceeded")
                require(all(p.poll() in (None, 0) for p in children), "Worker failed; zero retries")
                require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
                        <= c["maximum_artifact_bytes"], "Artifact budget exceeded")
                time.sleep(5)
            require(all(p.returncode == 0 for p in children), "Subject worker failed")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def validate_record(r, req, sm, parent, item, gold, tok, eos, c, m):
    require(r["request"] == req and r["stage_sha256"] == digest(sm) and r["gpu"] == req["gpu"],
            "Record provenance differs")
    tokens = r["tokens"]
    require(0 < len(tokens) <= m["model"]["max_new_tokens"] and r["generated_tokens"] == len(tokens), "Token budget")
    require(not any(x in eos for x in tokens[:-1]), "Generation continued after EOS")
    require(r["stop_reason"] == ("eos" if tokens[-1] in eos else "length_cap")
            and r["cap_contact"] == (len(tokens) == m["model"]["max_new_tokens"]), "Stop accounting")
    require(r["stop_reason"] == "eos" or r["cap_contact"], "Early stop without EOS")
    text = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    require(r["response"] == text and r["response_sha256"] == digest(text), "Token/text mismatch")
    require(all(r[k] == v for k, v in grade(r, gold).items()), "Extraction/label mismatch")
    require(r["noop"] == req["noop"], "No-op decision changed")
    require(all(np.isfinite(r[k]) and r[k] >= 0 for k in ["seconds", "experimental_seconds",
            "continuation_seconds", "reconstruction_seconds", "integrity_seconds"]), "Invalid cost")
    if parent is None:
        require(not r["interventions"] and r["charged_tokens"] == len(tokens)
                and r["prompt_tokens"] == len(item["input_ids"]) and r["replayed_prefix_tokens"] == 0,
                "Native intervention/accounting mismatch")
        first_marker = None
        for i in range(1, len(tokens) + 1):
            if contract.COMMITMENT.search(tok.decode(tokens[:i], skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False)):
                first_marker = i
                break
        require(r["first_marker_index_1based"] == first_marker, "Marker monitor differs")
        expected = [k for k in c["checkpoints"] if len(tokens) > k]
        require(set(r["snapshots"]) == {str(k) for k in expected}, "Checkpoint inventory differs")
        for k in expected:
            s = r["snapshots"][str(k)]
            require(s["checkpoint"] == k and s["prefix_ids"] == tokens[:k]
                    and s["prefix_sha256"] == digest(tokens[:k])
                    and s["eligible"] == (first_marker is None or first_marker > k), "Checkpoint mismatch")
            require(0 <= s["prefix_seconds"] <= r["seconds"] and s["rng_state"] and s["state_sha256"],
                    "Missing checkpoint state")
        return
    require(digest(parent) == req["parent_sha256"] and parent["gpu"] == req["gpu"], "Parent changed device/identity")
    k = req["checkpoint"]
    state = checkpoint_state(parent, k)
    require(req["noop"] == (state is None), "Eligibility changed")
    if state is None:
        expected = no_op(parent)
        require(all(r[key] == value for key, value in expected.items()), "No-op altered native outcome/cost")
        return
    require(tokens[:k] == parent["tokens"][:k] and tokens[k] == parent["tokens"][k], "Fixed prefix/first prediction changed")
    require(r["restored_state_sha256"] == state["state_sha256"] and r["snapshots"] == {}, "Replay state changed")
    require(r["charged_tokens"] == len(tokens) - k and r["replayed_prefix_tokens"] == k
            and r["prompt_tokens"] == len(item["input_ids"]), "Continuation accounting")
    require(abs(r["seconds"] - state["prefix_seconds"] - r["continuation_seconds"]) < 1e-6, "Deployment latency mismatch")
    expected_indices = []
    if req["stage"] == "fork":
        for i in range(k + 1, min(k + c["pulse_updates"], len(tokens) - 1) + 1):
            if contract.COMMITMENT.search(tok.decode(tokens[:i], skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False)):
                break
            expected_indices.append(i)
    require([a["consumed_generated_index_1based"] for a in r["interventions"]] == expected_indices,
            "Pulse positions differ")
    for a in r["interventions"]:
        require(a["nominal_alpha"] == 1. and a["affected_prediction_index_1based"] ==
                a["consumed_generated_index_1based"] + 1 and np.isfinite(a["effective_offset_l2"])
                and a["effective_offset_l2"] > 0, "Residual offset invalid")
    if req["stage"] == "replay":
        require(r["token_exact_replay"] == (tokens == parent["tokens"]), "Replay indicator differs")


def opportunity_report(c, records):
    by_checkpoint = {}
    for k in c["checkpoints"]:
        eligible = [r for r in records if checkpoint_state(r, k) is not None]
        by_checkpoint[str(k)] = {"eligible_parents": len(eligible),
                                "eligible_questions": len({r["request"]["family_id"] for r in eligible}),
                                "noop_parents": len(records) - len(eligible)}
    return {"cohort": base.cohort_summary(records), "opportunities": by_checkpoint,
            "opportunity_passed": by_checkpoint[str(c["primary_checkpoint"])]["eligible_questions"]
                                  >= c["minimum_opportunity_questions"],
            "measurement": prior.measurement(records)}


def grouped(records):
    result = defaultdict(list)
    for r in records:
        result[r["request"]["family_id"]].append(r)
    return {k: sorted(v, key=lambda r: r["request"]["sample"]) for k, v in result.items()}


def specificity(c, cells):
    ids = sorted(cells["v_C"])
    values, lower, upper = [], [], []
    for fid in ids:
        own = cells["v_C"][fid]
        random = [cells[f"random_{i}"][fid] for i in range(3101, 3106)]
        own_correct = np.mean([r["label"] == CORRECT for r in own])
        random_correct = np.mean([r["label"] == CORRECT for arm in random for r in arm])
        own_unknown = np.mean([r["label"] == "UNRESOLVED" for r in own])
        random_unknown = np.mean([r["label"] == "UNRESOLVED" for arm in random for r in arm])
        values.append(own_correct - random_correct)
        lower.append(own_correct - random_correct - random_unknown)
        upper.append(own_correct + own_unknown - random_correct)
    idx = np.random.default_rng(c["seed"]).integers(0, len(ids), (c["bootstrap_resamples"], len(ids)))
    return {"comparator": "mean of all five random directions", "accuracy_delta": float(np.mean(values)),
            "accuracy_delta_bootstrap95": np.quantile(np.array(values)[idx].mean(1), [.025, .975]).tolist(),
            "true_accuracy_delta_bounds": [float(np.mean(lower)), float(np.mean(upper))]}


def transition_cost(baseline, treated):
    result = defaultdict(lambda: {"pairs": 0, "baseline_tokens": 0, "treated_tokens": 0})
    for fid in sorted(baseline):
        for b, t in zip(baseline[fid], treated[fid]):
            cell = result[b["label"] + " -> " + t["label"]]
            cell["pairs"] += 1
            cell["baseline_tokens"] += b["generated_tokens"]
            cell["treated_tokens"] += t["generated_tokens"]
    return {k: {**v, "tokens_saved": v["baseline_tokens"] - v["treated_tokens"]} for k, v in result.items()}


def fork_report(c, records, native):
    baseline = grouped(list(native.values()))
    timings = {}
    for k in c["checkpoints"]:
        cells, arms = {}, {}
        for arm in c["arms"]:
            group = [r for r in records if r["request"]["checkpoint"] == k and r["request"]["arm"] == arm]
            require(len(group) == c["questions"] * 2, "Full logical cohort missing")
            cells[arm] = grouped(group)
            arms[arm] = {"cohort": base.cohort_summary(group), "measurement": prior.measurement(group),
                         "paired": base.paired_statistics(baseline, cells[arm], c),
                         "noops": sum(r["noop"] for r in group),
                         "applied_updates": dict(Counter(len(r["interventions"]) for r in group)),
                         "transition_cost_descriptive": transition_cost(baseline, cells[arm])}
        timings[str(k)] = {"arms": arms, "specificity": specificity(c, cells)}
    primary = timings[str(c["primary_checkpoint"])]
    b = list(native.values())
    baseline_measurement = prior.measurement(b)
    screen = {"baseline_coverage": base.cohort_summary(b)["label_coverage"] >= c["minimum_label_coverage"],
              "primary_coverage": primary["arms"]["v_C"]["cohort"]["label_coverage"] >= c["minimum_label_coverage"],
              "literal_fidelity": not baseline_measurement["failures"] and all(
                  not a["measurement"]["failures"] for t in timings.values() for a in t["arms"].values()),
              "positive_primary_lower95": primary["arms"]["v_C"]["paired"]["accuracy_delta_bootstrap95"][0] > 0,
              "positive_specificity_lower95": primary["specificity"]["accuracy_delta_bootstrap95"][0] > 0}
    return {"baseline": base.cohort_summary(b), "baseline_measurement": baseline_measurement,
            "checkpoints": timings, "screen": screen, "local_correctness_control": all(screen.values()),
            "process_correctness_established": False,
            "measurement_passed": all(screen[k] for k in ("baseline_coverage", "primary_coverage", "literal_fidelity"))}


def process_stage(config, stage, verify=False):
    from transformers import AutoTokenizer, GenerationConfig
    c, root, m, items, gold, reqs, sm, native = inventory(config, stage)
    if verify:
        sealed(root, stage)
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    eos = GenerationConfig.from_pretrained(m["model"]["snapshot"], local_files_only=True).eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    records, paths = [], [root / "requests" / (stage + ".json"), root / "requests" / (stage + ".manifest.json")]
    expected = {r["request_id"] for r in reqs}
    for directory in ("records", "attempts"):
        require({p.stem for p in (root / directory / stage).glob("*.json")} == expected, "Missing/extra stage files")
    for req in reqs:
        p = record_path(root, stage, req["request_id"])
        a = root / "attempts" / stage / (req["request_id"] + ".json")
        attempt, r = read(a), read(p)
        require(attempt["request_sha256"] == digest(req) and attempt["stage_sha256"] == digest(sm)
                and attempt["gpu"] == req["gpu"] and attempt["physical_generation"] == (not req["noop"]),
                "Attempt provenance mismatch")
        parent = None if native is None else native[req["parent_id"]]
        validate_record(r, req, sm, parent, items[req["family_id"]], gold[req["family_id"]], tok, eos, c, m)
        records.append(r)
        paths += [p, a]
    if stage == "native":
        report = opportunity_report(c, records)
    elif stage == "replay":
        report = {"checked": len(records), "passed": all(r["token_exact_replay"] for r in records),
                  "failures": [r["request"]["request_id"] for r in records if not r["token_exact_replay"]]}
    else:
        report = fork_report(c, records, native)
    report["compute"] = {"logical_records": len(records), "physical_requests": sum(not r["noop"] for r in records),
                         "generated_tokens": sum(r["charged_tokens"] for r in records),
                         "prompt_tokens": sum(r["prompt_tokens"] for r in records),
                         "replayed_prefix_tokens": sum(r["replayed_prefix_tokens"] for r in records),
                         "experimental_worker_seconds": sum(r["experimental_seconds"] for r in records),
                         "reconstruction_seconds": sum(r["reconstruction_seconds"] for r in records),
                         "integrity_seconds": sum(r["integrity_seconds"] for r in records)}
    rp = root / "reports" / (stage + ".json")
    if verify:
        require(read(rp) == report, "Report replay differs")
    else:
        immutable(rp, report)
        paths.append(rp)
        immutable(root / "reports" / (stage + ".completed.json"),
                  {"artifacts": {str(p): sha(p) for p in paths}, "report_sha256": digest(report)})
    return report


def verify(config=CONFIG):
    from transformers import AutoTokenizer
    c, root, m, items, gold = authenticate(config)
    raw = read(m["dataset"]["path"])
    require(raw == base.parent.source_rows(m["dataset"]), "Source replay differs")
    excluded = {k for a in read(root / "data/exclusions.json") for k in a["matched_questions"]}
    selected = select_inputs(raw, excluded, c)
    require({x["family_id"] for x in selected} == set(items), "Input selection differs")
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    for s in selected:
        fid = s["family_id"]
        x, source = items[fid], raw[s["source_index"]]
        require(all(x[k] == v for k, v in s.items()) and x["question"] == source["question"]
                and x["messages"] == task.render_messages(source), "Input replay differs")
        require(x["input_ids"] == tok.apply_chat_template(x["messages"], tokenize=True, add_generation_prompt=True)
                and x["prompt_sha256"] == digest(x["input_ids"]), "Prompt replay differs")
        require(gold[fid]["reference"] == task.reference_check(source)
                and gold[fid]["source_sha256"] == digest(source), "Reference replay differs")
    completed = {}
    for stage in STAGES:
        if (root / "reports" / (stage + ".completed.json")).exists():
            completed[stage] = process_stage(config, stage, verify=True)["compute"]
        else:
            require(not list((root / "attempts" / stage).glob("*.json")) and
                    not list((root / "records" / stage).glob("*.json")), "Unsealed subject attempts")
    total = {k: sum(r[k] for r in completed.values()) for k in (
        "physical_requests", "generated_tokens", "prompt_tokens", "replayed_prefix_tokens")}
    require(total["physical_requests"] <= c["maximum_requests"]
            and total["generated_tokens"] <= c["maximum_generated_tokens"], "Generation budget exceeded")
    require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) <= c["maximum_artifact_bytes"], "Artifact cap")
    result = {"verified": True, "stages": completed, "totals": total, "model_calls": 0,
              "parser_version": contract.VERSION, "frozen_direction_unchanged": True}
    write(root / "reports/verification.json", result)
    return result


def run(config=CONFIG):
    c, root, _, _, _ = authenticate(config)
    (root / "runtime").mkdir(exist_ok=True)
    with (root / "runtime/controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (root / "runtime/started.json").exists(), "Automatic run restart forbidden")
        start = time.time()
        deadline = start + c["maximum_seconds"]
        immutable(root / "runtime/started.json", {"pid": os.getpid(), "started_unix": start,
                  "deadline_unix": deadline, "config_sha256": sha(config)})
        try:
            collect(config, "native", deadline)
            n = process_stage(config, "native")
            status = {"status": "OPPORTUNITY_NO_GO", "stage": "native"}
            if n["opportunity_passed"]:
                collect(config, "replay", deadline)
                r = process_stage(config, "replay")
                status = {"status": "REPLAY_NO_GO", "stage": "replay"}
                if r["passed"]:
                    collect(config, "fork", deadline)
                    f = process_stage(config, "fork")
                    status = {"status": "COMPLETE" if f["measurement_passed"] else "MEASUREMENT_NO_GO",
                              "stage": "fork", "local_correctness_control": f["local_correctness_control"]}
            verified = verify(config)
            status.update({"verified": True, "seconds": time.time() - start})
            write(root / "status.json", status)
            immutable(root / "runtime/completion.json", {"status": status, "verification": verified})
            return status
        except BaseException as error:
            write(root / "status.json", {"status": "BLOCKED", "error": str(error), "seconds": time.time() - start})
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["prepare", "run", "verify", "worker"])
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--stage", choices=STAGES)
    p.add_argument("--shard", type=int)
    p.add_argument("--gpu", type=int)
    p.add_argument("--deadline-unix", type=float)
    a = p.parse_args()
    result = worker(a.config, a.stage, a.shard, a.gpu, a.deadline_unix) if a.command == "worker" else globals()[a.command](a.config)
    print(json.dumps(result, indent=2))
