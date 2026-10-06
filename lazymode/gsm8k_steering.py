"""Cycle 24: authenticated GSM8K reference outcomes, self-sampled contrasts and steering."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from lazymode.evidence_steering.contracts import (GuardError, require, read, rows, write, immutable,
    write_rows, unique, digest, sha, source_identity)
from lazymode.evidence_steering.runtime import ResidualController, save_npz, unit, prefinal_state_count
from lazymode.gsm8k_tasks import reference_check, choose_families, render_messages, parse_answer, outcome_label

CONFIG = "configs/gsm8k_steering_cycle24.json"
OWN_SOURCES = ["lazymode/gsm8k_tasks.py", "lazymode/gsm8k_steering.py", "scripts/run_gsm8k_steering.py"]


def identity():
    return {**source_identity(), **{p: sha(p) for p in OWN_SOURCES}}


def versions():
    return {k: importlib.metadata.version(k) for k in ("torch", "transformers", "numpy", "pyarrow")}


def model_inventory(snapshot):
    root = Path(snapshot)
    result = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            result[p.name] = {"blob": str(p.resolve()), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
            if not p.name.endswith(".safetensors"):
                result[p.name]["sha256"] = sha(p)
    require(any(n.endswith(".safetensors") for n in result), "Local subject weights unavailable")
    return result


def configuration(config_path=CONFIG):
    c = read(config_path)
    require(c["cycle"] == 24 and c["runtime"]["retries"] == 0, "Wrong exact-task scope")
    return c, Path(c["root"])


def source_rows(dc):
    import pyarrow.parquet as pq
    result = []
    for split in ("train", "test"):
        path = Path(dc["snapshot"]) / "main" / f"{split}-00000-of-00001.parquet"
        data = pq.read_table(path).to_pylist()
        require(len(data) == dc["split_counts"][split], "Native GSM8K split size differs")
        result.extend({**r, "source_split": split, "split_index": i} for i, r in enumerate(data))
    return result


def prepare(config_path=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(config_path)
    dc = c["dataset"]
    require(sha(dc["path"]) == dc["sha256"], "Public dataset identity changed")
    raw = read(dc["path"])
    require(len(raw) == dc["expected_count"], "Public dataset count differs")
    references = [reference_check(r) for r in raw]
    selected = choose_families(raw, c)
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    items = []
    for row in selected:
        r = raw[row["source_index"]]
        messages = render_messages(r)
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        require(len(ids) <= c["model"]["max_prompt_tokens"], "Prompt exceeds cap; truncation forbidden")
        items.append({**row, "item_id": row["family_id"], "source_sha256": digest(r),
                      "reference": references[row["source_index"]], "messages": messages,
                      "input_ids": ids, "prompt_sha256": digest(ids)})
    unique(items, "family_id")
    write_rows(root / "data/items.jsonl", items, frozen=True)
    summary = {"source_references": len(raw), "reference_failures": 0, "selected": len(items),
        "roles": dict(Counter(r["role"] for r in items)), "role_overlap": 0,
        "max_prompt_tokens": max(len(r["input_ids"]) for r in items),
        "reference_kind": "exact_numeric_reference", "human_calibration_required_for_this_numeric_contract": False,
        "published_prompt_reproduction": False}
    immutable(root / "data/summary.json", summary)
    source_paths = [Path(dc["source_hashes"])]
    original = read(dc["source_hashes"])
    for path, expected in original.items():
        require(sha(path) == expected, "Original GSM8K parquet source changed")
        source_paths.append(Path(path))
    require(raw == source_rows(dc), "Normalized rows differ from original GSM8K source")
    paths = [Path(dc["path"]), root / "data/items.jsonl", root / "data/summary.json"] + source_paths
    immutable(root / "data/manifest.json", {"config_sha256": sha(config_path), "code_sha256": identity(),
        "artifacts": {str(p): sha(p) for p in paths}, "model_inventory": model_inventory(c["model"]["snapshot"]),
        "versions": versions(), "reference_kind": "exact_numeric_reference"})
    return summary


def authenticate(config_path=CONFIG):
    c, root = configuration(config_path)
    manifest = read(root / "data/manifest.json")
    require(manifest["config_sha256"] == sha(config_path) and manifest["code_sha256"] == identity(), "Numeric method changed")
    require(manifest["versions"] == versions(), "Numerical runtime versions changed")
    require(manifest["model_inventory"] == model_inventory(c["model"]["snapshot"]), "Subject snapshot/cache inventory changed")
    for p, h in manifest["artifacts"].items():
        require(sha(p) == h, f"Numeric source artifact changed: {p}")
    return c, root, unique(rows(root / "data/items.jsonl"), "item_id")


def request(c, item, stage, arm="baseline", sample=None, direction=None, alpha=0., paired_seed=None):
    seed = int(digest([c["seed"], stage, item["family_id"], sample, paired_seed])[:8], 16)
    value = {"stage": stage, "item_id": item["item_id"], "family_id": item["family_id"],
        "prompt_sha256": item["prompt_sha256"], "arm": arm, "sample": sample,
        "regime": "greedy" if sample is None else "sample", "seed": seed,
        "direction": direction, "alpha": alpha}
    return {**value, "request_id": digest(value)[:24]}


def requests_for(c, root, items, stage):
    result = []
    role = "test" if stage == "test" else stage
    fit = None
    if stage == "test":
        fit = read(root / "directions/manifest.json")
        require(fit["passed"] and fit["code_sha256"] == identity(), "Direction fit did not pass or code changed")
        for path, expected in fit["artifacts"].items():
            require(sha(path) == expected, "Frozen fit dependency changed")
    for item in sorted((i for i in items.values() if i["role"] == role), key=lambda x: x["family_id"]):
        if stage in {"pilot", "construct"}:
            n = c["generation"]["pilot_samples" if stage == "pilot" else "construction_samples"]
            result += [request(c, item, stage, sample=s) for s in range(n)]
        else:
            directions = {"v_C": "v_C", "reverse": "reverse", "negative_v_nat": "negative_v_nat"}
            directions.update({f"random_{s}": f"random_{s}" for s in c["evaluation"]["random_seeds"]})
            result.append(request(c, item, stage))
            for arm, name in directions.items():
                result.append(request(c, item, stage, arm, direction=fit["vectors"][name], alpha=c["evaluation"]["alpha"]))
            for s in c["evaluation"]["sample_seeds"]:
                result.append(request(c, item, stage, sample=s, paired_seed=s))
                result.append(request(c, item, stage, "v_C", sample=s, direction=fit["vectors"]["v_C"],
                                      alpha=c["evaluation"]["alpha"], paired_seed=s))
    return sorted(result, key=lambda x: x["request_id"])


def stage_manifest(config_path, stage):
    c, root, items = authenticate(config_path)
    requests = requests_for(c, root, items, stage)
    unique(requests, "request_id")
    path = root / f"requests/{stage}.jsonl"
    write_rows(path, requests, frozen=True)
    paths = {str(path), str(root / "data/manifest.json")}
    paths.update(r["direction"] for r in requests if r["direction"])
    if stage == "test":
        paths.add(str(root / "directions/manifest.json"))
    manifest = {"stage": stage, "requests": len(requests), "config_sha256": sha(config_path),
        "code_sha256": identity(), "artifacts": {p: sha(p) for p in sorted(paths)},
        "maximum_generated_tokens": len(requests) * c["model"]["max_new_tokens"]}
    immutable(root / f"requests/{stage}.manifest.json", manifest)
    return requests, manifest


def load_stage(config_path, stage):
    c, root, items = authenticate(config_path)
    manifest = read(root / f"requests/{stage}.manifest.json")
    require(manifest["config_sha256"] == sha(config_path) and manifest["code_sha256"] == identity(), "Stage method changed")
    for p, h in manifest["artifacts"].items():
        require(sha(p) == h, f"Stage artifact changed: {p}")
    requests = list(rows(root / f"requests/{stage}.jsonl"))
    require(requests == requests_for(c, root, items, stage), "Request inventory replay differs")
    return c, root, items, requests, manifest


def saved_record(root, req, manifest):
    path = root / f"records/{req['stage']}/{req['request_id']}.json"
    if not path.exists():
        return None
    record = read(path)
    require(record["request"] == req and record["stage_sha256"] == digest(manifest), "Saved request differs")
    require(record["response_sha256"] == digest(record["response"]), "Saved text changed")
    require(record["features_sha256"] == sha(record["features_path"]), "Saved states changed")
    require(record["parsed"] == parse_answer(record["response"], record["stop_reason"]), "Answer-parser replay differs")
    attempt = read(root / f"attempts/{req['stage']}/{req['request_id']}.json")
    require(attempt["request_sha256"] == digest(req) and attempt["stage_sha256"] == digest(manifest), "Attempt identity differs")
    return record


def worker(config_path, stage, shard, shards, gpu):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    c, root, items, requests, manifest = load_stage(config_path, stage)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and gpu in c["runtime"]["gpus"], "GPU isolation mismatch")
    selected = requests[shard::shards]
    pending = [r for r in selected if saved_record(root, r, manifest) is None]
    if not pending:
        return {"stage": stage, "shard": shard, "pending": 0}
    torch.set_num_threads(c["runtime"]["torch_threads"])
    require(torch.cuda.device_count() == 1, "One GPU per subject worker required")
    lock_path = root / f"runtime/{stage}.worker{shard}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = time.monotonic()
        tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(c["model"]["snapshot"], local_files_only=True,
            torch_dtype=torch.float16, attn_implementation=c["model"]["attention"]).to("cuda").eval()
        require(model.config.hidden_size == c["model"]["hidden_size"], "Hidden size differs")
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos)
        vectors = {}
        for i, req in enumerate(pending):
            require(time.monotonic() - started < c["runtime"]["worker_seconds"], "Subject worker time budget exhausted")
            attempt_path = root / f"attempts/{stage}/{req['request_id']}.json"
            require(not attempt_path.exists(), "Interrupted subject attempt cannot be silently retried")
            item = items[req["item_id"]]
            require(req["prompt_sha256"] == digest(item["input_ids"]), "Prompt identity differs")
            direction = None
            if req["direction"]:
                if req["direction"] not in vectors:
                    with np.load(req["direction"], allow_pickle=False) as f:
                        v = f["direction"].astype(np.float32)
                    require(v.shape == (c["model"]["hidden_size"],) and abs(np.linalg.norm(v) - 1) < 1e-5, "Invalid direction")
                    vectors[req["direction"]] = torch.from_numpy(v).cuda()
                direction = vectors[req["direction"]]
            control = ResidualController(c["generation"]["capture_tokens"], direction, req["alpha"])
            ids = torch.tensor([item["input_ids"]], device="cuda")
            set_seed(req["seed"])
            sampling = req["regime"] == "sample"
            kwargs = dict(max_new_tokens=c["model"]["max_new_tokens"], do_sample=sampling, num_beams=1,
                temperature=c["generation"]["temperature"] if sampling else 1.,
                top_p=c["generation"]["top_p"] if sampling else 1., top_k=0, repetition_penalty=1.,
                eos_token_id=eos, pad_token_id=tok.eos_token_id, use_cache=True)
            immutable(attempt_path, {"request_sha256": digest(req), "stage_sha256": digest(manifest),
                "pid": os.getpid(), "gpu": gpu, "started_unix": time.time()})
            torch.cuda.synchronize()
            start = time.monotonic()
            handle = model.model.layers[c["model"]["layer"]].register_forward_hook(control)
            try:
                with torch.inference_mode():
                    output = model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
                torch.cuda.synchronize()
            finally:
                handle.remove()
            tokens = output[0, ids.shape[1]:].tolist()
            response = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            stop = "eos" if tokens and tokens[-1] in eos else "length_cap"
            parsed = parse_answer(response, stop)
            states = np.stack(control.states) if control.states else np.empty((0, c["model"]["hidden_size"]), dtype=np.float16)
            path = root / f"features/{stage}/{req['request_id']}.npz"
            save_npz(path, states=states, prompt=control.prompt_feature)
            record = {"request": req, "stage_sha256": digest(manifest), "response": response,
                "response_sha256": digest(response), "tokens": tokens, "generated_tokens": len(tokens),
                "stop_reason": stop, "cap_contact": len(tokens) >= c["model"]["max_new_tokens"],
                "seconds": time.monotonic() - start, "parsed": parsed,
                "label": outcome_label(parsed, item["reference"]["answer"]), "reference_kind": "exact_numeric_reference",
                "features_path": str(path), "features_sha256": sha(path), "captured_states": len(states),
                "prefinal_states": prefinal_state_count(tok, tokens, parsed["final_start"], len(states)),
                "intervened_calls": control.intervened_calls}
            immutable(root / f"records/{stage}/{req['request_id']}.json", record)
            status = {"stage": stage, "shard": shard, "gpu": gpu, "pid": os.getpid(),
                "completed": len(selected) - len(pending) + i + 1, "expected": len(selected),
                "seconds": time.monotonic() - started, "last_tokens": len(tokens)}
            write(root / f"runtime/{stage}.worker{shard}.json", status)
            print(json.dumps(status), flush=True)
    return status


def collect(config_path, stage, deadline):
    c, root, _ = authenticate(config_path)
    requests, manifest = stage_manifest(config_path, stage)
    previous = sum(saved_record(root, r, manifest) is not None for r in requests)
    if previous == len(requests):
        return audit_stage(config_path, stage)
    with ExitStack() as stack:
        lock = stack.enter_context((root / "run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        memory = {int(line.split(",")[0]): int(line.split(",")[1]) for line in gpu_text.splitlines()}
        devices = []
        for gpu in c["runtime"]["gpus"]:
            require(gpu not in c["runtime"]["preserve_gpus"], "Protected GPU requested")
            if memory.get(gpu, 999999) >= c["runtime"]["idle_memory_mib"]:
                continue
            lock = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock", "a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                devices.append(gpu)
            except BlockingIOError:
                continue
        require(devices, "No idle authorized GPU")
        children = []
        try:
            for shard, gpu in enumerate(devices):
                log = stack.enter_context((root / f"runtime/{stage}.worker{shard}.log").open("a"))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false",
                       "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"}
                children.append(subprocess.Popen([sys.executable, "scripts/run_gsm8k_steering.py", "worker",
                    "--config", str(config_path), "--stage", stage, "--shard", str(shard),
                    "--shards", str(len(devices)), "--gpu", str(gpu)], env=env, stdout=log, stderr=subprocess.STDOUT))
            write(root / f"runtime/{stage}.launch.json", {"stage": stage, "devices": devices,
                "pids": [p.pid for p in children], "controller_pid": os.getpid(), "requests": len(requests),
                "started_unix": time.time()})
            local_deadline = min(deadline, time.monotonic() + c["runtime"]["worker_seconds"])
            while any(p.poll() is None for p in children):
                require(time.monotonic() < local_deadline, "Numeric run wall-time budget exhausted")
                require(all(p.poll() in (None, 0) for p in children), "A numeric worker failed; inspect its log")
                time.sleep(2)
            require(all(p.returncode == 0 for p in children), "A numeric worker failed")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    return audit_stage(config_path, stage)


def stage_records(config_path, stage):
    c, root, items, requests, manifest = load_stage(config_path, stage)
    records = []
    for req in requests:
        r = saved_record(root, req, manifest)
        require(r is not None, f"Incomplete {stage}: {req['request_id']}")
        require(r["label"] == outcome_label(r["parsed"], items[req["item_id"]]["reference"]["answer"]), "Numeric label replay differs")
        records.append(r)
    return c, root, items, records


def audit_stage(config_path, stage):
    from transformers import AutoTokenizer
    c, root, items, records = stage_records(config_path, stage)
    expected_ids = {r["request"]["request_id"] for r in records}
    for directory, suffix in (("records", ".json"), ("features", ".npz"), ("attempts", ".json")):
        require({p.stem for p in (root / directory / stage).glob("*" + suffix)} == expected_ids,
                "Unexpected or missing stage artifacts")
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    paths, prompt_features = [], {}
    for r in records:
        req = r["request"]
        paths += [Path(r["features_path"]), root / f"records/{stage}/{req['request_id']}.json",
                  root / f"attempts/{stage}/{req['request_id']}.json"]
        require(tok.decode(r["tokens"], skip_special_tokens=True, clean_up_tokenization_spaces=False) == r["response"], "Response/token identity differs")
        expected = min(c["generation"]["capture_tokens"], len(r["tokens"]) - 1)
        require(r["captured_states"] == expected, "Generated-state alignment differs")
        with np.load(r["features_path"], allow_pickle=False) as f:
            require(f["states"].shape == (expected, c["model"]["hidden_size"]) and np.isfinite(f["states"]).all(), "Invalid generated states")
            require(f["prompt"].shape == (c["model"]["hidden_size"],) and np.isfinite(f["prompt"]).all(), "Invalid prompt states")
            fid = req["family_id"]
            if fid in prompt_features:
                require(np.array_equal(prompt_features[fid], f["prompt"]), "Same-input unsteered prefill differs")
            else:
                prompt_features[fid] = f["prompt"].copy()
        require(r["prefinal_states"] == prefinal_state_count(tok, r["tokens"], r["parsed"]["final_start"], expected), "Final boundary replay differs")
        require((req["alpha"] == 0 and r["intervened_calls"] == 0) or
                (req["alpha"] != 0 and r["intervened_calls"] == len(r["tokens"]) - 1), "Generated-only intervention mask differs")
    labels = dict(Counter(r["label"] for r in records))
    report = {"stage": stage, "records": len(records), "labels": labels,
        "label_coverage": 1 - labels.get("UNRESOLVED", 0) / len(records),
        "unresolved_reasons": dict(Counter(r["parsed"]["reason"] for r in records if r["label"] == "UNRESOLVED")),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "generated_tokens": sum(r["generated_tokens"] for r in records),
        "summed_seconds": sum(r["seconds"] for r in records), "same_input_prefill_identity": True,
        "reference_kind": "exact_numeric_reference"}
    immutable(root / f"reports/{stage}.json", report)
    paths.append(root / f"reports/{stage}.json")
    immutable(root / f"reports/{stage}.completed.json", {"artifacts": {str(p): sha(p) for p in paths},
        "requests_sha256": sha(root / f"requests/{stage}.manifest.json")})
    return report


def contrast(records, c, window):
    groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        n = min(window, r["prefinal_states"])
        if r["stop_reason"] != "eos" or r["cap_contact"] or n < c["generation"]["minimum_states"]:
            continue
        if r["label"] not in {"CORRECT_COMMITTED", "WRONG_COMMITTED"}:
            continue
        with np.load(r["features_path"], allow_pickle=False) as f:
            feature = f["states"][:n].astype(np.float32).mean(axis=0)
        groups[r["request"]["family_id"]][r["label"]].append(feature)
    ids, differences = [], []
    for fid, labels in sorted(groups.items()):
        if labels["CORRECT_COMMITTED"] and labels["WRONG_COMMITTED"]:
            ids.append(fid)
            differences.append(np.mean(labels["CORRECT_COMMITTED"], axis=0) - np.mean(labels["WRONG_COMMITTED"], axis=0))
    return ids, np.asarray(differences, dtype=np.float32)


def split_cosine(ids, diffs, seed):
    if len(ids) < 2:
        return None
    order = sorted(range(len(ids)), key=lambda i: digest([seed, ids[i]]))
    a, b = np.array_split(order, 2)
    if min(np.linalg.norm(diffs[a].mean(axis=0)), np.linalg.norm(diffs[b].mean(axis=0))) < 1e-8:
        return None
    return float(unit(diffs[a].mean(axis=0)) @ unit(diffs[b].mean(axis=0)))


def authenticate_completed(root, stage):
    path = root / f"reports/{stage}.completed.json"
    manifest = read(path)
    require(manifest["requests_sha256"] == sha(root / f"requests/{stage}.manifest.json"), "Completed stage request identity changed")
    for p, h in manifest["artifacts"].items():
        require(sha(p) == h, "Completed stage output changed")


def fit(config_path=CONFIG):
    import torch
    c, root, items, records = stage_records(config_path, "construct")
    authenticate_completed(root, "construct")
    report, differences = {}, {}
    for window in c["generation"]["windows"]:
        ids, diffs = contrast(records, c, window)
        report[str(window)] = {"mixed_families": len(ids), "family_ids": ids,
                               "split_cosine": split_cosine(ids, diffs, c["seed"])}
        differences[window] = diffs
    primary = report[str(c["generation"]["primary_window"])]
    coverage = read(root / "reports/construct.json")["label_coverage"]
    report["label_coverage"] = coverage
    report["passed"] = (coverage >= c["generation"]["minimum_label_coverage"] and
        primary["mixed_families"] >= c["generation"]["minimum_mixed_questions"] and
        primary["split_cosine"] is not None and primary["split_cosine"] >= c["generation"]["minimum_split_cosine"])
    immutable(root / "reports/fit.json", report)
    require(report["passed"], "Numeric fit support/coverage/stability guard failed; inspect reports/fit.json")
    direction = unit(differences[c["generation"]["primary_window"]].mean(axis=0))
    old = torch.load(c["evaluation"]["old_direction"], map_location="cpu", weights_only=True)["vectors"][c["model"]["layer"]]
    if hasattr(old, "detach"):
        old = old.detach().float().numpy()
    require(np.asarray(old).shape == direction.shape, "Old direction coordinates differ")
    vectors = {"v_C": direction, "reverse": -direction, "negative_v_nat": -unit(old)}
    for seed in c["evaluation"]["random_seeds"]:
        vectors[f"random_{seed}"] = unit(np.random.default_rng(seed).normal(size=direction.shape))
    paths = {}
    for name, vector in vectors.items():
        p = root / f"directions/{name}.npz"
        if p.exists():
            with np.load(p, allow_pickle=False) as f:
                require(np.array_equal(f["direction"], vector), "Frozen fitted direction differs")
        else:
            save_npz(p, direction=vector)
        paths[name] = str(p)
    artifacts = [Path(p) for p in paths.values()] + [root / "reports/fit.json", root / "reports/construct.completed.json",
                  Path(c["evaluation"]["old_direction"])]
    manifest = {"passed": True, "reference_kind": "exact_numeric_reference", "vectors": paths,
        "construction_families": primary["mixed_families"], "cosine_to_positive_v_nat": float(direction @ unit(old)),
        "artifacts": {str(p): sha(p) for p in artifacts}, "config_sha256": sha(config_path), "code_sha256": identity()}
    immutable(root / "directions/manifest.json", manifest)
    return manifest


def paired_stats(baseline, treated, seed, resamples):
    require(set(baseline) == set(treated), "Paired test families differ")
    ids = sorted(baseline)
    b = np.array([baseline[i]["label"] == "CORRECT_COMMITTED" for i in ids], dtype=float)
    t = np.array([treated[i]["label"] == "CORRECT_COMMITTED" for i in ids], dtype=float)
    bu = np.array([baseline[i]["label"] == "UNRESOLVED" for i in ids], dtype=float)
    tu = np.array([treated[i]["label"] == "UNRESOLVED" for i in ids], dtype=float)
    bt = np.array([baseline[i]["generated_tokens"] for i in ids], dtype=float)
    tt = np.array([treated[i]["generated_tokens"] for i in ids], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(ids), (resamples, len(ids)))
    return {"families": len(ids), "baseline_verified_correct": int(b.sum()), "treated_verified_correct": int(t.sum()),
        "verified_accuracy_delta": float((t - b).mean()),
        "delta_bootstrap_95": np.quantile((t - b)[idx].mean(axis=1), [.025, .975]).tolist(),
        "true_accuracy_delta_bounds": [float((t - b - bu).mean()), float((t + tu - b).mean())],
        "verified_repairs": sum(baseline[i]["label"] == "WRONG_COMMITTED" and treated[i]["label"] == "CORRECT_COMMITTED" for i in ids),
        "verified_harms": sum(baseline[i]["label"] == "CORRECT_COMMITTED" and treated[i]["label"] == "WRONG_COMMITTED" for i in ids),
        "mean_baseline_tokens": float(bt.mean()), "mean_treated_tokens": float(tt.mean()),
        "token_ratio": float(tt.sum() / bt.sum()),
        "baseline_unresolved": int(bu.sum()), "treated_unresolved": int(tu.sum())}


def analyze(config_path=CONFIG):
    c, root, items, records = stage_records(config_path, "test")
    authenticate_completed(root, "test")
    cells = defaultdict(dict)
    for r in records:
        req = r["request"]
        key = (req["regime"], req["sample"], req["arm"])
        require(req["family_id"] not in cells[key], "Duplicate test cell")
        cells[key][req["family_id"]] = r
    report = {}
    for (regime, sample, arm), treated in sorted(cells.items(), key=str):
        if arm == "baseline":
            continue
        key = f"{regime}:{sample}:{arm}"
        report[key] = paired_stats(cells[(regime, sample, "baseline")], treated, c["seed"], c["evaluation"]["bootstrap_resamples"])
    summary = {"state": "COMPLETE", "dataset": c["dataset"]["name"], "reference_kind": "exact_numeric_reference",
        "fit": read(root / "reports/fit.json"), "comparisons": report,
        "construction": read(root / "reports/construct.json"), "test": read(root / "reports/test.json"),
        "muSiQue_transfer_tested": False, "process_grounding_tested": False, "abstention_preservation_tested": False}
    immutable(root / "reports/results.json", summary)
    return summary


def verify(config_path=CONFIG):
    c, root, items = authenticate(config_path)
    require(len(set(i["family_id"] for i in items.values())) == len(items), "Family split overlap")
    raw = read(c["dataset"]["path"])
    require(raw == source_rows(c["dataset"]), "Native source replay differs")
    for item in items.values():
        source = raw[item["source_index"]]
        require(item["reference"] == reference_check(source), "Reference replay differs")
        require(item["messages"] == render_messages(source), "Visible input replay differs")
    stages = {}
    for stage in ("pilot", "construct", "test"):
        if (root / f"reports/{stage}.completed.json").exists():
            authenticate_completed(root, stage)
            stages[stage] = audit_stage(config_path, stage)["records"]
    require(sum(stages.values()) <= c["runtime"]["maximum_requests"], "Total generation budget exceeded")
    if (root / "directions/manifest.json").exists():
        fitted = read(root / "directions/manifest.json")
        require(fitted["config_sha256"] == sha(config_path) and fitted["code_sha256"] == identity(), "Fit identity differs")
        for p, h in fitted["artifacts"].items():
            require(sha(p) == h, "Fitted artifact changed")
        fit(config_path)
    if "test" in stages:
        analyze(config_path)
    result = {"verified": True, "selected": len(items), "stages": stages, "reference_kind": "exact_numeric_reference"}
    write(root / "reports/verification.json", result)
    return result


def run(config_path=CONFIG):
    c, root, _ = authenticate(config_path)
    (root / "runtime").mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic() + c["runtime"]["overall_seconds"]
        try:
            for stage in ("pilot", "construct"):
                write(root / "status.json", {"state": "RUNNING", "stage": stage, "pid": os.getpid()})
                result = collect(config_path, stage, deadline)
                require(result["label_coverage"] >= c["generation"]["minimum_label_coverage"], f"{stage} exact-label coverage below frozen minimum")
            write(root / "status.json", {"state": "RUNNING", "stage": "fit", "pid": os.getpid()})
            fit(config_path)
            write(root / "status.json", {"state": "RUNNING", "stage": "test", "pid": os.getpid()})
            collect(config_path, "test", deadline)
            result = analyze(config_path)
            verify(config_path)
            write(root / "status.json", {"state": "COMPLETE", "stage": "complete", "pid": os.getpid()})
            return result
        except BaseException as e:
            previous = read(root / "status.json")
            write(root / "status.json", {**previous, "state": "BLOCKED", "reason": str(e)})
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["prepare", "run", "worker", "fit", "analyze", "verify"])
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--stage", choices=["pilot", "construct", "test"])
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int)
    p.add_argument("--gpu", type=int)
    args = p.parse_args()
    try:
        result = worker(args.config, args.stage, args.shard, args.shards, args.gpu) if args.command == "worker" else globals()[args.command](args.config)
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return 0
    except (GuardError, OSError, ValueError, KeyError) as e:
        print(f"BLOCKED: {e}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
