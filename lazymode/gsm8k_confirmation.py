"""Cycle 27: independent replication and a gate-protected fixed-vector causal test."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

from lazymode import gsm8k_diagnosis as diag
from lazymode import gsm8k_steering as parent
from lazymode import gsm8k_tail_replay as prior
from lazymode import gsm8k_tasks as task
from lazymode.prefix_value_v2 import input_strings, question_key
from lazymode.evidence_steering.contracts import (GuardError, require, read, rows, write,
    write_rows, immutable, digest, sha)
from lazymode.evidence_steering.runtime import ResidualController, save_npz, unit, prefinal_state_count

CONFIG = "configs/gsm8k_confirmation_cycle27.json"
SOURCES = ["lazymode/gsm8k_confirmation.py", "scripts/run_gsm8k_confirmation.py",
           "tests/test_gsm8k_confirmation.py", "lazymode/prefix_value_v2.py"]
LABELS = [diag.CORRECT, diag.WRONG, "NO_ANSWER", "UNRESOLVED"]


def identity():
    return {**parent.identity(), **{p: sha(p) for p in SOURCES+diag.SOURCES+prior.SOURCES}}


def configuration(config=CONFIG):
    c = read(config)
    require(c["cycle"] == 27 and c["window"] == 32 and c["retries"] == 0, "Wrong confirmation scope")
    require(not set(c["gpus"]) & set(c["preserve_gpus"]), "Protected device requested")
    require(c["maximum_requests"] == c["replication_questions"]*c["replication_samples"]
            + c["test_questions"]*(4+len(c["random_seeds"])+2*len(c["sample_seeds"])), "Request budget mismatch")
    return c, Path(c["root"])


def historical_exclusions(raw, own_root):
    known = {question_key(r["question"]) for r in raw}
    paths = subprocess.check_output(["rg", "--files", "outputs"], text=True).splitlines()
    candidates = sorted(p for p in paths if ("/data/" in p or "/sampling/" in p)
        and p.endswith((".json", ".jsonl")) and not p.startswith(("outputs/public_sources/", str(own_root)+"/")))
    excluded, audit = set(), []
    for name in candidates:
        p = Path(name)
        require(p.suffix == ".jsonl" or p.stat().st_size < 100*1024**2, "Oversize historical JSON inventory")
        matched = set()
        for obj in rows(p) if p.suffix == ".jsonl" else [read(p)]:
            matched.update(question_key(s) for s in input_strings(obj) if question_key(s) in known)
        excluded.update(matched)
        audit.append({"path": name, "sha256": sha(p), "matched_questions": sorted(matched)})
    required = {"outputs/gsm8k_steering_cycle24/data/items.jsonl",
        "outputs/selective_disengagement_cycle10q_gsm8k_expansion/data/construction.jsonl"}
    require(required <= {r["path"] for r in audit if r["matched_questions"]}, "Required historical exclusions missing")
    return excluded, audit


def select_questions(raw, excluded, c):
    all_test = {question_key(r["question"]) for r in raw if r["source_split"] == "test"}
    selected, available = [], {}
    for role, split, count in (("replication", "train", c["replication_questions"]),
                                ("causal", "test", c["test_questions"])):
        pool = {}
        for i, r in enumerate(raw):
            key = question_key(r["question"])
            if r["source_split"] == split and key not in excluded and (split == "test" or key not in all_test):
                pool.setdefault(key, i)
        order = sorted(pool, key=lambda k: digest([c["namespace"], role, k]))
        require(len(order) >= count, "Insufficient independent "+role+" questions")
        available[role] = len(order)
        selected.extend({"role": role, "source_index": pool[k], "family_id": digest(k)} for k in order[:count])
    require(len({x["family_id"] for x in selected}) == len(selected), "Selected roles overlap")
    return selected, available


def make_vectors(candidate_mean, old, c):
    fixed = unit(candidate_mean)
    require(np.asarray(old).shape == fixed.shape, "Old direction coordinate dimension mismatch")
    out = {"v_C": fixed, "reverse": -fixed, "negative_v_nat": -unit(old)}
    for seed in c["random_seeds"]:
        out[f"random_{seed}"] = unit(np.random.default_rng(seed).normal(size=fixed.shape))
    return out


def prepare(config=CONFIG):
    import torch
    from transformers import AutoTokenizer
    c, root = configuration(config)
    require(not root.exists() or not list(root.iterdir()), "Preparation root is not empty")
    pc = read(c["parent_config"])
    dc, model = pc["dataset"], pc["model"]
    require(c["maximum_generated_tokens"] == c["maximum_requests"]*model["max_new_tokens"], "Token budget mismatch")
    require(sha(dc["path"]) == dc["sha256"], "Public source changed")
    raw = read(dc["path"])
    require(raw == parent.source_rows(dc), "Native public source mismatch")
    _, oldroot, _, _ = prior.load(c["candidate_config"])
    rm = read(oldroot/"report_manifest.json")
    verified = read(oldroot/"verification.json")
    require(verified["verified"] and verified["report_manifest_sha256"] == sha(oldroot/"report_manifest.json"), "Prior verification mismatch")
    require(rm["data_manifest_sha256"] == sha(oldroot/"data/manifest.json"), "Prior data identity changed")
    for name, h in {**rm["artifacts"], **rm["replay_artifacts"]}.items():
        require(sha(name) == h, "Prior completed artifact changed")
    require(read(oldroot/"report.json")["promising_development_candidate"], "Prior development screen failed")
    excluded, audit = historical_exclusions(raw, root)
    selected, available = select_questions(raw, excluded, c)
    tok = AutoTokenizer.from_pretrained(model["snapshot"], local_files_only=True)
    public, references = [], []
    for r in selected:
        source = raw[r["source_index"]]
        messages = task.render_messages(source)
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        require(len(ids) <= model["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**r, "item_id": r["family_id"], "question": source["question"],
            "messages": messages, "input_ids": ids, "prompt_sha256": digest(ids)})
        references.append({"family_id": r["family_id"], "role": r["role"],
            "reference": task.reference_check(source), "source_sha256": digest(source)})
    with np.load(oldroot/"diagnostics.npz", allow_pickle=False) as z:
        candidate_mean = z["tail32_mean"].copy()
    old_path = Path(pc["evaluation"]["old_direction"])
    old = torch.load(old_path, map_location="cpu", weights_only=True)["vectors"][model["layer"]]
    if hasattr(old, "detach"):
        old = old.detach().float().numpy()
    vectors = make_vectors(candidate_mean, old, c)
    require(vectors["v_C"].shape == (model["hidden_size"],), "Candidate coordinates differ")
    paths = {}
    for name, v in vectors.items():
        p = root/"directions"/(name+".npz")
        save_npz(p, direction=v)
        paths[name] = str(p)
    write_rows(root/"data/inputs.jsonl", public, frozen=True)
    write_rows(root/"data/references.jsonl", references, frozen=True)
    immutable(root/"data/exclusions.json", audit)
    summary = {"replication_questions": c["replication_questions"], "causal_questions": c["test_questions"],
        "historical_input_files": len(audit), "excluded_questions": len(excluded), "available": available,
        "role_overlap": 0, "max_prompt_tokens": max(len(p["input_ids"]) for p in public),
        "candidate_frozen_before_new_generation": True, "model_calls": 0}
    immutable(root/"data/summary.json", summary)
    artifacts = [root/"data/inputs.jsonl", root/"data/references.jsonl", root/"data/exclusions.json",
        root/"data/summary.json", Path(c["parent_config"]), Path(c["candidate_config"]),
        oldroot/"report_manifest.json", oldroot/"verification.json", oldroot/"diagnostics.npz", old_path,
        Path(dc["path"]), Path(dc["source_hashes"]), *map(Path, paths.values())]
    artifacts += [Path(p) for p in read(dc["source_hashes"])]
    for name, expected in read(dc["source_hashes"]).items():
        require(sha(name) == expected, "Native dataset artifact changed")
    immutable(root/"data/manifest.json", {"config_sha256": sha(config), "code_sha256": identity(),
        "model": model, "model_inventory": parent.model_inventory(model["snapshot"]), "versions": parent.versions(),
        "generation": pc["generation"], "dataset": dc, "vectors": paths,
        "artifacts": {str(p): sha(p) for p in artifacts}, "candidate_source_mean_sha256": digest(candidate_mean.tolist()),
        "source_direction_frozen": True})
    write(root/"status.json", {"status": "PREPARED", "summary": summary})
    return summary


def authenticate(config=CONFIG):
    c, root = configuration(config)
    m = read(root/"data/manifest.json")
    require(m["config_sha256"] == sha(config) and m["code_sha256"] == identity(), "Frozen method changed")
    require(m["versions"] == parent.versions() and m["model_inventory"] == parent.model_inventory(m["model"]["snapshot"]), "Runtime/model identity changed")
    for name, expected in m["artifacts"].items():
        require(sha(name) == expected, "Frozen input/vector changed: "+name)
    for entry in read(root/"data/exclusions.json"):
        if entry["matched_questions"]:
            require(sha(entry["path"]) == entry["sha256"], "Historical exclusion source changed")
    items = {r["family_id"]: r for r in rows(root/"data/inputs.jsonl")}
    gold = {r["family_id"]: r for r in rows(root/"data/references.jsonl")}
    require(len(items) == len(gold) == c["replication_questions"]+c["test_questions"], "Question counts differ")
    return c, root, m, items, gold


def build_requests(c, m, items, stage, gate=None):
    require(stage in {"replication", "causal"}, "Unknown stage")
    if stage == "causal":
        require(gate is not None and gate["passed"], "Causal generation requires passing replication")
    result = []
    for item in sorted(items.values(), key=lambda r: r["family_id"]):
        if item["role"] != stage:
            continue
        fid = item["family_id"]
        if stage == "replication":
            cells = [("baseline", sample) for sample in range(c["replication_samples"])]
        else:
            cells = [(a, None) for a in ["baseline", "v_C", "reverse", "negative_v_nat",
                     *[f"random_{s}" for s in c["random_seeds"]]]]
            cells += [(a, s) for s in c["sample_seeds"] for a in ("baseline", "v_C")]
        group = []
        for arm, sample in cells:
            seed = int(digest([c["seed"], stage, fid, sample])[:8], 16)
            req = {"stage": stage, "family_id": fid, "item_id": fid, "arm": arm, "sample": sample,
                "regime": "greedy" if sample is None else "sample", "seed": seed,
                "prompt_sha256": item["prompt_sha256"], "direction": None if arm == "baseline" else m["vectors"][arm],
                "alpha": 0. if arm == "baseline" else c["alpha"]}
            group.append({**req, "request_id": digest(req)[:24]})
        result.extend(sorted(group, key=lambda r: digest([c["seed"], "arm_order", r["request_id"]])))
    require(len({r["request_id"] for r in result}) == len(result), "Duplicate requests")
    return result


def check_seal(root, stage):
    seal = read(root/"reports"/(stage+".completed.json"))
    for name, h in seal["artifacts"].items():
        require(sha(name) == h, "Completed stage artifact changed")
    return seal


def stage_inventory(config, stage, create=False):
    c, root, m, items, gold = authenticate(config)
    gate = None
    if stage == "causal":
        check_seal(root, "replication")
        gate = read(root/"reports/replication.json")
    reqs = build_requests(c, m, items, stage, gate)
    expected = (c["replication_questions"]*c["replication_samples"] if stage == "replication" else
                c["test_questions"]*(4+len(c["random_seeds"])+2*len(c["sample_seeds"])))
    require(len(reqs) == expected, "Stage request budget/count mismatch")
    request_path = root/"requests"/(stage+".json")
    manifest_path = root/"requests"/(stage+".manifest.json")
    dependencies = {str(root/"data/manifest.json"): sha(root/"data/manifest.json")}
    if stage == "causal":
        dependencies[str(root/"reports/replication.completed.json")] = sha(root/"reports/replication.completed.json")
    sm = {"stage": stage, "requests_sha256": digest(reqs), "dependencies": dependencies,
          "config_sha256": sha(config), "code_sha256": identity(), "requests": len(reqs)}
    if create:
        immutable(request_path, reqs)
        immutable(manifest_path, sm)
    else:
        require(read(request_path) == reqs and read(manifest_path) == sm, "Request inventory changed")
    return c, root, m, items, gold, reqs, sm


def record(root, req, sm, item, gold):
    rid, stage = req["request_id"], req["stage"]
    path = root/"records"/stage/(rid+".json")
    if not path.exists():
        return None
    r = read(path)
    require(r["request"] == req and r["stage_sha256"] == digest(sm), "Response identity mismatch")
    a = read(root/"attempts"/stage/(rid+".json"))
    require(a["request_sha256"] == digest(req) and a["stage_sha256"] == digest(sm), "Attempt identity mismatch")
    require(r["parsed"] == task.parse_answer(r["response"], r["stop_reason"]), "Parser changed")
    require(r["label"] == task.outcome_label(r["parsed"], gold["reference"]["answer"]), "Numeric outcome changed")
    require(digest(r["response"]) == r["response_sha256"] and len(r["tokens"]) == r["generated_tokens"], "Response text/count mismatch")
    require(req["prompt_sha256"] == item["prompt_sha256"] == digest(item["input_ids"]), "Prompt identity mismatch")
    if r["features_path"]:
        require(sha(r["features_path"]) == r["features_sha256"], "Captured feature changed")
    return r


def worker(config, stage, shard, shards, gpu):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    c, root, m, items, gold, reqs, sm = stage_inventory(config, stage)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and c["gpus"][shard] == gpu
        and shards == len(c["gpus"]), "Device/shard mismatch")
    torch.set_num_threads(c["threads"])
    require(torch.cuda.device_count() == 1, "One GPU per worker required")
    fids = sorted({r["family_id"] for r in reqs})
    selected_ids = set(fids[shard::shards])
    selected = [r for r in reqs if r["family_id"] in selected_ids]
    model_spec = m["model"]
    tok = AutoTokenizer.from_pretrained(model_spec["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_spec["snapshot"], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation=model_spec["attention"]).to("cuda").eval()
    require(model.config.hidden_size == model_spec["hidden_size"], "Model dimension differs")
    eos = model.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    vectors = {}
    for name, path in m["vectors"].items():
        with np.load(path, allow_pickle=False) as z:
            v = z["direction"].copy()
        require(v.shape == (model_spec["hidden_size"],) and abs(np.linalg.norm(v)-1) < 1e-5, "Invalid frozen direction")
        vectors[path] = torch.from_numpy(v).to("cuda")
    started = time.monotonic()
    for i, req in enumerate(selected):
        require(time.monotonic()-started < c["maximum_seconds"], "Worker time limit")
        rid, fid = req["request_id"], req["family_id"]
        attempt = root/"attempts"/stage/(rid+".json")
        require(not attempt.exists(), "Interrupted/completed attempt cannot be retried")
        capture = model_spec["max_new_tokens"] if stage == "replication" else 0
        controller = ResidualController(capture, vectors.get(req["direction"]), req["alpha"])
        ids = torch.tensor([items[fid]["input_ids"]], device="cuda")
        set_seed(req["seed"])
        sampling = req["regime"] == "sample"
        kwargs = dict(max_new_tokens=model_spec["max_new_tokens"], do_sample=sampling,
            temperature=m["generation"]["temperature"] if sampling else 1.,
            top_p=m["generation"]["top_p"] if sampling else 1., top_k=0,
            repetition_penalty=1., num_beams=1, eos_token_id=eos, pad_token_id=tok.eos_token_id, use_cache=True)
        immutable(attempt, {"request_sha256": digest(req), "stage_sha256": digest(sm),
                           "pid": os.getpid(), "gpu": gpu, "started_unix": time.time()})
        handle = model.model.layers[model_spec["layer"]].register_forward_hook(controller)
        torch.cuda.synchronize()
        begin = time.monotonic()
        try:
            with torch.inference_mode():
                out = model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
            torch.cuda.synchronize()
        finally:
            handle.remove()
        seconds = time.monotonic()-begin
        tokens = out[0, ids.shape[1]:].tolist()
        response = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        stop = "eos" if tokens and tokens[-1] in eos else "length_cap"
        parsed = task.parse_answer(response, stop)
        feature, feature_hash, count, bounds = None, None, 0, None
        if stage == "replication":
            states = np.stack(controller.states) if controller.states else np.empty((0, model_spec["hidden_size"]), np.float16)
            require(len(states) == len(tokens)-1, "Captured consumed-state count differs")
            count = prefinal_state_count(tok, tokens, parsed["final_start"], len(states))
            bounds = {"start": max(0, count-c["window"]), "stop": count}
            feature = str(root/"features"/stage/(rid+".npz"))
            tail = states[bounds["start"]:count] if count >= c["window"] else states[:0]
            save_npz(feature, early=states[:32], tail=tail, prompt=controller.prompt_feature)
            feature_hash = sha(feature)
        result = {"request": req, "stage_sha256": digest(sm), "response": response,
            "response_sha256": digest(response), "tokens": tokens, "generated_tokens": len(tokens),
            "stop_reason": stop, "cap_contact": len(tokens) >= model_spec["max_new_tokens"],
            "parsed": parsed, "label": task.outcome_label(parsed, gold[fid]["reference"]["answer"]),
            "seconds": seconds, "features_path": feature, "features_sha256": feature_hash,
            "prefinal_states": count, "tail_bounds": bounds, "intervened_calls": controller.intervened_calls}
        immutable(root/"records"/stage/(rid+".json"), result)
        progress = {"stage": stage, "gpu": gpu, "pid": os.getpid(), "completed": i+1,
            "expected": len(selected), "seconds": time.monotonic()-started}
        write(root/"runtime"/(stage+f".worker{shard}.json"), progress)
        print(json.dumps(progress), flush=True)
    return progress


def collect(config, stage, deadline):
    c, root, m, items, gold, reqs, sm = stage_inventory(config, stage, create=True)
    require(not list((root/"attempts"/stage).glob("*.json")), "Automatic stage restart is forbidden")
    (root/"runtime").mkdir(exist_ok=True)
    children = []
    with ExitStack() as stack:
        for gpu in c["gpus"]:
            h = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock", "a"))
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        mem = {int(row.split(",")[0]): int(row.split(",")[1]) for row in gpu_text.splitlines()}
        require(all(mem.get(g,999999) < c["idle_memory_mib"] for g in c["gpus"]), "Authorized GPU occupied")
        try:
            for shard, gpu in enumerate(c["gpus"]):
                out = stack.enter_context((root/"runtime"/(stage+f".worker{shard}.log")).open("a"))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
                children.append(subprocess.Popen([sys.executable, "scripts/run_gsm8k_confirmation.py", "worker",
                    "--config", str(config), "--stage", stage, "--shard", str(shard),
                    "--shards", str(len(c["gpus"])), "--gpu", str(gpu)], env=env, stdout=out, stderr=subprocess.STDOUT))
            immutable(root/"runtime"/(stage+".launch.json"), {"controller_pid": os.getpid(), "pids": [p.pid for p in children], "gpus": c["gpus"], "requests": len(reqs), "started_unix": time.time()})
            write(root/"status.json", {"status": "RUNNING", "stage": stage, "expected": len(reqs)})
            while any(p.poll() is None for p in children):
                require(time.monotonic() < deadline, "Controller deadline exceeded")
                require(all(p.poll() in (None,0) for p in children), "Subject worker failed; inspect its log")
                require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) <= c["maximum_artifact_bytes"], "Artifact budget exceeded")
                time.sleep(5)
            require(all(p.returncode == 0 for p in children), "Subject worker failed")
        finally:
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for p in children:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()


def stage_records(config, stage):
    from transformers import AutoTokenizer
    c, root, m, items, gold, reqs, sm = stage_inventory(config, stage)
    expected = {q["request_id"] for q in reqs}
    for folder, suffix in (("records", ".json"), ("attempts", ".json")):
        require({p.stem for p in (root/folder/stage).glob('*'+suffix)} == expected, "Incomplete/extra stage records")
    if stage == "replication":
        require({p.stem for p in (root/"features"/stage).glob('*.npz')} == expected, "Feature inventory differs")
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    eos = read(Path(m["model"]["snapshot"])/"generation_config.json")["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else eos
    result = []
    for q in reqs:
        r = record(root, q, sm, items[q["family_id"]], gold[q["family_id"]])
        require(r is not None, "Incomplete request")
        require(tok.decode(r["tokens"], skip_special_tokens=True, clean_up_tokenization_spaces=False) == r["response"], "Token/text replay differs")
        require(r["stop_reason"] == ("eos" if r["tokens"][-1] in eos else "length_cap"), "Stop cause changed")
        require(0 < len(r["tokens"]) <= m["model"]["max_new_tokens"], "Generation cap exceeded")
        require(r["cap_contact"] == (len(r["tokens"]) == m["model"]["max_new_tokens"]), "Cap indicator differs")
        require(r["intervened_calls"] == (len(r["tokens"])-1 if q["alpha"] else 0), "Intervention mask differs")
        require(np.isfinite(r["seconds"]) and r["seconds"] > 0, "Invalid latency")
        if stage == "replication":
            count = prefinal_state_count(tok, r["tokens"], r["parsed"]["final_start"], len(r["tokens"])-1)
            require(count == r["prefinal_states"] and r["tail_bounds"] == {"start":max(0,count-32),"stop":count}, "Tail position mismatch")
            with np.load(r["features_path"], allow_pickle=False) as z:
                require(z["early"].shape == (min(32,len(r["tokens"])-1),m["model"]["hidden_size"]), "Early shape mismatch")
                require(z["tail"].shape == (32 if count >=32 else 0,m["model"]["hidden_size"]), "Tail shape mismatch")
                require(z["early"].dtype == z["tail"].dtype == np.float16 and all(np.isfinite(z[k]).all() for k in z.files), "Invalid feature dtype/value")
        else:
            require(r["features_path"] is None and r["features_sha256"] is None, "Unexpected causal-state selection")
        result.append(r)
    return c, root, m, result


def cohort_summary(records):
    labels = Counter(r["label"] for r in records)
    n = len(records)
    return {"records": n, "labels": {k: labels[k] for k in LABELS},
        "label_coverage": 1-labels["UNRESOLVED"]/n,
        "verified_accuracy": labels[diag.CORRECT]/n,
        "mean_generated_tokens": float(np.mean([r["generated_tokens"] for r in records])),
        "generated_tokens": sum(r["generated_tokens"] for r in records),
        "mean_seconds": float(np.mean([r["seconds"] for r in records])),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "cap_contact": sum(r["cap_contact"] for r in records)}


def replication_screen(c, summary, tail, alignment, null):
    return {"coverage": summary["label_coverage"] >= c["minimum_label_coverage"],
        "support": tail["families"] >= c["minimum_families"],
        "candidate_alignment": alignment is not None and alignment >= c["minimum_candidate_cosine"],
        "median_split": tail.get("balanced_split_cosines",{}).get("median", -1) >= c["stability_reference"],
        "original_split": tail.get("original_seed_cosine") is not None and tail["original_seed_cosine"] >= c["stability_reference"],
        "permutation": null is not None and null["p_upper"] <= c["permutation_p_limit"]}


def replication_report(c, m, records):
    groups, feats = defaultdict(list), {"early32":{}, "tail32":{}}
    excluded = Counter()
    for r in records:
        reason = ("noncommitted" if r["label"] not in {diag.CORRECT, diag.WRONG} else
            "cap_or_incomplete" if r["cap_contact"] or r["stop_reason"] != "eos" else
            "short_prefinal" if r["prefinal_states"] <32 else None)
        if reason:
            excluded[reason] += 1
            continue
        groups[r["request"]["family_id"]].append(r)
        with np.load(r["features_path"], allow_pickle=False) as z:
            for name, key in (("early32","early"),("tail32","tail")):
                feats[name][r["request"]["request_id"]] = z[key].astype(np.float32).mean(0)
    groups = {fid:g for fid,g in groups.items() if {r["label"] for r in g} == {diag.CORRECT,diag.WRONG}}
    summary = cohort_summary(records)
    report = {"stage":"replication", "cohort":summary, "contrast_exclusions":dict(excluded),
              "variants":{}, "permutation":{}, "trace_halves":{}, "frozen_candidate_refitted":False}
    arrays = {}
    for name in ("early32","tail32"):
        ids, d = diag.grouped_contrast(groups, feats[name], 32)
        rep, splits = diag.geometry(ids, d, c, c["seed"])
        null, nulls = diag.null_diagnostic(groups, feats[name], ids, d, c) if ids else (None,np.empty(0))
        report["variants"][name],report["permutation"][name] = rep,null
        report["trace_halves"][name] = diag.within_family_halves(groups,feats[name],c)
        arrays[name+"_differences"],arrays[name+"_splits"],arrays[name+"_null"] = d,splits,nulls
    with np.load(m["vectors"]["v_C"],allow_pickle=False) as z:
        frozen = z["direction"].copy()
    d = arrays["tail32_differences"]
    alignment = diag.cosine(frozen,d.mean(0)) if len(d) else None
    report["cosine_to_frozen_candidate"] = alignment
    report["screen"] = replication_screen(c,summary,report["variants"]["tail32"],alignment,report["permutation"]["tail32"])
    report["passed"] = all(report["screen"].values())
    return report, arrays


def paired_statistics(baseline, treated, c):
    """One row per question; all seeds for a question stay together in bootstrap."""
    require(set(baseline) == set(treated) and baseline, "Incomplete paired cohort")
    ids = sorted(baseline)
    metrics, transitions, repairs, harms, losses = [],Counter(),0,0,0
    for fid in ids:
        b,t = baseline[fid],treated[fid]
        require(len(b) == len(t) and len(b) > 0, "Seed counts differ")
        require([r["request"]["sample"] for r in b] == [r["request"]["sample"] for r in t], "Paired seeds differ")
        values=[]
        for br,tr in zip(b,t):
            bc,tc = br["label"] == diag.CORRECT,tr["label"] == diag.CORRECT
            bu,tu = br["label"] == "UNRESOLVED",tr["label"] == "UNRESOLVED"
            values.append([float(bc),float(tc),float(bu),float(tu),br["generated_tokens"],tr["generated_tokens"],br["seconds"],tr["seconds"]])
            transitions[br["label"]+" -> "+tr["label"]]+=1
            repairs += br["label"] == diag.WRONG and tc
            harms += bc and tr["label"] == diag.WRONG
            losses += bc and not tc
        metrics.append(np.mean(values,axis=0))
    a=np.asarray(metrics); b,t,bu,tu,bt,tt,bs,ts = a.T
    idx=np.random.default_rng(c["seed"]).integers(0,len(ids),(c["bootstrap_resamples"],len(ids)))
    deltas=(t-b)[idx].mean(1)
    ratios=tt[idx].mean(1)/bt[idx].mean(1)
    latency=ts[idx].mean(1)/bs[idx].mean(1)
    acc_ci=np.quantile(deltas,[.025,.975]).tolist();tok_ci=np.quantile(ratios,[.025,.975]).tolist()
    bounds=[float(np.mean(t-b-bu)),float(np.mean(t+tu-b))]
    return {"questions":len(ids),"paired_responses":sum(len(v) for v in baseline.values()),
        "baseline_verified_accuracy":float(b.mean()),"treated_verified_accuracy":float(t.mean()),
        "accuracy_delta":float((t-b).mean()),"accuracy_delta_bootstrap95":acc_ci,
        "mean_baseline_tokens":float(bt.mean()),"mean_treated_tokens":float(tt.mean()),
        "token_ratio":float(tt.mean()/bt.mean()),"token_ratio_bootstrap95":tok_ci,
        "mean_baseline_seconds":float(bs.mean()),"mean_treated_seconds":float(ts.mean()),
        "latency_ratio":float(ts.mean()/bs.mean()),"latency_ratio_bootstrap95":np.quantile(latency,[.025,.975]).tolist(),
        "true_accuracy_delta_bounds":bounds,"transitions":dict(transitions),
        "verified_repairs":int(repairs),"verified_harms":int(harms),"losses_of_verified_correct":int(losses),
        "joint_verified_benefit":bool(acc_ci[0]>0 and tok_ci[1]<1),
        "joint_benefit_with_unresolved_robustness":bool(acc_ci[0]>0 and tok_ci[1]<1 and bounds[0]>0)}


def causal_report(c, records):
    cells=defaultdict(lambda:defaultdict(list))
    for r in records:
        q=r["request"]
        cells[(q["regime"],q["sample"],q["arm"])][q["family_id"]].append(r)
    comparisons={}
    for (regime,sample,arm), group in sorted(cells.items(),key=str):
        if arm != "baseline":
            comparisons[f"{regime}:{sample}:{arm}"]=paired_statistics(cells[(regime,sample,"baseline")],group,c)
    agg={a:defaultdict(list) for a in ("baseline","v_C")}
    for a in agg:
        for sample in c["sample_seeds"]:
            for fid,rs in cells[("sample",sample,a)].items():
                agg[a][fid].extend(rs)
    comparisons["sample:combined:v_C"]=paired_statistics(agg["baseline"],agg["v_C"],c)
    arm_summary={f"{k[0]}:{k[1]}:{k[2]}":cohort_summary([r for rs in v.values() for r in rs]) for k,v in cells.items()}
    primary=comparisons["greedy:None:v_C"]
    return {"stage":"causal","cohort":cohort_summary(records),"arms":arm_summary,"comparisons":comparisons,
        "primary":"greedy:None:v_C","prediction_met":primary["accuracy_delta"]>=.03 and primary["token_ratio"]<=.95,
        "joint_verified_benefit":primary["joint_verified_benefit"],
        "joint_benefit_with_unresolved_robustness":primary["joint_benefit_with_unresolved_robustness"],
        "claims":{"process_grounding_tested":False,"insufficient_evidence_tested":False,"conditional_gate_fitted":False}}


def process_stage(config, stage, verify=False):
    c,root,m,records=stage_records(config,stage)
    if stage == "replication":
        report,arrays=replication_report(c,m,records)
    else:
        report,arrays=causal_report(c,records),None
    path=root/"reports"/(stage+".json")
    arraypath=root/"reports"/(stage+".npz")
    if verify:
        check_seal(root,stage)
        require(read(path) == report,"Stage report replay differs")
        if arrays is not None:
            with np.load(arraypath,allow_pickle=False) as z:
                require(set(z.files)==set(arrays),"Array fields differ")
                for k,v in arrays.items():
                    require(np.array_equal(z[k],v,equal_nan=True),"Array replay differs: "+k)
    else:
        immutable(path,report)
        if arrays is not None:
            save_npz(arraypath,**arrays)
        paths=[path,root/"requests"/(stage+".json"),root/"requests"/(stage+".manifest.json")]
        if arrays is not None: paths.append(arraypath)
        for r in records:
            rid=r["request"]["request_id"]
            paths += [root/"records"/stage/(rid+".json"),root/"attempts"/stage/(rid+".json")]
            if r["features_path"]:paths.append(Path(r["features_path"]))
        immutable(root/"reports"/(stage+".completed.json"),{"artifacts":{str(p):sha(p) for p in paths},"records":len(records)})
    return report


def verify(config=CONFIG):
    c,root,m,items,gold=authenticate(config)
    raw=read(m["dataset"]["path"])
    require(raw==parent.source_rows(m["dataset"]),"Native source replay differs")
    excluded={k for a in read(root/"data/exclusions.json") for k in a["matched_questions"]}
    selected,_=select_questions(raw,excluded,c)
    require({r["family_id"] for r in selected}==set(items),"Independent selection replay differs")
    for x in selected:
        fid=x["family_id"];source=raw[x["source_index"]]
        require(items[fid]["role"]==x["role"] and items[fid]["messages"]==task.render_messages(source),"Input role/prompt replay differs")
        require(items[fid]["source_index"]==x["source_index"] and items[fid]["question"]==source["question"],"Source/question identity differs")
        require(gold[fid]["reference"]==task.reference_check(source) and gold[fid]["source_sha256"]==digest(source),"Reference replay differs")
    completed={}
    for stage in ("replication","causal"):
        if (root/"reports"/(stage+".completed.json")).exists():
            r=process_stage(config,stage,verify=True)
            completed[stage]=r["cohort"]["records"]
    if "causal" in completed:
        require(read(root/"reports/replication.json")["passed"],"Causal run without passing replication")
    else:
        require(not list((root/"records/causal").glob('*.json')) and not list((root/"attempts/causal").glob('*.json')),"Unsealed causal attempts")
    total=sum(completed.values())
    require(total<=c["maximum_requests"],"Request budget exceeded")
    tokens=sum(read(root/"reports"/(s+".json"))["cohort"]["generated_tokens"] for s in completed)
    require(tokens<=c["maximum_generated_tokens"],"Token budget exceeded")
    result={"verified":True,"stages":completed,"generated_tokens":tokens,"model_calls":0,"frozen_direction_unchanged":True}
    write(root/"reports/verification.json",result)
    return result


def run(config=CONFIG):
    c,root,m,items,gold=authenticate(config)
    (root/"runtime").mkdir(exist_ok=True)
    started=time.monotonic(); deadline=started+c["maximum_seconds"]
    with (root/"runtime/run.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/"runtime/started.json").exists(),"Automatic controller restart forbidden")
        immutable(root/"runtime/started.json",{"pid":os.getpid(),"started_unix":time.time(),"config_sha256":sha(config)})
        try:
            collect(config,"replication",deadline)
            rep=process_stage(config,"replication")
            process_stage(config,"replication",verify=True)
            if rep["passed"]:
                require(time.monotonic()<deadline,"Deadline before causal stage")
                collect(config,"causal",deadline)
                result=process_stage(config,"causal")
                status={"status":"COMPLETE","stage":"causal","joint_verified_benefit":result["joint_verified_benefit"]}
            else:
                status={"status":"REPLICATION_NO_GO","stage":"replication","screen":rep["screen"]}
            verified=verify(config)
            status.update({"verified":verified["verified"],"seconds":time.monotonic()-started})
            write(root/"status.json",status)
            immutable(root/"runtime/completion.json",{"status":status,"verification":verified})
            return status
        except BaseException as error:
            write(root/"status.json",{"status":"BLOCKED","error":str(error),"seconds":time.monotonic()-started})
            raise


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["prepare","run","worker","verify"])
    p.add_argument("--config",default=CONFIG);p.add_argument("--stage",choices=["replication","causal"])
    p.add_argument("--shard",type=int);p.add_argument("--shards",type=int);p.add_argument("--gpu",type=int)
    args=p.parse_args()
    def deadline(*_): raise TimeoutError("Cycle 27 command deadline")
    signal.signal(signal.SIGALRM,deadline);signal.alarm(configuration(args.config)[0]["maximum_seconds"])
    if args.command=="worker":result=worker(args.config,args.stage,args.shard,args.shards,args.gpu)
    else:result=globals()[args.command](args.config)
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)


if __name__ == "__main__": main()
