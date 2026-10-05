"""Frozen request execution. The prefill is observed, never steered."""
from __future__ import annotations

from contextlib import ExitStack
import fcntl
import io
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .contracts import *
from .data import load_items


def save_npz(path, **arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    atomic_bytes(path, buf.getvalue())


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    require(x.ndim == 1 and np.isfinite(x).all(), "Invalid direction")
    norm = float(np.linalg.norm(x))
    require(norm > 1e-8, "Degenerate direction")
    return x / norm


def gate_score(feature, gate):
    z = ((feature.astype(np.float64) - gate["mean"]) / gate["scale"]) @ gate["coef"] + gate["intercept"]
    return float(1 / (1 + np.exp(-np.clip(z, -50, 50))))


class ResidualController:
    """One request, batch size one. Captures unmodified states at layer output.

    Call 0 is the full prefill. Calls 1.. consume generated tokens 0..; thus
    the first predicted token cannot be affected by this generated-only mask.
    """
    def __init__(self, capture_tokens, direction=None, alpha=0., gate=None, forced_gate=None):
        self.capture_tokens, self.direction, self.alpha = capture_tokens, direction, alpha
        self.gate, self.forced_gate = gate, forced_gate
        self.calls, self.states = 0, []
        self.prompt_feature = None
        self.active, self.score = True, None
        self.intervened_calls = 0

    def __call__(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        require(h.ndim == 3 and h.shape[0] == 1, "Controller requires batch size one")
        if self.calls == 0:
            self.prompt_feature = h[0, -1].detach().float().cpu().numpy()
            if self.gate is not None:
                self.score = gate_score(self.prompt_feature, self.gate)
                self.active = self.score >= float(self.gate["threshold"])
            if self.forced_gate is not None:
                self.active = bool(self.forced_gate)
        else:
            require(h.shape[1] == 1, "Generated-only steering requires cached single-token decode")
            if len(self.states) < self.capture_tokens:
                self.states.append(h[0, 0].detach().half().cpu().numpy())
            if self.active and self.alpha != 0:
                require(self.direction is not None, "Nonzero intervention without direction")
                h = h + self.alpha * self.direction.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
                self.intervened_calls += 1
                output = (h, *output[1:]) if isinstance(output, tuple) else h
        self.calls += 1
        return output


def request_manifest(config_path, stage, requests):
    c, root = load_config(config_path)
    require(requests, f"Empty request stage {stage}")
    require(all(r["stage"] == stage for r in requests), "Stage mismatch")
    unique(requests, "request_id")
    path = root / f"requests/{stage}.jsonl"
    write_rows(path, sorted(requests, key=lambda r: r["request_id"]), frozen=True)
    artifacts = {str(path): sha(path), str(root / "data/manifest.json"): sha(root / "data/manifest.json")}
    for r in requests:
        for field in ("direction", "gate"):
            p = r.get(field)
            if isinstance(p, str):
                artifacts[p] = sha(p)
    manifest = {"stage": stage, "config_sha256": sha(config_path), "code_sha256": source_identity(),
                "artifacts": artifacts, "requests": len(requests),
                "maximum_generated_tokens": len(requests) * c["model"]["max_new_tokens"]}
    immutable(root / f"requests/{stage}.manifest.json", manifest)
    return manifest


def completed_record(root, request):
    path = root / f"records/{request['stage']}/{request['request_id']}.json"
    if not path.exists():
        return None
    r = read(path)
    require(r["request"] == request, "Cached request differs")
    require(r["response_sha256"] == digest(r["response"]), "Response changed")
    require(sha(r["features_path"]) == r["features_sha256"], "Captured features changed")
    return r


def records_for_stage(config_path, stage, complete=True):
    c, root = load_config(config_path)
    manifest = authenticate_manifest(root / f"requests/{stage}.manifest.json", config_path)
    records = []
    for request in rows(root / f"requests/{stage}.jsonl"):
        record = completed_record(root, request)
        require(record is not None or not complete, f"Incomplete stage {stage}: {request['request_id']}")
        if record is not None:
            require(record["stage_manifest_sha256"] == digest(manifest), "Record stage identity changed")
            records.append(record)
    return records


def prefinal_state_count(tok, tokens, final_start, captured):
    if final_start is None:
        return 0
    # A state's token must end before the final-answer field begins.
    count = 0
    for k in range(min(len(tokens), captured)):
        end = len(tok.decode(tokens[:k + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False))
        if end <= final_start:
            count += 1
        else:
            break
    return count


def worker(config_path, stage, shard, shards):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    c, root, items = load_items(config_path)
    manifest = authenticate_manifest(root / f"requests/{stage}.manifest.json", config_path)
    requests = sorted(rows(root / f"requests/{stage}.jsonl"), key=lambda r: r["request_id"])[shard::shards]
    pending = [r for r in requests if completed_record(root, r) is None]
    if not pending:
        return
    torch.set_num_threads(c["runtime"]["torch_threads"])
    require(torch.cuda.is_available(), "A CUDA device is required for subject generation")
    start_worker = time.monotonic()
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(c["model"]["snapshot"], local_files_only=True,
              torch_dtype=torch.float16, attn_implementation=c["model"]["attention_implementation"]).to("cuda").eval()
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    require(c["model"]["max_prompt_tokens"] + c["model"]["max_new_tokens"] <= model.config.max_position_embeddings,
            "Context plus generation cap exceeds model capacity")
    require(model.config.hidden_size == c["model"]["hidden_size"], "Hidden size mismatch")
    vectors, gates = {}, {}
    for index, req in enumerate(pending):
        require(time.monotonic() - start_worker < c["runtime"]["worker_timeout_seconds"], "Worker time budget exhausted")
        item = items[req["item_id"]]
        require(req["prompt_sha256"] == digest(item["input_ids"]), "Prompt token identity differs")
        direction = None
        if req["direction"]:
            path = req["direction"]
            if path not in vectors:
                with np.load(path, allow_pickle=False) as f:
                    vec = f["direction"].astype(np.float32)
                require(vec.shape == (model.config.hidden_size,), "Direction shape mismatch")
                require(abs(np.linalg.norm(vec) - 1) < 1e-5, "Direction is not unit normalized")
                vectors[path] = torch.from_numpy(vec).cuda()
            direction = vectors[path]
        gate = None
        if isinstance(req["gate"], str):
            if req["gate"] not in gates:
                with np.load(req["gate"], allow_pickle=False) as f:
                    gates[req["gate"]] = {k: f[k] for k in f.files}
            gate = gates[req["gate"]]
        forced = req["gate"] if isinstance(req["gate"], bool) else None
        control = ResidualController(c["generation"]["capture_tokens"], direction, req["alpha"], gate, forced)
        set_seed(req["seed"])
        ids = torch.tensor([item["input_ids"]], device="cuda")
        kwargs = {"max_new_tokens": c["model"]["max_new_tokens"], "do_sample": req["regime"] == "sample",
                  "pad_token_id": tok.eos_token_id, "eos_token_id": eos_ids, "use_cache": True}
        if kwargs["do_sample"]:
            kwargs.update(temperature=c["generation"]["temperature"], top_p=c["generation"]["top_p"])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        handle = model.model.layers[c["model"]["layer"]].register_forward_hook(control)
        try:
            with torch.inference_mode():
                out = model.generate(ids, attention_mask=torch.ones_like(ids), **kwargs)
            torch.cuda.synchronize()
        finally:
            handle.remove()
        seconds = time.monotonic() - start
        tokens = out[0, ids.shape[1]:].tolist()
        response = tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        parsed = parse_final(response, c["measurement"]["final_prefix"], c["measurement"]["insufficient_token"])
        features_path = root / f"features/{stage}/{req['request_id']}.npz"
        states = np.stack(control.states) if control.states else np.empty((0, model.config.hidden_size), dtype=np.float16)
        save_npz(features_path, prompt=control.prompt_feature, states=states)
        record = {"request": req, "response": response, "response_sha256": digest(response), "tokens": tokens,
                  "generated_tokens": len(tokens), "prompt_tokens": ids.shape[1], "seconds": seconds,
                  "stop_reason": "eos" if tokens and tokens[-1] in eos_ids else "length",
                  "cap_contact": len(tokens) >= c["model"]["max_new_tokens"],
                  "peak_memory_bytes": torch.cuda.max_memory_allocated(), "parsed": parsed,
                  "prefinal_states": prefinal_state_count(tok, tokens, parsed["final_start"], len(states)),
                  "captured_states": len(states), "intervened_calls": control.intervened_calls,
                  "gate_active": control.active, "gate_score": control.score,
                  "features_path": str(features_path), "features_sha256": sha(features_path),
                  "stage_manifest_sha256": digest(manifest), "torch_version": torch.__version__}
        record["candidate"] = candidate_label(record, item, c["measurement"])
        immutable(root / f"records/{stage}/{req['request_id']}.json", record)
        print(f"[{stage} worker {shard}] {index+1}/{len(pending)} {req['request_id']} tokens={len(tokens)} stop={record['stop_reason']}", flush=True)


def idle_gpus(c):
    p = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True)
    memory = {int(line.split(',')[0]): int(line.split(',')[1]) for line in p.stdout.splitlines()}
    return [i for i in c["runtime"]["gpu_candidates"] if i not in c["runtime"]["preserve_gpus"]
            and memory.get(i, 10**9) < c["runtime"]["idle_memory_mib"]]


def execute_stage(config_path, stage, requests, deadline=None):
    c, root = load_config(config_path)
    request_manifest(config_path, stage, requests)
    if all(completed_record(root, r) is not None for r in requests):
        return records_for_stage(config_path, stage)
    with ExitStack() as stack:
        lock_path = root / "run.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = stack.enter_context(lock_path.open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise GuardError("Another Cycle 20 launcher is running") from exc
        devices = []
        for device in idle_gpus(c):
            handle = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{device}.lock", "a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                devices.append(device)
            except BlockingIOError:
                pass
        require(devices, "No idle authorized GPU; occupied devices were left untouched")
        processes = []
        try:
            for shard, device in enumerate(devices):
                log_path = root / f"logs/{stage}.worker{shard}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context(log_path.open("a"))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TOKENIZERS_PARALLELISM="false")
                cmd = [sys.executable, "scripts/run_evidence_steering.py", "--config", str(config_path),
                       "worker", "--stage", stage, "--shard", str(shard), "--shards", str(len(devices))]
                processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
            write(root / f"logs/{stage}.launch.json", {"devices": devices, "pids": [p.pid for p in processes],
                  "requests": len(requests), "started_unix": time.time()})
            local_deadline = time.monotonic() + c["runtime"]["worker_timeout_seconds"]
            if deadline is not None:
                local_deadline = min(local_deadline, deadline)
            while any(p.poll() is None for p in processes):
                require(time.monotonic() < local_deadline, "Runtime budget exhausted")
                require(all(p.poll() in (None, 0) for p in processes), f"A {stage} worker failed; inspect worker logs")
                time.sleep(2)
            require(all(p.returncode == 0 for p in processes), f"A {stage} worker failed")
        finally:
            # Only terminate subprocesses created by this launcher.
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
    return records_for_stage(config_path, stage)
