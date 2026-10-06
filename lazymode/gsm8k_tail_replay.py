"""Cycle 26: exact cached replay, one terminal-field-aligned residual contrast.

No new sampled responses and no deployable direction export. Original Cycle 24
and 25 executable sources and artifacts remain immutable dependencies.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import fcntl
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from lazymode import gsm8k_diagnosis as diag
from lazymode import gsm8k_steering as parent
from lazymode.evidence_steering.contracts import require, read, write, immutable, sha, digest
from lazymode.evidence_steering.runtime import ResidualController, save_npz, prefinal_state_count

CONFIG = "configs/gsm8k_tail_replay_cycle26.json"
SOURCES = ["lazymode/gsm8k_tail_replay.py", "scripts/replay_gsm8k_tail.py",
           "tests/test_gsm8k_tail_replay.py"]


class SavedTokens:
    """Force each next token; RNG/scores cannot change the saved causal history."""
    def __init__(self, prompt_length, tokens):
        self.prompt_length, self.tokens = prompt_length, tokens

    def __call__(self, input_ids, scores):
        import torch
        index = input_ids.shape[1] - self.prompt_length
        require(input_ids.shape[0] == 1 and 0 <= index < len(self.tokens), "Forced replay index/batch")
        result = torch.full_like(scores, -float("inf"))
        result[0, self.tokens[index]] = 0
        return result


def replay(model, input_ids, tokens, layer, pad_token_id):
    """Same prefill/cached-decode path as parent; final predicted token unconsumed."""
    import torch
    from transformers import LogitsProcessorList
    controller = ResidualController(len(tokens) - 1, None, 0.)
    device = next(model.parameters()).device
    ids = torch.tensor([input_ids], device=device)
    hook = model.model.layers[layer].register_forward_hook(controller)
    try:
        with torch.inference_mode():
            out = model.generate(ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=len(tokens), do_sample=False, num_beams=1,
                temperature=1., top_p=1., top_k=0, repetition_penalty=1.,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=pad_token_id, use_cache=True,
                logits_processor=LogitsProcessorList([SavedTokens(len(input_ids), tokens)]))
    finally:
        hook.remove()
    actual = out[0, len(input_ids):].tolist()
    require(actual == tokens, "Forced output token identity mismatch")
    require(controller.calls == len(tokens) and len(controller.states) == len(tokens) - 1,
            "Consumed-state count mismatch")
    require(controller.intervened_calls == 0, "Unexpected steering")
    return np.stack(controller.states), controller.prompt_feature


def exact_array(actual, expected, name):
    require(actual.dtype == expected.dtype and actual.shape == expected.shape
            and np.isfinite(actual).all() and actual.tobytes() == expected.tobytes(),
            "Bit-exact replay mismatch: " + name)


def window_bounds(tok, record, width=32):
    # Decoded prefix length is the parent's convention. Exclude any token that
    # contains even one character of the terminal field, not only answer digits.
    require(record["parsed"]["final_start"] is not None, "No terminal-field boundary")
    count = prefinal_state_count(tok, record["tokens"], record["parsed"]["final_start"],
                                len(record["tokens"]) - 1)
    return {"prefinal_states": count, "tail_start": max(0, count - width),
            "tail_stop": count, "eligible": count >= width}


def configuration(config):
    c = read(config)
    require(c["cycle"] == 26 and c["window"] == 32 and c["replay_equality"] == "bit_exact"
            and c["retries"] == c["new_sampled_answers"] == 0, "Wrong replay scope")
    require(not set(c["gpus"]) & set(c["preserve_gpus"]), "Protected GPU requested")
    return c, Path(c["root"])


def provenance(config):
    c, _ = configuration(config)
    pc, dc = read(c["parent_config"]), read(c["diagnostic_config"])
    pr, dr = Path(pc["root"]), Path(dc["root"])
    paths = [config, c["parent_config"], c["diagnostic_config"],
             pr/"data/items.jsonl", pr/"data/manifest.json", pr/"reports/construct.completed.json",
             pr/"reports/fit.json", dr/"manifest.json", dr/"report.json", dr/"traces.csv"]
    return {"files": {str(p): sha(p) for p in paths},
            "code": {p: sha(p) for p in SOURCES}, "parent_code": parent.identity(),
            "diagnostic_code": {p: sha(p) for p in diag.SOURCES},
            "versions": parent.versions(), "model_inventory": parent.model_inventory(pc["model"]["snapshot"])}


def prepare(config=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(config)
    require(not root.exists() or not list(root.iterdir()), "Replay root is not empty")
    prov = provenance(config)
    dc = read(c["diagnostic_config"])
    dr = Path(dc["root"])
    diag.authenticate_report(dr, diag.provenance(c["diagnostic_config"]))
    pc, pr, items, records = parent.stage_records(c["parent_config"], "construct")
    parent.authenticate_completed(pr, "construct")
    require(len(records) == c["expected_parent_records"], "Parent count changed")
    mixed = set(read(dr/"report.json")["variants"]["early32"]["family_ids"])
    with (dr/"traces.csv").open(newline="") as f:
        eligible = {r["request_id"] for r in csv.DictReader(f)
                    if r["eligibility"] == "eligible" and r["family_id"] in mixed}
    selected = [r for r in records if r["request"]["request_id"] in eligible]
    require(len(selected) == len(eligible) == c["expected_replays"], "Replay support changed")
    require(len(mixed) == c["expected_families"], "Question support changed")
    tok = AutoTokenizer.from_pretrained(pc["model"]["snapshot"], local_files_only=True)
    eos = read(Path(pc["model"]["snapshot"])/"generation_config.json")["eos_token_id"]
    eos = [eos] if isinstance(eos, int) else eos
    entries = []
    for r in selected:
        req = r["request"]
        item = items[req["item_id"]]
        require(item["role"] == "construct" and r["label"] in {diag.CORRECT, diag.WRONG}, "Wrong data role/label")
        require(not r["cap_contact"] and r["stop_reason"] == "eos" and r["prefinal_states"] >= 8,
                "Ineligible saved trace")
        require(r["tokens"][-1] in eos and not set(r["tokens"][:-1]) & set(eos), "EOS mismatch")
        require(len(r["tokens"]) == r["generated_tokens"] <= pc["model"]["max_new_tokens"], "Token budget differs")
        require(digest(item["input_ids"]) == req["prompt_sha256"], "Prompt mismatch")
        require(tok.decode(r["tokens"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                == r["response"], "Saved text mismatch")
        source = pr / "records/construct" / (req["request_id"] + ".json")
        entries.append({"request_id": req["request_id"], "family_id": req["family_id"],
                        "source": str(source), "source_sha256": sha(source),
                        "input_ids": item["input_ids"], "prompt_sha256": req["prompt_sha256"],
                        "label": r["label"], "bounds": window_bounds(tok, r, c["window"]),
                        "tokens": len(r["tokens"]), "captured_states": r["captured_states"]})
    root.mkdir(parents=True, exist_ok=True)
    immutable(root/"data/entries.json", entries)
    manifest = {"provenance": prov, "entries_sha256": sha(root/"data/entries.json"),
                "model": pc["model"], "parent_seed": pc["seed"], "replays": len(entries),
                "families": len(mixed), "forced_completion_tokens": sum(e["tokens"] for e in entries),
                "consumed_completion_states": sum(e["tokens"] - 1 for e in entries),
                "prompt_tokens": sum(len(e["input_ids"]) for e in entries),
                "bound_eligible": sum(e["bounds"]["eligible"] for e in entries),
                "labels": dict(Counter(e["label"] for e in entries))}
    immutable(root/"data/manifest.json", manifest)
    write(root/"status.json", {"status": "PREPARED", "replays": len(entries), "new_answers": 0})
    return {k: v for k, v in manifest.items() if k not in {"provenance", "model"}}


def load(config=CONFIG):
    c, root = configuration(config)
    m = read(root/"data/manifest.json")
    require(m["provenance"] == provenance(config), "Frozen replay provenance changed")
    require(sha(root/"data/entries.json") == m["entries_sha256"], "Replay inventory changed")
    entries = read(root/"data/entries.json")
    require(len(entries) == c["expected_replays"] == len({e["request_id"] for e in entries}), "Replay inventory count")
    return c, root, m, entries


def source_record(entry):
    require(sha(entry["source"]) == entry["source_sha256"], "Original record changed")
    r = read(entry["source"])
    require(sha(r["features_path"]) == r["features_sha256"], "Original features changed")
    require(entry["label"] == r["label"] and entry["request_id"] == r["request"]["request_id"], "Original label/request changed")
    return r


def check_saved(root, m, entry):
    rid = entry["request_id"]
    path = root/"records"/(rid+".json")
    if not path.exists():
        return None
    r = read(path)
    require(r["entry_sha256"] == digest(entry) and r["manifest_sha256"] == digest(m), "Replay record identity changed")
    a = read(root/"attempts"/(rid+".json"))
    require(a["entry_sha256"] == digest(entry) and a["manifest_sha256"] == digest(m), "Attempt identity changed")
    require(sha(r["features_path"]) == r["features_sha256"], "Replay features changed")
    require(r["bounds"] == entry["bounds"] and r["tokens_sha256"] == digest(source_record(entry)["tokens"]), "Replay boundary/tokens changed")
    require(r["early_bit_exact"] and r["prompt_bit_exact"] and r["consumed_states"] == entry["tokens"]-1,
            "Replay check was not passed")
    return r


def worker(config, shard, shards, gpu):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    c, root, m, entries = load(config)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == str(gpu) and gpu in c["gpus"], "GPU isolation differs")
    require(shards == len(c["gpus"]) and 0 <= shard < shards and c["gpus"][shard] == gpu, "Shard assignment differs")
    require(torch.cuda.device_count() == 1, "One device per worker required")
    torch.set_num_threads(c["threads"])
    model_spec = m["model"]
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(model_spec["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_spec["snapshot"], local_files_only=True,
        torch_dtype=torch.float16, attn_implementation=model_spec["attention"]).to("cuda").eval()
    require(model.config.hidden_size == model_spec["hidden_size"], "Hidden dimension differs")
    selected = entries[shard::shards]
    for i, entry in enumerate(selected):
        require(time.monotonic()-started < c["maximum_seconds"], "Worker replay deadline")
        rid = entry["request_id"]
        require(not (root/"attempts"/(rid+".json")).exists(), "Replay attempt cannot be retried")
        original = source_record(entry)
        require(window_bounds(tok, original, c["window"]) == entry["bounds"], "Boundary replay mismatch")
        immutable(root/"attempts"/(rid+".json"), {"entry_sha256": digest(entry),
            "manifest_sha256": digest(m), "pid": os.getpid(), "gpu": gpu, "started_unix": time.time()})
        torch.cuda.synchronize()
        begin = time.monotonic()
        states, prompt = replay(model, entry["input_ids"], original["tokens"], model_spec["layer"], tok.eos_token_id)
        torch.cuda.synchronize()
        require(states.shape == (entry["tokens"]-1, model_spec["hidden_size"]) and np.isfinite(states).all(), "Invalid replay states")
        with np.load(original["features_path"], allow_pickle=False) as z:
            exact_array(states[:entry["captured_states"]], z["states"], "original early states")
            exact_array(prompt, z["prompt"], "original prompt")
        b = entry["bounds"]
        tail = states[b["tail_start"]:b["tail_stop"]] if b["eligible"] else states[:0]
        feature = root/"features"/(rid+".npz")
        save_npz(feature, early=states[:entry["captured_states"]], tail=tail, prompt=prompt)
        result = {"entry_sha256": digest(entry), "manifest_sha256": digest(m),
            "features_path": str(feature), "features_sha256": sha(feature), "bounds": b,
            "tokens_sha256": digest(original["tokens"]), "consumed_states": len(states),
            "early_bit_exact": True, "prompt_bit_exact": True, "seconds": time.monotonic()-begin}
        immutable(root/"records"/(rid+".json"), result)
        status = {"shard": shard, "gpu": gpu, "pid": os.getpid(), "completed": i+1,
                  "expected": len(selected), "seconds": time.monotonic()-started}
        write(root/"runtime"/f"worker{shard}.json", status)
        print(json.dumps(status), flush=True)
    return status


def artifact_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def run(config=CONFIG):
    c, root, m, entries = load(config)
    (root/"runtime").mkdir(exist_ok=True)
    require(not list((root/"attempts").glob("*.json")), "Existing attempts; automatic restart is forbidden")
    with ExitStack() as stack:
        lock = stack.enter_context((root/"runtime/run.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for gpu in c["gpus"]:
            handle = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock", "a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        memory = {int(line.split(",")[0]): int(line.split(",")[1]) for line in text.splitlines()}
        require(all(memory.get(g, 999999) < c["idle_memory_mib"] for g in c["gpus"]), "Authorized GPU is not idle")
        children = []
        started = time.monotonic()
        try:
            for shard, gpu in enumerate(c["gpus"]):
                out = stack.enter_context((root/"runtime"/f"worker{shard}.log").open("a"))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HUB_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
                children.append(subprocess.Popen([sys.executable, "scripts/replay_gsm8k_tail.py", "worker",
                    "--config", str(config), "--shard", str(shard), "--shards", str(len(c["gpus"])),
                    "--gpu", str(gpu)], env=env, stdout=out, stderr=subprocess.STDOUT))
            immutable(root/"runtime/launch.json", {"controller_pid": os.getpid(), "worker_pids": [p.pid for p in children],
                "gpus": c["gpus"], "started_unix": time.time(), "replays": len(entries)})
            write(root/"status.json", {"status": "RUNNING", "expected": len(entries)})
            while any(p.poll() is None for p in children):
                require(time.monotonic()-started < c["maximum_seconds"], "Replay time budget exceeded")
                require(all(p.poll() in (None, 0) for p in children), "Replay worker failed; inspect logs")
                require(artifact_bytes(root) <= c["maximum_artifact_bytes"], "Replay artifact budget exceeded")
                time.sleep(3)
            require(all(p.returncode == 0 for p in children), "Replay worker failed")
        except BaseException as error:
            write(root/"status.json", {"status": "BLOCKED", "error": str(error)})
            raise
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
            for child in children:
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
    write(root/"status.json", {"status": "REPLAY_COMPLETE", "expected": len(entries), "seconds": time.monotonic()-started})
    return analyze(config)


def diagnostic_screen(report, c):
    tail = report["variants"]["tail32"]
    median = tail.get("balanced_split_cosines", {}).get("median")
    original = tail.get("original_seed_cosine")
    return {"support": tail["families"] >= c["minimum_families"],
            "median_cosine": median is not None and median >= c["stability_reference"],
            "original_split_cosine": original is not None and original >= c["stability_reference"],
            "permutation": report["permutation"]["tail32"]["p_upper"] <= c["permutation_p_limit"]}


def compute(config=CONFIG):
    from transformers import AutoTokenizer
    c, root, m, entries = load(config)
    pc, pr, _, _ = parent.stage_records(c["parent_config"], "construct")
    parent.authenticate_completed(pr, "construct")
    dc = read(c["diagnostic_config"])
    diag.authenticate_report(Path(dc["root"]), diag.provenance(c["diagnostic_config"]))
    expected = {e["request_id"] for e in entries}
    for folder, ext in (("records", ".json"), ("attempts", ".json"), ("features", ".npz")):
        require({p.stem for p in (root/folder).glob("*"+ext)} == expected, "Replay output inventory differs")
    tok = AutoTokenizer.from_pretrained(pc["model"]["snapshot"], local_files_only=True)
    groups, features = defaultdict(list), {"early32": {}, "tail32": {}}
    rows, hashes, positions = [], {}, []
    for entry in entries:
        rid = entry["request_id"]
        r = check_saved(root, m, entry)
        original = source_record(entry)
        require(window_bounds(tok, original, c["window"]) == r["bounds"], "Boundary verification differs")
        with np.load(r["features_path"], allow_pickle=False) as z, np.load(original["features_path"], allow_pickle=False) as old:
            exact_array(z["early"], old["states"], "saved early")
            exact_array(z["prompt"], old["prompt"], "saved prompt")
            eligible = entry["bounds"]["eligible"]
            require(z["tail"].dtype == np.float16 and z["tail"].shape == (32 if eligible else 0, pc["model"]["hidden_size"])
                    and np.isfinite(z["tail"]).all(), "Tail shape/finiteness")
            # Any overlap with authenticated first64 is independently checkable.
            b = entry["bounds"]
            overlap = max(0, min(b["tail_stop"], len(old["states"])) - b["tail_start"])
            if eligible and overlap:
                exact_array(z["tail"][:overlap], old["states"][b["tail_start"]:b["tail_start"]+overlap], "tail/early overlap")
            if eligible:
                groups[entry["family_id"]].append({**original, "prefinal_states": b["prefinal_states"]})
                features["early32"][rid] = z["early"][:32].astype(np.float32).mean(0)
                features["tail32"][rid] = z["tail"].astype(np.float32).mean(0)
                positions.append(b["tail_start"])
        rows.append({"request_id": rid, "family_id": entry["family_id"], "label": entry["label"],
            **entry["bounds"], "tokens": entry["tokens"]})
        for path in [root/"records"/(rid+".json"), root/"attempts"/(rid+".json"), Path(r["features_path"])]:
            hashes[str(path)] = sha(path)
    groups = {fid: g for fid, g in groups.items() if {r["label"] for r in g} == {diag.CORRECT, diag.WRONG}}
    require(len(groups) >= 2, "Too few mixed families for diagnostics")
    report = {"cycle": 26, "replays": len(entries), "new_answers": 0, "labels": m["labels"],
              "forced_completion_tokens": m["forced_completion_tokens"], "consumed_completion_states": m["consumed_completion_states"],
              "attrition_traces": sum(not e["bounds"]["eligible"] for e in entries),
              "attrition_families": m["families"]-len(groups), "tail_start_positions": diag.describe(positions),
              "integrity": {"all_early_and_prompt_bit_exact": True, "token_boundary_hashes_verified": True},
              "variants": {}, "permutation": {}, "within_family_trace_halves": {},
              "claims": {"causal_efficacy_tested": False, "independent_confirmation": False,
                         "process_correctness_verified": False, "deployable_direction_exported": False}}
    arrays = {}
    for name in ("early32", "tail32"):
        ids, d = diag.grouped_contrast(groups, features[name], minimum_prefinal=32)
        require(len(ids) == len(groups), "Control support differs")
        summary, splits = diag.geometry(ids, d, c, m["parent_seed"])
        null, null_values = diag.null_diagnostic(groups, features[name], ids, d, c)
        report["variants"][name], report["permutation"][name] = summary, null
        report["within_family_trace_halves"][name] = diag.within_family_halves(groups, features[name], c)
        arrays[name+"_differences"] = d
        arrays[name+"_splits"] = splits
        arrays[name+"_null_norms"] = null_values
        arrays[name+"_mean"] = d.mean(0)
    if report["attrition_traces"] == report["attrition_families"] == 0:
        old = read(Path(dc["root"])/"report.json")
        require(report["variants"]["early32"] == old["variants"]["early32"]["early32_same_questions"], "Original early32 diagnostic failed reproduction")
        require(report["permutation"]["early32"] == old["within_question_permutation"], "Original permutation failed reproduction")
        require(report["within_family_trace_halves"]["early32"] == old["within_family_trace_halves"], "Original trace-half failed reproduction")
    report["early_tail_mean_cosine"] = diag.cosine(arrays["early32_mean"], arrays["tail32_mean"])
    report["screen"] = diagnostic_screen(report, c)
    report["promising_development_candidate"] = all(report["screen"].values())
    report["primary_prediction"] = {"predicted_at_least": c["stability_reference"],
        "actual": report["variants"]["tail32"]["balanced_split_cosines"]["median"],
        "supported": report["screen"]["median_cosine"]}
    return report, arrays, diag.csv_text(rows), hashes


def plot(root, report, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, color in (("early32", "#667788"), ("tail32", "#287b65")):
        ax.hist(arrays[name+"_splits"], bins=25, alpha=.65, label=name, color=color)
    ax.axvline(.25, color="#a33", linestyle="--", label="frozen reference 0.25")
    ax.set(xlabel="Question-half cosine", ylabel="Count of 256 fixed partitions",
           title="Same saved traces: early versus pre-final residual means")
    ax.legend()
    fig.tight_layout()
    fig.savefig(root/"diagnostics.png", dpi=180)
    plt.close(fig)


def analyze(config=CONFIG, verify=False):
    c, root, m, _ = load(config)
    if verify:
        manifest = read(root/"report_manifest.json")
        require(manifest["data_manifest_sha256"] == sha(root/"data/manifest.json"), "Report input identity changed")
        for path, value in manifest["artifacts"].items():
            require(sha(path) == value, "Report artifact changed")
    else:
        require(not (root/"report_manifest.json").exists(), "Report exists; use verify")
    report, arrays, csv_text, hashes = compute(config)
    if verify:
        require(read(root/"report.json") == report, "Report numeric replay differs")
        require(manifest["replay_artifacts"] == hashes, "Replay artifact manifest differs")
        with np.load(root/"diagnostics.npz", allow_pickle=False) as z:
            require(set(z.files) == set(arrays), "Array names differ")
            for key, value in arrays.items():
                exact_array(z[key], value, key)
        diag.verify_text_artifact(root/"traces.csv", csv_text)
        immutable(root/"verification.json", {"verified": True, "replays": report["replays"],
            "model_calls": 0, "report_manifest_sha256": sha(root/"report_manifest.json")})
        return {"verified": True, "replays": report["replays"], "primary": report["primary_prediction"]}
    immutable(root/"report.json", report)
    save_npz(root/"diagnostics.npz", **arrays)
    (root/"traces.csv").write_bytes(csv_text.encode("utf-8"))
    plot(root, report, arrays)
    artifacts = {str(root/name): sha(root/name) for name in ("report.json", "diagnostics.npz", "traces.csv", "diagnostics.png")}
    immutable(root/"report_manifest.json", {"data_manifest_sha256": sha(root/"data/manifest.json"),
        "replay_artifacts": hashes, "artifacts": artifacts})
    write(root/"status.json", {"status": "COMPLETE", "replays": report["replays"],
        "promising_development_candidate": report["promising_development_candidate"], "screen": report["screen"]})
    return {"replays": report["replays"], "screen": report["screen"], "primary": report["primary_prediction"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "worker", "analyze", "verify"])
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int)
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    def deadline(*_):
        raise TimeoutError("Cycle 26 command wall-time budget exceeded")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(configuration(args.config)[0]["maximum_seconds"])
    if args.command == "worker":
        result = worker(args.config, args.shard, args.shards, args.gpu)
    elif args.command == "prepare":
        result = prepare(args.config)
    elif args.command == "run":
        result = run(args.config)
    else:
        result = analyze(args.config, verify=args.command == "verify")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
