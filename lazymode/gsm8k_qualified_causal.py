"""Independent measurement qualification; reuse the original frozen causal test.

The historical controller, vector, parser and outputs are never modified.
Temporary module bindings are confined to one worker/verifier process.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from fractions import Fraction
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from lazymode import gsm8k_confirmation as base
from lazymode import gsm8k_tasks as legacy
from lazymode import gsm8k_answer_contract as contract
from lazymode import gsm8k_answer_audit as audit
from lazymode.evidence_steering.contracts import (
    digest, immutable, read, require, rows, sha, write, write_rows,
)

CONFIG = "configs/gsm8k_qualified_causal_cycle29.json"
SOURCES = ["lazymode/gsm8k_qualified_causal.py", "scripts/run_gsm8k_qualified_causal.py",
           "tests/test_gsm8k_qualified_causal.py"]


def identity():
    return {**base.identity(), **audit.identity(), **{p: sha(p) for p in SOURCES}}


def configuration(config=CONFIG):
    c = read(config)
    require(c["cycle"] == 29 and c["retries"] == 0, "Wrong cycle/retry scope")
    require(c["qualification_questions"] == 60 and c["qualification_samples"] == 4,
            "Qualification scope changed")
    require(c["minimum_label_coverage"] == .9 and c["maximum_requests"] == 1080
            and c["maximum_generated_tokens"] == 1080*1024, "Measurement/budget changed")
    require(not set(c["gpus"]) & set(c["preserve_gpus"]), "Protected device requested")
    return c, Path(c["root"])


def select_qualification(raw, excluded, c):
    test = {base.question_key(r["question"]) for r in raw if r["source_split"] == "test"}
    pool = {}
    for i, r in enumerate(raw):
        key = base.question_key(r["question"])
        if r["source_split"] == "train" and key not in excluded | test:
            pool.setdefault(key, i)
    ordered = sorted(pool, key=lambda k: digest([c["namespace"], "qualification", k]))
    require(len(ordered) >= c["qualification_questions"], "Too few fresh questions")
    return [{"role": "qualification", "source_index": pool[k], "family_id": digest(k)}
            for k in ordered[:c["qualification_questions"]]]


def literal_audit(response, stop_reason, parsed):
    """Independent terminal-line scalar check. No gold or question is accepted.

    This checks literal fidelity, not reasoning or optimal coverage. Inherited
    last-terminal-field semantics are preserved; earlier reasoning is not mined.
    """
    if parsed["status"] == "UNRESOLVED":
        return {"checked": False, "agrees": None, "literal": None}
    tail = response.rstrip().splitlines()[-1].strip() if response.strip() else ""
    start = parsed["final_start"]
    aligned = isinstance(start, int) and start >= 0 and response[start:].strip() == tail
    marked = re.match(r"(?i)^(?:\*\*)?(?:(?:final|final answer|answer)\s*:\s*(?:\*\*)?"
                      r"|(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*|####\s*)", tail)
    text = tail[marked.end():].strip() if marked else tail
    if parsed["status"] == "NO_ANSWER":
        ok = bool(marked) and text.upper() == "INSUFFICIENT" and parsed["value"] is None
        return {"checked": True, "agrees": bool(ok and aligned and stop_reason == "eos"),
                "literal": text}
    # Strip presentation wrappers in the legacy contract's declared order.
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    if text.endswith("**"):
        text = text[:-2].strip()
    if text.startswith("$") and text.endswith("$"):
        text = text[1:-1].strip()
    # Standalone boxed lines can have a final period outside the box.
    if text.startswith("\\boxed{") and text.endswith("}."):
        text = text[:-1]
    if text.startswith("\\boxed{") and text.endswith("}"):
        text = text[7:-1].strip()
    if text.endswith("."):
        text = text[:-1].strip()
    if text.startswith("$"):
        text = text[1:].strip()
    number = re.fullmatch(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:/[+-]?[0-9]+)?", text)
    value = None
    if number and len(text) <= 80:
        try:
            value = str(Fraction(text.replace(",", "")))
        except (ValueError, ZeroDivisionError):
            pass
    return {"checked": True, "agrees": bool(aligned and stop_reason == "eos"
            and value is not None and value == parsed["value"]), "literal": text}


def prepare(config=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(config)
    require(not root.exists() or not list(root.iterdir()), "Preparation root not empty")
    oldc, oldroot, oldm, olditems, oldgold = base.authenticate(c["original_config"])
    audit.validate_seal(oldroot/"reports/replication.completed.json", c["original_seal_sha256"])
    auditroot = Path(c["audit_root"])
    audit.validate_seal(auditroot/"completed.json", c["audit_seal_sha256"])
    require(read(auditroot/"manifest.json")["code_sha256"] == audit.identity(), "Repair bytes changed")
    require(read(oldroot/"runtime/completion.json")["status"]["status"] == "REPLICATION_NO_GO",
            "Original history changed")
    screen = read(oldroot/"reports/replication.json")["screen"]
    require(not screen["coverage"] and all(v for k,v in screen.items() if k != "coverage"),
            "Original geometry prerequisites differ")
    require(not list((oldroot/"attempts/causal").glob("*.json"))
            and not (oldroot/"requests/causal.json").exists(), "Original causal test already opened")
    raw = read(oldm["dataset"]["path"])
    require(raw == base.parent.source_rows(oldm["dataset"]), "Native source differs")
    excluded, exclusion_audit = base.historical_exclusions(raw, root)
    selected = select_qualification(raw, excluded, c)
    tok = AutoTokenizer.from_pretrained(oldm["model"]["snapshot"], local_files_only=True)
    public, gold = [], []
    for x in selected:
        source = raw[x["source_index"]]
        messages = legacy.render_messages(source)
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        require(len(ids) <= oldm["model"]["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**x, "item_id": x["family_id"], "question": source["question"],
                       "messages": messages, "input_ids": ids, "prompt_sha256": digest(ids)})
        gold.append({"family_id": x["family_id"], "role": x["role"],
                     "reference": legacy.reference_check(source), "source_sha256": digest(source)})
    public += [x for x in olditems.values() if x["role"] == "causal"]
    gold += [x for x in oldgold.values() if x["role"] == "causal"]
    require(len(public) == len({x["family_id"] for x in public}) == 120, "Cohorts overlap")
    write_rows(root/"data/inputs.jsonl", public, frozen=True)
    write_rows(root/"data/references.jsonl", gold, frozen=True)
    immutable(root/"data/exclusions.json", exclusion_audit)
    paths = [root/"data/inputs.jsonl", root/"data/references.jsonl", root/"data/exclusions.json",
             Path(c["original_config"]), oldroot/"data/manifest.json", oldroot/"data/inputs.jsonl",
             oldroot/"data/references.jsonl", oldroot/"reports/replication.json",
             oldroot/"reports/replication.completed.json", oldroot/"runtime/completion.json",
             auditroot/"completed.json", auditroot/"manifest.json"]
    manifest = {**oldm, "config_sha256": sha(config), "code_sha256": identity(),
                "artifacts": {**oldm["artifacts"], **{str(p):sha(p) for p in paths}},
                "parser_version": contract.VERSION, "original_causal_config": oldc}
    immutable(root/"data/manifest.json", manifest)
    summary = {"qualification_questions": len(selected), "causal_questions": 60,
               "excluded_questions": len(excluded), "model_calls": 0,
               "direction_refitted": False, "parser_version": contract.VERSION}
    immutable(root/"data/summary.json", summary)
    write(root/"status.json", {"status": "PREPARED", **summary})
    return summary


def authenticate(config=CONFIG):
    c, root = configuration(config)
    m = read(root/"data/manifest.json")
    require(m["config_sha256"] == sha(config) and m["code_sha256"] == identity(), "Frozen method changed")
    require(m["versions"] == base.parent.versions() and m["model_inventory"] ==
            base.parent.model_inventory(m["model"]["snapshot"]), "Runtime/model changed")
    for name, expected in m["artifacts"].items():
        require(sha(name) == expected, "Frozen input/vector changed: "+name)
    for entry in read(root/"data/exclusions.json"):
        if entry["matched_questions"]:
            require(sha(entry["path"]) == entry["sha256"], "Historical inventory changed")
    items = {r["family_id"]:r for r in rows(root/"data/inputs.jsonl")}
    gold = {r["family_id"]:r for r in rows(root/"data/references.jsonl")}
    require(len(items) == len(gold) == 120 and set(items) == set(gold), "Question inventory differs")
    return c, root, m, items, gold


def build_requests(c, m, items, stage, gate=None):
    require(stage in {"qualification", "causal"}, "Unknown stage")
    if stage == "causal":
        require(gate is not None and gate["passed"], "Qualification must pass before causal inventory")
        return base.build_requests(m["original_causal_config"], m, items, "causal", {"passed": True})
    result = []
    for item in sorted(items.values(), key=lambda x:x["family_id"]):
        if item["role"] != "qualification":
            continue
        fid = item["family_id"]
        for sample in [None, *range(c["qualification_samples"])]:
            req = {"stage": stage, "family_id": fid, "item_id": fid, "arm": "baseline",
                   "sample": sample, "regime": "greedy" if sample is None else "sample",
                   "seed": int(digest([c["qualification_seed"], stage, fid, sample])[:8],16),
                   "prompt_sha256": item["prompt_sha256"], "direction": None, "alpha": 0.}
            result.append({**req, "request_id": digest(req)[:24]})
    return result


def stage_inventory(config, stage, create=False):
    c, root, m, items, gold = authenticate(config)
    gate, dependencies = None, {str(root/"data/manifest.json"):sha(root/"data/manifest.json")}
    if stage == "causal":
        base.check_seal(root, "qualification")
        gate = read(root/"reports/qualification.json")
        dependencies[str(root/"reports/qualification.completed.json")] = sha(root/"reports/qualification.completed.json")
    reqs = build_requests(c, m, items, stage, gate)
    require(len(reqs) == (300 if stage == "qualification" else 780)
            and len({r["request_id"] for r in reqs}) == len(reqs), "Request inventory scope")
    sm = {"stage": stage, "requests_sha256": digest(reqs), "dependencies": dependencies,
          "config_sha256": sha(config), "code_sha256": identity(), "requests": len(reqs)}
    for path, obj in ((root/"requests"/(stage+".json"), reqs),
                      (root/"requests"/(stage+".manifest.json"), sm)):
        if create:
            immutable(path, obj)
        else:
            require(read(path) == obj, "Request manifest differs")
    return c, root, m, items, gold, reqs, sm


@contextmanager
def bindings():
    old_inventory, old_task = base.stage_inventory, base.task
    base.stage_inventory = stage_inventory
    base.task = SimpleNamespace(parse_answer=contract.parse_answer, outcome_label=legacy.outcome_label)
    try:
        yield
    finally:
        base.stage_inventory, base.task = old_inventory, old_task


def worker(config, stage, shard, shards, gpu):
    with bindings():
        return base.worker(config, stage, shard, shards, gpu)


def collect(config, stage, deadline):
    c, root, _, _, _, reqs, _ = stage_inventory(config, stage, create=True)
    require(not list((root/"attempts"/stage).glob("*.json")), "Automatic stage restart forbidden")
    children = []
    with ExitStack() as stack:
        for gpu in c["gpus"]:
            h = stack.enter_context(open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock", "a"))
            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
        mem = {int(r.split(",")[0]):int(r.split(",")[1]) for r in gpu_text.splitlines()}
        require(all(mem.get(g,999999) < c["idle_memory_mib"] for g in c["gpus"]), "Authorized GPU occupied")
        try:
            for shard,gpu in enumerate(c["gpus"]):
                out = stack.enter_context((root/"runtime"/(stage+f".worker{shard}.log")).open("a"))
                env = {**os.environ, "CUDA_VISIBLE_DEVICES":str(gpu), "PYTHONUNBUFFERED":"1"}
                children.append(subprocess.Popen([sys.executable, "scripts/run_gsm8k_qualified_causal.py", "worker",
                    "--config",str(config),"--stage",stage,"--shard",str(shard),"--shards",str(len(c["gpus"])),
                    "--gpu",str(gpu)], env=env, stdout=out, stderr=subprocess.STDOUT))
            immutable(root/"runtime"/(stage+".launch.json"), {"controller_pid":os.getpid(),
                      "pids":[p.pid for p in children],"gpus":c["gpus"],"requests":len(reqs),"started_unix":time.time()})
            write(root/"status.json", {"status":"RUNNING","stage":stage,"expected":len(reqs)})
            while any(p.poll() is None for p in children):
                require(time.monotonic() < deadline, "Controller deadline exceeded")
                require(all(p.poll() in (None,0) for p in children), "Subject worker failed; inspect log")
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


def measurement(records):
    checked = [literal_audit(r["response"], r["stop_reason"], r["parsed"]) for r in records]
    old = [legacy.parse_answer(r["response"], r["stop_reason"]) for r in records]
    recovered = [r for r,o in zip(records,old) if o["status"] == "UNRESOLVED" and r["parsed"]["status"] != "UNRESOLVED"]
    return {"checked":sum(x["checked"] for x in checked),
            "failures":[r["request"]["request_id"] for r,x in zip(records,checked) if x["agrees"] is False],
            "legacy_coverage":sum(x["status"] != "UNRESOLVED" for x in old)/len(old),
            "recovered":len(recovered), "recovered_labels":dict(Counter(r["label"] for r in recovered))}


def qualification_report(c, records):
    regimes, screen = {}, {}
    for regime in ("greedy", "sample"):
        rs = [r for r in records if r["request"]["regime"] == regime]
        require(len(rs) == c["qualification_questions"]*(1 if regime == "greedy" else c["qualification_samples"]), "Qualification regime incomplete")
        summary = base.cohort_summary(rs)
        check = measurement(rs)
        regimes[regime] = {"cohort":summary,"measurement":check}
        screen[regime+"_coverage"] = summary["label_coverage"] >= c["minimum_label_coverage"]
        screen[regime+"_literal_fidelity"] = not check["failures"]
    return {"stage":"qualification","cohort":base.cohort_summary(records),"regimes":regimes,
            "screen":screen,"passed":all(screen.values()),"direction_refitted":False}


def process_stage(config, stage, verify=False):
    with bindings():
        c, root, m, records = base.stage_records(config, stage)
    if stage == "qualification":
        report = qualification_report(c, records)
    else:
        report = base.causal_report(m["original_causal_config"], records)
        report["measurement_by_arm"] = {}
        for key in report["arms"]:
            rs = [r for r in records if f'{r["request"]["regime"]}:{r["request"]["sample"]}:{r["request"]["arm"]}' == key]
            report["measurement_by_arm"][key] = measurement(rs)
        valid = all(not report["measurement_by_arm"][a]["failures"] for a in ("greedy:None:baseline","greedy:None:v_C"))
        report["primary_literal_fidelity"] = valid
        report["qualified_joint_benefit"] = valid and report["joint_verified_benefit"]
    path = root/"reports"/(stage+".json")
    if verify:
        base.check_seal(root, stage)
        require(read(path) == report, "Report replay differs")
    else:
        immutable(path, report)
        paths = [path, root/"requests"/(stage+".json"),root/"requests"/(stage+".manifest.json")]
        paths += [root/folder/stage/(r["request"]["request_id"]+".json") for r in records for folder in ("records","attempts")]
        immutable(root/"reports"/(stage+".completed.json"), {"artifacts":{str(p):sha(p) for p in paths},"records":len(records)})
    return report


def verify(config=CONFIG):
    from transformers import AutoTokenizer
    c, root, m, items, gold = authenticate(config)
    raw = read(m["dataset"]["path"])
    require(raw == base.parent.source_rows(m["dataset"]), "Native source replay differs")
    excluded = {k for a in read(root/"data/exclusions.json") for k in a["matched_questions"]}
    selected = select_qualification(raw, excluded, c)
    require({x["family_id"] for x in selected} == {fid for fid,x in items.items() if x["role"] == "qualification"}, "Fresh selection differs")
    oldroot = Path(read(c["original_config"])["root"])
    olditems = {x["family_id"]:x for x in rows(oldroot/"data/inputs.jsonl") if x["role"] == "causal"}
    require(olditems == {fid:x for fid,x in items.items() if x["role"] == "causal"}, "Original causal questions changed")
    expected = base.build_requests(m["original_causal_config"],m,olditems,"causal",{"passed":True})
    require(expected == build_requests(c,m,items,"causal",{"passed":True}), "Original causal requests differ")
    tok = AutoTokenizer.from_pretrained(m["model"]["snapshot"], local_files_only=True)
    for fid,x in items.items():
        source = raw[x["source_index"]]
        require(x["question"] == source["question"] and x["messages"] == legacy.render_messages(source), "Input replay differs")
        require(x["input_ids"] == tok.apply_chat_template(x["messages"],tokenize=True,add_generation_prompt=True), "Prompt token replay differs")
        require(gold[fid]["reference"] == legacy.reference_check(source) and gold[fid]["source_sha256"] == digest(source), "Reference replay differs")
    completed, tokens = {}, 0
    for stage in ("qualification","causal"):
        if (root/"reports"/(stage+".completed.json")).exists():
            rep = process_stage(config,stage,verify=True)
            completed[stage] = rep["cohort"]["records"]
            tokens += rep["cohort"]["generated_tokens"]
        else:
            require(not list((root/"attempts"/stage).glob('*.json')) and not list((root/"records"/stage).glob('*.json')), "Unsealed stage attempts")
    if "causal" in completed:
        require(read(root/"reports/qualification.json")["passed"], "Causal run without qualification")
    require(sum(completed.values()) <= c["maximum_requests"] and tokens <= c["maximum_generated_tokens"], "Budget exceeded")
    result = {"verified":True,"stages":completed,"generated_tokens":tokens,"model_calls":0,
              "original_causal_inventory_unchanged":True,"frozen_direction_unchanged":True,
              "parser_version":contract.VERSION}
    write(root/"reports/verification.json",result)
    return result


def run(config=CONFIG):
    c,root,_,_,_ = authenticate(config)
    (root/"runtime").mkdir(exist_ok=True)
    started = time.monotonic(); deadline = started+c["maximum_seconds"]
    with (root/"runtime/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/"runtime/started.json").exists(), "Automatic controller restart forbidden")
        immutable(root/"runtime/started.json",{"pid":os.getpid(),"started_unix":time.time(),"config_sha256":sha(config)})
        try:
            collect(config,"qualification",deadline)
            q = process_stage(config,"qualification")
            process_stage(config,"qualification",verify=True)
            if q["passed"]:
                require(time.monotonic()<deadline,"Deadline before causal stage")
                collect(config,"causal",deadline)
                result = process_stage(config,"causal")
                status = {"status":"COMPLETE","stage":"causal","qualified_joint_benefit":result["qualified_joint_benefit"]}
            else:
                status = {"status":"QUALIFICATION_NO_GO","stage":"qualification","screen":q["screen"]}
            verified = verify(config)
            status.update({"verified":True,"seconds":time.monotonic()-started})
            write(root/"status.json",status)
            immutable(root/"runtime/completion.json",{"status":status,"verification":verified})
            return status
        except BaseException as error:
            write(root/"status.json",{"status":"BLOCKED","error":str(error),"seconds":time.monotonic()-started})
            raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command",choices=["prepare","run","worker","verify"])
    p.add_argument("--config",default=CONFIG)
    p.add_argument("--stage",choices=["qualification","causal"])
    for key in ("shard","shards","gpu"):
        p.add_argument("--"+key,type=int)
    a = p.parse_args()
    def deadline(*_):
        raise TimeoutError("Cycle 29 deadline")
    signal.signal(signal.SIGALRM,deadline)
    signal.alarm(configuration(a.config)[0]["maximum_seconds"])
    result = worker(a.config,a.stage,a.shard,a.shards,a.gpu) if a.command == "worker" else globals()[a.command](a.config)
    import json
    print(json.dumps(result,sort_keys=True,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
