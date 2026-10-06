"""P1 v2: native-prefix one-action control with independent complete-cohort tests.

Gold is confined to preparation/offline grading; Decoder accepts tokens, seeds
and a frozen prefix-only policy. No learned weights or activation vectors.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import time
import unicodedata

import numpy as np

from lazymode.evidence_steering.contracts import (
    GuardError, require, read, rows, write, immutable, write_rows, digest, sha, canonical,
)
from lazymode.gsm8k_tasks import render_messages, reference_check, parse_answer, outcome_label
from lazymode.gsm8k_steering import model_inventory, versions, source_rows

CONFIG = "configs/prefix_value_trackp1_v2.json"
SOURCES = ["lazymode/prefix_value_v2.py", "scripts/run_prefix_value_v2.py",
           "lazymode/gsm8k_tasks.py", "lazymode/gsm8k_steering.py",
           "lazymode/evidence_steering/contracts.py"]
LABEL_CORRECT = "CORRECT_COMMITTED"
MARKER = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:(?:FINAL|Final answer|Answer)[ \t]*:|"
    r"(?:The[ \t]+)?(?:final[ \t]+)?answer[ \t]+is\b|####|(?:\$[ \t]*)?\\boxed\{)"
)


def method_identity():
    return {p: sha(p) for p in SOURCES}


def config(path=CONFIG):
    c = read(path)
    require(c["track"] == "P1-v2" and c["runtime"]["gpu"] == 7, "Wrong track/device")
    require(c["runtime"]["retries"] == 0, "Retries forbidden")
    return c, Path(c["root"])


def question_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def question_id(text):
    return hashlib.sha256(question_key(text).encode()).hexdigest()


def seeded(*parts):
    return int(digest(["P1-v2-20261006", *parts])[:16], 16) % (2**63 - 1)


def input_strings(obj):
    """Inspect prior input inventories only; never read trajectory outcome files."""
    if isinstance(obj, list):
        for x in obj:
            yield from input_strings(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in {"question", "problem", "prompt", "original_question"} and isinstance(v, str):
                yield v
            elif k == "messages" and isinstance(v, list):
                for msg in v:
                    if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        yield msg["content"]
            elif isinstance(v, (dict, list)) and k not in {"reference", "answer", "solution"}:
                yield from input_strings(v)


def exclusion_audit(raw):
    known = {question_key(r["question"]) for r in raw}
    paths = subprocess.check_output(["rg", "--files", "outputs"], text=True).splitlines()
    candidates = sorted(p for p in paths if ("/data/" in p or "/sampling/" in p)
                        and p.endswith((".json", ".jsonl"))
                        and not p.startswith(("outputs/public_sources/", "outputs/prefix_value_trackp1")))
    excluded, audit = set(), []
    for name in candidates:
        p = Path(name)
        # JSONL inventories are streamed, including large historical input bundles.
        require(p.suffix == ".jsonl" or p.stat().st_size < 100 * 1024**2,
                f"Non-streamable input inventory too large to audit: {p}")
        objects = rows(p) if p.suffix == ".jsonl" else [read(p)]
        matched = set()
        for obj in objects:
            matched.update(question_key(s) for s in input_strings(obj) if question_key(s) in known)
        excluded.update(matched)
        audit.append({"path": name, "sha256": sha(p), "gsm8k_questions": len(matched)})
    required = {"outputs/gsm8k_steering_cycle24/data/items.jsonl",
                "outputs/selective_disengagement_cycle10q_gsm8k_expansion/data/construction.jsonl"}
    require(required <= {r["path"] for r in audit if r["gsm8k_questions"]}, "Named exclusions missing")
    return excluded, audit


def select_roots(raw, excluded, counts, namespace):
    excluded = set(excluded) | {question_key(r["question"]) for r in raw if r["source_split"] == "test"}
    eligible = {}
    for index, row in enumerate(raw):
        k = question_key(row["question"])
        if row["source_split"] == "train" and k not in excluded:
            eligible.setdefault(k, index)
    ordered = sorted(eligible, key=lambda k: hashlib.sha256((namespace + k).encode()).hexdigest())
    require(len(ordered) >= sum(counts.values()), "Not enough disjoint train roots")
    result, offset = [], 0
    for role, n in counts.items():
        for k in ordered[offset:offset+n]:
            result.append({"role": role, "source_index": eligible[k],
                           "root_id": question_id(raw[eligible[k]]["question"])})
        offset += n
    return result, len(ordered)


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    c, root = config(path)
    require(not (root / "runtime/run.started.json").exists(), "Preparation after launch forbidden")
    dc = c["dataset"]
    require(sha(dc["path"]) == dc["sha256"], "Source hash mismatch")
    raw = read(dc["path"])
    require(raw == source_rows(dc), "Normalized source differs from original parquet")
    for p, h in read(dc["source_hashes"]).items():
        require(sha(p) == h, "Public source changed")
    excluded, audit = exclusion_audit(raw)
    selected, available = select_roots(raw, excluded, dc["role_counts"], c["namespace"])
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    for action, operator in c["controls"].items():
        require(tok.encode(operator["text"], add_special_tokens=False) == operator["ids"],
                f"Control tokenizer identity differs: {action}")
    public, gold = [], []
    for row in selected:
        source = raw[row["source_index"]]
        messages = render_messages({"question": source["question"]})
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        require(len(ids) <= c["model"]["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**row, "question": source["question"], "messages": messages,
                       "input_ids": ids, "prompt_sha256": digest(ids)})
        gold.append({"root_id": row["root_id"], "role": row["role"],
                     "reference": reference_check(source), "source_sha256": digest(source)})
    files = []
    for role in dc["role_counts"]:
        for suffix, data in (("inputs", public), ("references", gold)):
            p = root / f"data/{role}.{suffix}.jsonl"
            write_rows(p, [r for r in data if r["role"] == role], frozen=True)
            files.append(p)
    summary = {"roles": dc["role_counts"], "roots": len(public), "eligible_train_roots": available,
               "historical_input_files_audited": len(audit), "excluded_gsm8k_keys": len(excluded),
               "role_overlap": 0, "max_prompt_tokens": max(len(r["input_ids"]) for r in public),
               "subject_generation_calls": 0}
    immutable(root / "data/exclusions.json", audit)
    immutable(root / "data/summary.json", summary)
    files += [root / "data/exclusions.json", root / "data/summary.json", Path(dc["path"]), Path(dc["source_hashes"])]
    immutable(root / "data/manifest.json", {"config_sha256": sha(path), "code_sha256": method_identity(),
              "artifacts": {str(p): sha(p) for p in files}, "versions": versions(),
              "model_inventory": model_inventory(c["model"]["snapshot"])})
    return summary


def authenticate(path=CONFIG):
    c, root = config(path)
    m = read(root / "data/manifest.json")
    require(m["config_sha256"] == sha(path) and m["code_sha256"] == method_identity(), "Method changed after freeze")
    require(m["versions"] == versions(), "Runtime versions changed")
    require(m["model_inventory"] == model_inventory(c["model"]["snapshot"]), "Model snapshot changed")
    for p, h in m["artifacts"].items():
        require(sha(p) == h, f"Data changed: {p}")
    # Only inventories that contributed exclusions are dependencies after launch.
    for a in read(root / "data/exclusions.json"):
        if a["gsm8k_questions"]:
            require(sha(a["path"]) == a["sha256"], f"Historical input inventory changed: {a['path']}")
    return c, root, m


def opportunity(ids, text, seen, checkpoints, slack, eos):
    if any(t in eos for t in ids) or MARKER.search(text):
        return None
    t = len(ids)
    for k in checkpoints:
        if k not in seen and k <= t <= k + slack and text.endswith("\n") and text.strip():
            return k
    return None


def prefix_features(ids, entropy, surprisal, eos_probability, ceiling):
    tail = ids[-64:]
    grams = [tuple(tail[i:i+4]) for i in range(max(0, len(tail)-3))]
    repetition = 1-len(set(grams))/len(grams) if grams else 0.
    result = [len(ids)/ceiling, float(np.mean(entropy[-8:])),
              math.log(max(float(eos_probability), 1e-12)), repetition,
              float(np.mean(surprisal[-16:]))]
    require(all(math.isfinite(x) for x in result), "Nonfinite prefix feature")
    return [round(x, 6) for x in result]


def predicate(pred, features):
    value = features[pred["feature"]]
    return value < pred["threshold"] if pred["comparison"] == "lt" else value >= pred["threshold"]


def choose_action(policy, checkpoint, features):
    if policy["kind"] == "native":
        return "N"
    if policy["kind"] == "fixed":
        return policy["action"] if policy["checkpoint"] == checkpoint else "N"
    require(policy["kind"] == "rule", "Unresolved/non-prefix policy")
    for action in policy["priority"]:
        if predicate(policy[action], features):
            return action
    return "N"


class Decoder:
    """One batch, KV-cached native decoding and token-exact sequential prefix replay."""
    def __init__(self, model, tokenizer, c, check_budget=lambda: None):
        import torch
        self.torch, self.model, self.tok, self.c = torch, model, tokenizer, c
        self.device = next(model.parameters()).device
        eos = model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        self.check_budget = check_budget

    def forward(self, ids, cache=None):
        tensor = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        out = self.model(input_ids=tensor, past_key_values=cache, use_cache=True, return_dict=True)
        return out.logits[0, -1].float(), out.past_key_values

    def sample(self, logits, generator):
        # Same temperature/nucleus definition as Transformers' TopPLogitsWarper.
        from transformers import TopPLogitsWarper
        scores = (logits / self.c["generation"]["temperature"]).unsqueeze(0)
        scores = TopPLogitsWarper(self.c["generation"]["top_p"])(None, scores)
        return int(self.torch.multinomial(scores.softmax(-1), 1, generator=generator).item())

    def generate(self, input_ids, seed, policy=None, resume=None, forced=None, collect=False):
        torch, c = self.torch, self.c
        policy = policy or {"kind": "native"}
        require(set(policy) <= {"kind", "action", "checkpoint", "F", "C", "priority", "id"}, "Policy API contains forbidden fields")
        started = time.monotonic()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        response, seen, opportunities, entropies, surprises = [], set(), [], [], []
        inserted = 0
        intervention = None
        limit = c["model"]["max_new_tokens"]
        with torch.inference_mode():
            logits, cache = self.forward(input_ids)
            if resume:
                response = list(resume["prefix_ids"])
                require(response and not any(x in self.eos for x in response), "Cannot resume EOS prefix")
                # Exact shapes/positions match uninterrupted native generation.
                for token in response:
                    self.check_budget()
                    logits, cache = self.forward([token], cache)
                state = np.frombuffer(base64.b64decode(resume["rng_state"]), dtype=np.uint8).copy()
                generator.set_state(torch.from_numpy(state))
            initial = len(response)
            while len(response) < limit:
                self.check_budget()
                monitor = (collect or policy["kind"] == "rule") and intervention is None and not resume
                probabilities = logits.softmax(-1) if monitor else None
                k = None
                if intervention is None and not resume and (collect or policy["kind"] != "native"):
                    text = self.tok.decode(response, skip_special_tokens=True)
                    k = opportunity(response, text, seen, c["generation"]["checkpoints"],
                                    c["generation"]["boundary_slack"], self.eos)
                action = forced if forced and intervention is None else "N"
                if k is not None:
                    seen.add(k)
                    features = prefix_features(response, entropies, surprises,
                        probabilities[self.eos].sum().item(), c["model"]["max_new_tokens"]) if monitor else None
                    op = {"checkpoint": k, "t": len(response), "features": features,
                          "prefix_sha256": digest(response),
                          "rng_state": base64.b64encode(generator.get_state().numpy().tobytes()).decode()}
                    opportunities.append(op)
                    action = choose_action(policy, k, features)
                if action != "N":
                    require(intervention is None and action in c["controls"], "More than one intervention")
                    require(not MARKER.search(self.tok.decode(response, skip_special_tokens=True)), "Action after final marker")
                    intervention = {"action": action, "checkpoint": k if not resume else resume["checkpoint"], "t": len(response)}
                    if action == "F":
                        limit = min(limit, len(response) + c["generation"]["finalize_allowance"])
                    for token in c["controls"][action]["ids"]:
                        require(len(response) < limit, "Forced tokens exceed allowance")
                        response.append(token)
                        inserted += 1
                        logits, cache = self.forward([token], cache)
                    continue
                token = self.sample(logits, generator)
                if monitor:
                    entropies.append(float(-(probabilities * probabilities.clamp_min(1e-12).log()).sum().item()
                                           / math.log(len(probabilities))))
                    surprises.append(-math.log(max(probabilities[token].item(), 1e-12)))
                response.append(token)
                if token in self.eos:
                    break
                logits, cache = self.forward([token], cache)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        text = self.tok.decode(response, skip_special_tokens=True)
        return {"response_ids": response, "response": text, "response_sha256": digest(text),
                "stop_reason": "eos" if response[-1] in self.eos else "length_cap",
                "total_tokens": len(response), "charged_tokens": len(response)-initial,
                "inserted_tokens": inserted, "sampled_tokens": len(response)-initial-inserted,
                "intervention": intervention, "opportunities": opportunities,
                "seconds": time.monotonic()-started, "prompt_sha256": digest(input_ids)}


def grade(record, reference):
    parsed = parse_answer(record["response"], record["stop_reason"])
    return {**record, "parsed": parsed, "label": outcome_label(parsed, reference)}


def qualified(records, coverage, cap_rate):
    return bool(records) and (sum(r["label"] != "UNRESOLVED" for r in records)/len(records) >= coverage
                             and sum(r["stop_reason"] != "eos" for r in records)/len(records) <= cap_rate)


def outcome_summary(records):
    require(bool(records), "Empty response group")
    n = len(records)
    return {"n": n, "labels": dict(Counter(r["label"] for r in records)),
            "verified_accuracy": sum(r["label"] == LABEL_CORRECT for r in records)/n,
            "coverage": sum(r["label"] != "UNRESOLVED" for r in records)/n,
            "cap_rate": sum(r["stop_reason"] != "eos" for r in records)/n,
            "mean_tokens": sum(r["total_tokens"] for r in records)/n,
            "mean_seconds": sum(r["seconds"] for r in records)/n}


def weighted_thresholds(families, quantiles):
    points, weights = [], []
    for family in families:
        ops = family["native"]["opportunities"]
        for op in ops:
            points.append(op["features"])
            weights.append(1/len(ops))
    require(points, "No fitting opportunities")
    points, weights = np.asarray(points), np.asarray(weights)
    result = []
    for f in range(points.shape[1]):
        order = np.argsort(points[:, f], kind="stable")
        cumulative = np.cumsum(weights[order]) / np.sum(weights)
        result.append([float(points[order[min(int(np.searchsorted(cumulative, q)),len(order)-1)],f]) for q in quantiles])
    return result


def candidate_rules(thresholds):
    predicates = [{"feature": f, "comparison": comparison, "threshold": value}
                  for f, values in enumerate(thresholds) for comparison in ("lt", "ge") for value in values]
    candidates = {}
    for a, b, priority in itertools.product(predicates, predicates, [("F", "C"), ("C", "F")]):
        rule = {"kind": "rule", "F": a, "C": b, "priority": list(priority)}
        candidates[canonical(rule)] = rule
    return [{**r, "id": k} for k, r in sorted(candidates.items())]


def replay_policy(family, policy):
    for op in family["native"]["opportunities"]:
        action = choose_action(policy, op["checkpoint"], op["features"])
        if action != "N":
            return family["branches"][f"{op['checkpoint']}:{action}"]
    return family["native"]


def fit_score(families, policy):
    baseline = [f["native"] for f in families]
    treated = [replay_policy(f, policy) for f in families]
    n = len(families)
    return {"accuracy": sum(r["label"] == LABEL_CORRECT for r in treated)/n,
            "baseline_accuracy": sum(r["label"] == LABEL_CORRECT for r in baseline)/n,
            "tokens": sum(r["total_tokens"] for r in treated)/n,
            "baseline_tokens": sum(r["total_tokens"] for r in baseline)/n,
            "harms": sum(b["label"] == LABEL_CORRECT and t["label"] != LABEL_CORRECT for b,t in zip(baseline,treated)),
            "interventions": sum(r["intervention"] is not None for r in treated), "n": n}


def select_policy(families, candidates, c):
    qualified_rules = []
    for p in candidates:
        s = fit_score(families, p)
        if (s["accuracy"] + 1e-12 >= s["baseline_accuracy"]+c["policy"]["fit_accuracy_gain"]
                and s["tokens"] <= c["policy"]["fit_cost_ratio"]*s["baseline_tokens"]
                and s["harms"]/s["n"] <= c["policy"]["maximum_root_harm"]):
            qualified_rules.append(((s["tokens"], -s["accuracy"], s["harms"], s["interventions"], canonical(p)), p, s))
    if not qualified_rules:
        return {"kind": "native"}, None
    _, p, s = min(qualified_rules, key=lambda r:r[0])
    return p, s


def fit_policies(families, c):
    thresholds = weighted_thresholds(families, c["policy"]["quantiles"])
    candidates = candidate_rules(thresholds)
    require(len(candidates)+1 <= c["policy"]["max_candidates"], "Candidate bound exceeded")
    p, score = select_policy(families, candidates, c)
    fixed = [{"kind":"fixed", "action":a, "checkpoint":k} for a in ("F","C") for k in c["generation"]["checkpoints"]]
    u, u_score = select_policy(families, fixed, c)
    frequencies = Counter()
    for family in families:
        intervention = replay_policy(family, p)["intervention"]
        key = (intervention["action"], intervention["checkpoint"]) if intervention else ("N",0)
        frequencies[key] += 1
    distribution = [{"action": a, "checkpoint": k, "count": n} for (a,k),n in sorted(frequencies.items())]
    return {"passed": score is not None, "P": p, "U":u, "R_distribution":distribution,
            "P_fit_score":score, "U_fit_score":u_score, "candidate_count":len(candidates)+1,
            "thresholds":thresholds, "fit_roots":len(families)}


def random_policy(distribution, root_id, seed):
    rng = random.Random(seeded("R-choice",root_id,seed))
    row = rng.choices(distribution, weights=[r["count"] for r in distribution], k=1)[0]
    return ({"kind":"native"} if row["action"] == "N" else
            {"kind":"fixed", "action":row["action"], "checkpoint":row["checkpoint"]})


def paired_statistics(baseline, treated, c):
    require(set(baseline)==set(treated) and baseline, "Paired root inventory differs")
    keys = sorted(baseline)
    for key in keys:
        require(len(baseline[key]) == len(treated[key]) == c["evaluation"]["seeds"], "Incomplete seed block")
    def array(data, fn):
        return np.asarray([[fn(r) for r in data[k]] for k in keys], dtype=float)
    yb, yp = (array(v,lambda r:r["label"]==LABEL_CORRECT) for v in (baseline,treated))
    tb, tp = (array(v,lambda r:r["total_tokens"]) for v in (baseline,treated))
    ub = array(baseline,lambda r:r["label"]=="UNRESOLVED")
    delta = (yp-yb).mean(axis=1)
    worst = (yp-yb-ub).mean(axis=1)
    rng = np.random.default_rng(c["evaluation"]["bootstrap_seed"])
    draw = rng.integers(0,len(keys),(c["evaluation"]["bootstrap_resamples"],len(keys)))
    d = delta[draw].mean(axis=1)
    ratio = tp.mean(axis=1)[draw].mean(axis=1)/tb.mean(axis=1)[draw].mean(axis=1)-1
    w = worst[draw].mean(axis=1)
    interval = lambda x:[float(v) for v in np.quantile(x,[.025,.975])]
    harms = np.any((yb==1)&(yp==0),axis=1)
    verified = interval(d)[0]>0 and interval(ratio)[1]<0
    degenerate = bool(np.ptp(delta)==0 or np.ptp((tp-tb).mean(axis=1))==0)
    return {"roots":len(keys), "delta_accuracy":float(delta.mean()), "delta_accuracy_ci95":interval(d),
            "relative_token_change":float(tp.mean()/tb.mean()-1), "relative_token_change_ci95":interval(ratio),
            "worst_case_delta_accuracy":float(worst.mean()), "worst_case_delta_accuracy_ci95":interval(w),
            "harm_roots":int(harms.sum()), "harm_root_rate":float(harms.mean()),
            "verified_gain_joint":bool(verified), "unresolved_robust_gain":interval(w)[0]>0,
            "degenerate_effects":degenerate,
            "joint_go":bool(verified and interval(w)[0]>0 and not degenerate and harms.mean()<=c["policy"]["maximum_root_harm"])}


class Budget:
    def __init__(self, c, root):
        self.c, self.root, self.started = c, root, time.monotonic()
        self.calls, self.tokens = 0, 0

    def check(self):
        require(time.monotonic()-self.started < self.c["runtime"]["overall_seconds"], "Overall time budget exhausted")

    def reserve(self, allowance):
        self.check()
        require(self.calls < self.c["runtime"]["maximum_requests"], "Request budget exhausted")
        require(self.tokens+allowance <= self.c["runtime"]["maximum_charged_tokens"], "Token budget exhausted")
        size = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        require(size < self.c["runtime"]["maximum_artifact_bytes"], "Artifact budget exhausted")
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "7":
            require(set(gpu_state(7)["pids"]) <= {os.getpid()}, "Foreign process appeared on GPU 7")
        self.calls += 1

    def complete(self, record):
        self.tokens += record["charged_tokens"]
        write(self.root / "runtime/budget.json", {"calls":self.calls, "charged_tokens":self.tokens,
              "elapsed_seconds":time.monotonic()-self.started})


def gpu_state(gpu):
    output = subprocess.check_output(["nvidia-smi",f"--id={gpu}",
        "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],text=True).strip()
    index, uuid, memory, util = [s.strip() for s in output.split(",")]
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],text=True)
    pids = [int(line.split(",")[1].strip()) for line in processes.splitlines() if line.split(",")[0].strip()==uuid]
    return {"gpu":int(index), "uuid":uuid, "memory_mib":int(memory), "utilization":int(util), "pids":pids}


@contextmanager
def gpu_lease(c, root, budget):
    gpu = c["runtime"]["gpu"]
    with open(f"/tmp/lazymode_p1_gpu{gpu}.lock", "a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline = time.monotonic()+c["runtime"]["resource_wait_seconds"]
        while True:
            budget.check()
            state = gpu_state(gpu)
            if not state["pids"] and state["memory_mib"]<c["runtime"]["idle_memory_mib"]:
                break
            require(time.monotonic()<deadline,"GPU 7 resource wait exhausted")
            write(root/"status.json",{"state":"WAITING_RESOURCE", "gpu":state, "pid":os.getpid()})
            time.sleep(5)
        immutable(root/"runtime/gpu_lease.json",{**state,"pid":os.getpid(),"time":time.time()})
        yield


def load_role(root, role):
    inputs = list(rows(root / f"data/{role}.inputs.jsonl"))
    gold = {r["root_id"]:r["reference"]["answer"] for r in rows(root / f"data/{role}.references.jsonl")}
    require({r["root_id"] for r in inputs}==set(gold), "Input/reference IDs differ")
    return inputs, gold


def perform(decoder, budget, root, manifest_hash, role, item, reference, name, seed,
            policy=None, resume=None, forced=None, collect=False):
    req = {"role":role, "root_id":item["root_id"], "name":name, "seed":seed,
           "prompt_sha256":item["prompt_sha256"], "policy":policy,
           "resume":resume, "forced":forced, "collect":collect}
    rid = digest(req)[:24]
    attempt = root/f"attempts/{role}/{rid}.json"
    require(not attempt.exists(), "Interrupted/completed request cannot be regenerated")
    allowance = decoder.c["model"]["max_new_tokens"]-(len(resume["prefix_ids"]) if resume else 0)
    if forced=="F":
        allowance = min(allowance, decoder.c["generation"]["finalize_allowance"])
    budget.reserve(allowance)
    immutable(attempt,{"request":req,"manifest_sha256":manifest_hash,"started":time.time(),"max_charge":allowance})
    generated = decoder.generate(item["input_ids"],seed,policy,resume,forced,collect)
    require(generated["charged_tokens"]<=allowance,"Per-request token accounting exceeded")
    record = grade({**generated, "request":req, "request_id":rid, "manifest_sha256":manifest_hash},reference)
    immutable(root/f"records/{role}/{rid}.json",record)
    budget.complete(record)
    write(root/"status.json",{"state":"RUNNING","stage":role,"pid":os.getpid(),"last_request":rid,
                             "calls":budget.calls,"charged_tokens":budget.tokens})
    print(json.dumps({"stage":role,"request":name,"calls":budget.calls,"charged_tokens":budget.tokens}),flush=True)
    return record


def seal(root, name, paths):
    data = {str(p):sha(p) for p in sorted(set(paths))}
    immutable(root/f"reports/{name}.completed.json",{"artifacts":data})


def check_seal(root, name):
    for p,h in read(root/f"reports/{name}.completed.json")["artifacts"].items():
        require(sha(p)==h,f"Completed artifact changed: {p}")


def discovery(decoder, budget, root, manifest_hash, c, role):
    inputs, gold = load_role(root,role)
    families, replays = [], []
    for item in inputs:
        seed = seeded("native",role,item["root_id"],0)
        native = perform(decoder,budget,root,manifest_hash,role,item,gold[item["root_id"]],"N",seed,collect=True)
        branches = {}
        for op in native["opportunities"]:
            resume = {**op,"prefix_ids":native["response_ids"][:op["t"]]}
            require(digest(resume["prefix_ids"])==op["prefix_sha256"],"Native prefix mismatch")
            if role=="pilot" and len(replays)<c["guards"]["replay_checks"] and op==native["opportunities"][0]:
                replay = perform(decoder,budget,root,manifest_hash,role,item,gold[item["root_id"]],
                                 f"replay-{op['checkpoint']}",seed,resume=resume)
                passed = replay["response_ids"]==native["response_ids"]
                replays.append({"root_id":item["root_id"],"passed":passed,"request_id":replay["request_id"]})
                immutable(root/f"replay/{item['root_id']}.json",replays[-1])
                require(passed,"Native prefix/RNG replay failed")
            order = ["F","C"]
            random.Random(seeded("branch-order",role,item["root_id"],op["checkpoint"])).shuffle(order)
            for action in order:
                key = f"{op['checkpoint']}:{action}"
                branch = perform(decoder,budget,root,manifest_hash,role,item,gold[item["root_id"]],key,seed,
                                 resume=resume,forced=action)
                require(branch["response_ids"][:op["t"]]==resume["prefix_ids"],"Prefix mutated")
                branches[key] = branch
        family = {"root_id":item["root_id"],"native":native,"branches":branches}
        immutable(root/f"families/{role}/{item['root_id']}.json",family)
        families.append(family)
    groups = {"N":[f["native"] for f in families]}
    groups.update({a:[r for f in families for k,r in f["branches"].items() if k.endswith(":"+a)] for a in ("F","C")})
    support = sum(bool(f["native"]["opportunities"]) for f in families)
    passed = support>=c["guards"][f"{role}_opportunity_roots"] and all(
        qualified(r,c["guards"]["coverage"],c["guards"]["cap_rate"]) for r in groups.values())
    if role=="pilot":
        passed = passed and len(replays)==c["guards"]["replay_checks"] and all(r["passed"] for r in replays)
    report = {"role":role,"roots":len(families),"opportunity_roots":support,"passed":bool(passed),
              "replays":replays,"arms":{a:outcome_summary(r) if r else {"n":0} for a,r in groups.items()}}
    immutable(root/f"reports/{role}.json",report)
    paths = list((root/f"records/{role}").glob("*.json"))+list((root/f"attempts/{role}").glob("*.json"))
    paths += list((root/f"families/{role}").glob("*.json"))+[root/f"reports/{role}.json"]
    seal(root,role,paths)
    return families, report


def evaluation(decoder,budget,root,manifest_hash,c,role,policies):
    inputs,gold = load_role(root,role)
    groups = {p:{} for p in ("N","P","U","R")}
    for item in inputs:
        for arm in groups:
            groups[arm][item["root_id"]] = []
        for replicate in range(c["evaluation"]["seeds"]):
            seed = seeded("evaluation",role,item["root_id"],replicate)
            order = list(groups)
            random.Random(seeded("arm-order",role,item["root_id"],replicate)).shuffle(order)
            for arm in order:
                check_seal(root,"policy")
                policy = ({"kind":"native"} if arm=="N" else
                          random_policy(policies["R_distribution"],item["root_id"],seed) if arm=="R" else policies[arm])
                record = perform(decoder,budget,root,manifest_hash,role,item,gold[item["root_id"]],
                                 f"{arm}:{replicate}",seed,policy=policy)
                groups[arm][item["root_id"]].append(record)
    return groups


def evaluate_report(groups,c,role):
    expected = c["dataset"]["role_counts"][role]
    require(set(groups)=={"N","P","U","R"},"Missing evaluation arm")
    for group in groups.values():
        require(len(group)==expected and all(len(rs)==c["evaluation"]["seeds"] for rs in group.values()),"Incomplete complete-cohort test")
    flat = {arm:[r for rs in group.values() for r in rs] for arm,group in groups.items()}
    stats = {arm:paired_statistics(groups["N"],groups[arm],c) for arm in ("P","U","R")}
    summaries = {arm:outcome_summary(records) for arm,records in flat.items()}
    measurement = all(qualified(records,c["guards"]["coverage"],c["guards"]["cap_rate"]) for records in flat.values())
    if role=="calibration":
        p = stats["P"]
        passed = measurement and p["delta_accuracy"]>=0 and p["relative_token_change"]<=c["policy"]["calibration_cost_ratio"]-1+1e-12 and p["harm_root_rate"]<=c["policy"]["maximum_root_harm"]
        decision = "CALIBRATION_PASS" if passed else "CALIBRATION_NO_GO"
    else:
        passed = measurement and stats["P"]["joint_go"]
        decision = "P1V2_JOINT_GO" if passed else "MEASUREMENT_NO_GO" if not measurement else "INCONCLUSIVE_OR_NO_JOINT_GAIN"
    diagnostics = {}
    for arm in ("P","U","R"):
        pairs = [(b,t) for key in sorted(groups["N"]) for b,t in zip(groups["N"][key],groups[arm][key])]
        records = flat[arm]
        diagnostics[arm] = {
            "verified_wrong_to_correct":sum(b["label"]=="WRONG_COMMITTED" and t["label"]==LABEL_CORRECT for b,t in pairs),
            "correct_to_wrong":sum(b["label"]==LABEL_CORRECT and t["label"]=="WRONG_COMMITTED" for b,t in pairs),
            "correct_to_unresolved":sum(b["label"]==LABEL_CORRECT and t["label"]=="UNRESOLVED" for b,t in pairs),
            "actions":dict(Counter(r["intervention"]["action"] if r["intervention"] else "N" for r in records)),
            "inserted_tokens":sum(r["inserted_tokens"] for r in records),
            "sampled_tokens":sum(r["sampled_tokens"] for r in records),
            "timings":dict(Counter(str(r["intervention"]["checkpoint"]) for r in records if r["intervention"]))}
    return {"role":role,"roots":expected,"measurement_passed":measurement,"passed":bool(passed),
            "decision":decision,"summaries":summaries,"vs_native":stats,"diagnostics":diagnostics,
            "P_vs_U":paired_statistics(groups["U"],groups["P"],c),
            "P_vs_R":paired_statistics(groups["R"],groups["P"],c)}


def verify(path=CONFIG):
    from transformers import AutoTokenizer
    c,root,m = authenticate(path)
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"],local_files_only=True)
    gen = read(Path(c["model"]["snapshot"])/"generation_config.json")
    eos = gen["eos_token_id"]
    eos = eos if isinstance(eos,list) else [eos]
    checked, charged = 0,0
    for role in c["dataset"]["role_counts"]:
        paths = sorted((root/f"records/{role}").glob("*.json"))
        if not paths:
            continue
        inputs,gold = load_role(root,role)
        inputs = {r["root_id"]:r for r in inputs}
        for p in paths:
            r = read(p);req=r["request"];item=inputs[req["root_id"]]
            require(r["manifest_sha256"]==digest(m),"Manifest record binding differs")
            require(r["request_id"]==digest(req)[:24],"Request ID differs")
            attempt = read(root/f"attempts/{role}/{r['request_id']}.json")
            require(attempt["request"]==req and attempt["manifest_sha256"]==digest(m),"Attempt binding differs")
            require(r["prompt_sha256"]==item["prompt_sha256"],"Prompt differs")
            require(tok.decode(r["response_ids"],skip_special_tokens=True)==r["response"],"Decoded response differs")
            require(digest(r["response"])==r["response_sha256"],"Response hash differs")
            require(r["parsed"]==parse_answer(r["response"],r["stop_reason"]),"Parser replay differs")
            require(r["label"]==outcome_label(r["parsed"],gold[req["root_id"]]),"Outcome replay differs")
            initial=len(req["resume"]["prefix_ids"]) if req["resume"] else 0
            require(len(r["response_ids"])==r["total_tokens"]<=c["model"]["max_new_tokens"],"Response length mismatch")
            require(r["charged_tokens"]==r["total_tokens"]-initial==r["sampled_tokens"]+r["inserted_tokens"],"Cost mismatch")
            require(r["charged_tokens"]<=attempt["max_charge"],"Allowance exceeded")
            require((r["response_ids"][-1] in eos)==(r["stop_reason"]=="eos"),"EOS provenance differs")
            if req["resume"]:
                require(r["response_ids"][:initial]==req["resume"]["prefix_ids"],"Preserved prefix differs")
            seen=set()
            for op in r["opportunities"]:
                prefix=r["response_ids"][:op["t"]]
                require(digest(prefix)==op["prefix_sha256"],"Opportunity prefix differs")
                require(opportunity(prefix,tok.decode(prefix,skip_special_tokens=True),seen,c["generation"]["checkpoints"],c["generation"]["boundary_slack"],eos)==op["checkpoint"],"Opportunity is not prefix-visible")
                seen.add(op["checkpoint"])
            intervention=r["intervention"]
            if intervention:
                t=intervention["t"];action=intervention["action"];forced=c["controls"][action]["ids"]
                require(r["response_ids"][t:t+len(forced)]==forced and r["inserted_tokens"]==len(forced),"Control bytes/cost differ")
                require(not MARKER.search(tok.decode(r["response_ids"][:t],skip_special_tokens=True)),"Post-answer intervention")
                if action=="F":
                    require(r["total_tokens"]-t<=c["generation"]["finalize_allowance"],"F allowance exceeded")
            else:
                require(r["inserted_tokens"]==0,"Unexpected inserted tokens")
            checked+=1;charged+=r["charged_tokens"]
    for p in (root/"reports").glob("*.completed.json"):
        check_seal(root,p.name.removesuffix(".completed.json"))
    require(checked<=c["runtime"]["maximum_requests"] and charged<=c["runtime"]["maximum_charged_tokens"],"Global budget exceeded")
    result={"verified":True,"completed_records":checked,"charged_tokens":charged,
            "attempts":len(list((root/"attempts").rglob("*.json"))),"manifest_sha256":digest(m)}
    write(root/"reports/verification.json",result)
    return result


def analyze(path=CONFIG):
    c,root,_=authenticate(path)
    verify(path)
    if not (root/"reports/test.json").exists():
        return {"final_test_available":False,"status":read(root/"status.json")}
    groups={p:{} for p in ("N","P","U","R")}
    records=[read(p) for p in (root/"records/test").glob("*.json")]
    for r in sorted(records,key=lambda r:r["request"]["name"]):
        arm=r["request"]["name"].split(":")[0]
        groups[arm].setdefault(r["request"]["root_id"],[]).append(r)
    report=evaluate_report(groups,c,"test")
    require(report==read(root/"reports/test.json"),"Analysis replay differs")
    return report


def run(path=CONFIG):
    c,root,m=authenticate(path)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="7","Launch with CUDA_VISIBLE_DEVICES=7")
    def terminate(signum, frame):
        raise GuardError(f"Controller terminated by signal {signum}; no automatic retry")
    signal.signal(signal.SIGTERM, terminate)
    started_path=root/"runtime/run.started.json"
    require(not started_path.exists(),"No retry/resume of a started P1 run")
    immutable(started_path,{"pid":os.getpid(),"time":time.time(),"manifest_sha256":digest(m)})
    budget=Budget(c,root)
    stage="resource"
    try:
        with gpu_lease(c,root,budget):
            import torch
            from transformers import AutoTokenizer,AutoModelForCausalLM
            torch.set_num_threads(c["runtime"]["torch_threads"])
            torch.set_num_interop_threads(1)
            require(torch.cuda.device_count()==1,"Exactly one visible device required")
            tok=AutoTokenizer.from_pretrained(c["model"]["snapshot"],local_files_only=True)
            model=AutoModelForCausalLM.from_pretrained(c["model"]["snapshot"],local_files_only=True,
                 torch_dtype=torch.float16,attn_implementation=c["model"]["attention"]).to("cuda").eval()
            require(model.config.hidden_size==c["model"]["hidden_size"],"Model width changed")
            decoder=Decoder(model,tok,c,budget.check)
            for stage in ("pilot","fit"):
                authenticate(path)
                require(set(gpu_state(7)["pids"])<={os.getpid()},"Foreign GPU process appeared")
                families,report=discovery(decoder,budget,root,digest(m),c,stage)
                if not report["passed"]:
                    write(root/"status.json",{"state":"FEASIBILITY_NO_GO","stage":stage,"reason":"Frozen opportunity/coverage/cap/replay guard failed","pid":os.getpid()})
                    return report
                if stage=="fit":
                    policies=fit_policies(families,c)
                    immutable(root/"reports/policy.json",policies)
                    seal(root,"policy",[root/"reports/policy.json",root/"reports/fit.completed.json"])
                    if not policies["passed"]:
                        write(root/"status.json",{"state":"NO_JOINT_CANDIDATE","stage":"fit","pid":os.getpid()})
                        return policies
            for stage in ("calibration","test"):
                authenticate(path)
                require(set(gpu_state(7)["pids"])<={os.getpid()},"Foreign GPU process appeared")
                groups=evaluation(decoder,budget,root,digest(m),c,stage,policies)
                report=evaluate_report(groups,c,stage)
                immutable(root/f"reports/{stage}.json",report)
                paths=list((root/f"records/{stage}").glob("*.json"))+list((root/f"attempts/{stage}").glob("*.json"))+[root/f"reports/{stage}.json"]
                seal(root,stage,paths)
                if stage=="calibration" and not report["passed"]:
                    write(root/"status.json",{"state":"CALIBRATION_NO_GO","stage":stage,"pid":os.getpid()})
                    return report
            write(root/"status.json",{"state":"COMPLETE","stage":"test","decision":report["decision"],"pid":os.getpid()})
            return report
    except BaseException as exc:
        write(root/"status.json",{"state":"BLOCKED","stage":stage,"reason":str(exc),"pid":os.getpid()})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","guard","run","verify","analyze"])
    parser.add_argument("--config",default=CONFIG)
    parser.add_argument("--stage",choices=["prepared"],default="prepared")
    args=parser.parse_args()
    try:
        if args.command=="guard":
            c,root,m=authenticate(args.config)
            result={"passed":True,"stage":"prepared","manifest_sha256":digest(m),"summary":read(root/"data/summary.json")}
        else:
            result={"prepare":prepare,"run":run,"verify":verify,"analyze":analyze}[args.command](args.config)
        print(json.dumps(result,sort_keys=True,indent=2),flush=True)
        return 0
    except GuardError as exc:
        print(f"BLOCKED: {exc}",flush=True)
        return 2
