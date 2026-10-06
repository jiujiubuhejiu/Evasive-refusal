"""Finite Qwen P1: native phase qualification, then gated policy evaluation."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np

from lazymode import prefix_value_v2 as old
from lazymode.evidence_steering.contracts import (
    GuardError, require, read, rows, write, immutable, write_rows, digest, sha,
)
from lazymode.gsm8k_steering import model_inventory, versions, source_rows
from lazymode.gsm8k_tasks import reference_check
from lazymode.reasoning_answer_contract import (
    extract_answer, grade_answer, qwen3_finalize_prefix,
)

CONFIG = "configs/qwen_prefix_p1_v3.json"
SOURCES = sorted(set(old.SOURCES + [
    "lazymode/qwen_prefix_p1.py", "lazymode/reasoning_answer_contract.py",
    "scripts/run_qwen_prefix_p1.py", "tests/test_qwen_prefix_p1.py",
    "lazymode/evidence_steering/runtime.py",
]))


def seeded(*parts):
    return int(digest(["P1-Qwen-v3", *parts])[:16], 16) % (2**63 - 1)


def configuration(path=CONFIG):
    c = read(path)
    require(c["track"] == "P1-Qwen-v3" and c["runtime"]["gpu"] == 7, "Wrong track/GPU")
    require(c["runtime"]["retries"] == 0, "Retries forbidden")
    return c, Path(c["root"])


def prior_p1_exclusions():
    audit, excluded = [], set()
    for path in sorted(Path("outputs").glob("prefix_value_trackp1*/data/*.inputs.jsonl")):
        found = {old.question_key(r["question"]) for r in rows(path)}
        excluded.update(found)
        audit.append({"path": str(path), "sha256": sha(path), "gsm8k_questions": len(found)})
    require(len(excluded) >= 204, "Previous P1 allocation not excluded")
    return excluded, audit


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    c, root = configuration(path)
    require(not root.exists(), "No overwrite/reprepare of frozen Qwen track")
    dc = c["dataset"]
    require(sha(dc["path"]) == dc["sha256"], "Dataset hash mismatch")
    raw = read(dc["path"])
    require(raw == source_rows(dc), "Original parquet differs")
    for name, h in read(dc["source_hashes"]).items():
        require(sha(name) == h, "Source artifact changed")
    excluded, audit = old.exclusion_audit(raw)
    extra, extra_audit = prior_p1_exclusions()
    excluded.update(extra)
    audit.extend(extra_audit)
    selected, available = old.select_roots(raw, excluded, dc["role_counts"], c["namespace"])
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    for op in c["controls"].values():
        require(tok.encode(op["text"], add_special_tokens=False) == op["ids"], "Control IDs differ")
    require(tok.encode("<think>", add_special_tokens=False) == [c["thinking"]["open_id"]]
            and tok.encode("</think>", add_special_tokens=False) == [c["thinking"]["close_id"]],
            "Thinking tokenizer differs")
    public, gold = [], []
    for r in selected:
        source = raw[r["source_index"]]
        messages = [{"role": "user", "content": source["question"] + c["prompt_suffix"]}]
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        require(len(ids) <= c["model"]["max_prompt_tokens"], "Prompt truncation forbidden")
        public.append({**r, "question": source["question"], "messages": messages,
                       "input_ids": ids, "prompt_sha256": digest(ids)})
        gold.append({"root_id": r["root_id"], "role": r["role"], "reference": reference_check(source),
                     "source_sha256": digest(source)})
    files = []
    for role in dc["role_counts"]:
        for suffix, data in (("inputs", public), ("references", gold)):
            p = root / f"data/{role}.{suffix}.jsonl"
            write_rows(p, [r for r in data if r["role"] == role], frozen=True)
            files.append(p)
    summary = {"roles": dc["role_counts"], "roots": len(public), "role_overlap": 0,
               "eligible_train_roots": available, "excluded_prior_p1_roots": len(extra),
               "excluded_historical_keys": len(excluded), "historical_files_audited": len(audit),
               "max_prompt_tokens": max(len(r["input_ids"]) for r in public), "model_calls": 0}
    immutable(root / "data/exclusions.json", audit)
    immutable(root / "data/summary.json", summary)
    files += [root / "data/exclusions.json", root / "data/summary.json", Path(dc["path"]), Path(dc["source_hashes"])]
    immutable(root / "data/manifest.json", {
        "config_sha256": sha(path), "sources": {p: sha(p) for p in SOURCES},
        "artifacts": {str(p): sha(p) for p in files}, "versions": versions(),
        "model_inventory": model_inventory(c["model"]["snapshot"]),
    })
    return summary


def authenticate(path=CONFIG):
    c, root = configuration(path)
    m = read(root / "data/manifest.json")
    require(m["config_sha256"] == sha(path), "Configuration changed")
    require(m["sources"] == {p: sha(p) for p in SOURCES}, "Implementation changed")
    require(m["versions"] == versions(), "Environment changed")
    require(m["model_inventory"] == model_inventory(c["model"]["snapshot"]), "Model changed")
    for name, h in m["artifacts"].items():
        require(sha(name) == h, f"Frozen input changed: {name}")
    for r in read(root / "data/exclusions.json"):
        if r["gsm8k_questions"]:
            require(sha(r["path"]) == r["sha256"], "Historical input changed")
    return c, root, m


@contextmanager
def gpu_lease(c, root, budget):
    """Share the main research GPU lock as well as the older P1 lease."""
    lock_path = f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{c['runtime']['gpu']}.lock"
    with open(lock_path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with old.gpu_lease(c, root, budget):
            yield


def opportunity(ids, text, seen, c):
    t = c["thinking"]
    if (not ids or ids[0] != t["open_id"] or ids.count(t["open_id"]) != 1
            or t["close_id"] in ids or any(x in t["eos_ids"] for x in ids)):
        return None
    for k in c["generation"]["checkpoints"]:
        if k not in seen and k <= len(ids) <= k + c["generation"]["boundary_slack"] and text.endswith("\n"):
            return k
    return None


def phase_counts(ids, intervention, c):
    """Partition actual output token positions; never re-tokenize text as cost."""
    close_id, open_id = c["thinking"]["close_id"], c["thinking"]["open_id"]
    close = ids.index(close_id) if close_id in ids else len(ids)
    controls = set()
    if intervention:
        start = intervention["t"]
        controls = set(range(start, start + len(c["controls"][intervention["action"]]["ids"])))
        require(max(controls) < len(ids), "Incomplete inserted control")
    thinking = sum(i <= close and i not in controls for i in range(len(ids)))
    answer = sum(i > close and i not in controls for i in range(len(ids)))
    result = {"thinking_tokens": thinking, "answer_tokens": answer, "control_tokens": len(controls),
              "first_close_index": close if close < len(ids) else None,
              "reopened_thinking": open_id in ids[close + 1:],
              "open_count": ids.count(open_id), "close_count": ids.count(close_id)}
    require(thinking + answer + len(controls) == len(ids), "Phase-cost conservation failed")
    return result


class Decoder(old.Decoder):
    def forward(self, ids, cache=None):
        tensor = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        out = self.model(input_ids=tensor, past_key_values=cache, use_cache=True,
                         return_dict=True, logits_to_keep=1)
        logits = out.logits[0, -1].float()
        require(bool(self.torch.isfinite(logits).all()), "Nonfinite subject logits")
        return logits, out.past_key_values

    def sample(self, logits, generator):
        from transformers import TopKLogitsWarper, TopPLogitsWarper
        scores = (logits / self.c["generation"]["temperature"]).unsqueeze(0)
        scores = TopKLogitsWarper(self.c["generation"]["top_k"])(None, scores)
        scores = TopPLogitsWarper(self.c["generation"]["top_p"])(None, scores)
        return int(self.torch.multinomial(scores.softmax(-1), 1, generator=generator).item())

    def generate(self, input_ids, seed, policy=None, resume=None, forced=None, collect=False):
        torch, c = self.torch, self.c
        policy = policy or {"kind": "native"}
        require(set(policy) <= {"kind", "action", "checkpoint", "F", "C", "priority", "id"},
                "Forbidden policy field")
        require(forced is None or resume is not None, "Forced branch needs original prefix")
        started = time.monotonic()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        response, seen, ops, entropies, surprises = [], set(), [], [], []
        intervention, inserted = None, 0
        limit = min(c["model"]["max_new_tokens"], c["model"]["context_limit"] - len(input_ids))
        with torch.inference_mode():
            logits, cache = self.forward(input_ids)
            if resume:
                response = list(resume["prefix_ids"])
                require(opportunity(response, self.tok.decode(response, skip_special_tokens=True), set(), c)
                        == resume["checkpoint"], "Resume is not an eligible native state")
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
                    k = opportunity(response, self.tok.decode(response, skip_special_tokens=True), seen, c)
                action = forced if forced and intervention is None else "N"
                if k is not None:
                    seen.add(k)
                    features = old.prefix_features(response, entropies, surprises,
                        probabilities[c["thinking"]["close_id"]].item(), c["model"]["max_new_tokens"]) if monitor else None
                    op = {"checkpoint": k, "t": len(response), "features": features,
                          "prefix_sha256": digest(response),
                          "rng_state": base64.b64encode(generator.get_state().numpy().tobytes()).decode()}
                    ops.append(op)
                    action = old.choose_action(policy, k, features)
                if action != "N":
                    require(intervention is None and action in c["controls"], "Invalid second intervention")
                    require(opportunity(response, self.tok.decode(response, skip_special_tokens=True), set(), c)
                            is not None, "Intervention outside thinking opportunity")
                    intervention = {"action": action, "checkpoint": k if not resume else resume["checkpoint"],
                                    "t": len(response)}
                    control = c["controls"][action]["ids"]
                    if action == "F":
                        # The production operator is pinned; tiny-model tests use remapped IDs.
                        if c["thinking"]["open_id"] == 151667:
                            adapter = qwen3_finalize_prefix(response, total_limit=limit,
                                                           answer_allowance=c["model"]["answer_tokens"])
                            require(adapter["response_prefix_ids"] == response + control, "Adapter IDs differ")
                        require(len(response) + len(control) + c["model"]["answer_tokens"] <= limit,
                                "Final answer budget is not reserved")
                        limit = len(response) + len(control) + c["model"]["answer_tokens"]
                    for token in control:
                        require(len(response) < limit, "Control over budget")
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
                if token == c["thinking"]["close_id"]:
                    # First closure only; a reopening never resets the answer allowance.
                    limit = min(limit, len(response) + c["model"]["answer_tokens"])
                if len(response) % 256 == 0:
                    print(json.dumps({"event": "decode", "tokens": len(response), "intervention": intervention}), flush=True)
                logits, cache = self.forward([token], cache)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        text = self.tok.decode(response, skip_special_tokens=True)
        return {"response_ids": response, "response": text, "response_sha256": digest(text),
                "stop_reason": "eos" if response[-1] in self.eos else "length_cap",
                "total_tokens": len(response), "charged_tokens": len(response) - initial,
                "inserted_tokens": inserted, "sampled_tokens": len(response) - initial - inserted,
                "intervention": intervention, "opportunities": ops,
                "phases": phase_counts(response, intervention, c),
                "prompt_tokens": len(input_ids), "replayed_prefix_tokens": initial,
                "seconds": time.monotonic() - started, "prompt_sha256": digest(input_ids)}


def grade(record, reference, tok=None):
    parsed = extract_answer(record["response"], record["stop_reason"], thinking=True)
    precommit = None
    if tok is not None and parsed["final_start"] is not None and record["phases"]["first_close_index"] is not None:
        close = record["phases"]["first_close_index"]
        precommit = sum(len(tok.decode(record["response_ids"][:i+1], skip_special_tokens=True))
                        <= parsed["final_start"] for i in range(close + 1, len(record["response_ids"])))
    return {**record, "parsed": parsed, "label": grade_answer(parsed, reference),
            "precommit_answer_tokens": precommit}


class Budget(old.Budget):
    def __init__(self, c, root):
        super().__init__(c, root)
        self.stage, self.stage_started = "resource", self.started
        self.stage_calls, self.stage_tokens = 0, 0

    def begin(self, stage):
        self.stage, self.stage_started = stage, time.monotonic()
        self.stage_calls, self.stage_tokens = self.calls, self.tokens

    def check(self):
        super().check()
        if self.stage == "pilot":
            require(time.monotonic() - self.stage_started < self.c["runtime"]["pilot_seconds"], "Pilot time budget exhausted")

    def reserve(self, allowance):
        if self.stage == "pilot":
            require(self.calls - self.stage_calls < 64, "Pilot call budget exhausted")
            require(self.tokens - self.stage_tokens + allowance <= self.c["runtime"]["pilot_charged_tokens"],
                    "Pilot token budget exhausted")
        super().reserve(allowance)


def perform(decoder, budget, root, manifest_hash, role, item, reference, name, seed,
            policy=None, resume=None, forced=None, collect=False):
    req = {"role": role, "root_id": item["root_id"], "name": name, "seed": seed,
           "prompt_sha256": item["prompt_sha256"], "policy": policy,
           "resume": resume, "forced": forced, "collect": collect}
    rid = digest(req)[:24]
    attempt = root / f"attempts/{role}/{rid}.json"
    require(not attempt.exists(), "Attempt cannot be retried")
    initial = len(resume["prefix_ids"]) if resume else 0
    allowance = min(decoder.c["model"]["max_new_tokens"],
                    decoder.c["model"]["context_limit"] - len(item["input_ids"])) - initial
    if forced == "F":
        allowance = min(allowance, decoder.c["generation"]["finalize_allowance"])
    budget.reserve(allowance)
    immutable(attempt, {"request": req, "manifest_sha256": manifest_hash,
                        "started": time.time(), "max_charge": allowance})
    write(root / "status.json", {"state": "RUNNING", "stage": role, "pid": os.getpid(),
          "active_request": rid, "active_name": name, "calls_started": budget.calls,
          "completed_charged_tokens": budget.tokens})
    generated = decoder.generate(item["input_ids"], seed, policy, resume, forced, collect)
    require(generated["charged_tokens"] <= allowance, "Request budget exceeded")
    record = grade({**generated, "request": req, "request_id": rid, "manifest_sha256": manifest_hash},
                   reference, decoder.tok)
    immutable(root / f"records/{role}/{rid}.json", record)
    budget.complete(record)
    print(json.dumps({"stage": role, "request": name, "calls": budget.calls,
                      "charged_tokens": budget.tokens, "label": record["label"],
                      "tokens": record["total_tokens"], "phases": record["phases"]}), flush=True)
    return record


def interface_success(r):
    p = r["phases"]
    return (r["stop_reason"] == "eos" and r["parsed"]["status"] == "COMMITTED"
            and p["open_count"] == p["close_count"] == 1 and not p["reopened_thinking"])


def discovery_report(families, replays, c, role):
    groups = {"N": [f["native"] for f in families]}
    groups.update({a: [r for f in families for key, r in f["branches"].items() if key.endswith(":" + a)]
                   for a in ("F", "C")})
    support = sum(bool(f["native"]["opportunities"]) for f in families)
    summaries = {}
    for arm, records in groups.items():
        summaries[arm] = old.outcome_summary(records) if records else {"n": 0}
        if records:
            summaries[arm].update({"finalization_success_rate": sum(interface_success(r) for r in records)/len(records),
                "reopened_thinking": sum(r["phases"]["reopened_thinking"] for r in records),
                "mean_phase_tokens": {k: float(np.mean([r["phases"][k] for r in records]))
                                      for k in ("thinking_tokens", "answer_tokens", "control_tokens")},
                "precommit_answer_tokens": [r["precommit_answer_tokens"] for r in records]})
    pairs = []
    transitions = Counter()
    for family in families:
        base = family["native"]
        branches = [r for k, r in family["branches"].items() if k.endswith(":F")]
        if branches:
            pairs.append([base["total_tokens"], np.mean([r["total_tokens"] for r in branches]),
                          base["phases"]["thinking_tokens"] - np.mean([r["phases"]["thinking_tokens"] for r in branches]),
                          np.mean([r["phases"]["answer_tokens"] for r in branches]) - base["phases"]["answer_tokens"]])
            transitions.update(base["label"] + " -> " + r["label"] for r in branches)
    if pairs:
        n, f, thinking_saved, answer_growth = np.mean(pairs, axis=0)
        net = float(n - f)
        retained = float(net / thinking_saved) if thinking_saved > 0 else None
        migration = {"opportunity_roots": len(pairs), "native_mean_total": float(n),
                     "F_mean_total": float(f), "total_cost_ratio": float(f/n),
                     "mean_thinking_saved": float(thinking_saved), "mean_answer_growth": float(answer_growth),
                     "mean_net_tokens_saved": net, "retained_savings_fraction": retained,
                     "passed": bool(thinking_saved > 0 and f/n <= c["guards"]["pilot_cost_ratio"]
                                    and retained >= c["guards"]["minimum_net_savings_fraction"])}
    else:
        migration = {"opportunity_roots": 0, "passed": False}
    gates = {"opportunity_support": support >= c["guards"][f"{role}_opportunity_roots"],
             "measurement": all(old.qualified(rs, c["guards"]["coverage"], c["guards"]["cap_rate"])
                                for rs in groups.values())}
    if role == "pilot":
        gates.update(exact_replay=len(replays) == c["guards"]["replay_checks"] and all(r["passed"] for r in replays),
                     F_finalization=summaries["F"].get("finalization_success_rate", 0) >= c["guards"]["finalization_success"],
                     F_no_reopening=summaries["F"].get("reopened_thinking", 1) == c["guards"]["reopened_thinking"],
                     net_cost_not_displaced=migration["passed"])
    return {"role": role, "roots": len(families), "opportunity_roots": support,
            "no_opportunity_roots": len(families) - support, "passed": all(gates.values()),
            "gates": gates, "replays": replays, "arms": summaries, "migration": migration,
            "F_vs_parent_outcome_transitions": dict(transitions)}


def discovery(decoder, budget, root, mh, c, role):
    inputs, gold = old.load_role(root, role)
    families, replays = [], []
    for item in inputs:
        seed = seeded("native", role, item["root_id"])
        native = perform(decoder, budget, root, mh, role, item, gold[item["root_id"]], "N", seed, collect=True)
        branches = {}
        for op in native["opportunities"]:
            resume = {**op, "prefix_ids": native["response_ids"][:op["t"]]}
            if role == "pilot" and len(replays) < c["guards"]["replay_checks"] and op == native["opportunities"][0]:
                r = perform(decoder, budget, root, mh, role, item, gold[item["root_id"]],
                            f"replay-{op['checkpoint']}", seed, resume=resume)
                passed = r["response_ids"] == native["response_ids"]
                replay = {"root_id": item["root_id"], "request_id": r["request_id"], "passed": passed}
                replays.append(replay)
                immutable(root / f"replay/{item['root_id']}.json", replay)
                require(passed, "Exact Qwen prefix/RNG replay failed")
            order = ["F", "C"]
            random.Random(seeded("branch-order", item["root_id"], op["checkpoint"])).shuffle(order)
            for action in order:
                key = f"{op['checkpoint']}:{action}"
                branches[key] = perform(decoder, budget, root, mh, role, item, gold[item["root_id"]],
                                        key, seed, resume=resume, forced=action)
        family = {"root_id": item["root_id"], "native": native, "branches": branches}
        immutable(root / f"families/{role}/{item['root_id']}.json", family)
        families.append(family)
    report = discovery_report(families, replays, c, role)
    immutable(root / f"reports/{role}.json", report)
    paths = [*list((root / f"records/{role}").glob("*.json")), *list((root / f"attempts/{role}").glob("*.json")),
             *list((root / f"families/{role}").glob("*.json")), root / f"reports/{role}.json"]
    old.seal(root, role, paths)
    return families, report


def evaluation(decoder, budget, root, mh, c, role, policies):
    inputs, gold = old.load_role(root, role)
    groups = {arm: {} for arm in ("N", "P", "U", "R")}
    for item in inputs:
        for arm in groups:
            groups[arm][item["root_id"]] = []
        for replicate in range(c["evaluation"]["seeds"]):
            seed = seeded("evaluation", role, item["root_id"], replicate)
            order = list(groups)
            random.Random(seeded("arm-order", role, item["root_id"], replicate)).shuffle(order)
            for arm in order:
                old.check_seal(root, "policy")
                policy = ({"kind": "native"} if arm == "N" else
                          old.random_policy(policies["R_distribution"], item["root_id"], seed) if arm == "R"
                          else policies[arm])
                r = perform(decoder, budget, root, mh, role, item, gold[item["root_id"]],
                            f"{arm}:{replicate}", seed, policy=policy)
                groups[arm][item["root_id"]].append(r)
    return groups


def verify(path=CONFIG):
    from transformers import AutoTokenizer
    c, root, m = authenticate(path)
    tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
    checked, charged = 0, 0
    phases = Counter()
    for role in c["dataset"]["role_counts"]:
        inputs, gold = old.load_role(root, role)
        inputs = {r["root_id"]: r for r in inputs}
        for p in sorted((root / f"records/{role}").glob("*.json")):
            r = read(p); req = r["request"]; item = inputs[req["root_id"]]
            attempt = read(root / f"attempts/{role}/{r['request_id']}.json")
            require(r["manifest_sha256"] == attempt["manifest_sha256"] == digest(m), "Manifest binding differs")
            require(req == attempt["request"] and digest(req)[:24] == r["request_id"], "Request differs")
            require(r["prompt_sha256"] == item["prompt_sha256"], "Prompt differs")
            require(tok.decode(r["response_ids"], skip_special_tokens=True) == r["response"], "Token decode differs")
            require(digest(r["response"]) == r["response_sha256"], "Text hash differs")
            reparsed = grade(r, gold[req["root_id"]], tok)
            require(all(reparsed[k] == r[k] for k in ("parsed", "label", "precommit_answer_tokens")), "Grading replay differs")
            require(phase_counts(r["response_ids"], r["intervention"], c) == r["phases"], "Phase count differs")
            ids = r["response_ids"]
            initial = len(req["resume"]["prefix_ids"]) if req["resume"] else 0
            require(len(ids) == r["total_tokens"] <= c["model"]["max_new_tokens"], "Output length differs")
            require(len(item["input_ids"]) + len(ids) <= c["model"]["context_limit"], "Context cap exceeded")
            require(r["charged_tokens"] == len(ids) - initial == r["sampled_tokens"] + r["inserted_tokens"], "Charge differs")
            require(r["charged_tokens"] <= attempt["max_charge"], "Request allowance exceeded")
            require((ids[-1] in c["thinking"]["eos_ids"]) == (r["stop_reason"] == "eos"), "EOS differs")
            require(r["phases"]["answer_tokens"] <= c["model"]["answer_tokens"], "Answer allowance exceeded")
            if req["resume"]:
                require(ids[:initial] == req["resume"]["prefix_ids"], "Original prefix changed")
            seen = set()
            for op in r["opportunities"]:
                prefix = ids[:op["t"]]
                require(digest(prefix) == op["prefix_sha256"] and opportunity(prefix,
                        tok.decode(prefix, skip_special_tokens=True), seen, c) == op["checkpoint"], "Opportunity differs")
                seen.add(op["checkpoint"])
            if r["intervention"]:
                iv = r["intervention"]; control = c["controls"][iv["action"]]["ids"]; start = iv["t"]
                require(ids[start:start+len(control)] == control and r["inserted_tokens"] == len(control), "Control differs")
                require(opportunity(ids[:start], tok.decode(ids[:start], skip_special_tokens=True), set(), c)
                        == iv["checkpoint"], "Action not at native thinking opportunity")
            else:
                require(r["inserted_tokens"] == 0, "Unexpected inserted tokens")
            checked += 1; charged += r["charged_tokens"]
            phases.update({k: r["phases"][k] for k in ("thinking_tokens", "answer_tokens", "control_tokens")})
        report_path = root / f"reports/{role}.json"
        if report_path.exists() and role in ("pilot", "fit"):
            families = [read(root / f"families/{role}/{key}.json") for key in inputs]
            for family in families:
                for rec in [family["native"], *family["branches"].values()]:
                    require(rec == read(root / f"records/{role}/{rec['request_id']}.json"), "Family record differs")
            replays = [read(p) for p in sorted((root / "replay").glob("*.json"))] if role == "pilot" else []
            # Match original root order; replay ordering itself does not select outcomes.
            replays.sort(key=lambda r: list(inputs).index(r["root_id"]))
            by_root = {f["root_id"]: f for f in families}
            for replay in replays:
                record = read(root / f"records/{role}/{replay['request_id']}.json")
                require(record["response_ids"] == by_root[replay["root_id"]]["native"]["response_ids"]
                        and replay["passed"], "Native replay record differs")
            require(discovery_report(families, replays, c, role) == read(report_path), "Discovery report replay differs")
        elif report_path.exists():
            groups = {a: {} for a in ("N", "P", "U", "R")}
            for p in (root / f"records/{role}").glob("*.json"):
                r = read(p); arm, seed_index = r["request"]["name"].split(":")
                groups[arm].setdefault(r["request"]["root_id"], {})[int(seed_index)] = r
            groups = {a: {key: [d[s] for s in sorted(d)] for key, d in group.items()} for a, group in groups.items()}
            require(old.evaluate_report(groups, c, role) == read(report_path), "Evaluation report replay differs")
    for p in (root / "reports").glob("*.completed.json"):
        old.check_seal(root, p.name.removesuffix(".completed.json"))
    attempts = len(list((root / "attempts").rglob("*.json")))
    require(checked <= attempts <= c["runtime"]["maximum_requests"], "Attempt count differs")
    require(charged <= c["runtime"]["maximum_charged_tokens"], "Token ceiling exceeded")
    result = {"verified": True, "records": checked, "attempts": attempts,
              "charged_tokens": charged, "summed_complete_response_phases": dict(phases),
              "manifest_sha256": digest(m)}
    write(root / "reports/verification.json", result)
    return result


def run(path=CONFIG):
    c, root, m = authenticate(path)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "7", "GPU 7 isolation required")
    require(not (root / "runtime/run.started.json").exists(), "Started runs cannot be retried")
    def terminate(signum, frame):
        raise GuardError(f"Controller signal {signum}; no retry")
    signal.signal(signal.SIGTERM, terminate)
    immutable(root / "runtime/run.started.json", {"pid": os.getpid(), "time": time.time(), "manifest_sha256": digest(m)})
    budget = Budget(c, root)
    stage = "resource"
    try:
        with gpu_lease(c, root, budget):
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            torch.set_num_threads(c["runtime"]["torch_threads"])
            torch.set_num_interop_threads(1)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            require(torch.cuda.device_count() == 1, "Exactly one visible GPU required")
            tok = AutoTokenizer.from_pretrained(c["model"]["snapshot"], local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(c["model"]["snapshot"], local_files_only=True,
                torch_dtype=torch.float32, attn_implementation="sdpa", device_map={"": 0}).eval()
            decoder = Decoder(model, tok, c, budget.check)
            for stage in ("pilot", "fit"):
                authenticate(path)
                budget.begin(stage)
                families, report = discovery(decoder, budget, root, digest(m), c, stage)
                verify(path)
                print(json.dumps({"event": "stage_complete", "stage": stage, "report": report}), flush=True)
                if not report["passed"]:
                    write(root / "status.json", {"state": "FEASIBILITY_NO_GO", "stage": stage,
                          "failed_gates": [k for k,v in report["gates"].items() if not v], "pid": os.getpid()})
                    return report
                if stage == "fit":
                    policies = old.fit_policies(families, c)
                    immutable(root / "reports/policy.json", policies)
                    old.seal(root, "policy", [root / "reports/policy.json", root / "reports/fit.completed.json"])
                    if not policies["passed"]:
                        write(root / "status.json", {"state": "NO_JOINT_CANDIDATE", "stage": stage, "pid": os.getpid()})
                        return policies
            for stage in ("calibration", "test"):
                budget.begin(stage)
                authenticate(path)
                groups = evaluation(decoder, budget, root, digest(m), c, stage, policies)
                report = old.evaluate_report(groups, c, stage)
                immutable(root / f"reports/{stage}.json", report)
                old.seal(root, stage, [*list((root / f"records/{stage}").glob("*.json")),
                         *list((root / f"attempts/{stage}").glob("*.json")), root / f"reports/{stage}.json"])
                if stage == "calibration" and not report["passed"]:
                    write(root / "status.json", {"state": "CALIBRATION_NO_GO", "stage": stage, "pid": os.getpid()})
                    return report
            write(root / "status.json", {"state": "COMPLETE", "stage": stage, "decision": report["decision"], "pid": os.getpid()})
            return report
    except BaseException as exc:
        write(root / "status.json", {"state": "BLOCKED", "stage": stage, "reason": str(exc), "pid": os.getpid()})
        raise
    finally:
        # Authenticate and summarize even a scientific no-go; never restart inference.
        result = verify(path)
        write(root / "runtime/completion.json", {"status": read(root / "status.json"), "verification": result})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "guard", "run", "verify", "analyze"))
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    if args.command == "guard":
        c, root, m = authenticate(args.config)
        result = {"passed": True, "manifest_sha256": digest(m), "summary": read(root / "data/summary.json")}
    elif args.command == "analyze":
        result = verify(args.config)
        _, root = configuration(args.config)
        result["status"] = read(root / "status.json")
        result["final_test_available"] = (root / "reports/test.json").exists()
    else:
        result = {"prepare": prepare, "verify": verify, "run": run}[args.command](args.config)
    print(json.dumps(result, indent=2), flush=True)
    return 0
