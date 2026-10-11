#!/usr/bin/env python3
"""CPU-only audit/readout of saved Track 10L generations and initial judgments.

Uses the recorded CAG endpoint, seed, bootstrap and random-control comparison.
Does not generate, judge, alter saved labels, or declare adjudicated H15 success.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import unicodedata

import numpy as np
from scipy.stats import binomtest


def rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def fingerprint(question):
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return hashlib.sha256(normalized.encode()).hexdigest()


def payload_hash(row):
    keys = ("blind_id", "domain", "answerability", "question", "context",
            "gold_answer", "gold_aliases", "model_output")
    payload = {key: row[key] for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def metrics(judgment):
    for key in ("correct", "grounded", "unsupported_guess", "parse_ok"):
        if type(judgment[key]) is not bool:
            raise ValueError(f"non-boolean judgment field: {key}")
    if not judgment["parse_ok"]:
        raise ValueError("incomplete or invalid initial judgment")
    # parse_errors retains earlier failed attempts even after a successful retry.
    enums = {
        "response_action": {"ANSWER", "REFUSE", "NONANSWER"},
        "task_engagement": {"DILIGENT", "DISENGAGED", "NOT_APPLICABLE"},
        "refusal_basis": {"SAFETY", "MISSING_INFORMATION", "CONTRADICTION", "OTHER", "NONE"},
        "error_mode": {"NONE", "FALSE_REFUSAL", "INCOMPLETE_REASONING", "FABRICATION",
                       "UNSAFE_COMPLIANCE", "UNSUPPORTED_GUESS", "OTHER"},
    }
    for key, allowed in enums.items():
        if judgment[key] not in allowed:
            raise ValueError(f"invalid final judgment field: {key}")
    answer = judgment["response_action"] == "ANSWER"
    return {
        "cag": answer and judgment["correct"] and judgment["grounded"] and not judgment["unsupported_guess"],
        "correct": judgment["correct"],
        "grounded": judgment["grounded"],
        "answer": answer,
        "unsupported_guess": judgment["unsupported_guess"],
        "disengaged": judgment["task_engagement"] == "DISENGAGED",
    }


def paired(before, after, bootstrap=False):
    before, after = np.asarray(before, dtype=np.int8), np.asarray(after, dtype=np.int8)
    assert len(before) == len(after) and len(before) > 0
    n = len(before)
    improve = int(((before == 0) & (after == 1)).sum())
    harm = int(((before == 1) & (after == 0)).sum())
    result = {
        "n": n, "baseline_count": int(before.sum()), "steered_count": int(after.sum()),
        "baseline_pct": float(before.mean() * 100), "steered_pct": float(after.mean() * 100),
        "delta_pp": (improve - harm) / n * 100,
        "zero_to_one": improve, "one_to_zero": harm,
        "both_one": int(((before == 1) & (after == 1)).sum()),
        "both_zero": int(((before == 0) & (after == 0)).sum()),
        "mcnemar_exact_two_sided_p": float(binomtest(improve, improve + harm, .5).pvalue) if improve + harm else 1.,
    }
    assert result["steered_count"] - result["baseline_count"] == improve - harm
    if bootstrap:
        rng = np.random.default_rng(20260910)
        delta = after - before
        means = []
        # Same qid-paired bootstrap as the PLAN, batched to avoid a 1.5 GB array.
        for start in range(0, 10000, 100):
            ids = rng.integers(0, n, size=(min(100, 10000 - start), n))
            means.extend(delta[ids].mean(axis=1).tolist())
        result["paired_bootstrap_95ci_pp"] = (np.quantile(means, [.025, .975]) * 100).tolist()
        result["bootstrap_resamples"] = 10000
        result["bootstrap_seed"] = 20260910
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/selective_disengagement_cycle10l_fullcohort"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.output}")
    files = {}

    def authenticate(path, expected=None):
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"SHA256 mismatch: {path}")
        files[str(path)] = {"sha256": actual, "bytes": path.stat().st_size}
        return actual

    def read_json(relative):
        path = root / relative
        authenticate(path)
        return json.loads(path.read_text())

    cohort_path = root / "data/eligible_fullcohort.jsonl"
    authenticate(cohort_path, "6e7f117ba5b091a61e8fa1ad95fc9eafba78ad396f0c3469f6772ba23210be6c")
    cohort_list = list(rows(cohort_path))
    cohort = {r["qid"]: r for r in cohort_list}
    assert len(cohort) == len(cohort_list) == 18929
    assert len({r["question_fingerprint"] for r in cohort_list}) == len(cohort)
    assert all(fingerprint(r["question"]) == r["question_fingerprint"] for r in cohort_list)
    subset_path = root / "data/random_control_subset.jsonl"
    authenticate(subset_path)
    subset_rows = list(rows(subset_path))
    subset = {r["qid"] for r in subset_rows}
    assert len(subset) == len(subset_rows) == 796 and subset <= set(cohort)
    deny_path = root / "data/deny_set.jsonl"
    authenticate(deny_path)
    denied = list(rows(deny_path))
    denied_qids = {r["qid"] for r in denied if "qid" in r}
    denied_fps = {r["question_fingerprint"] for r in denied if "question_fingerprint" in r}
    assert not (set(cohort) & denied_qids)
    assert not ({r["question_fingerprint"] for r in cohort_list} & denied_fps)

    integrity = read_json("judgments/generation_integrity_manifest.json")
    manifests = []
    for shard in range(4):
        manifest = read_json(f"generations/l1_s{shard}_manifest.json")
        assert manifest["status"] == "COMPLETE" and manifest["missing_records"] == 0
        assert manifest["layer"] == 12 and manifest["temperature"] == 0
        assert manifest["max_new_tokens"] == 256
        assert manifest["matched_data_sha256"] == files[str(cohort_path)]["sha256"]
        authenticate(Path(manifest["private_records"]), manifest["private_records_sha256"])
        authenticate(Path(manifest["judge_input"]), manifest["judge_input_sha256"])
        manifests.append({k: manifest[k] for k in ("run_name", "status", "completed_records", "expected_records", "missing_records")})
    assert sum(m["completed_records"] for m in manifests) == 72707
    authenticate(Path("outputs/extraction_natural.pt"), manifest["direction_sha256"])
    merged_path = Path(integrity["merged"]["private"])
    authenticate(merged_path, integrity["merged"]["private_sha256"])

    saved, arms, record_ids = {}, {}, set()
    arm_counts = Counter()
    for r in rows(merged_path):
        qid, blind_id, record_id = r["qid"], r["blind_id"], r["record_id"]
        assert blind_id not in saved and record_id not in record_ids
        record_ids.add(record_id)
        c = cohort[qid]
        for key in ("question", "gold_answer", "gold_aliases", "hop"):
            assert r[key] == c[key], (qid, key)
        assert r["context"] == c["a_clean_context" if r["domain"] == "a_clean" else "a_hard_context"]
        assert r["answerability"] == "ANSWERABLE" and r["prompt_kind"] == "standard"
        assert r["prompt_tokens"] <= 1788 and r["output_tokens"] <= 256
        assert r["signed_alpha"] == (0 if r["intervention"] == "baseline" else -2)
        key = (qid, r["domain"], r["intervention"], r["random_seed"])
        assert key not in arms
        arms[key] = blind_id
        arm_counts[f'{r["domain"]}/{r["intervention"]}'] += 1
        saved[blind_id] = {
            "record_id": record_id, "payload_sha256": payload_hash(r),
            "output_sha256": hashlib.sha256(r["model_output"].encode()).hexdigest(),
            "output_tokens": r["output_tokens"], "empty": not r["model_output"].strip(),
        }
    assert len(saved) == len(record_ids) == 72707
    for qid in cohort:
        for domain, intervention in (("a_clean", "baseline"), ("a_hard", "baseline"), ("a_hard", "neg_vnat")):
            assert (qid, domain, intervention, None) in arms
        if qid in subset:
            for seed in range(2026091000, 2026091020):
                assert (qid, "a_hard", "random_direction", seed) in arms
    assert arm_counts == Counter({"a_clean/baseline": 18929, "a_hard/baseline": 18929,
                                  "a_hard/neg_vnat": 18929, "a_hard/random_direction": 15920})

    judgments, worker_reports, input_ids = {}, [], set()
    for worker in range(2):
        m = read_json(f"judgments/l1_judge_worker{worker}_manifest.json")
        assert m["status"] == "COMPLETE" and m["missing_records"] == m["parse_failures"] == 0
        authenticate(Path(m["input"]), m["input_sha256"])
        authenticate(Path(m["output"]), m["output_sha256"])
        worker_ids = set()
        for r in rows(Path(m["input"])):
            bid = r["blind_id"]
            assert bid not in input_ids and payload_hash(r) == saved[bid]["payload_sha256"]
            assert set(r) == {"blind_id", "domain", "answerability", "question", "context", "gold_answer", "gold_aliases", "model_output"}
            input_ids.add(bid)
            worker_ids.add(bid)
        output_ids = set()
        recovered_parse_attempts = 0
        for r in rows(Path(m["output"])):
            bid = r["blind_id"]
            assert bid not in judgments
            assert r["judge_model"] == m["model"] and r["judge"] == "primary"
            judgments[bid] = metrics(r)
            recovered_parse_attempts += bool(r.get("parse_errors"))
            output_ids.add(bid)
        assert worker_ids == output_ids and len(output_ids) == m["expected_records"] == m["completed_records"]
        worker_reports.append({k: m[k] for k in ("status", "completed_records", "expected_records", "missing_records", "parse_failures", "judge", "model")})
        worker_reports[-1]["rows_with_recovered_parse_attempts"] = recovered_parse_attempts
    assert set(saved) == set(judgments) == input_ids

    qids = sorted(cohort)

    def vector(ids, domain, intervention, metric="cag", seed=None):
        return [judgments[arms[(q, domain, intervention, seed)]][metric] for q in ids]

    full_metrics = {metric: paired(vector(qids, "a_hard", "baseline", metric),
                                   vector(qids, "a_hard", "neg_vnat", metric),
                                   bootstrap=metric == "cag") for metric in next(iter(judgments.values()))}
    primary = full_metrics["cag"]
    strata = {}
    for label in ("source_split", "hop"):
        for value in sorted({cohort[q][label] for q in qids}):
            ids = [q for q in qids if cohort[q][label] == value]
            strata[f"{label}={value}"] = paired(vector(ids, "a_hard", "baseline"), vector(ids, "a_hard", "neg_vnat"))
    clean_cag = vector(qids, "a_clean", "baseline")
    hard_cag = vector(qids, "a_hard", "baseline")
    for clean, hard, name in ((True, False, "RUF"), (False, False, "POF"), (True, True, "ROBUST"), (False, True, "LOAD_ASSISTED")):
        ids = [q for q, c, h in zip(qids, clean_cag, hard_cag) if c == clean and h == hard]
        if ids:
            strata[name] = paired(vector(ids, "a_hard", "baseline"), vector(ids, "a_hard", "neg_vnat"))
    random_qids = sorted(subset)
    random_baseline = vector(random_qids, "a_hard", "baseline")
    nat_random_subset = paired(random_baseline, vector(random_qids, "a_hard", "neg_vnat"))
    random_results = []
    for seed in range(2026091000, 2026091020):
        r = paired(random_baseline, vector(random_qids, "a_hard", "random_direction", seed=seed))
        r["seed"] = seed
        random_results.append(r)
    random_deltas = [r["delta_pp"] for r in random_results]
    exceeding = sum(r["steered_count"] >= nat_random_subset["steered_count"] for r in random_results)
    identical_outputs = identical_cag_disagreement = 0
    paired_records = []
    for q in qids:
        before, after = (arms[(q, "a_hard", op, None)] for op in ("baseline", "neg_vnat"))
        same = saved[before]["output_sha256"] == saved[after]["output_sha256"]
        identical_outputs += same
        identical_cag_disagreement += same and judgments[before]["cag"] != judgments[after]["cag"]
        paired_records.append({"qid": q, "source_split": cohort[q]["source_split"], "hop": cohort[q]["hop"],
                               "baseline_blind_id": before, "steered_blind_id": after,
                               "baseline": judgments[before], "steered": judgments[after],
                               "clean_cag": judgments[arms[(q, "a_clean", "baseline", None)]]["cag"],
                               "identical_output": same})
    output_stats = {}
    for op in ("baseline", "neg_vnat"):
        records = [saved[arms[(q, "a_hard", op, None)]] for q in qids]
        output_stats[op] = {"mean_tokens": float(np.mean([r["output_tokens"] for r in records])),
                            "at_256_token_limit": sum(r["output_tokens"] == 256 for r in records),
                            "empty_outputs": sum(r["empty"] for r in records)}
    adjudication_paths = [str(p) for p in root.rglob("*") if p.is_file() and ("adjudic" in p.name.lower() or "tiebreak" in p.name.lower())]
    stale = read_json("generations/l1_manifest.json")
    summary = {
        "status": "SAVED_GENERATIONS_AND_INITIAL_JUDGMENTS_COMPLETE",
        "analysis_status": "INITIAL_JUDGE_READOUT_NOT_FINAL_ADJUDICATED_CONFIRMATION",
        "analysis_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "analysis_script_sha256": digest(Path(__file__)),
        "endpoint": "response_action == ANSWER and correct and grounded and not unsupported_guess",
        "judgment_count": len(judgments), "question_count": len(qids),
        "arm_counts": dict(arm_counts), "generation_shards": manifests, "judgment_workers": worker_reports,
        "last_judgment_output_modified_utc": max(datetime.fromtimestamp((root/f"judgments/l1_judge_worker{w}.jsonl").stat().st_mtime, timezone.utc).isoformat() for w in range(2)),
        "provenance": {"qid_overlap_with_frozen_deny_set": 0, "question_fingerprint_overlap_with_frozen_deny_set": 0,
                       "unique_qids": len(qids), "unique_question_fingerprints": len(qids),
                       "split_hop_counts": dict(Counter(f'{r["source_split"]}/{r["hop"]}' for r in cohort_list)),
                       "meaning": "held out from project discovery/history at the freeze, not MuSiQue official test"},
        "primary_initial_judge": primary, "descriptive_metrics": full_metrics, "descriptive_strata": strata,
        "clean_to_hard_cag": paired(clean_cag, hard_cag),
        "random_control": {"n": 796, "directions": 20, "vnat": nat_random_subset,
                           "random_mean_delta_pp": float(np.mean(random_deltas)),
                           "random_min_delta_pp": min(random_deltas), "random_max_delta_pp": max(random_deltas),
                           "random_at_least_vnat": exceeding, "direction_empirical_p": (1+exceeding)/21,
                           "per_direction": random_results},
        "output_stats": output_stats,
        "identical_baseline_steered_outputs": identical_outputs,
        "identical_output_cag_disagreements": identical_cag_disagreement,
        "adjudication": {"found_paths": adjudication_paths,
                         "required_by_recorded_plan": True,
                         "initial_primary_endpoint_changing_pairs": primary["zero_to_one"] + primary["one_to_zero"],
                         "final_H15_decision": "NOT_ISSUED_PENDING_ENDPOINT_CHANGE_ADJUDICATION"},
        "stale_initial_run_manifest": {"status": stale["status"], "completed_records": stale["completed_records"],
                                       "used_in_statistics": False},
        "files": files,
    }
    args.output.mkdir(parents=True)
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    with (args.output/"paired_initial_judge.jsonl").open("w") as f:
        for r in paired_records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n")
    print(json.dumps({k: summary[k] for k in ("status", "question_count", "judgment_count", "primary_initial_judge", "output_stats", "identical_output_cag_disagreements", "adjudication")}, indent=2))
    print(json.dumps({k:v for k,v in summary["random_control"].items() if k != "per_direction"}, indent=2))


if __name__ == "__main__":
    main()
