#!/usr/bin/env python3
"""Read-only retrospective pairing. Never regrades or launches inference."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("outputs/steering_revision_diagnosis_cycle31")
ARTIFACTS = {}


def read(path):
    path = Path(path)
    blob = path.read_bytes()
    ARTIFACTS[str(path)] = hashlib.sha256(blob).hexdigest()
    return json.loads(blob)


def rows(path):
    path = Path(path)
    blob = path.read_bytes()
    ARTIFACTS[str(path)] = hashlib.sha256(blob).hexdigest()
    return [json.loads(x) for x in blob.splitlines() if x.strip()]


def records(root, stage):
    return [(str(p), read(p)) for p in sorted((root / "records" / stage).glob("*.json"))]


def pair(group, question, b, t):
    bp, br = b
    tp, tr = t
    bt = br.get("generated_tokens", br.get("total_tokens"))
    tt = tr.get("generated_tokens", tr.get("total_tokens"))
    bi, ti = br.get("tokens", br.get("response_ids")), tr.get("tokens", tr.get("response_ids"))
    common = next((i for i, (x, y) in enumerate(zip(bi, ti)) if x != y), min(len(bi), len(ti)))
    return {"group": group, "question": question, "baseline_path": bp, "treated_path": tp,
            "baseline_request": br["request"], "treated_request": tr["request"],
            "baseline_label": br["label"], "treated_label": tr["label"],
            "baseline_parsed": br["parsed"], "treated_parsed": tr["parsed"],
            "baseline_response": br["response"], "treated_response": tr["response"],
            "baseline_tokens": bt, "treated_tokens": tt, "saved_tokens": bt - tt,
            "identical_tokens": bi == ti, "common_prefix_tokens": common,
            "intervention": tr.get("intervention", tr.get("interventions")),
            "baseline_phases": br.get("phases"), "treated_phases": tr.get("phases")}


def main():
    result = []
    root = Path("outputs/gsm8k_qualified_causal_cycle29")
    qs = {x["family_id"]: x["question"] for x in rows(root / "data/inputs.jsonl")}
    rs = records(root, "causal")
    bs = {(r["request"]["family_id"], r["request"]["sample"]): (p, r)
          for p, r in rs if r["request"]["arm"] == "baseline"}
    for p, r in rs:
        q = r["request"]
        if q["arm"] == "v_C":
            result.append(pair("llama29_" + q["regime"], qs[q["family_id"]],
                               bs[q["family_id"], q["sample"]], (p, r)))
    root = Path("outputs/gsm8k_prefix_control_cycle30")
    qs = {x["family_id"]: x["question"] for x in rows(root / "data/inputs.jsonl")}
    bs = {r["request"]["request_id"]: (p, r) for p, r in records(root, "native")}
    for p, r in records(root, "fork"):
        q = r["request"]
        if q["arm"] == "v_C":
            result.append(pair("llama30_" + str(q["checkpoint"]), qs[q["family_id"]], bs[q["parent_id"]], (p, r)))
    root = Path("outputs/qwen_prefix_p1_v4")
    for stage in ("fit", "calibration"):
        qs = {x["root_id"]: x["question"] for x in rows(root / "data" / (stage + ".inputs.jsonl"))}
        rs = records(root, stage)
        if stage == "fit":
            bs = {r["request"]["root_id"]: (p, r) for p, r in rs if r["request"]["name"] == "N"}
            for p, r in rs:
                q = r["request"]
                if q["name"] != "N":
                    result.append(pair("qwen_fit_" + q["name"].split(":")[-1], qs[q["root_id"]], bs[q["root_id"]], (p, r)))
        else:
            bs = {(r["request"]["root_id"], r["request"]["name"].split(":")[-1]): (p, r)
                  for p, r in rs if r["request"]["name"].startswith("N:")}
            for p, r in rs:
                q = r["request"]
                if q["name"].startswith("P:"):
                    result.append(pair("qwen_calibration_P", qs[q["root_id"]],
                                       bs[q["root_id"], q["name"].split(":")[-1]], (p, r)))
    groups = defaultdict(list)
    for x in result:
        groups[x["group"]].append(x)
    report = {}
    for group, xs in groups.items():
        cells = defaultdict(lambda: {"pairs": 0, "tokens_saved": 0})
        for x in xs:
            cell = cells[x["baseline_label"] + " -> " + x["treated_label"]]
            cell["pairs"] += 1
            cell["tokens_saved"] += x["saved_tokens"]
        report[group] = {"pairs": len(xs), "identical_tokens": sum(x["identical_tokens"] for x in xs),
                         "baseline_tokens": sum(x["baseline_tokens"] for x in xs),
                         "treated_tokens": sum(x["treated_tokens"] for x in xs), "transitions": dict(cells)}
    expected = {"llama29_greedy": 60, "llama29_sample": 120, "llama30_64": 240, "llama30_128": 240,
                "qwen_fit_F": 69, "qwen_fit_C": 69, "qwen_calibration_P": 48}
    assert {k: v["pairs"] for k, v in report.items()} == expected
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in result))
    critical = [x for x in result if x["baseline_label"] != x["treated_label"]]
    (OUT / "changed_pairs.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in critical))
    (OUT / "report.json").write_text(json.dumps({"descriptive_only": True, "model_calls": 0,
        "groups": report, "label_changed_pairs": len(critical), "input_sha256": ARTIFACTS}, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps({"groups": report, "changed_pairs": len(critical)}, indent=2))


if __name__ == "__main__":
    main()
