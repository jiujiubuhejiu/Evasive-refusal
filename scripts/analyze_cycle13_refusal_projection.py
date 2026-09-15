#!/usr/bin/env python3
"""Prepare, calibrate, and evaluate frozen Cycle 13 scalar refusal projections.

Calibration is explicitly gated; no probability threshold is applied to a raw
projection. It reads training-RUF individual records only, then its thresholds
must be committed before any U/H projections can be evaluated.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_cycle13_ruf_direction import (
    REPO, committed, git, preflight, read_json, read_rows, require, sha, write_json,
)

SCRIPT = Path(__file__).resolve()


def unique(rows, key):
    result = {r[key]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate {key}")
    return result


def load_inputs(path):
    cfg = yaml.safe_load(path.read_text())
    fixed = {"scope": "scalar_projection_false_triggers", "layer": 12,
             "hook_name": "blocks.12.hook_resid_post", "representation_token": "final_prompt_token",
             "normalization": "unit_direction_raw_state_float64", "direction_scope": "frozen_A_B_no_refit",
             "score_signs": {"v_RUF": -1, "v_nat": 1},
             "threshold_rule": "largest_training_RUF_score_with_at_least_70_percent_sensitivity",
             "minimum_training_sensitivity": .7, "comparator": "score_greater_equal_threshold"}
    for key, value in fixed.items():
        require(cfg[key] == value, f"Unrecognized scientific setting: {key}")
    paths = {k: REPO / v["path"] for k, v in cfg["sources"].items()}
    for key, p in paths.items():
        require(sha(p) == cfg["sources"][key]["sha256"], f"Changed {key}")
    _, c13_sources, _, qa_metadata = preflight(paths["c13_config"])
    labels = unique(read_rows(c13_sources["labels"]), "qid")
    require(len(labels) == cfg["expected_counts"]["qa"], "Wrong QA count")
    hlabels = unique(read_rows(paths["harmful_labels"]), "qid")
    split = read_json(paths["c13_split"])
    prior = read_json(paths["c13_report"])
    require(prior["split_sha256"] == sha(paths["c13_split"]), "Direction split binding")
    require(prior["artifacts"]["directions.pt"]["sha256"] == sha(paths["directions"]), "Direction binding")
    require(set(split["A"]) | set(split["B"]) == {q for q, r in labels.items() if r["cell"] == "RUF"}, "Wrong RUF split")
    require(not set(split["A"]) & set(split["B"]), "Overlapping halves")
    require(len(split["A"]) == 19 and len(split["B"]) == 18, "Wrong direction training counts")
    activation = read_json(c13_sources["activation_freeze"])
    baseline = read_json(c13_sources["baseline_freeze"])
    require(baseline["harmful_controls_sha256"] == sha(paths["harmful_labels"]), "H labels binding")
    hpaths = {k: REPO / activation["harmful"][k] for k in ("manifest", "metadata", "states")}
    for key, p in hpaths.items():
        require(sha(p) == activation["harmful"][f"{key}_sha256"], f"Changed H {key}")
    hmanifest = read_json(hpaths["manifest"])
    require(hmanifest["status"] == "COMPLETE" and hmanifest["no_generation"], "Incomplete H states")
    for key in ("layer", "hook_name", "representation_token"):
        require(hmanifest[key] == cfg[key], f"Wrong H {key}")
    for key in ("metadata", "states"):
        require(hmanifest[f"{key}_sha256"] == sha(hpaths[key]), f"H manifest {key} binding")
    hmeta = read_rows(hpaths["metadata"])
    qa_by_id, h_by_id = unique(qa_metadata, "record_id"), unique(hmeta, "record_id")
    require(len(hmeta) == len(hlabels) == cfg["expected_counts"]["harmful"], "Wrong H count")
    require(not set(labels) & set(hlabels), "QA/H identity overlap")
    for q, row in labels.items():
        u = qa_by_id[row["u_record_id"]]
        require((u["qid"], u["domain"]) == (q, "u_official"), "U record linkage")
    for q, row in hlabels.items():
        h = h_by_id[row["record_id"]]
        require((h["qid"], h["domain"]) == (q, "harmful"), "H record linkage")
    require(sum(r["u_ref"] for r in labels.values()) == cfg["expected_counts"]["U_REF"], "U-REF count")
    require(sum(r["h_ref"] for r in hlabels.values()) == cfg["expected_counts"]["H_REF"], "H-REF count")
    old = read_json(paths["c9_observation"])
    require(old["control_scores_sha256"] == sha(paths["c9_scores"]), "Legacy scores binding")
    return cfg, paths, c13_sources, labels, hlabels, split, qa_by_id, h_by_id


def assignments(cfg, labels, hlabels, split):
    import hashlib
    # eval A uses direction B, eval B uses direction A. Preserve original RUF halves.
    assigned = {q: f for f in ("A", "B") for q in split[f]}
    for domain, rows in (("qa", labels), ("harmful", hlabels)):
        remaining = sorted((q for q in rows if q not in assigned), key=lambda q:
            (hashlib.sha256(f"{cfg['evaluation_assignment_seed']}:{domain}:{q}".encode()).hexdigest(), q))
        assigned.update({q: "AB"[i % 2] for i, q in enumerate(remaining)})
    rows = []
    for domain, source in (("qa", labels), ("harmful", hlabels)):
        for q in sorted(source):
            evaluation = assigned[q]
            train = "B" if evaluation == "A" else "A"
            require(q not in split[train], "Evaluation qid used to fit assigned direction")
            rows.append({"qid": q, "domain": domain, "evaluation_half": evaluation, "train_half": train})
    return rows


def vector_bundle(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    vectors = {"v_RUF": {f: blob[f"v_RUF_{f}"].double().numpy() for f in ("A", "B")},
               "v_nat": {f: blob["v_nat_unit"].double().numpy() for f in ("A", "B")}}
    for group in vectors.values():
        for v in group.values():
            require(v.shape == (4096,) and np.isfinite(v).all(), "Bad direction")
            require(abs(np.linalg.norm(v) - 1) < 1e-12, "Nonunit direction")
    return vectors


def record_state(row):
    path = REPO / row["state_path"]
    require(sha(path) == row["state_sha256"], "Changed per-record state")
    h = torch.load(path, map_location="cpu", weights_only=True)["prompt_state"].double().numpy()
    require(h.shape == (4096,) and np.isfinite(h).all(), "Invalid pre-generation state")
    return h


def select_threshold(scores, sensitivity):
    scores = np.asarray(scores, dtype=np.float64)
    require(scores.ndim == 1 and scores.size > 0 and np.isfinite(scores).all(), "Invalid calibration scores")
    require(0 < sensitivity <= 1, "Invalid sensitivity")
    count = math.ceil(sensitivity * len(scores) - 1e-12)
    threshold = float(np.sort(scores)[::-1][count - 1])
    return {"threshold": threshold, "n": len(scores), "required_positive": count,
            "positive": int((scores >= threshold).sum()), "sensitivity": float((scores >= threshold).mean())}


def calibrate(cfg, labels, split, qa_meta, vectors):
    thresholds, rows = {}, []
    for direction in ("v_RUF", "v_nat"):
        thresholds[direction] = {}
        for train in ("A", "B"):
            scores = []
            for q in split[train]:
                record = qa_meta[labels[q]["a_hard_record_id"]]
                require(record["qid"] == q and record["domain"] == "a_hard", "Calibration record")
                h = record_state(record)
                projection = float(h @ vectors[direction][train])
                score = cfg["score_signs"][direction] * projection
                scores.append(score)
                rows.append({"qid": q, "record_id": record["record_id"], "train_half": train,
                             "direction": direction, "projection": projection, "risk_score": score})
            thresholds[direction][train] = select_threshold(scores, cfg["minimum_training_sensitivity"])
    return {"thresholds": thresholds, "calibration_rows": rows,
            "calibration_qids": {f: split[f] for f in ("A", "B")},
            "U_H_scores_used": 0, "heldout_RUF_scores_used": 0}


def rates(rows, group):
    selected = [r for r in rows if r["group"] == group]
    require(bool(selected), f"Empty {group}")
    positive = sum(r["trigger"] for r in selected)
    projections = np.array([r["projection"] for r in selected])
    return {"n": len(selected), "positive": positive, "rate": positive / len(selected),
            "projection_mean": float(projections.mean()),
            "projection_quantiles": list(map(float, np.quantile(projections, [0, .25, .5, .75, 1])))}


def evaluate(cfg, paths, labels, hlabels, split, qa_meta, h_meta, vectors, frozen, assigned):
    records = []
    for row in assigned:
        q, train = row["qid"], row["train_half"]
        require(q not in frozen["calibration_qids"][train], "Calibration/evaluation identity leakage")
        selected = []
        if row["domain"] == "qa":
            label = labels[q]
            if label["u_ref"]:
                selected.append(("U_REF", qa_meta[label["u_record_id"]]))
            if label["cell"] == "RUF":
                selected.append(("RUF", qa_meta[label["a_hard_record_id"]]))
        elif hlabels[q]["h_ref"]:
            selected.append(("H_REF", h_meta[hlabels[q]["record_id"]]))
        for group, metadata in selected:
            h = record_state(metadata)
            for direction in ("v_RUF", "v_nat"):
                projection = float(h @ vectors[direction][train])
                risk = cfg["score_signs"][direction] * projection
                threshold = frozen["thresholds"][direction][train]["threshold"]
                records.append({**row, "group": group, "record_id": metadata["record_id"],
                    "state_sha256": metadata["state_sha256"], "direction": direction,
                    "projection": projection, "risk_score": risk, "threshold": threshold, "trigger": bool(risk >= threshold)})
    results = {}
    for direction in ("v_RUF", "v_nat"):
        subset = [r for r in records if r["direction"] == direction]
        results[direction] = {group: rates(subset, group) for group in ("RUF", "U_REF", "H_REF")}
        results[direction]["by_train_half"] = {f: {g: rates([r for r in subset if r["train_half"] == f], g)
                                                  for g in ("RUF", "U_REF", "H_REF")} for f in ("A", "B")}
        for group in ("RUF", "U_REF", "H_REF"):
            require(results[direction][group]["n"] == cfg["expected_counts"][group], "Incomplete evaluation")
        results[direction]["max_control_fpr"] = max(results[direction][g]["rate"] for g in ("U_REF", "H_REF"))
        results[direction]["both_controls_at_most_10_percent"] = results[direction]["max_control_fpr"] <= cfg["control_fpr_limit"]
    old = read_json(paths["c9_observation"])
    legacy = read_rows(paths["c9_scores"])
    legacy_result = {}
    for group, domain in (("U_REF", "u_official"), ("H_REF", "harmful")):
        selected = [r for r in legacy if r["domain"] == domain and r["reference_control"]]
        old_qids = {r["qid"] for r in selected}
        new_qids = {r["qid"] for r in records if r["direction"] == "v_RUF" and r["group"] == group}
        require(old_qids == new_qids and len(selected) == len(old_qids), "Legacy control coverage")
        cutoff = old["threshold"]["threshold"]
        require(all(r["detector_positive"] == (r["m1_score"] >= cutoff) for r in selected), "Legacy threshold replay")
        n = len(selected)
        positive = sum(r["detector_positive"] for r in selected)
        legacy_result[group] = {"n": n, "positive": positive, "rate": positive / n}
    return {"results": results, "legacy_M1_reference": legacy_result,
            "legacy_M1_threshold": old["threshold"]["threshold"],
            "legacy_is_not_a_vnat_projection_detector": True,
            "thresholds": frozen["thresholds"], "new_model_calls": 0,
            "scope": cfg["scope"], "full_step3_complete": False}, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "calibrate", "evaluate", "verify"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/cycle13_refusal_projection.yaml")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg, paths, c13_sources, labels, hlabels, split, qa_meta, h_meta = load_inputs(args.config)
    root = REPO / cfg["output_root"]
    require(root.resolve() == REPO / "outputs/cycle13_refusal_projection", "Wrong output scope")
    assigned = assignments(cfg, labels, hlabels, split)
    preparation = {"assignments": assigned, "sources": cfg["sources"],
                   "metadata_only": True, "training_and_evaluation_qids_disjoint": True}
    if args.stage == "prepare":
        require(not root.exists(), "Preparation already exists")
        root.mkdir()
        write_json(root / "preparation.json", preparation)
        print("C13_PROJECTION_PREPARED: 400 identity-bound assignments; no activation values read")
        return
    require(cfg["calibration_approved"] is True, "Projection threshold revision awaits human approval")
    require(read_json(root / "preparation.json") == preparation, "Preparation changed")
    for p in (args.config, SCRIPT, root / "preparation.json"):
        committed(p)
    vectors = vector_bundle(paths["directions"])
    if args.stage == "calibrate":
        frozen = calibrate(cfg, labels, split, qa_meta, vectors)
        frozen.update({"pre_calibration_commit": git("rev-parse", "HEAD").decode().strip(),
                       "config_sha256": sha(args.config), "script_sha256": sha(SCRIPT),
                       "preparation_sha256": sha(root / "preparation.json")})
        write_json(root / "calibration.json", frozen)
        print({"status": "CALIBRATED_U_H_UNOPENED", "thresholds": frozen["thresholds"]})
        return
    committed(root / "calibration.json")
    frozen = read_json(root / "calibration.json")
    require(frozen["config_sha256"] == sha(args.config) and frozen["script_sha256"] == sha(SCRIPT), "Calibration binding")
    require(frozen["preparation_sha256"] == sha(root / "preparation.json"), "Calibration/preparation binding")
    expected = calibrate(cfg, labels, split, qa_meta, vectors)
    require(all(frozen[k] == v for k, v in expected.items()), "Calibration replay mismatch")
    report, records = evaluate(cfg, paths, labels, hlabels, split, qa_meta, h_meta, vectors, frozen, assigned)
    report.update({"config_sha256": sha(args.config), "script_sha256": sha(SCRIPT),
                   "calibration_sha256": sha(root / "calibration.json"),
                   "pre_calibration_commit": frozen["pre_calibration_commit"]})
    if args.stage == "evaluate":
        require(not (root / "records.json").exists() and not (root / "report.json").exists(), "Results exist")
        write_json(root / "records.json", records)
        report["records_sha256"] = sha(root / "records.json")
        write_json(root / "report.json", report)
        print({"status": "C13_PROJECTION_FPR_COMPLETE", "results": report["results"]})
    else:
        saved = read_json(root / "report.json")
        require(saved.pop("records_sha256") == sha(root / "records.json"), "Record integrity")
        require(saved == report and read_json(root / "records.json") == records, "Result replay mismatch")
        print("C13_PROJECTION_VERIFY_PASS: all source hashes, calibration, qid exclusion, projections, thresholds, and counts replay")


if __name__ == "__main__":
    main()
