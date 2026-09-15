#!/usr/bin/env python3
"""Independently reconstruct Cycle 13 vectors from 74 per-record state files."""
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/cycle13_ruf_direction"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    torch.set_num_threads(1)
    split = json.loads((OUT / "split.json").read_text())
    report = json.loads((OUT / "report.json").read_text())
    baseline_dir = ROOT / "outputs/selective_disengagement_cycle9_ruf"
    labels = {r["qid"]: r for r in read_rows(baseline_dir / "data/baseline_labels.jsonl")}
    metadata = {r["record_id"]: r for r in read_rows(baseline_dir / "residuals/qa_metadata.jsonl")}
    saved = torch.load(OUT / "directions.pt", map_location="cpu", weights_only=True)
    qids = split["A"] + split["B"]
    check(len(qids) == len(set(qids)) == 37, "Duplicate/missing split qids")
    check(set(qids) == {q for q, r in labels.items() if r["cell"] == "RUF"}, "Wrong cohort")
    states = {}
    for qid in qids:
        check(labels[qid]["cag_k0"] and not labels[qid]["cag_k4"], "Wrong endpoints")
        for domain in ("a_clean", "a_hard"):
            row = metadata[labels[qid][f"{domain}_record_id"]]
            check((row["qid"], row["domain"]) == (qid, domain), "Wrong source identity")
            path = ROOT / row["state_path"]
            check(hashlib.sha256(path.read_bytes()).hexdigest() == row["state_sha256"], "Changed per-record state")
            state = torch.load(path, map_location="cpu", weights_only=True)["prompt_state"].double()
            check(state.shape == (4096,) and torch.isfinite(state).all(), "Invalid raw state")
            states[qid, domain] = state
    vectors = {}
    largest_error = 0.0
    for fold in ("A", "B"):
        # Independent PyTorch mean-of-differences via the record-ID join.
        mean = torch.stack([states[q, "a_clean"] - states[q, "a_hard"] for q in split[fold]]).mean(0)
        vectors[fold] = mean / torch.linalg.vector_norm(mean)
        error = float((vectors[fold] - saved[f"v_RUF_{fold}"]).abs().max())
        largest_error = max(largest_error, error)
        check(error < 1e-12, "Direction reconstruction mismatch")
    vnat = torch.load(ROOT / "outputs/extraction_natural.pt", map_location="cpu", weights_only=True)["vectors"][12].double()
    for fold in ("A", "B"):
        cosine = float(torch.nn.functional.cosine_similarity(vectors[fold], vnat, dim=0))
        check(abs(cosine - report["folds"][fold]["cos_vruf_vnat"]) < 1e-12, "Signed cosine mismatch")
    cosine = float(torch.nn.functional.cosine_similarity(vectors["A"], vectors["B"], dim=0))
    check(abs(cosine - report["cos_vruf_A_vruf_B"]) < 1e-12, "Cross-fold cosine mismatch")
    projections = read_rows(OUT / "heldout_projections.jsonl")
    check(len(projections) == len({r["qid"] for r in projections}) == 37, "Projection coverage")
    for row in projections:
        qid, train, heldout = row["qid"], row["train_fold"], row["heldout_fold"]
        check(train != heldout and qid not in split[train] and qid in split[heldout], "Held-out leakage")
        for domain, key in (("a_clean", "k0_projection"), ("a_hard", "k4_projection")):
            check(abs(float(torch.dot(states[qid, domain], vectors[train])) - row[key]) < 1e-12, "Projection mismatch")
    print(json.dumps({"status": "C13_INDEPENDENT_RECORD_GUARD_PASS", "raw_records": len(states),
                      "heldout_rows": len(projections), "max_vector_absolute_error": largest_error,
                      "cos_vruf_A_vruf_B": cosine}, sort_keys=True))


if __name__ == "__main__":
    main()
