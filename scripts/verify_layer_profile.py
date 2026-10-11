"""Independently verify the saved layer profile without importing its statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata
import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rank_auc(scores, y):
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if not n1 or not n0:
        return None
    return float((rankdata(scores)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()
    root = args.root.resolve()
    preflight = json.loads((root / "logs/cycle39_layer_profile_preflight.json").read_text())
    result = json.loads((root / "outputs/figures/layer_profile.json").read_text())
    for path, meta in preflight["inputs"].items():
        assert digest(root / path) == meta["sha256"], path
    for path, sha in result["provenance"]["inputs_sha256"].items():
        assert digest(root / path) == sha, path
    assert digest(root / "layer_profile.py") == result["provenance"]["script_sha256"]
    bundle = torch.load(root / "outputs/load_modulation_finedose_resid.pt", map_location="cpu", weights_only=True)
    rows = bundle["rows"]
    labels = [json.loads(x) for x in (root / "outputs/load_modulation_finedose_labels.jsonl").read_text().splitlines()]
    lab = {(r["qid"], int(r["k"])): r for r in labels}
    row_index = {(r["qid"], int(r["k"])): i for i, r in enumerate(rows)}
    qids = sorted({r["qid"] for r in rows})
    assert len(row_index) == len(lab) == len(rows) == result["n_conditions"] == 600
    assert set(row_index) == set(lab)
    assert len(qids) == result["n_paired_questions"] == 150
    assert result["k_high"] == 4 and result["provenance"]["mark_layer"] == 12
    assert len(result["per_layer"]) == 32
    y = np.array([int(lab[(r["qid"], int(r["k"]))]["label"] in ("LAZY", "SER")) for r in rows])
    cell_keys = [(int(r["hop"]), int(r["k"])) for r in rows]
    cells = [np.array([x == key for x in cell_keys]) for key in sorted(set(cell_keys))]
    i0 = [row_index[(q, 0)] for q in qids]
    i4 = [row_index[(q, 4)] for q in qids]
    disc = json.loads((root / "outputs/natural_layer_separation.json").read_text())
    disc = {r["layer"]: r for r in disc["per_layer"]}
    checks = 0
    max_abs_error = 0.0
    for L, entry in enumerate(result["per_layer"]):
        assert entry["layer"] == L
        resid = bundle["resid"][L].double()
        norm = torch.linalg.vector_norm(resid, dim=-1).numpy()
        nat = bundle["projections"]["nat"]["dot"][L].double().numpy() / norm
        rnd = bundle["projections"]["random"]["dot"][L].double().numpy() / norm
        numerator = denominator = 0.0
        for mask in cells:
            yc = y[mask]
            weight = int(yc.sum()) * int((1 - yc).sum())
            if weight:
                numerator += rank_auc(nat[mask], yc) * weight
                denominator += weight
        change = (nat[i4] - rnd[i4]) - (nat[i0] - rnd[i0])
        sem = np.sqrt(np.sum((change - change.mean()) ** 2) / (len(change) * (len(change) - 1)))
        expected = {"discovery_cohen_d": disc[L]["cohen_d"], "discovery_auc": disc[L]["auc"],
                    "heldout_auroc": rank_auc(nat, y), "heldout_auroc_within_cells": numerator / denominator,
                    "push_minus_random_mean": float(change.mean()), "push_minus_random_sem": float(sem),
                    "push_minus_random_t": float(change.mean() / sem) if sem > 0 else None}
        for key, value in expected.items():
            if value is None:
                assert entry[key] is None, (L, key)
            else:
                assert np.isclose(entry[key], value, atol=1e-10, rtol=1e-9), (L, key, entry[key], value)
                max_abs_error = max(max_abs_error, abs(entry[key] - value))
            checks += 1
    for h, summary in result["hop_breakdown"].items():
        counts = np.zeros((2, 2), dtype=int)
        for q in qids:
            if int(lab[(q, 0)]["hop"]) != int(h):
                continue
            a, b = [int(lab[(q, k)]["label"] in ("LAZY", "SER")) for k in (0, 4)]
            counts[a, b] += 1
        assert summary["to_ser"] == counts[0, 1]
        assert summary["away"] == counts[1, 0]
        assert summary["stable_ser"] == counts[1, 1]
        assert summary["stable_diligent"] == counts[0, 0]
        assert summary["n_pairs"] == counts.sum() == 50
        discordant = int(counts[0, 1] + counts[1, 0])
        p = binomtest(int(counts[0, 1]), discordant).pvalue if discordant else 1.0
        assert np.isclose(p, summary["mcnemar_p"], atol=1e-15)
        for k, rate in summary["ser_by_k"].items():
            ys = [int(r["label"] in ("LAZY", "SER")) for r in labels if int(r["hop"]) == int(h) and int(r["k"]) == int(k)]
            assert rate == {"n": len(ys), "ser": sum(ys), "rate": sum(ys) / len(ys)}
    previous = json.loads((root / "outputs/natural_ser_auroc_validation.json").read_text())["fine_dose_heldout"]
    l12 = result["per_layer"][12]
    deltas = {"pooled_auroc": abs(l12["heldout_auroc"] - previous["raw_cos_nat"]["auroc"]),
              "within_cell_auroc": abs(l12["heldout_auroc_within_cells"] - previous["within_hop_k_cos_nat"]["auroc"])}
    assert max(deltas.values()) <= 1e-6, deltas
    files = ["outputs/figures/layer_profile.json", "outputs/figures/layer_profile.pdf", "outputs/figures/layer_profile.png"]
    for p in files:
        assert (root / p).stat().st_size > 1000, p
    report = {"status": "PASS", "per_layer_scalar_checks": checks, "max_absolute_arithmetic_error": max_abs_error,
              "historical_L12_replication_absolute_errors": deltas, "hop_groups_verified": 3,
              "inputs_unchanged": True, "model_calls": 0,
              "method": "SciPy midrank AUROC and binomial tests; independent tensor norms and paired arithmetic; same Codex author, not external review.",
              "artifacts": {p: {"bytes": (root / p).stat().st_size, "sha256": digest(root / p)} for p in files}}
    (root / "logs/cycle39_layer_profile_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
