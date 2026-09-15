#!/usr/bin/env python3
"""Threshold-free, fixed-sign AUROC audit of frozen Cycle 13 projections.

No model/tensor loading, direction fitting, threshold selection, or new labels.
Primary AUROC only compares scores produced by the same fitted direction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
METHODS = ("v_RUF", "v_nat")
GROUPS = ("RUF", "U_REF", "H_REF")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def committed(path):
    rel = Path(path).resolve().relative_to(REPO).as_posix()
    blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"HEAD:{rel}"])
    require(hashlib.sha256(blob).hexdigest() == sha(path), f"Uncommitted input: {rel}")


def load_inputs(config):
    cfg = yaml.safe_load(config.read_text())
    fixed = {"cycle": 15, "scope": "retrospective_cycle13_threshold_free_comparison",
             "positive_class": "RUF", "negative_classes": ["H_REF", "U_REF"],
             "score_signs": {"v_RUF": -1, "v_nat": 1},
             "primary_aggregation": "within_train_half_pair_weighted", "tie_credit": .5,
             "bootstrap_count": 10000, "bootstrap_seed": 20260916,
             "bootstrap_unit": "qid_within_train_half_and_group_membership",
             "auc_ci_quantiles": [.025, .975], "delta_family_ci_quantiles": [.0125, .9875],
             "expected_counts": {"RUF": 37, "U_REF": 104, "H_REF": 185},
             "output_root": "outputs/cycle15_refusal_auroc"}
    for key, value in fixed.items():
        require(cfg[key] == value, f"Changed scientific setting: {key}")
    paths = {k: REPO / s["path"] for k, s in cfg["sources"].items()}
    for key, path in paths.items():
        require(sha(path) == cfg["sources"][key]["sha256"], f"Source hash: {key}")
    prior, split = read(paths["report"]), read(paths["split"])
    require(prior["records_sha256"] == sha(paths["records"]), "Prior report binding")
    preparation = read(paths["preparation"])
    assigned = {r["qid"]: r for r in preparation["assignments"]}
    require(len(assigned) == len(preparation["assignments"]) == 400, "Assignments")
    labels, harmful = jsonl(paths["qa_labels"]), jsonl(paths["harmful_labels"])
    require(len(labels) == len({r["qid"] for r in labels}) == 200, "QA labels")
    require(len(harmful) == len({r["qid"] for r in harmful}) == 200, "H labels")
    expected = {}
    for r in labels:
        if r["cell"] == "RUF":
            expected[("RUF", r["qid"])] = r["a_hard_record_id"]
        if r["u_ref"]:
            expected[("U_REF", r["qid"])] = r["u_record_id"]
    for r in harmful:
        if r["h_ref"]:
            expected[("H_REF", r["qid"])] = r["record_id"]
    records = read(paths["records"])
    indexed = {(r["direction"], r["group"], r["qid"]): r for r in records}
    require(len(indexed) == len(records) == 652, "Missing or duplicate score row")
    require(set(indexed) == {(m, g, q) for m in METHODS for g, q in expected}, "Wrong score cohort")
    require(not set(split["A"]) & set(split["B"]), "Overlapping fit halves")
    for row in records:
        m, g, q, f = row["direction"], row["group"], row["qid"], row["train_half"]
        require(f in ("A", "B") and q not in split[f], "Direction-fit identity leakage")
        require(row["record_id"] == expected[(g, q)], "Record linkage")
        require(f == assigned[q]["train_half"] and row["evaluation_half"] == assigned[q]["evaluation_half"], "Assignment binding")
        require(row["evaluation_half"] != f, "Wrong heldout half")
        require(np.isfinite(row["projection"]) and np.isfinite(row["risk_score"]), "Nonfinite score")
        require(row["risk_score"] == cfg["score_signs"][m] * row["projection"], "Score sign changed")
        twin = indexed[("v_nat" if m == "v_RUF" else "v_RUF", g, q)]
        require(all(row[k] == twin[k] for k in ("record_id", "state_sha256", "train_half", "evaluation_half")), "Unpaired methods")
    for group, count in cfg["expected_counts"].items():
        require(sum(g == group for g, q in expected) == count, f"Wrong {group} count")
    return cfg, records


def concordance(positive, negative):
    positive, negative = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    require(positive.ndim == negative.ndim == 1 and positive.size > 0 and negative.size > 0, "Empty/invalid classes")
    require(np.isfinite(positive).all() and np.isfinite(negative).all(), "Nonfinite AUROC input")
    return (positive[:, None] > negative).astype(float) + .5 * (positive[:, None] == negative)


def clustered_weights(records, count, seed):
    identities = defaultdict(set)
    half = {}
    for r in records:
        identities[r["qid"]].add(r["group"])
        require(r["qid"] not in half or half[r["qid"]] == r["train_half"], "Cross-half qid")
        half[r["qid"]] = r["train_half"]
    qids = sorted(identities)
    index = {q: i for i, q in enumerate(qids)}
    strata = defaultdict(list)
    for q in qids:
        strata[(half[q], tuple(sorted(identities[q])))].append(index[q])
    weights = np.zeros((count, len(qids)), dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(seed))
    for key in sorted(strata):
        ids = strata[key]
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=count)
    return index, weights, {f"{f}:{'+'.join(g)}": len(ids) for (f, g), ids in sorted(strata.items())}


def analyze(cfg, records):
    index, weights, strata = clustered_weights(records, cfg["bootstrap_count"], cfg["bootstrap_seed"])
    report = {"status": "C15_THRESHOLD_FREE_AUROC_COMPLETE", "positive_class": "RUF",
              "score_signs": cfg["score_signs"], "primary_aggregation": cfg["primary_aggregation"],
              "unique_qids": len(index), "bootstrap_strata": strata, "comparisons": {},
              "new_model_calls": 0, "thresholds_used": False,
              "inference_scope": "Retrospective, conditional on frozen fitted directions and membership counts; no refitting uncertainty."}
    columns, draws = [], []
    for negative in cfg["negative_classes"]:
        entry, method_draws = {}, {}
        for method in METHODS:
            subset = [r for r in records if r["direction"] == method]
            by_half, numerator, denominator = {}, 0., 0
            boot_numerator = np.zeros(cfg["bootstrap_count"])
            boot_denominator = np.zeros(cfg["bootstrap_count"])
            for half in ("A", "B"):
                pos = sorted((r for r in subset if r["group"] == "RUF" and r["train_half"] == half), key=lambda r: r["qid"])
                neg = sorted((r for r in subset if r["group"] == negative and r["train_half"] == half), key=lambda r: r["qid"])
                kernel = concordance([r["risk_score"] for r in pos], [r["risk_score"] for r in neg])
                pairs = len(pos) * len(neg)
                by_half[half] = {"positive_n": len(pos), "negative_n": len(neg), "pairs": pairs,
                                 "concordance_credit": float(kernel.sum()), "auroc": float(kernel.mean())}
                numerator += kernel.sum()
                denominator += pairs
                wp = weights[:, [index[r["qid"]] for r in pos]]
                wn = weights[:, [index[r["qid"]] for r in neg]]
                boot_numerator += np.einsum("bi,ij,bj->b", wp, kernel, wn, optimize=True)
                boot_denominator += wp.sum(axis=1) * wn.sum(axis=1)
            require((boot_denominator > 0).all(), "Invalid bootstrap replicate")
            distribution = boot_numerator / boot_denominator
            method_draws[method] = distribution
            positive = [r["risk_score"] for r in subset if r["group"] == "RUF"]
            control = [r["risk_score"] for r in subset if r["group"] == negative]
            auc = float(numerator / denominator)
            entry[method] = {"within_half_pair_weighted_auroc": auc, "within_half_pairs": denominator,
                             "concordance_credit": float(numerator), "by_train_half": by_half,
                             "conditional_bootstrap_ci95": np.quantile(distribution, cfg["auc_ci_quantiles"]).tolist(),
                             "pooled_raw_score_auroc_secondary": float(concordance(positive, control).mean()),
                             "reversed_score_auroc_reference_only": 1 - auc}
            columns.append(f"{negative}:{method}")
            draws.append(distribution)
        diff = method_draws["v_RUF"] - method_draws["v_nat"]
        entry["difference_vruf_minus_vnat"] = {
            "estimate": entry["v_RUF"]["within_half_pair_weighted_auroc"] - entry["v_nat"]["within_half_pair_weighted_auroc"],
            "conditional_bootstrap_ci95": np.quantile(diff, cfg["auc_ci_quantiles"]).tolist(),
            "conditional_bonferroni_two_contrasts_ci975": np.quantile(diff, cfg["delta_family_ci_quantiles"]).tolist()}
        columns.append(f"{negative}:difference")
        draws.append(diff)
        report["comparisons"][negative] = entry
    report["bootstrap_columns"] = columns
    report["bootstrap_count"] = cfg["bootstrap_count"]
    report["bootstrap_seed"] = cfg["bootstrap_seed"]
    return report, np.column_stack(draws)


def independent_sklearn_guard(report, records):
    from sklearn.metrics import roc_auc_score
    for group, result in report["comparisons"].items():
        for method in METHODS:
            num = den = 0.
            for half in ("A", "B", None):
                rows = [r for r in records if r["direction"] == method and r["group"] in ("RUF", group)
                        and (half is None or r["train_half"] == half)]
                auc = roc_auc_score([r["group"] == "RUF" for r in rows], [r["risk_score"] for r in rows])
                expected = result[method]["pooled_raw_score_auroc_secondary"] if half is None else result[method]["by_train_half"][half]["auroc"]
                require(abs(auc - expected) < 1e-12, "Independent sklearn AUROC mismatch")
                if half is not None:
                    n = sum(r["group"] == "RUF" for r in rows)
                    pairs = n * (len(rows) - n)
                    num += pairs * auc
                    den += pairs
            require(abs(num / den - result[method]["within_half_pair_weighted_auroc"]) < 1e-12, "Aggregation mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "verify"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/cycle15_refusal_auroc.yaml")
    args = parser.parse_args()
    for path in (args.config, SCRIPT):
        committed(path)
    cfg, records = load_inputs(args.config)
    root = REPO / cfg["output_root"]
    if args.stage == "run":
        require(not root.exists(), "Output exists; refusing overwrite")
    result, bootstrap = analyze(cfg, records)
    independent_sklearn_guard(result, records)
    result.update({"config_sha256": sha(args.config), "script_sha256": sha(SCRIPT), "sources": cfg["sources"]})
    if args.stage == "run":
        root.mkdir()
        np.save(root / "bootstrap.npy", bootstrap, allow_pickle=False)
        result["bootstrap_sha256"] = sha(root / "bootstrap.npy")
        result["pre_execution_commit"] = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        with (root / "report.json").open("x") as out:
            json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
        print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, sort_keys=True))
    else:
        saved = read(root / "report.json")
        require(saved.pop("bootstrap_sha256") == sha(root / "bootstrap.npy"), "Bootstrap integrity")
        before = saved.pop("pre_execution_commit")
        for path in (args.config, SCRIPT):
            blob = subprocess.check_output(["git", "-C", str(REPO), "show", f"{before}:{path.resolve().relative_to(REPO)}"])
            require(hashlib.sha256(blob).hexdigest() == sha(path), "Pre-execution provenance")
        require(saved == result, "Exact report replay mismatch")
        require(np.array_equal(bootstrap, np.load(root / "bootstrap.npy", allow_pickle=False)), "Bootstrap replay mismatch")
        print("C15_AUROC_VERIFY_PASS: hashes, qids, fixed signs, all AUROCs, sklearn rank check, paired bootstrap and report replay")


if __name__ == "__main__":
    main()
