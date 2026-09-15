#!/usr/bin/env python3
"""Frozen Cycle 13 Steps 0--1: CPU-only RUF direction fitting and validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def write_json(path, data):
    with Path(path).open("x") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def committed(path, revision="HEAD"):
    relative = Path(path).resolve().relative_to(REPO).as_posix()
    blob = git("show", f"{revision}:{relative}")
    require(hashlib.sha256(blob).hexdigest() == sha(path), f"Uncommitted input: {relative}")


def preflight(config_path):
    cfg = yaml.safe_load(config_path.read_text())
    fixed = {"scope": "revision1_steps0_1_only", "layer": 12, "d_model": 4096,
             "hook_name": "blocks.12.hook_resid_post", "representation_token": "final_prompt_token",
             "direction": "unit_mean_h_k0_minus_h_k4", "arithmetic": "float64_cpu",
             "split_method": "sha256_seed_colon_qid_sort_alternating_A_B"}
    for key, value in fixed.items():
        require(cfg[key] == value, f"Wrong {key}")
    require(not cfg["allow_new_model_calls"] and not cfg["allow_later_steps"], "Scope expansion")
    sources = {key: REPO / value["path"] for key, value in cfg["sources"].items()}
    for key, path in sources.items():
        require(sha(path) == cfg["sources"][key]["sha256"], f"Changed source: {key}")
    baseline = read_json(sources["baseline_freeze"])
    activation = read_json(sources["activation_freeze"])
    manifest = read_json(sources["manifest"])
    require(baseline["status"] == "R0_GO", "Baseline not frozen")
    require(activation["status"] == "ACTIVATION_FREEZE", "Activations not frozen")
    require(manifest["status"] == "COMPLETE", "Incomplete activations")
    for key in ("layer", "hook_name", "representation_token"):
        require(manifest[key] == cfg[key] == activation[key], f"Mismatched {key}")
    require(manifest["no_generation"] and activation["no_generation"], "Wrong extraction")
    require(manifest["completed_records"] == cfg["expected_qa_rows"], "Wrong record count")
    require(baseline["baseline_labels_sha256"] == sha(sources["labels"]), "Label binding")
    require(activation["baseline_labels_sha256"] == sha(sources["labels"]), "Activation labels")
    for key in ("manifest", "metadata", "states"):
        require(activation["qa"][f"{key}_sha256"] == sha(sources[key]), f"Unbound {key}")
    for key in ("metadata", "states"):
        require(manifest[f"{key}_sha256"] == sha(sources[key]), f"Manifest {key}")
    require(manifest["v_nat_sha256"] == activation["v_nat_sha256"] == sha(sources["vnat"]), "v_nat binding")
    labels = read_rows(sources["labels"])
    require(len(labels) == len({r["qid"] for r in labels}) == cfg["expected_qids"], "Cohort count/duplicates")
    ruf = [r for r in labels if r["cell"] == "RUF"]
    require(len(ruf) == cfg["expected_ruf"], "RUF count")
    require(all(r["cag_k0"] is True and r["cag_k4"] is False for r in ruf), "Wrong RUF endpoint")
    metadata = read_rows(sources["metadata"])
    require(len(metadata) == len({r["record_id"] for r in metadata}) == cfg["expected_qa_rows"], "Metadata count/duplicates")
    pairs = {(r["qid"], r["domain"]) for r in metadata}
    expected = {(r["qid"], d) for r in labels for d in ("a_clean", "a_hard", "u_official")}
    require(pairs == expected, "Metadata cohort/domain mismatch")
    by_id = {r["record_id"]: r for r in metadata}
    for row in labels:
        for domain in ("a_clean", "a_hard"):
            entry = by_id[row[f"{domain}_record_id"]]
            require((entry["qid"], entry["domain"]) == (row["qid"], domain), "Record/qid/domain mismatch")
    return cfg, sources, ruf, metadata


def make_split(cfg, ruf):
    seed = cfg["split_seed"]
    qids = sorted((r["qid"] for r in ruf), key=lambda q: (hashlib.sha256(f"{seed}:{q}".encode()).hexdigest(), q))
    return {"schema_version": 1, "seed": seed, "method": cfg["split_method"],
            "A": qids[::2], "B": qids[1::2],
            "roles": {"A": "train A, evaluate B", "B": "train B, evaluate A"},
            "labels_sha256": cfg["sources"]["labels"]["sha256"]}


def unit(vector):
    norm = float(np.linalg.norm(vector))
    require(np.isfinite(vector).all() and norm > 0, "Nonfinite/zero direction")
    return vector / norm


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    require(len(values) > 1 and np.isfinite(values).all(), "Invalid summary data")
    return {"n": len(values), "mean": float(values.mean()),
            "std": float(values.std(ddof=1)), "positive_count": int((values > 0).sum()),
            "quantiles": dict(zip(("min", "q025", "q25", "median", "q75", "q975", "max"),
                                  map(float, np.quantile(values, [0, .025, .25, .5, .75, .975, 1]))))}


def empirical(observed, null, two_sided=False):
    values = np.abs(null) if two_sided else null
    target = abs(observed) if two_sided else observed
    return float((1 + np.count_nonzero(values >= target)) / (len(values) + 1))


def calculate(cfg, sources, metadata, split):
    # No early-decode features, repair outputs, model loading, or generation.
    bundle = torch.load(sources["states"], map_location="cpu", weights_only=True)
    states = bundle["prompt_states"].to(torch.float64).numpy()
    require(states.shape == (cfg["expected_qa_rows"], cfg["d_model"]), "State shape")
    require(np.isfinite(states).all(), "Nonfinite prompt states")
    require([int(x) for x in bundle["prompt_tokens"]] == [r["prompt_tokens"] for r in metadata], "Tensor/metadata order")
    index = {(row["qid"], row["domain"]): i for i, row in enumerate(metadata)}
    qids = {f: split[f] for f in ("A", "B")}
    delta = {f: np.stack([states[index[(q, "a_clean")]] - states[index[(q, "a_hard")]] for q in qids[f]]) for f in qids}
    means = {f: delta[f].mean(axis=0) for f in qids}
    vectors = {f: unit(means[f]) for f in qids}
    natural = torch.load(sources["vnat"], map_location="cpu", weights_only=True)["vectors"][cfg["layer"]].to(torch.float64).numpy()
    require(natural.shape == (cfg["d_model"],), "v_nat shape")
    vnat = unit(natural)
    cross_cos = float(vectors["A"] @ vectors["B"])
    fold_reports, projections = {}, []
    for train, heldout in (("A", "B"), ("B", "A")):
        cos = float(vectors[train] @ vnat)
        fold_reports[train] = {"train_n": len(qids[train]), "heldout_fold": heldout,
            "heldout_n": len(qids[heldout]), "raw_mean_norm": float(np.linalg.norm(means[train])),
            "cos_vruf_vnat": cos, "cos_vruf_negative_vnat": -cos,
            "heldout_paired_projection": summary(delta[heldout] @ vectors[train])}
        for q in qids[heldout]:
            h0, h4 = (states[index[(q, d)]] for d in ("a_clean", "a_hard"))
            projections.append({"qid": q, "train_fold": train, "heldout_fold": heldout,
                "k0_projection": float(h0 @ vectors[train]), "k4_projection": float(h4 @ vectors[train]),
                "k0_minus_k4_projection": float((h0 - h4) @ vectors[train]),
                "vnat_k0_minus_k4_projection": float((h0 - h4) @ vnat)})
    # Isotropic geometry, not a label-permutation or specificity null.
    rng = np.random.Generator(np.random.PCG64(cfg["null_seed"]))
    columns = ["cross_cos", "A_cos_vnat", "B_cos_vnat", "A_to_B_mean_projection", "B_to_A_mean_projection"]
    null = np.empty((cfg["null_count"], len(columns)), dtype=np.float64)
    for start in range(0, len(null), cfg["null_batch_size"]):
        stop = min(start + cfg["null_batch_size"], len(null))
        random = rng.standard_normal((stop - start, 2, cfg["d_model"]))
        random /= np.linalg.norm(random, axis=-1, keepdims=True)
        null[start:stop] = np.column_stack([
            np.einsum("ij,ij->i", random[:, 0], random[:, 1]),
            random[:, 0] @ vnat, random[:, 1] @ vnat,
            random[:, 0] @ means["B"], random[:, 1] @ means["A"]])
    null_report = {name: summary(null[:, j]) for j, name in enumerate(columns)}
    for train, j in (("A", 1), ("B", 2)):
        fold_reports[train]["cosine_geometric_null_p_two_sided"] = empirical(fold_reports[train]["cos_vruf_vnat"], null[:, j], True)
        fold_reports[train]["heldout_geometric_null_p_upper"] = empirical(fold_reports[train]["heldout_paired_projection"]["mean"], null[:, j + 2])
    report = {"scope": cfg["scope"], "quality_status": "C13_STEP1_COMPLETE_FINITE",
        "n_ruf": cfg["expected_ruf"], "layer": cfg["layer"], "representation_token": cfg["representation_token"],
        "direction_definition": "normalize(mean(h_k0 - h_k4))", "vnat_positive_sign": "natural SER",
        "cos_vruf_A_vruf_B": cross_cos, "cross_cos_geometric_null_p_upper": empirical(cross_cos, null[:, 0]),
        "folds": fold_reports, "null": null_report, "null_columns": columns,
        "null_seed": cfg["null_seed"], "null_count": cfg["null_count"],
        "null_interpretation": "Unit isotropic random directions; unadjusted descriptive geometric comparisons, not RUF-specificity or causal evidence.",
        "new_model_calls": 0, "later_steps_opened": False}
    tensors = {f"v_RUF_{f}": torch.from_numpy(vectors[f]) for f in qids}
    tensors.update({f"raw_mean_{f}": torch.from_numpy(means[f]) for f in qids})
    tensors["v_nat_unit"] = torch.from_numpy(vnat)
    return report, projections, tensors, null


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "verify"))
    parser.add_argument("--config", type=Path, default=REPO / "configs/cycle13_ruf_direction.yaml")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg, sources, ruf, metadata = preflight(args.config)
    root = REPO / cfg["output_root"]
    require(root.resolve() == REPO / "outputs/cycle13_ruf_direction", "Wrong output scope")
    split_path = root / "split.json"
    expected_split = make_split(cfg, ruf)
    if args.command == "freeze":
        require(not root.exists(), "Output root exists; refusing to replace frozen split")
        root.mkdir()
        write_json(split_path, expected_split)
        print(json.dumps({"status": "SPLIT_FROZEN", "A": len(expected_split["A"]), "B": len(expected_split["B"]), "split_sha256": sha(split_path)}))
        return
    split = read_json(split_path)
    require(split == expected_split, "Split changed")
    require(not set(split["A"]) & set(split["B"]), "Train/held-out overlap")
    report_path = root / "report.json"
    if args.command == "run":
        require(not any((root / f).exists() for f in ("report.json", "directions.pt", "heldout_projections.jsonl", "random_null.npy")), "Results exist")
        revision = git("rev-parse", "HEAD").decode().strip()
        for path in (args.config, SCRIPT, split_path, REPO / "RSD.md"):
            committed(path)
    else:
        revision = read_json(report_path)["pre_execution_commit"]
        for path in (args.config, SCRIPT, split_path):
            committed(path, revision)
    report, projections, tensors, null = calculate(cfg, sources, metadata, split)
    report.update({"pre_execution_commit": revision, "split_sha256": sha(split_path),
                   "config_sha256": sha(args.config), "script_sha256": sha(SCRIPT), "sources": cfg["sources"]})
    if args.command == "run":
        tensors["split_sha256"] = sha(split_path)
        torch.save(tensors, root / "directions.pt")
        with (root / "heldout_projections.jsonl").open("x") as handle:
            for row in projections:
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        with (root / "random_null.npy").open("xb") as handle:
            np.save(handle, null, allow_pickle=False)
        report["artifacts"] = {name: {"sha256": sha(root / name), "bytes": (root / name).stat().st_size}
                               for name in ("directions.pt", "heldout_projections.jsonl", "random_null.npy")}
        write_json(report_path, report)
        print(json.dumps({"status": report["quality_status"], "cos_A_B": report["cos_vruf_A_vruf_B"], "folds": report["folds"]}, indent=2))
    else:
        stored = read_json(report_path)
        artifacts = stored.pop("artifacts")
        require(stored == report, "Report replay mismatch")
        for name, details in artifacts.items():
            require(sha(root / name) == details["sha256"], f"Changed artifact {name}")
            require((root / name).stat().st_size == details["bytes"], f"Artifact size {name}")
        actual = torch.load(root / "directions.pt", map_location="cpu", weights_only=True)
        require(actual.pop("split_sha256") == sha(split_path), "Vector split binding")
        require(actual.keys() == tensors.keys(), "Vector keys")
        for key in tensors:
            require(torch.equal(actual[key], tensors[key]), f"Vector replay {key}")
        require(read_rows(root / "heldout_projections.jsonl") == projections, "Projection replay")
        require(np.array_equal(np.load(root / "random_null.npy", allow_pickle=False), null), "Null replay")
        print("C13_STEP1_VERIFY_PASS: hashes, identities, split, signs, vectors, all 37 held-out rows, and 10000 random nulls replay exactly")


if __name__ == "__main__":
    main()
