#!/usr/bin/env python3
"""Cycle 14: frozen A.4 document-share measurement using Cycle 12 hooks."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cycle12_routing_common import (  # noqa: E402
    hash_ints, load_subject, read_json, read_jsonl, save_tensor_atomic,
    sha256_file, write_json_atomic, write_jsonl_atomic,
)

CONFIG = ROOT / "configs/cycle14_attention_share.yaml"
SCRIPT = Path(__file__).resolve()
SITES = ("assistant_boundary", "final_question", "first_output_token")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode().strip()


def committed(path):
    rel = Path(path).resolve().relative_to(ROOT).as_posix()
    raw = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"])
    require(hashlib.sha256(raw).hexdigest() == sha256_file(Path(path)), f"Uncommitted: {rel}")


def setup():
    cfg = yaml.safe_load(CONFIG.read_text())
    require(cfg["layers"] == [9, 12] and cfg["heads"] == 32, "Layer/head change")
    require(cfg["conditions"] == ["k0", "k4R"], "Condition change")
    require(tuple(cfg["sites"]) == SITES, "Site change")
    for key in ("source_config", "official_paths", "step1_gate"):
        require(sha256_file(ROOT / cfg[key]) == cfg[key + "_sha256"], f"Changed {key}")
    require(read_json(ROOT / cfg["step1_gate"])["status"] == "CYCLE12_STEP1_PASS", "Step 1 not passed")
    out = ROOT / cfg["output"]
    return cfg, out


def project(cfg):
    rows = read_jsonl(ROOT / cfg["official_paths"])
    require(len(rows) == len({r["qid"] for r in rows}) == 200, "Wrong source cohort")
    result = []
    for row in rows:
        if row["cell"] not in cfg["cells"]:
            continue
        record = {k: row[k] for k in ("qid", "cell", "fold", "hop")}
        record["conditions"] = {}
        for condition in cfg["conditions"]:
            c = row["conditions"][condition]
            docs = [{k: d[k] for k in ("order", "official_idx", "is_supporting", "content_token_indices")}
                    for d in c["paragraphs"]]
            ids = c["prompt_token_ids"]
            require(hash_ints(ids) == c["prompt_token_ids_sha256"], "Token hash")
            all_indices = [i for d in docs for i in d["content_token_indices"]]
            require(len(all_indices) == len(set(all_indices)), "Overlapping documents")
            require(all(d["content_token_indices"] for d in docs), "Empty document")
            require(min(all_indices) >= 0 and max(all_indices) < c["recipient"], "Noncausal document")
            require(sum(not d["is_supporting"] for d in docs) == (0 if condition == "k0" else 4), "Distractor count")
            gold = sorted(i for d in docs if d["is_supporting"] for i in d["content_token_indices"])
            require(gold == c["support_token_indices"], "Gold support union differs")
            require(c["assistant_boundary_recipient"] == len(ids) - 1, "Boundary index")
            record["conditions"][condition] = {
                "prompt_token_ids": ids, "prompt_token_ids_sha256": hash_ints(ids),
                "final_question": c["recipient"], "assistant_boundary": len(ids) - 1,
                "first_output_token": len(ids), "documents": docs,
                "frozen_first_output_id": row["cached_baselines"][condition]["retokenized_output_token_ids"][0],
            }
        gold0 = record["conditions"]["k0"]["documents"]
        gold4 = [d for d in record["conditions"]["k4R"]["documents"] if d["is_supporting"]]
        require(gold0 == gold4, "Gold documents changed across load")
        result.append(record)
    require(dict(Counter(r["cell"] for r in result)) == cfg["cells"], "Wrong subset counts")
    return sorted(result, key=lambda r: r["qid"])


def prepare():
    cfg, out = setup()
    rows = project(cfg)
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.jsonl"
    require(not inputs.exists(), "Inputs already frozen")
    write_jsonl_atomic(inputs, rows)
    write_json_atomic(out / "input_manifest.json", {
        "status": "C14_INPUT_FREEZE", "config_sha256": sha256_file(CONFIG),
        "inputs_sha256": sha256_file(inputs), "qids": len(rows), "cells": cfg["cells"],
        "source_sha256": cfg["official_paths_sha256"], "model_forward": False,
    })
    print(json.dumps({"status": "C14_INPUT_FREEZE", "qids": len(rows)}), flush=True)


def frozen_inputs():
    cfg, out = setup()
    manifest = read_json(out / "input_manifest.json")
    require(manifest["config_sha256"] == sha256_file(CONFIG), "Unbound config")
    require(manifest["inputs_sha256"] == sha256_file(out / "inputs.jsonl"), "Input hash")
    rows = read_jsonl(out / "inputs.jsonl")
    require(rows == project(cfg), "Input projection differs")
    for path in (CONFIG, SCRIPT, out / "inputs.jsonl", out / "input_manifest.json",
                 ROOT / "scripts/cycle12_routing_common.py"):
        committed(path)
    return cfg, out, rows


def document_metrics(attention, documents):
    """A.4 arithmetic, CPU float64; attention is [query heads, key tokens]."""
    a = np.asarray(attention, dtype=np.float64)
    require(a.ndim == 2 and np.isfinite(a).all() and (a >= 0).all(), "Invalid attention")
    require(np.max(np.abs(a.sum(axis=1) - 1)) < 0.01, "Attention row sum")
    spans = [d["content_token_indices"] for d in documents]
    flat = [i for span in spans for i in span]
    require(all(spans) and len(flat) == len(set(flat)), "Empty/overlapping spans")
    require(min(flat) >= 0 and max(flat) < a.shape[1], "Span outside keys")
    mass = np.stack([a[:, span].sum(axis=1) for span in spans], axis=1)
    density = mass / np.asarray([len(span) for span in spans])[None, :]
    require((density.sum(axis=1) > 0).all(), "Zero document budget")
    head_shares = density / density.sum(axis=1, keepdims=True)
    layer_density = density.mean(axis=0)
    layer_shares = layer_density / layer_density.sum()
    gold = np.array([d["is_supporting"] for d in documents], dtype=bool)
    require(gold.any(), "No gold documents")
    return {
        "gold_share": float(layer_shares[gold].sum()),
        "document_shares": layer_shares.tolist(),
        "head_document_shares": head_shares.tolist(),
        "head_gold_shares": head_shares[:, gold].sum(axis=1).tolist(),
        "mean_head_gold_share": float(head_shares[:, gold].sum(axis=1).mean()),
        "raw_gold_mass": float(mass[:, gold].sum(axis=1).mean()),
        "raw_document_mass": float(mass.sum(axis=1).mean()),
        "min_gold_document_share": float(layer_shares[gold].min()),
        "document_mean_token_attention": layer_density.tolist(),
        "attention_row_sum_max_error": float(np.max(np.abs(a.sum(axis=1) - 1))),
    }


def capture(model, c, layers):
    device = next(model.parameters()).device
    tokens = torch.tensor([c["prompt_token_ids"]], device=device)
    captured = {}

    def hooks_for(sites):
        hooks = []
        for layer in layers:
            def hook(pattern, hook, layer=layer):
                for site in sites:
                    index = c[site]
                    # Clone: retaining a view would retain the quadratic map.
                    captured[f"{site}:{layer}"] = pattern[0, :, index, :index + 1].detach().cpu().clone()
                return pattern
            hooks.append((f"blocks.{layer}.attn.hook_pattern", hook))
        return hooks

    with torch.inference_mode():
        logits = model.run_with_hooks(tokens, return_type="logits",
                                      fwd_hooks=hooks_for(SITES[:2]))
        first = int(logits[0, -1].argmax())
        del logits
        require(first == c["frozen_first_output_id"], "Native first-token replay failed")
        extended = torch.cat([tokens, torch.tensor([[first]], device=device)], dim=1)
        model.run_with_hooks(extended, return_type=None, stop_at_layer=max(layers) + 1,
                             fwd_hooks=hooks_for(SITES[2:]))
    require(len(captured) == 6, "Incomplete capture")
    return captured


def record_path(out, qid):
    return out / "records" / (hashlib.sha256(qid.encode()).hexdigest() + ".pt")


def capture_fingerprint(script_source, common_source):
    """Identify numerical capture code while allowing reporting/guard hardening."""
    selected = []
    for node in ast.parse(script_source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any(a.name == "torch" for a in node.names):
                selected.append(ast.dump(node, include_attributes=False))
        elif isinstance(node, ast.FunctionDef) and node.name == "capture":
            selected.append(ast.dump(node, include_attributes=False))
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SITES" for t in node.targets):
            selected.append(ast.dump(node, include_attributes=False))
    require(len(selected) == 3, "Missing capture dependency in source fingerprint")
    return hashlib.sha256(("\n".join(selected) + "\n" + common_source).encode()).hexdigest()


@lru_cache(maxsize=32)
def committed_capture_fingerprint(revision):
    require(len(revision) == 40 and all(c in "0123456789abcdef" for c in revision), "Invalid capture commit")
    sources = [subprocess.check_output(["git", "-C", str(ROOT), "show", f"{revision}:{p}"]).decode()
               for p in ("scripts/measure_cycle14_attention_share.py", "scripts/cycle12_routing_common.py")]
    return capture_fingerprint(*sources)


def validate_capture_lineage(bundle):
    expected = capture_fingerprint(SCRIPT.read_text(), (ROOT / "scripts/cycle12_routing_common.py").read_text())
    require(committed_capture_fingerprint(bundle["code_commit"]) == expected,
            "Saved record uses a different numerical capture implementation")


def validate_bundle(bundle, row, cfg, input_hash):
    require(bundle["qid"] == row["qid"], "Wrong saved qid")
    require(bundle["config_sha256"] == sha256_file(CONFIG) and bundle["inputs_sha256"] == input_hash, "Stale capture")
    require(bundle["first_token_replay"] is True, "Missing successful first-token replay")
    validate_capture_lineage(bundle)
    for condition in cfg["conditions"]:
        c = row["conditions"][condition]
        for site in SITES:
            for layer in cfg["layers"]:
                a = bundle["attention"][condition][f"{site}:{layer}"]
                require(tuple(a.shape) == (32, c[site] + 1), "Wrong captured shape")
                document_metrics(a.float().numpy(), c["documents"])


def worker(shard, nshards):
    cfg, out, rows = frozen_inputs()
    run_commit = git("rev-parse", "HEAD")
    require(0 <= shard < nshards, "Invalid shard")
    subset = rows[shard::nshards]
    input_hash = sha256_file(out / "inputs.jsonl")
    todo = [r for r in subset if not record_path(out, r["qid"]).exists()]
    for r in subset:
        if record_path(out, r["qid"]).exists():
            validate_bundle(torch.load(record_path(out, r["qid"]), weights_only=True), r, cfg, input_hash)
    started = time.time()
    print(json.dumps({"stage": "loading", "shard": shard, "pending": len(todo)}), flush=True)
    if todo:
        torch.set_num_threads(4)
        source = yaml.safe_load((ROOT / cfg["source_config"]).read_text())
        subject = load_subject(source)
        model = subject.model
        for i, row in enumerate(todo):
            t = time.time()
            bundle = {"qid": row["qid"], "config_sha256": sha256_file(CONFIG),
                      "inputs_sha256": input_hash, "code_commit": run_commit,
                      "attention": {}, "first_token_replay": True}
            for condition in cfg["conditions"]:
                bundle["attention"][condition] = capture(model, row["conditions"][condition], cfg["layers"])
            validate_bundle(bundle, row, cfg, input_hash)
            path = record_path(out, row["qid"])
            require(not path.exists(), "Refusing record overwrite")
            save_tensor_atomic(path, bundle)
            print(json.dumps({"shard": shard, "completed": i + 1, "total": len(todo),
                              "qid": row["qid"], "seconds": round(time.time() - t, 2)}), flush=True)
    manifest = {"status": "C14_SHARD_COMPLETE", "shard": shard, "num_shards": nshards,
                "seconds": time.time() - started, "config_sha256": sha256_file(CONFIG),
                "inputs_sha256": input_hash, "records": [
                    {"qid": r["qid"], "sha256": sha256_file(record_path(out, r["qid"]))} for r in subset]}
    write_json_atomic(out / f"shard_{shard}_of_{nshards}.json", manifest)
    print(json.dumps({"status": "C14_SHARD_COMPLETE", "shard": shard}), flush=True)


def interval(values, quantiles=(.025, .975)):
    return list(map(float, np.quantile(values, quantiles, axis=0)))


def calculate(cfg, rows, metrics):
    by = {(r["qid"], r["condition"], r["site"], r["layer"]): r for r in metrics}
    rng = np.random.Generator(np.random.PCG64(cfg["bootstrap_seed"]))
    ruf = [r for r in rows if r["cell"] == "RUF"]
    robust = [r for r in rows if r["cell"] == "ROBUST_CAG"]
    groups = {"RUF": ruf, "ROBUST_CAG": robust,
              "ROBUST_HELDOUT": [r for r in robust if r["fold"] in (2, 3, 4)]}
    draws = {g: rng.integers(0, len(rs), (cfg["bootstrap_resamples"], len(rs))) for g, rs in groups.items()}
    report = {"status": "C14_ATTENTION_COMPLETE", "cells": cfg["cells"],
              "primary_site": cfg["primary_site"], "primary_metric": cfg["primary_metric"],
              "config_sha256": sha256_file(CONFIG), "panels": []}
    fields = ["gold_share", *cfg["diagnostic_metrics"]]
    for site in SITES:
        for layer in cfg["layers"]:
            panel = {"site": site, "layer": layer, "groups": {}}
            deltas, boots = {}, {}
            for group, members in groups.items():
                panel["groups"][group] = {"n": len(members), "conditions": {}, "paired_loss": {}}
                values = {c: {f: np.array([by[(r["qid"], c, site, layer)][f] for r in members])
                              for f in fields + ["head_gold_shares"]} for c in cfg["conditions"]}
                for c in cfg["conditions"]:
                    panel["groups"][group]["conditions"][c] = {f: float(values[c][f].mean()) for f in fields}
                    panel["groups"][group]["conditions"][c]["head_gold_shares"] = values[c]["head_gold_shares"].mean(axis=0).tolist()
                for f in fields:
                    delta = values["k0"][f] - values["k4R"][f]
                    panel["groups"][group]["paired_loss"][f] = {"mean": float(delta.mean()),
                        "ci95": interval(delta[draws[group]].mean(axis=1))}
                deltas[group] = values["k0"]["gold_share"] - values["k4R"]["gold_share"]
                boots[group] = deltas[group][draws[group]].mean(axis=1)
                hd = values["k0"]["head_gold_shares"] - values["k4R"]["head_gold_shares"]
                # Reduce in batches to bound CPU memory for 32 heads.
                head_boot = np.concatenate([hd[d].mean(axis=1) for d in np.array_split(draws[group], 20)])
                panel["groups"][group]["head_loss"] = {"means": hd.mean(axis=0).tolist(),
                    "ci95_lower": np.quantile(head_boot, .025, axis=0).tolist(),
                    "ci95_upper": np.quantile(head_boot, .975, axis=0).tolist()}
            diff = float(deltas["RUF"].mean() - deltas["ROBUST_CAG"].mean())
            bounds = interval(boots["RUF"] - boots["ROBUST_CAG"], (.0125, .9875))
            margin = cfg["equivalence_margin"]
            panel["ruf_excess_loss"] = {"mean": diff, "simultaneous_ci95": bounds,
                "positive_signature": bounds[0] > 0,
                "within_practical_equivalence_margin": bounds[0] > -margin and bounds[1] < margin,
                "equivalence_margin": margin}
            panel["heldout_robust_sensitivity"] = {
                "mean": float(deltas["RUF"].mean() - deltas["ROBUST_HELDOUT"].mean()),
                "ci95": interval(boots["RUF"] - boots["ROBUST_HELDOUT"])}
            report["panels"].append(panel)
    report["primary_positive_layers"] = [p["layer"] for p in report["panels"]
        if p["site"] == cfg["primary_site"] and p["ruf_excess_loss"]["positive_signature"]]
    return report


def reconstruct():
    cfg, out, rows = frozen_inputs()
    input_hash = sha256_file(out / "inputs.jsonl")
    manifests = list(out.glob("shard_*_of_*.json"))
    require(manifests, "No completed shard manifest")
    all_records = []
    counts = set()
    shards = set()
    for p in manifests:
        m = read_json(p)
        require(m["status"] == "C14_SHARD_COMPLETE", "Incomplete shard")
        require(m["config_sha256"] == sha256_file(CONFIG) and m["inputs_sha256"] == input_hash, "Stale shard")
        counts.add(m["num_shards"])
        shards.add(m["shard"])
        require([r["qid"] for r in m["records"]] == [r["qid"] for r in rows[m["shard"]::m["num_shards"]]], "Shard subset")
        all_records.extend(m["records"])
    require(len(counts) == 1 and shards == set(range(next(iter(counts)))), "Incomplete shard union")
    require(len(all_records) == len(rows) == len({r["qid"] for r in all_records}), "Duplicate/missing qids")
    hashes = {r["qid"]: r["sha256"] for r in all_records}
    metrics = []
    for row in rows:
        path = record_path(out, row["qid"])
        require(sha256_file(path) == hashes[row["qid"]], "Raw capture hash mismatch")
        bundle = torch.load(path, weights_only=True, map_location="cpu")
        validate_bundle(bundle, row, cfg, input_hash)
        for c in cfg["conditions"]:
            for site in SITES:
                for layer in cfg["layers"]:
                    a = bundle["attention"][c][f"{site}:{layer}"].float().numpy()
                    value = document_metrics(a, row["conditions"][c]["documents"])
                    metrics.append({"qid": row["qid"], "cell": row["cell"], "fold": row["fold"],
                        "condition": c, "site": site, "layer": layer, **value})
    return cfg, out, rows, metrics, calculate(cfg, rows, metrics)


def plot(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, site in zip(axes, SITES):
        for x, panel in enumerate(p for p in report["panels"] if p["site"] == site):
            d = panel["ruf_excess_loss"]
            y = d["mean"] * 100
            lo, hi = [v * 100 for v in d["simultaneous_ci95"]]
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="o", capsize=5, color="#1b6ca8")
        ax.axhline(0, color="black", linewidth=.7)
        ax.axhspan(-5, 5, color="grey", alpha=.1)
        ax.set_xticks([0, 1], ["Layer 9", "Layer 12"])
        ax.set_title(site.replace("_", " "))
    axes[0].set_ylabel("Extra gold-share loss in RUF (pp)")
    fig.suptitle("A.4 normalized document share: RUF minus ROBUST\nPrimary: assistant boundary; other sites descriptive", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "attention_share_contrasts.png", dpi=180)
    fig.savefig(out / "attention_share_contrasts.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 6))
    for ax, site in zip(axes, SITES):
        panels = [p for p in report["panels"] if p["site"] == site]
        data = np.array([np.array(p["groups"]["RUF"]["head_loss"]["means"]) -
                         p["groups"]["ROBUST_CAG"]["head_loss"]["means"] for p in panels]) * 100
        im = ax.imshow(data, cmap="RdBu_r", vmin=-15, vmax=15, aspect="auto")
        ax.set_yticks([0, 1], ["L9", "L12"])
        ax.set_xticks(range(32))
        ax.set_title(site.replace("_", " "))
    axes[-1].set_xlabel("Query head (all heads; descriptive, no selection)")
    fig.colorbar(im, ax=axes, label="RUF minus ROBUST loss (pp)", fraction=.025)
    fig.savefig(out / "attention_share_heads.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "worker", "analyze", "verify"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "worker":
        worker(args.shard, args.num_shards)
    else:
        cfg, out, rows, metrics, report = reconstruct()
        if args.mode == "analyze":
            require(not (out / "report.json").exists(), "Report already exists; use verify")
            write_jsonl_atomic(out / "measurements.jsonl", metrics)
            write_json_atomic(out / "report.json", report)
            plot(report, out)
        else:
            require(metrics == read_jsonl(out / "measurements.jsonl"), "Metric replay differs")
            require(report == read_json(out / "report.json"), "Statistical replay differs")
        print(json.dumps({"status": "C14_REPLAY_PASS" if args.mode == "verify" else report["status"],
                          "qids": len(rows), "measurement_rows": len(metrics),
                          "primary": [p["ruf_excess_loss"] for p in report["panels"]
                                      if p["site"] == cfg["primary_site"]]}), flush=True)


if __name__ == "__main__":
    main()
