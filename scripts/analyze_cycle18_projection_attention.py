#!/usr/bin/env python3
"""Frozen CPU-only join of Cycle 13 projections and Cycle 14 attention shares."""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import scipy
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/cycle18_projection_attention.yaml"
LAYERS = (9, 12)
SITES = ("assistant_boundary", "final_question", "first_output_token")
XS = ("k0_minus_k4_projection", "k4_projection")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def unique(rows, key, name):
    indexed = {key(r): r for r in rows}
    require(len(indexed) == len(rows), f"Duplicate {name}")
    return indexed


def join_rows(projections, attention, split, labels, refusal):
    p = unique(projections, lambda r: r["qid"], "projection qid")
    label_index = unique(labels, lambda r: r["qid"], "label qid")
    expected = {q for q, r in label_index.items() if r["cell"] == "RUF"}
    require(len(expected) == 37 and set(p) == expected, "Exact 37-RUF cohort mismatch")
    require(len(split["A"]) == 19 and len(split["B"]) == 18, "Frozen split size")
    require(not set(split["A"]) & set(split["B"]), "Overlapping folds")
    require(set(split["A"]) | set(split["B"]) == expected, "Split cohort")
    a = unique(attention, lambda r: (r["qid"], r["condition"], r["site"], r["layer"]),
               "attention key")
    require(len(a) == 1524, "Cycle 14 total coverage")
    expected_keys = {(q, c, s, l) for q in expected for c in ("k0", "k4R")
                     for s in SITES for l in LAYERS}
    require({k for k, r in a.items() if r["cell"] == "RUF"} == expected_keys,
            "Missing/extra/mislabeled RUF attention")
    refusal = [r for r in refusal if r["direction"] == "v_RUF" and r["group"] == "RUF"]
    ref = unique(refusal, lambda r: r["qid"], "refusal qid")
    require(set(ref) == expected, "Refusal cohort")
    rows = []
    for q in sorted(expected):
        pr = p[q]
        heldout = "A" if q in split["A"] else "B"
        train = "B" if heldout == "A" else "A"
        require(pr["heldout_fold"] == heldout and pr["train_fold"] == train,
                "Not opposite-half projection")
        require(ref[q]["train_half"] == train and ref[q]["evaluation_half"] == heldout,
                "Refusal split mismatch")
        require(ref[q]["record_id"] == label_index[q]["a_hard_record_id"],
                "Refusal source record mismatch")
        require(np.isclose(pr["k4_projection"], ref[q]["projection"], atol=1e-12, rtol=0),
                "Raw-k4 projection mismatch")
        require(np.isclose(pr["k0_minus_k4_projection"],
                           pr["k0_projection"] - pr["k4_projection"], atol=1e-12, rtol=0),
                "Paired projection/sign mismatch")
        row = {k: pr[k] for k in ("qid", "heldout_fold", "train_fold", "k0_projection", *XS)}
        require(all(np.isfinite(row[k]) for k in ("k0_projection", *XS)), "Nonfinite x")
        for s in SITES:
            for l in LAYERS:
                r0, r4 = (a[(q, c, s, l)] for c in ("k0", "k4R"))
                v0, v4 = r0["gold_share"], r4["gold_share"]
                require(np.isfinite([v0, v4]).all(), "Nonfinite attention")
                require(abs(v0 - 1) < 1e-12 and -1e-12 <= v4 <= 1 + 1e-12,
                        "Invalid normalized share")
                stem = f"{s}_l{l}"
                row[stem + "_k0"] = v0
                row[stem + "_k4"] = v4
                row[stem + "_loss"] = v0 - v4
        rows.append(row)
    return rows


def load_inputs():
    cfg = yaml.safe_load(CONFIG.read_text())
    require(cfg["cycle"] == 18 and cfg["expected_qids"] == 37 and
            cfg["layers"] == list(LAYERS) and cfg["sites"] == list(SITES) and
            cfg["primary_site"] == SITES[0] and cfg["primary_projection"] == XS[0] and
            cfg["diagnostic_projection"] == XS[1] and cfg["new_model_calls"] == 0,
            "Frozen scientific setting mismatch")
    paths = {key: ROOT / item["path"] for key, item in cfg["sources"].items()}
    for key, path in paths.items():
        require(sha(path) == cfg["sources"][key]["sha256"], f"Source hash: {key}")
    pr = read(paths["projection_report"])
    require(pr["artifacts"]["heldout_projections.jsonl"]["sha256"] == sha(paths["projections"]),
            "Cycle 13 report binding")
    require(pr["split_sha256"] == sha(paths["split"]), "Cycle 13 split binding")
    require(pr["layer"] == 12 and pr["representation_token"] == "final_prompt_token",
            "Projection layer/site")
    am = read(paths["attention_manifest"])
    require(am["files"][cfg["sources"]["attention"]["path"]]["sha256"] == sha(paths["attention"]),
            "Cycle 14 manifest binding")
    split = read(paths["split"])
    require(split["labels_sha256"] == sha(paths["labels"]), "Split-label binding")
    rows = join_rows(jsonl(paths["projections"]), jsonl(paths["attention"]), split,
                     jsonl(paths["labels"]), read(paths["refusal_records"]))
    return cfg, rows


def corr(x, y):
    """Vectorized last-axis Pearson; fail closed on degenerate resamples."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.shape == y.shape and x.shape[-1] >= 3, "Correlation shape")
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    den = np.sqrt(np.sum(x*x, axis=-1) * np.sum(y*y, axis=-1))
    require(np.all(np.isfinite(den)) and np.all(den > 0), "Constant correlation input")
    return np.clip(np.sum(x*y, axis=-1) / den, -1, 1)


def center_by_half(x, halves):
    x = np.asarray(x, float).copy()
    for half in ("A", "B"):
        mask = halves == half
        require(mask.any(), "Missing half")
        x[..., mask] -= x[..., mask].mean(axis=-1, keepdims=True)
    return x


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p, kind="stable")
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    result = np.empty_like(p)
    result[order] = np.minimum(1., adjusted)
    return result.tolist()


def indices(halves, count, seed, permutation=False):
    rng = np.random.Generator(np.random.PCG64(seed))
    ix = np.broadcast_to(np.arange(len(halves)), (count, len(halves))).copy()
    for half in ("A", "B"):
        ids = np.flatnonzero(halves == half)
        if permutation:
            ix[:, ids] = ids[np.argsort(rng.random((count, len(ids))), axis=1)]
        else:
            ix[:, ids] = rng.choice(ids, size=(count, len(ids)), replace=True)
    return ix


def calculate(cfg, rows):
    halves = np.array([r["train_fold"] for r in rows])
    boot_ix = indices(halves, cfg["bootstrap_count"], cfg["bootstrap_seed"])
    perm_ix = indices(halves, cfg["permutation_count"], cfg["permutation_seed"], True)
    panels, draws, columns = [], [], []
    for xkey in XS:
        x = np.array([r[xkey] for r in rows])
        xc = center_by_half(x, halves)
        for site in SITES:
            for layer in LAYERS:
                y = np.array([r[f"{site}_l{layer}_loss"] for r in rows])
                yc = center_by_half(y, halves)
                direct = stats.pearsonr(x, y)
                rank = stats.spearmanr(x, y)
                r = float(corr(x, y))
                rc = float(corr(xc, yc))
                require(abs(r - direct.statistic) < 1e-12, "Independent Pearson disagreement")
                br = corr(x[boot_ix], y[boot_ix])
                bc = corr(center_by_half(x[boot_ix], halves),
                          center_by_half(y[boot_ix], halves))
                null = corr(np.broadcast_to(xc, perm_ix.shape), yc[perm_ix])
                cp = float((1 + np.sum(np.abs(null) >= abs(rc))) / (len(null) + 1))
                loo = [float(corr(np.delete(x, i), np.delete(y, i))) for i in range(len(x))]
                panel = {
                    "projection": xkey, "site": site, "layer": layer, "n": len(rows),
                    "primary": xkey == XS[0] and site == SITES[0],
                    "pearson_r": r, "pearson_p_two_sided": float(direct.pvalue),
                    "pearson_ci95": np.quantile(br, cfg["bootstrap_ci"]).tolist(),
                    "spearman_rho": float(rank.statistic), "spearman_p_two_sided": float(rank.pvalue),
                    "within_half_pearson_r": rc, "within_half_permutation_p": cp,
                    "within_half_ci95": np.quantile(bc, cfg["bootstrap_ci"]).tolist(),
                    "by_train_half": {
                        half: {"n": int(np.sum(halves == half)),
                               "pearson_r": float(corr(x[halves == half], y[halves == half]))}
                        for half in ("A", "B")},
                    "leave_one_out_r_range": [min(loo), max(loo)],
                    "x_mean": float(x.mean()), "x_sd": float(x.std(ddof=1)),
                    "loss_mean": float(y.mean()), "loss_sd": float(y.std(ddof=1))
                }
                if panel["primary"]:
                    panel["pearson_simultaneous_ci95"] = np.quantile(br, cfg["primary_family_ci"]).tolist()
                panels.append(panel)
                for name, values in (("pearson", br), ("within_half", bc)):
                    columns.append(f"{xkey}:{site}:l{layer}:{name}")
                    draws.append(values)
    primary = [p for p in panels if p["primary"]]
    for p, adjusted in zip(primary, holm([p["pearson_p_two_sided"] for p in primary])):
        p["pearson_p_holm_two_layers"] = adjusted
    report = {
        "status": "C18_CORRELATION_COMPLETE", "n_qids": len(rows), "new_model_calls": 0,
        "primary_definition": "(h_k0-h_k4) dot opposite-half unit v_RUF versus S(k0)-S(k4R), assistant boundary",
        "diagnostic_definition": "Raw h_k4 dot unit v_RUF, other sites, ranks and within-fit checks; no replacement primary",
        "inference_scope": "Retrospective selected RUF cohort; conditional on frozen directions/strata. Pearson p assumes independent fixed scores under its null; no end-to-end vector-fit uncertainty or causal independence inference.",
        "bootstrap_count": cfg["bootstrap_count"], "bootstrap_seed": cfg["bootstrap_seed"],
        "permutation_count": cfg["permutation_count"], "permutation_seed": cfg["permutation_seed"],
        "bootstrap_columns": columns, "panels": panels,
        "primary_abs_r_below_predicted_0_30": all(abs(p["pearson_r"]) < .30 for p in primary)
    }
    return report, np.array(draws).T


def joined_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def draw_figure(rows, report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), constrained_layout=True)
    colors = {"A": "#2468a2", "B": "#cf7635"}
    halves = np.array([r["train_fold"] for r in rows])
    for j, xkey in enumerate(XS):
        x = np.array([r[xkey] for r in rows])
        for k, layer in enumerate(LAYERS):
            ax = axes[j, k]
            y = np.array([100*r[f"assistant_boundary_l{layer}_loss"] for r in rows])
            for half in ("A", "B"):
                mask = halves == half
                ax.scatter(x[mask], y[mask], color=colors[half], s=39, alpha=.85,
                           label=f"Direction fit on {half} (n={mask.sum()})")
            slope, intercept = np.polyfit(x, y, 1)
            xx = np.array([x.min(), x.max()])
            ax.plot(xx, intercept + slope*xx, color="#555555", linewidth=1)
            p = next(p for p in report["panels"] if p["projection"] == xkey and
                     p["site"] == SITES[0] and p["layer"] == layer)
            ax.set_title(f"Attention layer {layer}: r={p['pearson_r']:+.3f}, rho={p['spearman_rho']:+.3f}")
            ax.set_xlabel("Layer-12 paired projection (k0 - k4)" if j == 0 else
                          "Layer-12 raw k4 projection (recovery orientation)")
            ax.set_ylabel("Gold-share loss (percentage points)")
            ax.grid(alpha=.15)
            ax.spines[["top", "right"]].set_visible(False)
            if j == k == 0:
                ax.legend(frameon=False, fontsize=9)
    fig.suptitle("37 RUF items: frozen projection versus attention loss\nAssistant boundary; top: primary paired shift, bottom: raw-k4 diagnostic", fontsize=13)
    fig.savefig(output / "projection_attention.png", dpi=180)
    fig.savefig(output / "projection_attention.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("analyze", "verify"))
    args = parser.parse_args()
    cfg, rows = load_inputs()
    # Commit-before-analysis: both immutable config and numerical implementation.
    for path in (CONFIG, Path(__file__).resolve()):
        rel = path.relative_to(ROOT).as_posix()
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"])
        require(hashlib.sha256(blob).hexdigest() == sha(path), f"Uncommitted implementation: {rel}")
    output = ROOT / cfg["output_root"]
    manifest_path = output / "manifest.json"
    if args.action == "analyze":
        require(not manifest_path.exists(), "Results already exist; use verify")
    report, draws = calculate(cfg, rows)
    table = joined_csv(rows)
    if args.action == "analyze":
        output.mkdir(parents=True, exist_ok=True)
        (output / "joined.csv").write_text(table)
        (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        np.save(output / "bootstrap.npy", draws, allow_pickle=False)
        draw_figure(rows, report, output)
        files = ("joined.csv", "report.json", "bootstrap.npy", "projection_attention.png", "projection_attention.pdf")
        manifest = {"status": "C18_ARTIFACTS_COMPLETE", "pre_analysis_commit": git("rev-parse", "HEAD"),
                    "script_sha256": sha(__file__), "config_sha256": sha(CONFIG), "sources": cfg["sources"],
                    "versions": {"numpy": np.__version__, "scipy": scipy.__version__},
                    "files": {f: {"sha256": sha(output/f), "bytes": (output/f).stat().st_size} for f in files}}
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    else:
        manifest = read(manifest_path)
        require(manifest["script_sha256"] == sha(__file__) and manifest["config_sha256"] == sha(CONFIG),
                "Capture/code config changed")
        require(manifest["sources"] == cfg["sources"], "Changed source ledger")
        for f, entry in manifest["files"].items():
            require(sha(output/f) == entry["sha256"] and (output/f).stat().st_size == entry["bytes"],
                    f"Artifact hash: {f}")
        require(read(output/"report.json") == report, "Statistical replay")
        require((output/"joined.csv").read_text() == table, "Join replay")
        require(np.array_equal(np.load(output/"bootstrap.npy", allow_pickle=False), draws), "Bootstrap replay")
    status = "C18_REPLAY_PASS" if args.action == "verify" else report["status"]
    print(json.dumps({"status": status, "qids": len(rows), "panels": len(report["panels"]),
                      "new_model_calls": 0, "primary": [p for p in report["panels"] if p["primary"]]}))


if __name__ == "__main__":
    main()
