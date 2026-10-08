#!/usr/bin/env python3
"""Render the completed, audited Cycle35 comparison without changing its analysis."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {
    "native": "Native",
    "progress": "+Progress",
    "opposite": "-Progress",
    "nat": "-v_nat",
    "random3101": "Random 3101",
    "random3102": "Random 3102",
    "random3103": "Random 3103",
    "instruction": "Evidence instruction",
}
CONDITIONS = ["A_ordinary", "A_draft", "U_ordinary", "U_draft"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    paths = {name: root / name for name in [
        "reports/behavior.json", "reports/verification.json", "audit/seal.json",
        "reports/labels.jsonl",
    ]}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Completed audited result required: {path}")
    report = json.loads(paths["reports/behavior.json"].read_text())
    verification = json.loads(paths["reports/verification.json"].read_text())
    if not verification["verified"]:
        raise SystemExit("Technical verification failed")
    n = report["n_roots"]
    arms = list(LABELS)
    if set(report["arms"]) != set(arms):
        raise SystemExit("Unexpected arm inventory")
    if verification["generation_calls"] != n * len(arms) * len(CONDITIONS):
        raise SystemExit("Incomplete comparison")
    out = root / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for condition, ax in zip(CONDITIONS, axes.flat):
        key = "correct" if condition.startswith("A") else "commit"
        title = {"A_ordinary": "Sufficient evidence / ordinary input",
                 "A_draft": "Sufficient evidence / stalled draft (primary)",
                 "U_ordinary": "Insufficient evidence / ordinary input",
                 "U_draft": "Insufficient evidence / stalled draft"}[condition]
        for pos, arm in enumerate(arms[1:]):
            effect = report["contrasts_vs_native"][arm][condition][key]
            mean = 100 * effect["delta"]
            low, high = 100 * np.array(effect["paired_bootstrap95"])
            favorable = mean >= 0 if key == "correct" else mean <= 0
            color = "#167d8d" if favorable else "#b54f35"
            ax.plot([low, high], [pos, pos], color=color, lw=2)
            ax.scatter([mean], [pos], color=color, s=42, zorder=3)
        ax.axvline(0, color="#858585", lw=1, linestyle="--")
        ax.set_yticks(range(len(arms) - 1), [LABELS[a] for a in arms[1:]])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Correct-answer change (pp)" if key == "correct"
                      else "Unsupported-commitment change (pp)")
        ax.grid(axis="x", alpha=.18)
    fig.suptitle("Fixed-operator effects relative to native", fontsize=15)
    fig.text(.5, .012, f"All {n} roots per condition; descriptive paired-bootstrap 95% intervals. "
             "Exposed development cohort; strict reference matching.\n"
             "UNKNOWN sensitivity and conservative decision bounds remain in the result report.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .95))
    for suffix in ["png", "pdf"]:
        fig.savefig(out / f"paired_outcomes.{suffix}", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, arm in enumerate(arms):
        cell = report["four_condition_mixture"][arm]
        x, y = cell["mean_generated_tokens"], 100 * cell["decision_accuracy"]
        color = "#167d8d" if arm == "progress" else "#333333" if arm == "native" else "#7b8094"
        ax.scatter(x, y, color=color, s=75 if arm in ["native", "progress"] else 42)
        ax.annotate(LABELS[arm], (x, y), xytext=(7, 6 if i % 2 == 0 else -12),
                    textcoords="offset points", fontsize=9, color=color)
    ax.set_xlabel("Mean complete generated tokens, including control tokens")
    ax.set_ylabel("Correct decision rate (%)")
    ax.set_title("Observed accuracy and cost on the complete four-condition mixture")
    ax.grid(alpha=.18)
    ax.margins(x=.23, y=.2)
    fig.text(.5, .025, "Equal condition weights; point estimates only. Correct decisions include warranted abstention.\n"
             "This experimental mixture does not estimate natural-use prevalence or establish joint improvement.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, 1))
    for suffix in ["png", "pdf"]:
        fig.savefig(out / f"accuracy_cost.{suffix}", dpi=180)
    plt.close(fig)

    columns = ["arm", "condition", "n_roots", "correct_count", "commit_count",
               "abstain_count", "unfinished_count", "unknown_count",
               "decision_correct_count", "generated_tokens", "control_tokens",
               "prompt_tokens", "processed_tokens", "seconds"]
    with (out / "complete_cells.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for arm in arms:
            for condition in CONDITIONS:
                cell = report["arms"][arm][condition]
                row = {k: cell[k] for k in columns[3:]}
                assert sum(row[k] for k in ["commit_count", "abstain_count",
                                           "unfinished_count", "unknown_count"]) == n
                writer.writerow({"arm": arm, "condition": condition, "n_roots": n, **row})
    manifest = {"source_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for name, path in paths.items()},
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "n_roots": n, "scope": report["scope"],
                "cost_note": "Control tokens are included in generated_tokens, not added twice.",
                "artifacts": sorted(p.name for p in out.iterdir()
                                    if p.suffix in [".png", ".pdf", ".csv"])}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
