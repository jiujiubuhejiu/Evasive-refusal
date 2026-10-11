#!/usr/bin/env python3
"""Plot AUROC robustness ladder and held-out natural-SER projection distributions."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_AUROC = Path("outputs/natural_ser_auroc_validation.json")
DEFAULT_PROBE = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_OUT_PNG = Path("outputs/natural_ser_auroc_robustness.png")
DEFAULT_OUT_PDF = Path("outputs/natural_ser_auroc_robustness.pdf")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def auc_score(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def fmt(x: float) -> str:
    if math.isnan(x):
        return "nan"
    return f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auroc-json", type=Path, default=DEFAULT_AUROC)
    ap.add_argument("--probe-jsonl", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--labels-jsonl", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    args = ap.parse_args()

    obj = json.loads(args.auroc_json.read_text())
    ext = obj["extraction_set"]
    fine = obj["fine_dose_heldout"]

    ladder = [
        {
            "label": "Extraction\nin-sample",
            "value": ext["in_sample"]["auroc"],
            "ci": ext["in_sample"]["bootstrap_ci95"],
            "kind": "nat",
            "note": "n=200",
        },
        {
            "label": "Leave-one-out\nextraction",
            "value": ext["loo_dim"]["auroc"],
            "ci": ext["loo_dim"]["bootstrap_ci95"],
            "kind": "nat",
            "note": "n=200",
        },
        {
            "label": "Held-out\nfine-dose",
            "value": fine["raw_cos_nat"]["auroc"],
            "ci": fine["raw_cos_nat"]["bootstrap_ci95"],
            "kind": "nat",
            "note": "n=600",
        },
        {
            "label": "Within (hop,k)\nfine-dose",
            "value": fine["within_hop_k_cos_nat"]["auroc"],
            "ci": None,
            "kind": "nat",
            "note": f"{fine['within_hop_k_cos_nat']['n_pairs']} pairs",
        },
        {
            "label": "Within (hop,k)\nrandom direction",
            "value": fine["within_hop_k_cos_random"]["auroc"],
            "ci": None,
            "kind": "random",
            "note": f"{fine['within_hop_k_cos_random']['n_pairs']} pairs",
        },
    ]

    probe = {(r["qid"], int(r["k"])): r for r in read_jsonl(args.probe_jsonl)}
    scores_ser: list[float] = []
    scores_dil: list[float] = []
    rows = []
    for lab in read_jsonl(args.labels_jsonl):
        if lab.get("truncated_budget"):
            continue
        key = (lab["qid"], int(lab["k"]))
        p = probe[key]
        score = float(p["cos_nat"])
        is_ser = lab["label"] == "LAZY"
        rows.append({"score": score, "is_ser": is_ser})
        if is_ser:
            scores_ser.append(score)
        else:
            scores_dil.append(score)

    heldout_auc = auc_score([r["score"] for r in rows], [1 if r["is_ser"] else 0 for r in rows])

    fig, ax_a = plt.subplots(figsize=(8.4, 4.9), dpi=220)

    nat_color = "#C8553D"
    random_color = "#8A8A8A"
    blue = "#2F6F9F"
    grid = "#E6E6E6"

    y = np.arange(len(ladder))
    vals = [r["value"] for r in ladder]
    colors = [nat_color if r["kind"] == "nat" else random_color for r in ladder]
    ax_a.barh(y, vals, color=colors, edgecolor="white", height=0.66, zorder=2)
    for yi, rec in zip(y, ladder):
        if rec["ci"] is not None:
            lo, hi = rec["ci"]
            ax_a.errorbar(
                rec["value"],
                yi,
                xerr=[[rec["value"] - lo], [hi - rec["value"]]],
                fmt="none",
                ecolor="#262626",
                elinewidth=1.35,
                capsize=3.5,
                zorder=4,
            )
        ax_a.text(
            rec["value"] + 0.015,
            yi,
            f"{rec['value']:.3f}\n{rec['note']}",
            ha="left",
            va="center",
            fontsize=9.6,
            color="#262626",
        )

    ax_a.axvline(0.5, color="#333333", linestyle=(0, (4, 4)), linewidth=1.2, zorder=1)
    ax_a.text(0.505, -0.63, "chance", ha="left", va="center", fontsize=9.5, color="#333333")
    ax_a.set_yticks(y, labels=[r["label"] for r in ladder])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.45, 0.94)
    ax_a.set_xlabel("AUROC for Qwen-SER label", fontsize=12)
    ax_a.set_title("Robustness ladder for v_nat projection", fontsize=15.2, pad=12)
    ax_a.grid(axis="x", color=grid, linewidth=0.9)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)

    fig.suptitle("Natural SER Direction: AUROC Robustness Ladder", fontsize=16.8, y=1.02)
    fig.text(
        0.015,
        -0.035,
        "AUROC uses Qwen SER/DILIGENT labels; within-(hop,k) controls reasoning depth and distractor load.",
        ha="left",
        va="top",
        fontsize=10.2,
        color="#444444",
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, bbox_inches="tight")
    fig.savefig(args.out_pdf, bbox_inches="tight")
    print(f"wrote {args.out_png}")
    print(f"wrote {args.out_pdf}")


if __name__ == "__main__":
    main()
