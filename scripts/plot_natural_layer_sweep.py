#!/usr/bin/env python3
"""Plot the natural SER layer sweep from cached separation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="outputs/natural_layer_separation.json")
    parser.add_argument("--out", default="outputs/natural_ser_layer_sweep_cohend_auc.png")
    args = parser.parse_args()

    metrics_path = Path(args.metrics)
    with metrics_path.open() as f:
        metrics = json.load(f)

    per_layer = metrics["per_layer"]
    layers = np.array([x["layer"] for x in per_layer])
    cohen_d = np.array([x["cohen_d"] for x in per_layer])
    auc = np.array([x["auc"] for x in per_layer])

    best_layer = int(metrics["best_layer_by_cohen_d"])
    best_idx = int(np.where(layers == best_layer)[0][0])
    best_d = float(cohen_d[best_idx])
    best_auc = float(auc[best_idx])

    fig, ax = plt.subplots(figsize=(11.4, 6.4), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    d_color = "#2F6F9F"
    auc_color = "#C8553D"
    guide_color = "#3F3F3F"

    ax.plot(layers, cohen_d, color=d_color, linewidth=2.8, marker="o", markersize=4.8)
    ax.scatter([best_layer], [best_d], s=118, facecolor="white", edgecolor=d_color, linewidth=2.4, zorder=7)
    ax.scatter([best_layer], [best_d], s=26, color=d_color, linewidth=0, zorder=8)
    ax.axvline(best_layer, color=guide_color, linestyle=(0, (5, 4)), linewidth=1.5, alpha=0.62)

    ax2 = ax.twinx()
    ax2.plot(layers, auc, color=auc_color, linewidth=2.4, marker="s", markersize=4.2, alpha=0.92)
    ax2.scatter([best_layer], [best_auc], s=92, facecolor="white", edgecolor=auc_color, marker="s", linewidth=2.2, zorder=7)
    ax2.scatter([best_layer], [best_auc], s=22, color=auc_color, marker="s", linewidth=0, zorder=8)

    ax.annotate(
        f"L{best_layer} peak\nProjection d = {best_d:.4f}\nAUC = {best_auc:.4f}",
        xy=(best_layer, best_d),
        xytext=(best_layer + 2.0, best_d - 0.22),
        fontsize=12,
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="->", color=guide_color, lw=1.35),
        bbox=dict(boxstyle="round,pad=0.36", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )

    ax.set_title("Natural SER Direction Layer Sweep", fontsize=18, pad=14)
    ax.set_xlabel("Layer", fontsize=13.5)
    ax.set_ylabel("Projection Cohen's d: SER vs. DILIGENT separation", color=d_color, fontsize=13.5)
    ax2.set_ylabel("AUC: pairwise SER > DILIGENT ordering", color=auc_color, fontsize=13.5)

    ax.tick_params(axis="y", labelcolor=d_color)
    ax2.tick_params(axis="y", labelcolor=auc_color)
    ax.set_xticks(layers)
    ax.set_xlim(layers.min() - 0.6, layers.max() + 0.6)
    ax.set_ylim(0.55, 1.65)
    ax2.set_ylim(0.64, 0.89)

    ax.grid(axis="y", color="#E7E7E7", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    note = (
        "For each layer, cached last-prompt-token residuals are scored by projection "
        "onto that layer's natural SER direction; projection Cohen's d and AUC are computed from "
        "Qwen SER/DILIGENT labels."
    )
    fig.text(0.085, 0.015, note, ha="left", va="bottom", fontsize=10.4, color="#444444")

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"wrote {out_path}")
    print(f"best_layer={best_layer} cohen_d={best_d:.4f} auc={best_auc:.4f}")


if __name__ == "__main__":
    main()
