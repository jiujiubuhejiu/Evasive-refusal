#!/usr/bin/env python3
"""Plot Qwen-blind natural SER length-control analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def fmt_rate(x: float | None) -> str:
    if x is None:
        return ""
    return f"{x:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--analysis",
        type=Path,
        default=Path("outputs/qwen_blind_causal_length_control.json"),
    )
    ap.add_argument("--tag", default="natural_L12")
    ap.add_argument(
        "--out-png",
        type=Path,
        default=Path("outputs/qwen_blind_causal_length_control.png"),
    )
    ap.add_argument(
        "--out-pdf",
        type=Path,
        default=Path("outputs/qwen_blind_causal_length_control.pdf"),
    )
    args = ap.parse_args()

    obj = json.loads(args.analysis.read_text())
    tag = obj["tags"][args.tag]
    alphas = [float(a) for a in tag["alphas"]]
    alpha_keys = [str(a) for a in alphas]

    raw_rates = [tag["raw_by_alpha"][k]["ser_rate"] for k in alpha_keys]
    std_rates = [tag["standardized_by_alpha"][k]["ser_rate"] for k in alpha_keys]
    mean_words = [tag["raw_by_alpha"][k]["mean_words"] for k in alpha_keys]

    bin_keys = sorted(tag["by_length_bin"], key=lambda x: int(x))
    bin_labels = [tag["by_length_bin"][k]["label"] for k in bin_keys]
    heat = np.array([
        [tag["by_length_bin"][b]["alphas"][a]["ser_rate"] for a in alpha_keys]
        for b in bin_keys
    ], dtype=float)
    ns = np.array([
        [tag["by_length_bin"][b]["alphas"][a]["n"] for a in alpha_keys]
        for b in bin_keys
    ], dtype=int)

    fig = plt.figure(figsize=(10.8, 8.4), dpi=220)
    gs = fig.add_gridspec(
        2, 1,
        height_ratios=[1.0, 1.08],
        hspace=0.38,
    )
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[1, 0])

    natural = "#C8553D"
    blue = "#2F6F9F"
    gray = "#737373"
    grid = "#E6E6E6"

    ax_curve.plot(
        alphas,
        raw_rates,
        marker="o",
        markersize=7,
        linewidth=2.8,
        color=natural,
        label="Raw Qwen SER",
    )
    ax_curve.plot(
        alphas,
        std_rates,
        marker="s",
        markersize=6.2,
        linewidth=2.8,
        color=blue,
        linestyle=(0, (5, 3)),
        label="Length-standardized Qwen SER",
    )
    ax_words = ax_curve.twinx()
    ax_words.plot(
        alphas,
        mean_words,
        marker="^",
        markersize=5.8,
        linewidth=1.8,
        color=gray,
        linestyle=(0, (2, 3)),
        label="Mean words",
    )

    ax_curve.set_title("A. Dose-response survives length standardization", fontsize=15.5, pad=10)
    ax_curve.set_xlabel("Steering coefficient alpha", fontsize=12)
    ax_curve.set_ylabel("Qwen-blind SER rate", fontsize=12)
    ax_words.set_ylabel("Mean output words", fontsize=12, color=gray)
    ax_curve.set_xticks(alphas)
    ax_curve.set_ylim(-0.03, 1.05)
    ax_words.set_ylim(0, max(mean_words) * 1.22)
    ax_curve.grid(axis="y", color=grid, linewidth=0.9)
    ax_curve.spines["top"].set_visible(False)
    ax_words.spines["top"].set_visible(False)
    ax_curve.legend(loc="lower right", frameon=True, framealpha=0.96, edgecolor="#C8C8C8")
    ax_words.tick_params(axis="y", colors=gray)

    for a, y in zip(alphas, std_rates):
        ax_curve.text(a, min(y + 0.045, 1.02), f"{y:.3f}", ha="center", va="bottom",
                      fontsize=9.5, color=blue)

    im = ax_heat.imshow(heat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=1.0)
    ax_heat.set_title("B. SER rate within each length bin", fontsize=15.5, pad=10)
    ax_heat.set_xlabel("Steering coefficient alpha", fontsize=12)
    ax_heat.set_ylabel("Output length bin", fontsize=12)
    ax_heat.set_xticks(np.arange(len(alphas)), labels=[f"{a:g}" for a in alphas])
    ax_heat.set_yticks(np.arange(len(bin_labels)), labels=bin_labels)
    ax_heat.tick_params(axis="both", length=0)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            color = "white" if heat[i, j] >= 0.62 else "#262626"
            ax_heat.text(
                j,
                i,
                f"{heat[i, j]:.2f}\nn={ns[i, j]}",
                ha="center",
                va="center",
                fontsize=9.2,
                color=color,
            )
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.025)
    cbar.set_label("Qwen SER rate", fontsize=11)

    ax_curve.text(
        0.02,
        0.06,
        f"Standardized SER: {fmt_rate(std_rates[0])} -> {fmt_rate(std_rates[-1])}",
        transform=ax_curve.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )

    fig.suptitle("Qwen-Blind Natural SER Length Control", fontsize=18.5, y=0.995)
    fig.text(
        0.015,
        0.01,
        (
            "Bins use pooled n_words quintiles. Standardized rates reweight each alpha "
            "to the common pooled length-bin distribution."
        ),
        ha="left",
        va="bottom",
        fontsize=10.5,
        color="#444444",
    )

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_png, bbox_inches="tight")
    fig.savefig(args.out_pdf, bbox_inches="tight")
    print(f"wrote {args.out_png}")
    print(f"wrote {args.out_pdf}")


if __name__ == "__main__":
    main()
