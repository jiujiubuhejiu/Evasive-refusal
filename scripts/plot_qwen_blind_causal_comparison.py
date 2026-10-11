#!/usr/bin/env python3
"""Plot Qwen-blind natural SER causal induction against a random L12 control."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_series(path: Path, tag_name: str) -> dict:
    analysis = json.loads(path.read_text())
    tag = analysis["tags"][tag_name]
    alphas = [float(a) for a in tag["alphas"]]
    rates = []
    counts = []
    lows = []
    highs = []

    for alpha in alphas:
        cell = tag["cells"][str(alpha)]
        n = int(cell["n"])
        rate = float(cell["qwen_ser_rate"])
        k = round(rate * n)
        lo, hi = wilson_ci(k, n)
        rates.append(rate)
        counts.append(k)
        lows.append(rate - lo)
        highs.append(hi - rate)

    return {
        "tag": tag_name,
        "alphas": alphas,
        "rates": rates,
        "counts": counts,
        "yerr": np.array([lows, highs]),
        "primary": tag["primary_contrast"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--natural-analysis", type=Path, default=Path("outputs/qwen_blind_causal_natural_analysis.json"))
    ap.add_argument("--natural-tag", default="natural_L12")
    ap.add_argument("--random-analysis", type=Path, default=Path("outputs/qwen_blind_causal_random_L12_analysis.json"))
    ap.add_argument("--random-tag", default="random_L12")
    ap.add_argument("--out", type=Path, default=Path("outputs/qwen_blind_causal_natural_vs_random_L12.png"))
    args = ap.parse_args()

    natural = load_series(args.natural_analysis, args.natural_tag)
    random = load_series(args.random_analysis, args.random_tag)

    fig = plt.figure(figsize=(12.8, 6.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.27)
    ax = fig.add_subplot(gs[0, 0])
    ax_flip = fig.add_subplot(gs[0, 1])

    natural_color = "#C8553D"
    random_color = "#5B6470"
    blue = "#3B78A8"

    ax.errorbar(
        natural["alphas"],
        natural["rates"],
        yerr=natural["yerr"],
        color=natural_color,
        marker="o",
        markersize=7.8,
        linewidth=3.0,
        capsize=4,
        label=r"$v_{\mathrm{nat}}$ at L12",
        zorder=5,
    )
    ax.errorbar(
        random["alphas"],
        random["rates"],
        yerr=random["yerr"],
        color=random_color,
        marker="s",
        markersize=6.4,
        linewidth=2.4,
        capsize=4,
        linestyle=(0, (5, 3)),
        label="random L12 unit vector",
        zorder=4,
    )

    for series, color, dy in [(natural, natural_color, 0.045), (random, random_color, -0.075)]:
        last_alpha = series["alphas"][-1]
        last_rate = series["rates"][-1]
        last_count = series["counts"][-1]
        ax.text(
            last_alpha + 0.08,
            min(max(last_rate + dy, 0.03), 1.03),
            f"{last_rate:.3f} ({last_count}/80)",
            ha="left",
            va="center",
            fontsize=10.8,
            color=color,
        )

    ax.set_title("Qwen-blind SER dose-response", fontsize=16, pad=12)
    ax.set_xlabel(r"Steering coefficient $\alpha$", fontsize=12.5)
    ax.set_ylabel("SER rate on held-out MuSiQue prompts", fontsize=12.5)
    ax.set_xticks(natural["alphas"])
    ax.set_xlim(min(natural["alphas"]) - 0.25, max(natural["alphas"]) + 0.72)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(axis="y", color="#E7E7E7", linewidth=0.9)
    ax.legend(loc="upper left", frameon=True, framealpha=0.97, edgecolor="#C8C8C8", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.annotate(
        "strong monotone induction",
        xy=(3.0, natural["rates"][3]),
        xytext=(1.55, 0.93),
        fontsize=11.5,
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )
    ax.annotate(
        "no comparable random-direction effect",
        xy=(4.0, random["rates"][-1]),
        xytext=(1.25, 0.48),
        fontsize=11.5,
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )

    groups = ["natural\nv_nat", "random\nL12"]
    x = np.arange(len(groups))
    width = 0.34
    dil_to_ser = [
        int(natural["primary"]["diligent_to_ser"]),
        int(random["primary"]["diligent_to_ser"]),
    ]
    ser_to_dil = [
        int(natural["primary"]["ser_to_diligent"]),
        int(random["primary"]["ser_to_diligent"]),
    ]

    ax_flip.bar(x - width / 2, dil_to_ser, width, color=natural_color, label="DILIGENT -> SER")
    ax_flip.bar(x + width / 2, ser_to_dil, width, color=blue, label="SER -> DILIGENT")
    ax_flip.set_title("Paired alpha 0 -> 4 flips", fontsize=16, pad=12)
    ax_flip.set_ylabel("Number of held-out qids", fontsize=12.5)
    ax_flip.set_xticks(x)
    ax_flip.set_xticklabels(groups, fontsize=11.5)
    ax_flip.set_ylim(0, max(dil_to_ser + ser_to_dil) * 1.28)
    ax_flip.grid(axis="y", color="#E7E7E7", linewidth=0.9)
    ax_flip.legend(loc="upper right", frameon=True, framealpha=0.97, edgecolor="#C8C8C8", fontsize=10.2)
    ax_flip.spines["top"].set_visible(False)
    ax_flip.spines["right"].set_visible(False)

    for xpos, val in zip(x - width / 2, dil_to_ser):
        ax_flip.text(xpos, val + 1.5, str(val), ha="center", va="bottom", fontsize=11.5, color=natural_color)
    for xpos, val in zip(x + width / 2, ser_to_dil):
        ax_flip.text(xpos, val + 1.5, str(val), ha="center", va="bottom", fontsize=11.5, color=blue)

    ax_flip.text(
        x[0],
        max(dil_to_ser + ser_to_dil) * 1.16,
        f"p={natural['primary']['mcnemar_p']:.1e}",
        ha="center",
        va="center",
        fontsize=10.8,
        color="#333333",
    )
    ax_flip.text(
        x[1],
        max(dil_to_ser + ser_to_dil) * 1.16,
        f"p={random['primary']['mcnemar_p']:.3f}",
        ha="center",
        va="center",
        fontsize=10.8,
        color="#333333",
    )

    fig.suptitle("Causal Sufficiency of the Natural SER Direction", fontsize=19, y=1.02)
    fig.text(
        0.02,
        -0.02,
        "Both conditions use the same held-out answerable MuSiQue prompts, natural QA prompt, L12 residual-stream intervention, and Qwen-blind judge.",
        ha="left",
        va="top",
        fontsize=10.5,
        color="#444444",
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
