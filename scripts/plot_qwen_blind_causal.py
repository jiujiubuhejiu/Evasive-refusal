#!/usr/bin/env python3
"""Plot Qwen-blind causal induction results for natural SER."""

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, default=Path("outputs/qwen_blind_causal_natural_analysis.json"))
    ap.add_argument("--tag", default="natural_L12")
    ap.add_argument("--out", type=Path, default=Path("outputs/qwen_blind_causal_natural_main_figure.png"))
    args = ap.parse_args()

    analysis = json.loads(args.analysis.read_text())
    tag = analysis["tags"][args.tag]
    alphas = [float(a) for a in tag["alphas"]]

    qwen_rates = []
    qwen_counts = []
    regex_rates = []
    grounding_rates = []
    ci_low = []
    ci_high = []
    for a in alphas:
        cell = tag["cells"][str(a)]
        n = int(cell["n"])
        k = round(float(cell["qwen_ser_rate"]) * n)
        lo, hi = wilson_ci(k, n)
        qwen_counts.append(k)
        qwen_rates.append(float(cell["qwen_ser_rate"]))
        regex_rates.append(float(cell["regex_lazy_rate"]))
        grounding_rates.append(float(cell["grounding_rate"]))
        ci_low.append(float(cell["qwen_ser_rate"]) - lo)
        ci_high.append(hi - float(cell["qwen_ser_rate"]))

    primary = tag["primary_contrast"]
    flip_labels = [
        "DILIGENT -> SER",
        "SER -> DILIGENT",
        "same SER",
        "same DILIGENT",
    ]
    flip_counts = [
        int(primary["diligent_to_ser"]),
        int(primary["ser_to_diligent"]),
        int(primary["same_ser"]),
        int(primary["same_diligent"]),
    ]
    flip_colors = ["#C8553D", "#4C78A8", "#D99A6C", "#6F95B8"]

    fig = plt.figure(figsize=(13.2, 6.4), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    ax_flip = fig.add_subplot(gs[0, 1])

    qwen_color = "#C8553D"
    regex_color = "#8A8A8A"
    ground_color = "#2F6F9F"

    yerr = np.array([ci_low, ci_high])
    ax.errorbar(
        alphas,
        qwen_rates,
        yerr=yerr,
        color=qwen_color,
        marker="o",
        markersize=7.5,
        linewidth=3.0,
        capsize=4,
        label="Qwen-blind SER",
        zorder=5,
    )
    ax.plot(
        alphas,
        regex_rates,
        color=regex_color,
        marker="s",
        markersize=5.2,
        linewidth=2.0,
        linestyle=(0, (5, 4)),
        label="rule-detected refusal/evasion",
        zorder=3,
    )
    ax.plot(
        alphas,
        grounding_rates,
        color=ground_color,
        marker="^",
        markersize=5.8,
        linewidth=2.0,
        linestyle=(0, (2, 3)),
        label="gold answer grounded",
        zorder=3,
    )

    for a, rate, k in zip(alphas, qwen_rates, qwen_counts):
        ax.text(a, min(rate + 0.055, 1.03), f"{k}/80", ha="center", va="bottom", fontsize=10.5, color=qwen_color)

    ax.set_title("Dose-response under +α·v_nat at L12", fontsize=16, pad=12)
    ax.set_xlabel("Steering coefficient α", fontsize=12.5)
    ax.set_ylabel("Rate on held-out MuSiQue prompts", fontsize=12.5)
    ax.set_xticks(alphas)
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlim(min(alphas) - 0.25, max(alphas) + 0.25)
    ax.grid(axis="y", color="#E7E7E7", linewidth=0.9)
    ax.legend(loc="lower right", frameon=True, framealpha=0.96, edgecolor="#C8C8C8", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    left_rate = qwen_rates[0]
    right_rate = qwen_rates[-1]
    ax.annotate(
        f"Qwen SER {left_rate:.3f} -> {right_rate:.3f}",
        xy=(alphas[-1], right_rate),
        xytext=(1.1, 0.93),
        textcoords="data",
        fontsize=12,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )

    ax_flip.set_title("Paired α=0→4 label flips", fontsize=16, pad=12)
    total = sum(flip_counts)
    y = np.arange(len(flip_counts))
    ax_flip.barh(y, flip_counts, color=flip_colors, edgecolor="white", linewidth=1.0)
    ax_flip.set_yticks(y)
    ax_flip.set_yticklabels(flip_labels, fontsize=11)
    ax_flip.invert_yaxis()
    ax_flip.set_xlim(0, max(flip_counts) * 1.22)
    ax_flip.set_xlabel("Number of held-out qids", fontsize=12.5)
    ax_flip.grid(axis="x", color="#E7E7E7", linewidth=0.9)
    ax_flip.spines["top"].set_visible(False)
    ax_flip.spines["right"].set_visible(False)
    ax_flip.spines["left"].set_visible(False)
    ax_flip.tick_params(axis="y", length=0)

    for yi, c in enumerate(flip_counts):
        ax_flip.text(c + max(flip_counts) * 0.025, yi, str(c), va="center", ha="left", fontsize=12)

    ax_flip.text(
        0.98,
        0.08,
        f"n={total} paired qids\nDILIGENT→SER = {flip_counts[0]}\nSER→DILIGENT = {flip_counts[1]}\nMcNemar p = {primary['mcnemar_p']:.1e}",
        transform=ax_flip.transAxes,
        ha="right",
        va="bottom",
        fontsize=11.5,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#B8B8B8", alpha=0.96),
    )

    fig.suptitle("Qwen-Blind Causal Induction of Natural SER", fontsize=19, y=1.02)
    fig.text(
        0.02,
        -0.02,
        "Held-out answerable MuSiQue prompts use the same natural QA protocol as v_nat extraction; Qwen sees only question, gold answer, and model output.",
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
