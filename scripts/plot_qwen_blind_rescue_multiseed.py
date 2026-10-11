#!/usr/bin/env python3
"""Plot the multi-seed random-direction control for negative SER rescue."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", type=Path, required=True)
    ap.add_argument("--out-png", type=Path, required=True)
    ap.add_argument("--out-pdf", type=Path, required=True)
    args = ap.parse_args()

    report = json.loads(args.analysis.read_text())
    seed_results = report["random_seeds"]
    seeds = [int(result["seed"]) for result in seed_results]
    rescue_rates = [
        float(result["endpoint"]["rescue_rate_among_baseline_ser"])
        for result in seed_results
    ]
    distribution = report["random_direction_distribution"]
    comparison = report["target_vs_random_distribution"]
    random_mean = float(distribution["rescue_rate_summary"]["mean"])
    ci_low, ci_high = [
        float(value)
        for value in distribution["mean_rescue_rate_bootstrap_95_ci"]
    ]
    target_rate = float(comparison["target_rescue_rate"])

    natural_better = [
        int(result["natural_vs_random_primary"]["natural_better"])
        for result in seed_results
    ]
    random_better = [
        int(result["natural_vs_random_primary"]["random_better"])
        for result in seed_results
    ]

    fig, (ax_dist, ax_pair) = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.8),
        dpi=220,
        gridspec_kw={"width_ratios": [0.9, 1.6], "wspace": 0.3},
    )

    random_color = "#287271"
    target_color = "#C8553D"
    reverse_color = "#6B7280"
    grid_color = "#E5E7EB"

    jitter = np.linspace(-0.16, 0.16, len(seeds))
    ax_dist.scatter(
        jitter,
        rescue_rates,
        s=58,
        color=random_color,
        edgecolor="white",
        linewidth=0.8,
        zorder=4,
        label="random direction seeds",
    )
    for x, y, seed in zip(jitter, rescue_rates, seeds):
        ax_dist.text(
            x,
            y + 0.035,
            str(seed),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#374151",
        )
    ax_dist.errorbar(
        [0.0],
        [random_mean],
        yerr=[[random_mean - ci_low], [ci_high - random_mean]],
        fmt="D",
        markersize=7.5,
        color="#111827",
        capsize=7,
        linewidth=2.0,
        zorder=5,
        label="random mean and bootstrap 95% CI",
    )
    ax_dist.scatter(
        [1.0],
        [target_rate],
        marker="*",
        s=230,
        color=target_color,
        edgecolor="#7F1D1D",
        linewidth=0.7,
        zorder=5,
        label="-v_nat target",
    )
    ax_dist.set_xticks([0, 1])
    ax_dist.set_xticklabels(["Random L12\n10 directions", "-v_nat L12"])
    ax_dist.set_xlim(-0.45, 1.4)
    ax_dist.set_ylim(0.0, 1.02)
    ax_dist.set_ylabel("SER to DILIGENT rescue rate", fontsize=11.5)
    ax_dist.set_title("Direction-level rescue distribution", fontsize=14, pad=10)
    ax_dist.grid(axis="y", color=grid_color, linewidth=0.9)
    ax_dist.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.97,
        edgecolor="#D1D5DB",
        fontsize=8.8,
    )
    ax_dist.text(
        0.97,
        0.04,
        (
            f"target wins: {comparison['random_directions_weaker']}/"
            f"{len(seeds)}\n"
            f"tail p: {comparison['empirical_upper_tail_p_plus_one']:.3f}\n"
            f"sign p: {comparison['direction_level_sign_test_p_one_sided']:.4f}"
        ),
        transform=ax_dist.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.2,
        color="#374151",
        bbox={
            "boxstyle": "square,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#D1D5DB",
            "alpha": 0.96,
        },
    )

    x = np.arange(len(seeds))
    width = 0.36
    ax_pair.bar(
        x - width / 2,
        natural_better,
        width,
        color=target_color,
        label="-v_nat DILIGENT, random SER",
    )
    ax_pair.bar(
        x + width / 2,
        random_better,
        width,
        color=reverse_color,
        label="-v_nat SER, random DILIGENT",
    )
    ymax = max(natural_better + random_better + [1]) + 3
    ax_pair.set_ylim(0, ymax)
    ax_pair.set_xticks(x)
    ax_pair.set_xticklabels([str(seed) for seed in seeds])
    ax_pair.set_xlabel("Random direction seed", fontsize=11.5)
    ax_pair.set_ylabel("Discordant same-qid outcomes", fontsize=11.5)
    ax_pair.set_title("Matched target vs. random comparison", fontsize=14, pad=10)
    ax_pair.grid(axis="y", color=grid_color, linewidth=0.9)
    ax_pair.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.97,
        edgecolor="#D1D5DB",
        fontsize=9.0,
    )
    for xpos, value in zip(x - width / 2, natural_better):
        ax_pair.text(
            xpos,
            value + 0.35,
            str(value),
            ha="center",
            va="bottom",
            fontsize=9,
            color="#7F1D1D",
        )
    for xpos, value in zip(x + width / 2, random_better):
        ax_pair.text(
            xpos,
            value + 0.35,
            str(value),
            ha="center",
            va="bottom",
            fontsize=9,
            color="#374151",
        )

    for ax in (ax_dist, ax_pair):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Multi-Seed Random Control for Negative Steering Rescue",
        fontsize=17,
        y=1.01,
    )
    fig.text(
        0.02,
        -0.015,
        (
            "Primary endpoint: alpha 0 to -3 on the same 30 SER-enriched "
            "held-out prompts. Inference treats random direction as the unit."
        ),
        ha="left",
        va="top",
        fontsize=9.8,
        color="#4B5563",
    )

    for path in (args.out_png, args.out_pdf):
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
