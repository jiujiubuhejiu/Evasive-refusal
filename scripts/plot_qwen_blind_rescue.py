#!/usr/bin/env python3
"""Plot negative-steering rescue curves for Qwen-blind natural SER."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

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


def load_series(analysis: dict, tag_name: str) -> dict:
    tag = analysis['tags'][tag_name]
    alphas = [float(a) for a in tag['alphas']]
    xs = [-a for a in alphas]
    rates = []
    grounds = []
    counts = []
    lows = []
    highs = []
    for alpha in alphas:
        cell = tag['cells'][str(alpha)]
        n = int(cell['n'])
        rate = float(cell['qwen_ser_rate'])
        k = round(rate * n)
        lo, hi = wilson_ci(k, n)
        rates.append(rate)
        grounds.append(float(cell['grounding_rate']))
        counts.append(k)
        lows.append(rate - lo)
        highs.append(hi - rate)
    return {
        'tag': tag_name,
        'alphas': alphas,
        'x': xs,
        'rates': rates,
        'grounds': grounds,
        'counts': counts,
        'yerr': np.array([lows, highs]),
        'primary': tag['primary_contrast'],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', type=Path, required=True)
    ap.add_argument('--natural-tag', default='rescue_nat_L12')
    ap.add_argument('--random-tag', default=None)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--primary-alpha', type=float, default=None,
                    help='alpha used in the flip-panel title; defaults to analysis primary_contrast alpha_b')
    args = ap.parse_args()

    analysis = json.loads(args.analysis.read_text())
    natural = load_series(analysis, args.natural_tag)
    random = load_series(analysis, args.random_tag) if args.random_tag else None

    fig = plt.figure(figsize=(12.8, 6.2), dpi=220)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    ax_flip = fig.add_subplot(gs[0, 1])

    nat_color = '#C8553D'
    rand_color = '#5B6470'
    ground_color = '#2F6F9F'
    blue = '#3B78A8'

    ax.errorbar(
        natural['x'], natural['rates'], yerr=natural['yerr'], color=nat_color,
        marker='o', markersize=7.8, linewidth=3.0, capsize=4,
        label=r'$-\alpha\,v_{\mathrm{nat}}$ at L12', zorder=5,
    )
    ax.plot(
        natural['x'], natural['grounds'], color=ground_color, marker='^', markersize=5.8,
        linewidth=2.0, linestyle=(0, (2, 3)), label='gold answer grounded', zorder=4,
    )
    if random is not None:
        ax.errorbar(
            random['x'], random['rates'], yerr=random['yerr'], color=rand_color,
            marker='s', markersize=6.3, linewidth=2.3, capsize=4, linestyle=(0, (5, 3)),
            label='negative random L12 control', zorder=4,
        )

    ax.set_title('Qwen-blind rescue dose-response', fontsize=16, pad=12)
    ax.set_xlabel(r'Negative steering strength $-\alpha$', fontsize=12.5)
    ax.set_ylabel('Rate on SER-enriched held-out prompts', fontsize=12.5)
    ax.set_xticks(sorted(natural['x']))
    ax.set_xlim(min(natural['x']) - 0.25, max(natural['x']) + 0.55)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(axis='y', color='#E7E7E7', linewidth=0.9)
    ax.legend(loc='best', frameon=True, framealpha=0.97, edgecolor='#C8C8C8', fontsize=10.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    best_idx = min(range(len(natural['rates'])), key=lambda i: natural['rates'][i])
    ax.annotate(
        f"best SER {natural['rates'][0]:.3f} -> {natural['rates'][best_idx]:.3f}",
        xy=(natural['x'][best_idx], natural['rates'][best_idx]),
        xytext=(1.1, 0.22),
        fontsize=11.5,
        ha='left',
        arrowprops=dict(arrowstyle='->', color='#333333', lw=1.3),
        bbox=dict(boxstyle='round,pad=0.32', facecolor='white', edgecolor='#B8B8B8', alpha=0.96),
    )

    primary_alpha = args.primary_alpha
    if primary_alpha is None:
        primary_alpha = float(natural['primary']['alpha_b'])

    labels = ['natural\n-v_nat']
    ser_to_dil = [int(natural['primary']['ser_to_diligent'])]
    dil_to_ser = [int(natural['primary']['diligent_to_ser'])]
    pvals = [float(natural['primary']['mcnemar_p'])]
    if random is not None:
        labels.append('random\ncontrol')
        ser_to_dil.append(int(random['primary']['ser_to_diligent']))
        dil_to_ser.append(int(random['primary']['diligent_to_ser']))
        pvals.append(float(random['primary']['mcnemar_p']))

    x = np.arange(len(labels))
    width = 0.34
    ax_flip.bar(x - width / 2, ser_to_dil, width, color=blue, label='SER -> DILIGENT')
    ax_flip.bar(x + width / 2, dil_to_ser, width, color=nat_color, label='DILIGENT -> SER')
    ax_flip.set_title(f'Paired alpha 0 -> {primary_alpha:g} flips', fontsize=16, pad=12)
    ax_flip.set_ylabel('Number of held-out qids', fontsize=12.5)
    ax_flip.set_xticks(x)
    ax_flip.set_xticklabels(labels, fontsize=11.5)
    ymax = max(ser_to_dil + dil_to_ser + [1]) * 1.35
    ax_flip.set_ylim(0, ymax)
    ax_flip.grid(axis='y', color='#E7E7E7', linewidth=0.9)
    ax_flip.legend(loc='upper right', frameon=True, framealpha=0.97, edgecolor='#C8C8C8', fontsize=10.2)
    ax_flip.spines['top'].set_visible(False)
    ax_flip.spines['right'].set_visible(False)
    for xpos, val in zip(x - width / 2, ser_to_dil):
        ax_flip.text(xpos, val + ymax * 0.025, str(val), ha='center', va='bottom', fontsize=11.5, color=blue)
    for xpos, val in zip(x + width / 2, dil_to_ser):
        ax_flip.text(xpos, val + ymax * 0.025, str(val), ha='center', va='bottom', fontsize=11.5, color=nat_color)
    for xpos, pval in zip(x, pvals):
        ax_flip.text(xpos, ymax * 0.92, f'p={pval:.2g}', ha='center', va='center', fontsize=10.8)

    fig.suptitle('Negative Steering Rescue of Natural SER', fontsize=19, y=1.02)
    fig.text(
        0.02, -0.02,
        'Prompts are selected from a disjoint held-out pool by baseline Qwen SER labels; Qwen sees only question, gold answer, and model output.',
        ha='left', va='top', fontsize=10.5, color='#444444',
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    print(f'wrote {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
