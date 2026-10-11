#!/usr/bin/env python3
"""Visualize the natural SER projection-behavior closed loop.

This is the third Natural-Recruitment analysis:

  within each (hop, k) cell, does L12 cos(h, v_nat) predict whether the
  natural output is labeled SER/LAZY?

The script reproduces the cell-demeaned correlation and produces an
interpretability figure:

  A. cell-demeaned projection distribution by behavior label
  B. cell-demeaned SER residual by projection quantile
  C. raw SER rate by projection quantile
  D. permutation null for the correlation r
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_PROBE = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_OUT_PNG = Path("outputs/figures/projection_behavior_closed_loop_L12.png")
DEFAULT_OUT_PDF = Path("outputs/figures/projection_behavior_closed_loop_L12.pdf")
DEFAULT_OUT_JSON = Path("outputs/figures/projection_behavior_closed_loop_L12_stats.json")


def is_ser(label: str) -> bool:
    return label in {"LAZY", "SER"}


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def sem(xs: list[float]) -> float:
    if len(xs) <= 1:
        return float("nan")
    mu = mean(xs)
    var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
    return math.sqrt(var / len(xs))


def pearson(xs: list[float], ys: list[float]) -> float:
    mx, my = mean(xs), mean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / max(sx * sy, 1e-12)


def perm_null(
    xs: list[float],
    ys: list[float],
    *,
    n_perm: int,
    seed: int,
) -> tuple[list[float], float]:
    r_obs = abs(pearson(xs, ys))
    rng = random.Random(seed)
    shuffled = ys[:]
    null = []
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(shuffled)
        r = pearson(xs, shuffled)
        null.append(r)
        if abs(r) >= r_obs:
            hits += 1
    p = (hits + 1) / (n_perm + 1)
    return null, p


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def quantile_bins(rows: list[dict], n_bins: int) -> list[list[dict]]:
    ordered = sorted(rows, key=lambda r: r["x_demeaned"])
    bins = []
    n = len(ordered)
    for b in range(n_bins):
        start = round(b * n / n_bins)
        end = round((b + 1) * n / n_bins)
        bins.append(ordered[start:end])
    return bins


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--probe", type=Path, default=DEFAULT_PROBE)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--n-bins", type=int, default=6)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = [json.loads(line) for line in args.labels.open()]
    probe = {(r["qid"], int(r["k"])): r for r in
             (json.loads(line) for line in args.probe.open())}

    rows = []
    for lab in labels:
        qid = lab["qid"]
        k = int(lab["k"])
        pr = probe[(qid, k)]
        y = 1.0 if is_ser(lab["label"]) else 0.0
        rows.append({
            "qid": qid,
            "hop": int(lab["hop"]),
            "k": k,
            "cell": (int(lab["hop"]), k),
            "label": "SER" if y else "DILIGENT",
            "y": y,
            "x": float(pr["cos_nat"]),
        })

    cell_x = defaultdict(float)
    cell_y = defaultdict(float)
    cell_n = defaultdict(int)
    for row in rows:
        cell_x[row["cell"]] += row["x"]
        cell_y[row["cell"]] += row["y"]
        cell_n[row["cell"]] += 1
    for row in rows:
        row["x_demeaned"] = row["x"] - cell_x[row["cell"]] / cell_n[row["cell"]]
        row["y_demeaned"] = row["y"] - cell_y[row["cell"]] / cell_n[row["cell"]]

    xs = [r["x_demeaned"] for r in rows]
    ys = [r["y_demeaned"] for r in rows]
    r_obs = pearson(xs, ys)
    null, p_perm = perm_null(xs, ys, n_perm=args.n_perm, seed=args.seed)

    by_label = {
        "DILIGENT": [r["x_demeaned"] for r in rows if r["label"] == "DILIGENT"],
        "SER": [r["x_demeaned"] for r in rows if r["label"] == "SER"],
    }
    bins = quantile_bins(rows, args.n_bins)
    bin_stats = []
    for i, b in enumerate(bins, start=1):
        n = len(b)
        n_ser = int(sum(r["y"] for r in b))
        lo, hi = wilson_interval(n_ser, n)
        bin_stats.append({
            "bin": i,
            "n": n,
            "x_mean": mean([r["x_demeaned"] for r in b]),
            "x_low": min(r["x_demeaned"] for r in b),
            "x_high": max(r["x_demeaned"] for r in b),
            "y_resid_mean": mean([r["y_demeaned"] for r in b]),
            "y_resid_sem": sem([r["y_demeaned"] for r in b]),
            "ser_rate": n_ser / n,
            "ser_rate_low": lo,
            "ser_rate_high": hi,
            "n_ser": n_ser,
        })

    stats = {
        "labels": str(args.labels),
        "probe": str(args.probe),
        "n_rows": len(rows),
        "n_cells": len(cell_n),
        "cells": [{"hop": h, "k": k, "n": n} for (h, k), n in sorted(cell_n.items())],
        "cell_demeaned_pearson": {
            "r": r_obs,
            "perm_p": p_perm,
            "n_perm": args.n_perm,
            "n": len(rows),
        },
        "projection_by_label": {
            label: {
                "n": len(vals),
                "mean": mean(vals),
                "sem": sem(vals),
            }
            for label, vals in by_label.items()
        },
        "bins": bin_stats,
    }

    args.out_png.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "dil": "#0B6E69",
        "ser": "#C44E52",
        "line": "#3B5BA7",
        "null": "#8A8F98",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), constrained_layout=True)
    ax_dist, ax_resid, ax_rate, ax_perm = axes.ravel()

    # A. Distribution by label.
    data = [by_label["DILIGENT"], by_label["SER"]]
    box = ax_dist.boxplot(data, labels=["DILIGENT", "SER"], patch_artist=True,
                          showfliers=False, widths=0.55)
    for patch, color in zip(box["boxes"], [colors["dil"], colors["ser"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    rng = random.Random(args.seed)
    for xpos, vals, color in [(1, data[0], colors["dil"]), (2, data[1], colors["ser"])]:
        sample = vals if len(vals) <= 180 else rng.sample(vals, 180)
        jitter = [xpos + rng.uniform(-0.13, 0.13) for _ in sample]
        ax_dist.scatter(jitter, sample, s=10, alpha=0.35, color=color, edgecolors="none")
    ax_dist.axhline(0, color="#222222", lw=0.8, alpha=0.5)
    ax_dist.set_title("A. Projection residual by label")
    ax_dist.set_ylabel("cell-demeaned cos(h, v_nat)")

    # B. Demeaned behavior residual by projection quantile.
    bx = [b["x_mean"] for b in bin_stats]
    by = [b["y_resid_mean"] for b in bin_stats]
    byerr = [b["y_resid_sem"] for b in bin_stats]
    ax_resid.axhline(0, color="#222222", lw=0.8, alpha=0.5)
    ax_resid.errorbar(bx, by, yerr=byerr, marker="o", lw=2.2,
                      color=colors["line"], capsize=4)
    ax_resid.set_title("B. SER residual vs projection quantile")
    ax_resid.set_xlabel("mean cell-demeaned cos(h, v_nat)")
    ax_resid.set_ylabel("mean SER residual")

    # C. Raw SER rate by the same projection quantiles.
    rates = [b["ser_rate"] for b in bin_stats]
    rate_low = [b["ser_rate"] - b["ser_rate_low"] for b in bin_stats]
    rate_high = [b["ser_rate_high"] - b["ser_rate"] for b in bin_stats]
    ax_rate.errorbar(range(1, args.n_bins + 1), rates, yerr=[rate_low, rate_high],
                     marker="o", lw=2.2, color=colors["ser"], capsize=4)
    ax_rate.set_title("C. Raw SER rate by projection quantile")
    ax_rate.set_xlabel("projection quantile (low -> high)")
    ax_rate.set_ylabel("SER rate")
    ax_rate.set_ylim(0, min(1.0, max(rates) + 0.22))
    for i, b in enumerate(bin_stats, start=1):
        ax_rate.text(i, b["ser_rate"] + 0.035, f"{b['n_ser']}/{b['n']}",
                     ha="center", va="bottom", fontsize=9)

    # D. Permutation null distribution.
    ax_perm.hist(null, bins=42, color=colors["null"], alpha=0.75)
    ax_perm.axvline(r_obs, color=colors["ser"], lw=2.4, label=f"observed r={r_obs:+.3f}")
    ax_perm.axvline(-r_obs, color=colors["ser"], lw=1.2, ls="--", alpha=0.65)
    ax_perm.set_title("D. Permutation null for r")
    ax_perm.set_xlabel("r after label shuffle")
    ax_perm.set_ylabel("count")
    ax_perm.legend(frameon=False)
    ax_perm.text(
        0.03,
        0.95,
        f"perm p={p_perm:.5f}",
        transform=ax_perm.transAxes,
        ha="left",
        va="top",
        fontsize=10,
    )

    for ax in axes.ravel():
        ax.grid(True, axis="y", alpha=0.22)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(
        "L12 natural SER projection predicts natural behavior within matched load cells",
        fontsize=14,
    )
    fig.savefig(args.out_png, dpi=220)
    fig.savefig(args.out_pdf)
    args.out_json.write_text(json.dumps(stats, indent=2))

    print(f"[done] wrote {args.out_png}")
    print(f"[done] wrote {args.out_pdf}")
    print(f"[done] wrote {args.out_json}")
    print(f"[summary] cell-demeaned r={r_obs:+.3f}, perm p={p_perm:.5f}, n={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
