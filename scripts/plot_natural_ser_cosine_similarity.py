#!/usr/bin/env python3
"""Plot cosine similarity between natural residual states and v_nat."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            labels[rec["qid"]] = rec["label"].upper()
    return labels


def cohen_d(a: np.ndarray, b: np.ndarray) -> float:
    var_a = a.var(ddof=1)
    var_b = b.var(ddof=1)
    pooled = math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled)


def auc_pairwise(pos: np.ndarray, neg: np.ndarray) -> float:
    cmp = pos[:, None] - neg[None, :]
    return float(((cmp > 0).sum() + 0.5 * (cmp == 0).sum()) / cmp.size)


def kde_1d(values: np.ndarray, xs: np.ndarray) -> np.ndarray:
    std = values.std(ddof=1)
    bw = 1.06 * std * (len(values) ** (-1 / 5)) if std > 0 else 1e-3
    z = (xs[:, None] - values[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (len(values) * bw * math.sqrt(2 * math.pi))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resid", default="outputs/baseline_natural_resid.pt")
    parser.add_argument("--direction", default="outputs/extraction_natural.pt")
    parser.add_argument("--labels", default="outputs/baseline_natural_labels.jsonl")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--out", default="outputs/natural_ser_l12_cosine_similarity.png")
    args = parser.parse_args()

    labels = load_labels(Path(args.labels))
    resid_blob = torch.load(args.resid, map_location="cpu")
    direction_blob = torch.load(args.direction, map_location="cpu")

    qids = resid_blob["qids"]
    h = resid_blob["resid"][args.layer].float()
    v = direction_blob["vectors"][args.layer].float()

    keep_idx: list[int] = []
    keep_labels: list[str] = []
    for i, qid in enumerate(qids):
        label = labels.get(qid)
        if label in {"LAZY", "SER", "DILIGENT"}:
            keep_idx.append(i)
            keep_labels.append("SER / LAZY" if label in {"LAZY", "SER"} else "DILIGENT")

    h_keep = h[keep_idx]
    v_expand = v.unsqueeze(0).expand_as(h_keep)
    scores = F.cosine_similarity(h_keep, v_expand, dim=-1).numpy()
    keep_labels_arr = np.array(keep_labels)

    ser = scores[keep_labels_arr == "SER / LAZY"]
    diligent = scores[keep_labels_arr == "DILIGENT"]

    d = cohen_d(ser, diligent)
    auc = auc_pairwise(ser, diligent)
    mean_gap = ser.mean() - diligent.mean()

    colors = {"DILIGENT": "#4C78A8", "SER / LAZY": "#D65F4A"}

    all_scores = np.concatenate([ser, diligent])
    pad = 0.08 * (all_scores.max() - all_scores.min())
    xs = np.linspace(all_scores.min() - pad, all_scores.max() + pad, 500)

    fig, ax = plt.subplots(figsize=(10.8, 6.0), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bins = np.linspace(xs.min(), xs.max(), 24)
    ax.hist(
        diligent,
        bins=bins,
        density=True,
        color=colors["DILIGENT"],
        alpha=0.22,
        edgecolor="white",
        linewidth=0.8,
        label=f"DILIGENT (n={len(diligent)})",
    )
    ax.hist(
        ser,
        bins=bins,
        density=True,
        color=colors["SER / LAZY"],
        alpha=0.25,
        edgecolor="white",
        linewidth=0.8,
        label=f"SER / LAZY (n={len(ser)})",
    )

    for label, values in [("DILIGENT", diligent), ("SER / LAZY", ser)]:
        ys = kde_1d(values, xs)
        ax.plot(xs, ys, color=colors[label], linewidth=2.8)
        ax.fill_between(xs, 0, ys, color=colors[label], alpha=0.10)

    ymax = ax.get_ylim()[1]
    rug_y = -0.055 * ymax
    rng = np.random.default_rng(0)
    for label, values, marker_y in [
        ("DILIGENT", diligent, rug_y),
        ("SER / LAZY", ser, rug_y * 1.8),
    ]:
        jitter = rng.normal(0, 0.006 * ymax, size=len(values))
        ax.scatter(
            values,
            np.full_like(values, marker_y) + jitter,
            s=18,
            color=colors[label],
            alpha=0.62,
            linewidths=0,
            clip_on=False,
        )

    mean_dil = diligent.mean()
    mean_ser = ser.mean()
    ax.axvline(mean_dil, color=colors["DILIGENT"], linestyle=(0, (5, 4)), linewidth=2.2)
    ax.axvline(mean_ser, color=colors["SER / LAZY"], linestyle=(0, (5, 4)), linewidth=2.2)

    arrow_y = 0.86 * ymax
    ax.annotate(
        "",
        xy=(mean_ser, arrow_y),
        xytext=(mean_dil, arrow_y),
        arrowprops=dict(arrowstyle="<->", color="#2F2F2F", lw=1.8, shrinkA=0, shrinkB=0),
    )
    ax.text(
        (mean_ser + mean_dil) / 2,
        arrow_y + 0.035 * ymax,
        f"mean gap = {mean_gap:+.4f}\n= {d:.2f} pooled SD",
        ha="center",
        va="bottom",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#B8B8B8", alpha=0.94),
    )

    ax.text(
        0.985,
        0.80,
        f"AUC = {auc:.4f}\nP(score_SER > score_DILIGENT)\n= {100 * auc:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#B8B8B8", alpha=0.94),
    )

    note = "Each dot is a residual state cached at the last prompt token, before generation."
    ax.text(0.01, -0.20, note, transform=ax.transAxes, ha="left", va="top", fontsize=10.5, color="#4A4A4A")

    ax.set_title("Cosine Similarity to Natural SER Direction at L12", fontsize=18, pad=14)
    ax.set_xlabel(r"$\cos(h_{\mathrm{L12}}, \hat{v}_{\mathrm{nat}})$", fontsize=14)
    ax.set_ylabel("Density", fontsize=13)
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#C8C8C8", fontsize=11)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(rug_y * 2.6, ymax)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"wrote {out_path}")
    print(f"layer={args.layer} n_ser={len(ser)} n_diligent={len(diligent)} cohen_d={d:.6f} auc={auc:.6f}")
    print(f"mean_ser={mean_ser:.6f} mean_diligent={mean_dil:.6f} mean_gap={mean_gap:.6f}")


if __name__ == "__main__":
    main()
