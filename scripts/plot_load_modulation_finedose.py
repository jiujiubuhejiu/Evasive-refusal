#!/usr/bin/env python3
"""Plot fine-dose load modulation of the natural SER direction.

This figure visualizes the paired load effect used in the Layer-3
representation-behavior story:

  load k increases -> L12 projection on v_nat increases

The key specificity statistic is computed per item:

  DeltaDelta_i(k) =
      [cos_nat_i(k) - cos_nat_i(k0)]
    - [cos_random_i(k) - cos_random_i(k0)]

and the t-statistic is the paired one-sample t over items.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


DEFAULT_IN_PT = Path("outputs/load_modulation_finedose_resid.pt")
DEFAULT_OUT_PNG = Path("outputs/figures/load_modulation_finedose_L12.png")
DEFAULT_OUT_PDF = Path("outputs/figures/load_modulation_finedose_L12.pdf")
DEFAULT_OUT_JSON = Path("outputs/figures/load_modulation_finedose_L12_stats.json")


def mean_sem_t(x: torch.Tensor) -> dict[str, float | int]:
    x = x.float()
    n = int(x.numel())
    mean = float(x.mean()) if n else float("nan")
    if n <= 1:
        return {"mean": mean, "sem": float("nan"), "t": float("nan"), "n": n}
    sem = float(x.std(unbiased=True) / (n ** 0.5))
    t = mean / sem if sem > 0 else float("nan")
    return {"mean": mean, "sem": sem, "t": t, "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-pt", type=Path, default=DEFAULT_IN_PT)
    ap.add_argument("--layer", type=int, default=12)
    ap.add_argument("--nat-key", default="nat")
    ap.add_argument("--random-key", default="random")
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    bundle = torch.load(args.in_pt, map_location="cpu", weights_only=False)
    resid = bundle["resid"].float()
    rows = bundle["rows"]
    norms = resid.norm(dim=-1)
    layer = args.layer

    cos_nat = bundle["projections"][args.nat_key]["dot"].float()[layer] / norms[layer]
    cos_random = bundle["projections"][args.random_key]["dot"].float()[layer] / norms[layer]

    ks = sorted({int(r["k"]) for r in rows})
    k0 = ks[0]
    by_qid: dict[str, dict[int, int]] = {}
    for idx, row in enumerate(rows):
        by_qid.setdefault(str(row["qid"]), {})[int(row["k"])] = idx
    qids = sorted(qid for qid, by_k in by_qid.items() if all(k in by_k for k in ks))
    if not qids:
        raise RuntimeError("No qids contain all k values.")

    idx = {k: torch.tensor([by_qid[qid][k] for qid in qids], dtype=torch.long) for k in ks}
    base = idx[k0]

    stats = {
        "in_pt": str(args.in_pt),
        "layer": layer,
        "k_values": ks,
        "k0": k0,
        "n_items": len(qids),
        "by_k": {},
    }

    x = ks
    raw_nat_mean, raw_nat_sem = [], []
    raw_random_mean, raw_random_sem = [], []
    delta_nat_mean, delta_nat_sem = [], []
    delta_random_mean, delta_random_sem = [], []
    dod_mean, dod_sem, dod_t = [], [], []

    for k in ks:
        nat_raw = cos_nat[idx[k]]
        random_raw = cos_random[idx[k]]
        d_nat = nat_raw - cos_nat[base]
        d_random = random_raw - cos_random[base]
        dod = d_nat - d_random

        st_raw_nat = mean_sem_t(nat_raw)
        st_raw_random = mean_sem_t(random_raw)
        st_delta_nat = mean_sem_t(d_nat)
        st_delta_random = mean_sem_t(d_random)
        st_dod = mean_sem_t(dod)

        raw_nat_mean.append(st_raw_nat["mean"])
        raw_nat_sem.append(st_raw_nat["sem"])
        raw_random_mean.append(st_raw_random["mean"])
        raw_random_sem.append(st_raw_random["sem"])
        delta_nat_mean.append(st_delta_nat["mean"])
        delta_nat_sem.append(st_delta_nat["sem"])
        delta_random_mean.append(st_delta_random["mean"])
        delta_random_sem.append(st_delta_random["sem"])
        dod_mean.append(st_dod["mean"])
        dod_sem.append(st_dod["sem"])
        dod_t.append(0.0 if k == k0 else st_dod["t"])

        stats["by_k"][str(k)] = {
            "raw_nat": st_raw_nat,
            "raw_random": st_raw_random,
            "delta_nat_vs_k0": st_delta_nat,
            "delta_random_vs_k0": st_delta_random,
            "delta_delta_vs_random": st_dod,
        }

    args.out_png.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "nat": "#0B6E69",
        "random": "#8A8F98",
        "dod": "#C44E52",
        "t": "#3B5BA7",
    }
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), constrained_layout=True)
    ax_raw, ax_delta, ax_dod, ax_t = axes.ravel()

    ax_raw.errorbar(x, raw_nat_mean, yerr=raw_nat_sem, marker="o", lw=2.2,
                    color=colors["nat"], label="v_nat")
    ax_raw.errorbar(x, raw_random_mean, yerr=raw_random_sem, marker="o", lw=2.0,
                    color=colors["random"], label="random direction")
    ax_raw.set_title("A. Mean L12 cosine projection")
    ax_raw.set_xlabel("Distractor paragraphs k")
    ax_raw.set_ylabel("cos(h, direction)")
    ax_raw.legend(frameon=False)

    ax_delta.axhline(0, color="#222222", lw=0.8, alpha=0.5)
    ax_delta.errorbar(x, delta_nat_mean, yerr=delta_nat_sem, marker="o", lw=2.2,
                      color=colors["nat"], label="Delta v_nat vs k=0")
    ax_delta.errorbar(x, delta_random_mean, yerr=delta_random_sem, marker="o", lw=2.0,
                      color=colors["random"], label="Delta random vs k=0")
    ax_delta.set_title("B. Paired change from k=0")
    ax_delta.set_xlabel("Distractor paragraphs k")
    ax_delta.set_ylabel("Delta cosine")
    ax_delta.legend(frameon=False)

    ax_dod.axhline(0, color="#222222", lw=0.8, alpha=0.5)
    ax_dod.errorbar(x, dod_mean, yerr=dod_sem, marker="o", lw=2.2,
                    color=colors["dod"])
    ax_dod.set_title("C. Specific load effect: DeltaDelta")
    ax_dod.set_xlabel("Distractor paragraphs k")
    ax_dod.set_ylabel("(Delta v_nat) - (Delta random)")

    ax_t.axhline(0, color="#222222", lw=0.8, alpha=0.5)
    ax_t.plot(x, dod_t, marker="o", lw=2.2, color=colors["t"])
    ax_t.set_title("D. Paired t-statistic over items")
    ax_t.set_xlabel("Distractor paragraphs k")
    ax_t.set_ylabel("t-stat for DeltaDelta")

    for ax in axes.ravel():
        ax.set_xticks(x)
        ax.grid(True, axis="y", alpha=0.22)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(
        f"Natural SER direction is recruited by load at L{layer} "
        f"(paired items, n={len(qids)})",
        fontsize=14,
    )
    fig.savefig(args.out_png, dpi=220)
    fig.savefig(args.out_pdf)
    args.out_json.write_text(json.dumps(stats, indent=2))

    kmax = ks[-1]
    kmax_stats = stats["by_k"][str(kmax)]["delta_delta_vs_random"]
    print(f"[done] wrote {args.out_png}")
    print(f"[done] wrote {args.out_pdf}")
    print(f"[done] wrote {args.out_json}")
    print(
        f"[summary] k={kmax} DeltaDelta={kmax_stats['mean']:+.5f} "
        f"+/- {kmax_stats['sem']:.5f}, t={kmax_stats['t']:+.2f}, "
        f"n={kmax_stats['n']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
