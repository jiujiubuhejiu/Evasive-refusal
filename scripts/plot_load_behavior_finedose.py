#!/usr/bin/env python3
"""Plot fine-dose natural SER behavior under distractor load.

The companion representation plot shows that L12 projection on v_nat rises
with load. This script visualizes the behavioral side of the same story:

  more distractors -> higher natural SER rate

and the paired k=0 -> k=max transition asymmetry used by the McNemar test.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_OUT_PNG = Path("outputs/figures/load_behavior_finedose_ser_flips.png")
DEFAULT_OUT_PDF = Path("outputs/figures/load_behavior_finedose_ser_flips.pdf")
DEFAULT_OUT_JSON = Path("outputs/figures/load_behavior_finedose_ser_flips_stats.json")


def is_ser(label: str) -> bool:
    return label in {"LAZY", "SER"}


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate_stats(rows: list[dict]) -> dict[str, float | int]:
    n = len(rows)
    n_ser = sum(is_ser(r["label"]) for r in rows)
    lo, hi = wilson_interval(n_ser, n)
    return {
        "n": n,
        "n_ser": n_ser,
        "ser_rate": n_ser / n if n else float("nan"),
        "wilson_low": lo,
        "wilson_high": hi,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.labels.open()]
    ks = sorted({int(r["k"]) for r in rows})
    k0, kmax = ks[0], ks[-1]

    by_qid: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        by_qid[str(row["qid"])][int(row["k"])] = row
    complete = {qid: by_k for qid, by_k in by_qid.items() if all(k in by_k for k in ks)}
    if not complete:
        raise RuntimeError("No qids contain all k values.")

    rate_by_k = {}
    rate_by_hop = defaultdict(dict)
    for k in ks:
        k_rows = [by_k[k] for by_k in complete.values()]
        rate_by_k[str(k)] = rate_stats(k_rows)
        for hop in sorted({int(r["hop"]) for r in k_rows}):
            hop_rows = [r for r in k_rows if int(r["hop"]) == hop]
            rate_by_hop[str(hop)][str(k)] = rate_stats(hop_rows)

    dd = ds = sd = ss = 0
    transitions = []
    for qid, by_k in complete.items():
        y0 = is_ser(by_k[k0]["label"])
        y1 = is_ser(by_k[kmax]["label"])
        if not y0 and not y1:
            dd += 1
            transition = "DILIGENT->DILIGENT"
        elif not y0 and y1:
            ds += 1
            transition = "DILIGENT->SER"
        elif y0 and not y1:
            sd += 1
            transition = "SER->DILIGENT"
        else:
            ss += 1
            transition = "SER->SER"
        transitions.append({
            "qid": qid,
            "hop": int(by_k[k0]["hop"]),
            f"k{k0}_label": "SER" if y0 else "DILIGENT",
            f"k{kmax}_label": "SER" if y1 else "DILIGENT",
            "transition": transition,
        })

    p_mcnemar = mcnemar_exact(ds, sd)
    n_items = len(complete)

    stats = {
        "labels": str(args.labels),
        "k_values": ks,
        "k0": k0,
        "kmax": kmax,
        "n_items": n_items,
        "rate_by_k": rate_by_k,
        "rate_by_hop": dict(rate_by_hop),
        "transition_counts": {
            "DILIGENT->DILIGENT": dd,
            "DILIGENT->SER": ds,
            "SER->DILIGENT": sd,
            "SER->SER": ss,
        },
        "mcnemar": {
            "diligent_to_ser": ds,
            "ser_to_diligent": sd,
            "p": p_mcnemar,
        },
        "transitions": transitions,
    }

    args.out_png.parent.mkdir(parents=True, exist_ok=True)

    colors = {
        "ser": "#C44E52",
        "dil": "#0B6E69",
        "neutral": "#8A8F98",
        "hop2": "#0B6E69",
        "hop3": "#3B5BA7",
        "hop4": "#C44E52",
    }

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)
    ax_rate, ax_matrix, ax_flips, ax_hop = axes.ravel()

    x = ks
    rates = [rate_by_k[str(k)]["ser_rate"] for k in ks]
    err_low = [rate_by_k[str(k)]["ser_rate"] - rate_by_k[str(k)]["wilson_low"] for k in ks]
    err_high = [rate_by_k[str(k)]["wilson_high"] - rate_by_k[str(k)]["ser_rate"] for k in ks]
    ax_rate.errorbar(
        x,
        rates,
        yerr=[err_low, err_high],
        marker="o",
        lw=2.4,
        color=colors["ser"],
        capsize=4,
    )
    ax_rate.set_title("A. Natural SER rate rises with load")
    ax_rate.set_xlabel("Distractor paragraphs k")
    ax_rate.set_ylabel("SER rate")
    ax_rate.set_ylim(0, max(0.42, max(rates) + 0.12))
    for k, rate in zip(ks, rates):
        ax_rate.text(k, rate + 0.025, f"{rate:.3f}", ha="center", va="bottom", fontsize=9)

    matrix = [[dd, ds], [sd, ss]]
    im = ax_matrix.imshow(matrix, cmap="Reds", vmin=0)
    ax_matrix.set_title(f"B. Paired transitions k={k0} -> k={kmax}")
    ax_matrix.set_xticks([0, 1], labels=[f"k={kmax}\nDILIGENT", f"k={kmax}\nSER"])
    ax_matrix.set_yticks([0, 1], labels=[f"k={k0} DILIGENT", f"k={k0} SER"])
    for i in range(2):
        for j in range(2):
            ax_matrix.text(j, i, str(matrix[i][j]), ha="center", va="center",
                           color="#111111", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax_matrix, fraction=0.046, pad=0.04)

    ax_flips.bar(["DILIGENT->SER", "SER->DILIGENT"], [ds, sd],
                 color=[colors["ser"], colors["neutral"]], width=0.62)
    ax_flips.set_title("C. Discordant paired flips")
    ax_flips.set_ylabel("Number of items")
    ax_flips.text(0.5, max(ds, sd) + 1.8, f"Exact McNemar p={p_mcnemar:.4f}",
                  ha="center", va="bottom", fontsize=10)
    for pos, val in enumerate([ds, sd]):
        ax_flips.text(pos, val + 0.8, str(val), ha="center", va="bottom",
                      fontsize=12, fontweight="bold")
    ax_flips.set_ylim(0, max(ds, sd) + 7)

    for hop in sorted(rate_by_hop, key=int):
        hop_rates = [rate_by_hop[hop][str(k)]["ser_rate"] for k in ks]
        ax_hop.plot(ks, hop_rates, marker="o", lw=2.0,
                    label=f"hop {hop}", color=colors.get(f"hop{hop}", colors["neutral"]))
    ax_hop.set_title("D. SER rate by reasoning hop")
    ax_hop.set_xlabel("Distractor paragraphs k")
    ax_hop.set_ylabel("SER rate")
    ax_hop.set_ylim(0, 0.62)
    ax_hop.legend(frameon=False)

    for ax in (ax_rate, ax_flips, ax_hop):
        ax.set_xticks(ks if ax is not ax_flips else ax.get_xticks())
        ax.grid(True, axis="y", alpha=0.22)
    for ax in axes.ravel():
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    fig.suptitle(
        f"Natural SER behavior increases under distractor load "
        f"(paired MuSiQue items, n={n_items})",
        fontsize=14,
    )

    fig.savefig(args.out_png, dpi=220)
    fig.savefig(args.out_pdf)
    args.out_json.write_text(json.dumps(stats, indent=2))

    print(f"[done] wrote {args.out_png}")
    print(f"[done] wrote {args.out_pdf}")
    print(f"[done] wrote {args.out_json}")
    print(
        f"[summary] SER rate k={k0}: {rate_by_k[str(k0)]['ser_rate']:.3f}; "
        f"k={kmax}: {rate_by_k[str(kmax)]['ser_rate']:.3f}; "
        f"DILIGENT->SER={ds}, SER->DILIGENT={sd}, "
        f"McNemar p={p_mcnemar:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
