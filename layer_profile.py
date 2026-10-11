"""Profile cached SER directions by layer and distractor transitions by hop.

No model calls. Reads the three original outputs named below and writes
layer_profile.json, layer_profile.pdf, and layer_profile.png.

Usage:
    python layer_profile.py --root /path/to/Evasive-refusal-main --out outputs/figures

Relative output paths are resolved under --root. Layers are zero-based
TransformerLens blocks; the readout is hook_resid_post at the last prompt token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

C_SER = "#D55E00"
C_DIST = "#7B3294"
INPUTS = (
    "outputs/natural_layer_separation.json",
    "outputs/load_modulation_finedose_resid.pt",
    "outputs/load_modulation_finedose_labels.jsonl",
)


def is_ser(label: str) -> bool:
    label = str(label).upper()
    if label not in {"LAZY", "SER", "DILIGENT"}:
        raise ValueError(f"Unrecognized behavioral label: {label!r}")
    return label in {"LAZY", "SER"}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pairwise AUROC, giving ties one half credit."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def within_cell_auroc(scores, labels, cells) -> float:
    """Pool positive-negative pairs within (hop, k), weighted by pair count."""
    num, den = 0.0, 0
    for c in sorted(set(cells)):
        m = np.array([x == c for x in cells])
        pos, neg = scores[m & (labels == 1)], scores[m & (labels == 0)]
        if len(pos) and len(neg):
            diff = pos[:, None] - neg[None, :]
            num += (diff > 0).sum() + 0.5 * (diff == 0).sum()
            den += diff.size
    return float(num / den) if den else float("nan")


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def as_int(k):
    if isinstance(k, (bool, np.bool_)):
        return None
    try:
        value = int(k)
        if isinstance(k, (float, np.floating)) and value != k:
            return None
        return value
    except (TypeError, ValueError, OverflowError):
        return None


def index_rows(rows, name):
    indexed = {}
    for row in rows:
        k = as_int(row["k"])
        if k is None:
            raise ValueError(f"{name}: non-integer k {row['k']!r}")
        key = (str(row["qid"]), k)
        if key in indexed:
            raise ValueError(f"{name}: duplicate (qid, k) {key}")
        indexed[key] = row
    return indexed


def json_safe(value):
    """Represent undefined statistics as standard JSON null, never NaN."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--k-high", type=int, default=4)
    ap.add_argument("--mark-layer", type=int, default=12)
    args = ap.parse_args()
    root = args.root.resolve()
    out_dir = args.out if args.out.is_absolute() else root / args.out
    sep = json.loads((root / INPUTS[0]).read_text())
    bundle = torch.load(root / INPUTS[1], map_location="cpu", weights_only=True)
    labels_rows = [json.loads(l) for l in (root / INPUTS[2]).read_text().splitlines() if l.strip()]

    resid = bundle["resid"]
    rows = bundle["rows"]
    if resid.ndim != 3 or resid.shape[1] != len(rows):
        raise ValueError("Expected resid [layers, rows, dimension] aligned with rows")
    # Convert one layer at a time: same float64 norm as the supplied script,
    # without keeping an extra float64 copy of the entire residual tensor.
    norms = np.stack([np.linalg.norm(to_np(layer), axis=-1) for layer in resid])
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Residual norms must be positive and finite")
    dots = {name: to_np(bundle["projections"][name]["dot"]) for name in ("nat", "random")}
    if any(x.shape != norms.shape or not np.isfinite(x).all() for x in dots.values()):
        raise ValueError("Projection shape/finiteness mismatch")
    cos_nat, cos_rnd = dots["nat"] / norms, dots["random"] / norms
    n_layers = cos_nat.shape[0]
    if not 0 <= args.mark_layer < n_layers or args.k_high <= 0:
        raise ValueError("mark-layer must be in range and k-high must exceed zero")
    print(f"resid {tuple(resid.shape)}  layers: {n_layers}  rows: {len(rows)}")

    lab = index_rows(labels_rows, "labels")
    row_map = index_rows(rows, "residuals")
    if set(lab) != set(row_map):
        raise ValueError("Labels and residuals must have exactly the same (qid, k) keys")
    y, cells, by_q = [], [], defaultdict(dict)
    for i, r in enumerate(rows):
        key = (str(r["qid"]), as_int(r["k"]))
        h = as_int(lab[key].get("hop"))
        if h is None or h != as_int(r.get("hop")):
            raise ValueError(f"Missing or inconsistent hop for {key}")
        y.append(int(is_ser(lab[key]["label"])))
        cells.append((h, key[1]))
        by_q[key[0]][key[1]] = i
    y = np.array(y, dtype=np.int64)
    ks = sorted({c[1] for c in cells})
    qids = sorted(by_q)
    if not qids or any(set(d) != set(ks) for d in by_q.values()):
        raise ValueError("Each question must have the complete common k grid")
    if 0 not in ks or args.k_high not in ks or len(qids) < 2:
        raise ValueError("Need at least two paired questions with k=0 and k-high")
    for q in qids:
        if len({cells[i][0] for i in by_q[q].values()}) != 1:
            raise ValueError(f"Hop changes across conditions for {q}")
    i0 = np.array([by_q[q][0] for q in qids])
    i4 = np.array([by_q[q][args.k_high] for q in qids])
    disc = {int(x["layer"]): x for x in sep["per_layer"]}
    if len(disc) != len(sep["per_layer"]) or set(disc) != set(range(n_layers)):
        raise ValueError("Discovery layers must match residual layers exactly")

    per_layer = []
    for L in range(n_layers):
        dod = (cos_nat[L, i4] - cos_nat[L, i0]) - (cos_rnd[L, i4] - cos_rnd[L, i0])
        sem = dod.std(ddof=1) / math.sqrt(len(dod))
        per_layer.append({
            "layer": L,
            "discovery_cohen_d": disc[L]["cohen_d"],
            "discovery_auc": disc[L]["auc"],
            "heldout_auroc": auroc(cos_nat[L], y),
            "heldout_auroc_within_cells": within_cell_auroc(cos_nat[L], y, cells),
            "push_minus_random_mean": float(dod.mean()),
            "push_minus_random_sem": float(sem),
            "push_minus_random_t": float(dod.mean() / sem) if sem > 0 else float("nan"),
        })

    hop = {}
    for h in sorted({c[0] for c in cells}):
        rates = {}
        for k in ks:
            ys = [y[j] for j in range(len(y)) if cells[j] == (h, k)]
            rates[str(k)] = {"n": len(ys), "ser": int(sum(ys)), "rate": float(np.mean(ys)) if ys else None}
        to_ser = away = stable_ser = stable_diligent = 0
        for q in qids:
            a, b = lab[(q, 0)], lab[(q, args.k_high)]
            if int(a["hop"]) != h:
                continue
            ya, yb = is_ser(a["label"]), is_ser(b["label"])
            to_ser += int(not ya and yb)
            away += int(ya and not yb)
            stable_ser += int(ya and yb)
            stable_diligent += int(not ya and not yb)
        hop[str(h)] = {"ser_by_k": rates, "to_ser": to_ser, "away": away,
                       "stable_ser": stable_ser, "stable_diligent": stable_diligent,
                       "n_pairs": to_ser + away + stable_ser + stable_diligent,
                       "mcnemar_p": mcnemar_exact(to_ser, away)}

    out = {"n_conditions": len(y), "n_paired_questions": len(qids), "k_high": args.k_high,
           "per_layer": per_layer, "hop_breakdown": hop,
           "provenance": {"inputs_sha256": {p: sha256(root / p) for p in INPUTS},
                          "script_sha256": sha256(__file__), "mark_layer": args.mark_layer,
                          "readout": "zero-based blocks.L.hook_resid_post, last prompt token",
                          "discovery_note": "Existing in-sample dot-projection separation; not a held-out estimate.",
                          "heldout_note": "Cosine score; held out from direction fitting, historically analyzed cohort; 4 conditions per qid.",
                          "band_note": "Pointwise mean +/- 1.96 paired-question SEM; one frozen random direction per layer; no simultaneous inference.",
                          "hop_test_note": "Two-sided exact McNemar; descriptive, not multiplicity-adjusted."}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "layer_profile.json").write_text(json.dumps(json_safe(out), indent=2, allow_nan=False) + "\n")

    mpl.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    Ls = np.array([p["layer"] for p in per_layer])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.1, 3.3), sharex=True, constrained_layout=True)
    d_auc = np.array([p["discovery_auc"] for p in per_layer])
    h_auc = np.array([p["heldout_auroc"] for p in per_layer])
    a1.plot(Ls, d_auc, "--", color=C_SER, lw=1.1, alpha=0.7, label="Discovery set")
    a1.plot(Ls, h_auc, "-o", color=C_SER, lw=1.4, ms=2.5, label="Held-out cohort")
    a1.axhline(0.5, color="#999999", lw=0.6)
    a1.set_ylabel("AUROC for SER")
    a1.set_title("(a) Prediction by layer", loc="left", fontsize=8.5, pad=13)
    a1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.98), ncol=2,
              borderaxespad=0.0, handlelength=1.6, columnspacing=1.0)
    m = np.array([p["push_minus_random_mean"] for p in per_layer])
    se = np.array([p["push_minus_random_sem"] for p in per_layer])
    a2.fill_between(Ls, m - 1.96 * se, m + 1.96 * se, color=C_DIST, alpha=0.18, lw=0)
    a2.plot(Ls, m, "-o", color=C_DIST, lw=1.4, ms=2.5)
    a2.axhline(0, color="#999999", lw=0.6)
    a2.set_ylabel("Push minus random")
    a2.set_xlabel("Layer")
    a2.set_title(f"(b) Push from $k=0$ to $k={args.k_high}$", loc="left", fontsize=8.5)
    for ax in (a1, a2):
        ax.axvline(args.mark_layer, color="#555555", lw=0.6, ls=":")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(out_dir / "layer_profile.pdf")
    fig.savefig(out_dir / "layer_profile.png", dpi=300)
    plt.close(fig)
    print("wrote", out_dir / "layer_profile.json", "and figure")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
