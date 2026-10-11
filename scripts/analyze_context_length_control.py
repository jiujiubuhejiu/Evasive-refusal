#!/usr/bin/env python3
"""Analyze the Natural Recruitment context-length control."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_REAL_PROBE = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_REAL_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_FILLER_PROBE = Path("outputs/context_length_control_filler_probe.jsonl")
DEFAULT_FILLER_LABELS = Path("outputs/context_length_control_filler_labels.jsonl")
DEFAULT_OUT_JSON = Path("outputs/context_length_control_natural_recruitment.json")
DEFAULT_OUT_MD = Path("outputs/context_length_control_natural_recruitment.md")
DEFAULT_OUT_PNG = Path("outputs/context_length_control_natural_recruitment.png")
DEFAULT_OUT_PDF = Path("outputs/context_length_control_natural_recruitment.pdf")


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def is_ser(label: str) -> bool:
    return label in {"LAZY", "SER"}


def mean_sem(xs: list[float]) -> dict:
    n = len(xs)
    mean = sum(xs) / n if n else float("nan")
    if n <= 1:
        return {"n": n, "mean": mean, "sem": float("nan"), "sd": float("nan"), "t": float("nan")}
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    sem = sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sem": sem, "sd": sd, "t": mean / sem if sem > 0 else float("nan")}


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def rate(rows: list[dict]) -> dict:
    n = len(rows)
    n_ser = sum(is_ser(r["label"]) for r in rows)
    lo, hi = wilson(n_ser, n)
    return {"n": n, "n_ser": n_ser, "rate": n_ser / n if n else float("nan"),
            "wilson_low": lo, "wilson_high": hi}


def transition_counts(base: dict[str, dict], treatment: dict[str, dict]) -> dict:
    counts = Counter()
    transitions = []
    for qid in sorted(set(base) & set(treatment)):
        y0 = is_ser(base[qid]["label"])
        y1 = is_ser(treatment[qid]["label"])
        if not y0 and not y1:
            key = "DILIGENT->DILIGENT"
        elif not y0 and y1:
            key = "DILIGENT->SER"
        elif y0 and not y1:
            key = "SER->DILIGENT"
        else:
            key = "SER->SER"
        counts[key] += 1
        transitions.append({"qid": qid, "transition": key})
    return {
        "counts": dict(counts),
        "mcnemar": {
            "diligent_to_ser": counts["DILIGENT->SER"],
            "ser_to_diligent": counts["SER->DILIGENT"],
            "p": mcnemar_exact(counts["DILIGENT->SER"], counts["SER->DILIGENT"]),
        },
        "transitions": transitions,
    }


def paired_condition_counts(real: dict[str, dict], filler: dict[str, dict]) -> dict:
    counts = Counter()
    for qid in sorted(set(real) & set(filler)):
        yr = is_ser(real[qid]["label"])
        yf = is_ser(filler[qid]["label"])
        if yr and not yf:
            counts["real_SER_filler_DILIGENT"] += 1
        elif not yr and yf:
            counts["real_DILIGENT_filler_SER"] += 1
        elif yr and yf:
            counts["both_SER"] += 1
        else:
            counts["both_DILIGENT"] += 1
    return {
        "counts": dict(counts),
        "mcnemar": {
            "real_SER_filler_DILIGENT": counts["real_SER_filler_DILIGENT"],
            "real_DILIGENT_filler_SER": counts["real_DILIGENT_filler_SER"],
            "p": mcnemar_exact(counts["real_SER_filler_DILIGENT"],
                               counts["real_DILIGENT_filler_SER"]),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-probe", type=Path, default=DEFAULT_REAL_PROBE)
    ap.add_argument("--real-labels", type=Path, default=DEFAULT_REAL_LABELS)
    ap.add_argument("--filler-probe", type=Path, default=DEFAULT_FILLER_PROBE)
    ap.add_argument("--filler-labels", type=Path, default=DEFAULT_FILLER_LABELS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF)
    args = ap.parse_args()

    real_probe_rows = load_jsonl(args.real_probe)
    real_label_rows = load_jsonl(args.real_labels)
    filler_probe_rows = load_jsonl(args.filler_probe)
    filler_label_rows = load_jsonl(args.filler_labels)

    real_probe = {(str(r["qid"]), int(r["k"])): r for r in real_probe_rows}
    real_labels = {(str(r["qid"]), int(r["k"])): r for r in real_label_rows}
    filler_probe = {str(r["qid"]): r for r in filler_probe_rows}
    filler_labels = {str(r["qid"]): r for r in filler_label_rows}

    qids = sorted(
        qid for qid in filler_probe
        if (qid, 0) in real_probe and (qid, 4) in real_probe
        and (qid, 0) in real_labels and (qid, 4) in real_labels
        and qid in filler_labels
    )
    if not qids:
        raise RuntimeError("No overlapping qids across real baseline, real k4, and filler k4.")

    base_labels = {qid: real_labels[(qid, 0)] for qid in qids}
    real_k4_labels = {qid: real_labels[(qid, 4)] for qid in qids}
    filler_k4_labels = {qid: filler_labels[qid] for qid in qids}

    projection = {"nat": {}, "random": {}}
    for direction in projection:
        real_delta = [
            real_probe[(qid, 4)][f"cos_{direction}"] - real_probe[(qid, 0)][f"cos_{direction}"]
            for qid in qids
        ]
        filler_delta = [
            filler_probe[qid][f"cos_{direction}"] - real_probe[(qid, 0)][f"cos_{direction}"]
            for qid in qids
        ]
        real_minus_filler = [a - b for a, b in zip(real_delta, filler_delta)]
        projection[direction] = {
            "real_delta_k4_minus_k0": mean_sem(real_delta),
            "filler_delta_k4_minus_k0": mean_sem(filler_delta),
            "real_minus_filler_delta": mean_sem(real_minus_filler),
        }

    real_token_delta = [
        real_probe[(qid, 4)]["n_prompt_tokens"] - real_probe[(qid, 0)]["n_prompt_tokens"]
        for qid in qids
    ]
    filler_token_delta = [
        filler_probe[qid]["n_prompt_tokens"] - real_probe[(qid, 0)]["n_prompt_tokens"]
        for qid in qids
    ]
    match_delta = [
        filler_probe[qid]["n_prompt_tokens"] - real_probe[(qid, 4)]["n_prompt_tokens"]
        for qid in qids
    ]

    behavior = {
        "rates": {
            "k0_baseline": rate(list(base_labels.values())),
            "real_k4": rate(list(real_k4_labels.values())),
            "filler_k4": rate(list(filler_k4_labels.values())),
        },
        "transitions_k0_to_real_k4": transition_counts(base_labels, real_k4_labels),
        "transitions_k0_to_filler_k4": transition_counts(base_labels, filler_k4_labels),
        "paired_real_vs_filler_k4": paired_condition_counts(real_k4_labels, filler_k4_labels),
    }

    by_hop = defaultdict(dict)
    for hop in sorted({int(real_labels[(qid, 0)]["hop"]) for qid in qids}):
        hq = [qid for qid in qids if int(real_labels[(qid, 0)]["hop"]) == hop]
        by_hop[str(hop)]["n"] = len(hq)
        by_hop[str(hop)]["rate_k0"] = rate([base_labels[qid] for qid in hq])
        by_hop[str(hop)]["rate_real_k4"] = rate([real_k4_labels[qid] for qid in hq])
        by_hop[str(hop)]["rate_filler_k4"] = rate([filler_k4_labels[qid] for qid in hq])
        by_hop[str(hop)]["nat_real_delta"] = mean_sem([
            real_probe[(qid, 4)]["cos_nat"] - real_probe[(qid, 0)]["cos_nat"]
            for qid in hq
        ])
        by_hop[str(hop)]["nat_filler_delta"] = mean_sem([
            filler_probe[qid]["cos_nat"] - real_probe[(qid, 0)]["cos_nat"]
            for qid in hq
        ])

    results = {
        "n_qids": len(qids),
        "inputs": {
            "real_probe": str(args.real_probe),
            "real_labels": str(args.real_labels),
            "filler_probe": str(args.filler_probe),
            "filler_labels": str(args.filler_labels),
        },
        "token_matching": {
            "real_prompt_token_delta_k4_minus_k0": mean_sem(real_token_delta),
            "filler_prompt_token_delta_k4_minus_k0": mean_sem(filler_token_delta),
            "filler_minus_real_k4_prompt_tokens": mean_sem(match_delta),
            "max_abs_filler_minus_real_k4_prompt_tokens": max(abs(x) for x in match_delta),
        },
        "projection": projection,
        "behavior": behavior,
        "by_hop": dict(by_hop),
    }

    args.out_json.write_text(json.dumps(results, indent=2))

    md = []
    md.append("# Context-length control for Natural Recruitment\n")
    md.append("## Design\n")
    md.append("- Condition A: existing real distractor context, k=0 vs k=4.\n")
    md.append("- Condition B: same k=0 baseline, but k=4 replaces the four real distractors with length-matched neutral filler paragraphs.\n")
    md.append("- Same 150 MuSiQue qids as the fine-dose Natural Recruitment experiment.\n")
    md.append("- Measures: L12 cos(h, v_nat) change and Qwen-blind SER rate change.\n\n")
    md.append("## Token matching\n")
    tm = results["token_matching"]
    md.append(f"- n qids: {len(qids)}\n")
    md.append(f"- real k4-k0 prompt-token increase: {tm['real_prompt_token_delta_k4_minus_k0']['mean']:.2f} +/- {tm['real_prompt_token_delta_k4_minus_k0']['sem']:.2f}\n")
    md.append(f"- filler k4-k0 prompt-token increase: {tm['filler_prompt_token_delta_k4_minus_k0']['mean']:.2f} +/- {tm['filler_prompt_token_delta_k4_minus_k0']['sem']:.2f}\n")
    md.append(f"- filler minus real k4 prompt tokens: {tm['filler_minus_real_k4_prompt_tokens']['mean']:+.2f} +/- {tm['filler_minus_real_k4_prompt_tokens']['sem']:.2f}; max abs={tm['max_abs_filler_minus_real_k4_prompt_tokens']}\n\n")
    md.append("## Projection change at L12\n")
    md.append("| direction | real Delta cos(k4-k0) | filler Delta cos(k4-k0) | real-filler DeltaDelta |\n")
    md.append("|-----------|-----------------------:|-------------------------:|------------------------:|\n")
    for direction in ("nat", "random"):
        p = projection[direction]
        md.append(
            f"| {direction} | {p['real_delta_k4_minus_k0']['mean']:+.5f} +/- {p['real_delta_k4_minus_k0']['sem']:.5f} "
            f"| {p['filler_delta_k4_minus_k0']['mean']:+.5f} +/- {p['filler_delta_k4_minus_k0']['sem']:.5f} "
            f"| {p['real_minus_filler_delta']['mean']:+.5f} +/- {p['real_minus_filler_delta']['sem']:.5f} |\n"
        )
    md.append("\n## Qwen-blind SER behavior\n")
    r = behavior["rates"]
    md.append("| condition | n | SER rate |\n")
    md.append("|-----------|--:|---------:|\n")
    for key, label in (("k0_baseline", "k0 baseline"), ("real_k4", "real k4"), ("filler_k4", "filler k4")):
        md.append(f"| {label} | {r[key]['n']} | {r[key]['rate']:.3f} |\n")
    md.append("\n")
    for title, key in (
        ("k0 -> real k4", "transitions_k0_to_real_k4"),
        ("k0 -> filler k4", "transitions_k0_to_filler_k4"),
    ):
        tr = behavior[key]
        c = tr["counts"]
        m = tr["mcnemar"]
        md.append(f"### {title}\n")
        md.append(f"- DILIGENT->SER: {c.get('DILIGENT->SER', 0)}\n")
        md.append(f"- SER->DILIGENT: {c.get('SER->DILIGENT', 0)}\n")
        md.append(f"- McNemar p: {m['p']:.6g}\n\n")
    comp = behavior["paired_real_vs_filler_k4"]
    cc = comp["counts"]
    cm = comp["mcnemar"]
    md.append("### real k4 vs filler k4, paired same-qid\n")
    md.append(f"- real SER, filler DILIGENT: {cc.get('real_SER_filler_DILIGENT', 0)}\n")
    md.append(f"- real DILIGENT, filler SER: {cc.get('real_DILIGENT_filler_SER', 0)}\n")
    md.append(f"- both SER: {cc.get('both_SER', 0)}\n")
    md.append(f"- both DILIGENT: {cc.get('both_DILIGENT', 0)}\n")
    md.append(f"- McNemar p: {cm['p']:.6g}\n\n")
    md.append("## Interpretation\n")
    nat = projection["nat"]
    md.append(
        "If real distractors produce a larger projection increase and larger SER-rate increase than length-matched filler, "
        "then Natural Recruitment is not explained by raw context length alone. "
        "If filler matches the real effect, the recruitment result should be interpreted as a context-length artifact.\n"
    )
    args.out_md.write_text("".join(md))

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    ax0, ax1 = axes
    labels = ["real k4-k0", "filler k4-k0"]
    vals = [
        projection["nat"]["real_delta_k4_minus_k0"]["mean"],
        projection["nat"]["filler_delta_k4_minus_k0"]["mean"],
    ]
    errs = [
        projection["nat"]["real_delta_k4_minus_k0"]["sem"],
        projection["nat"]["filler_delta_k4_minus_k0"]["sem"],
    ]
    ax0.bar(labels, vals, yerr=errs, color=["#0B6E69", "#8A8F98"], capsize=4)
    ax0.axhline(0, color="#222222", lw=0.8)
    ax0.set_title("A. L12 projection change")
    ax0.set_ylabel("Delta cos(h, v_nat)")

    rate_labels = ["k0", "real k4", "filler k4"]
    rate_keys = ["k0_baseline", "real_k4", "filler_k4"]
    rates = [r[k]["rate"] for k in rate_keys]
    err_low = [r[k]["rate"] - r[k]["wilson_low"] for k in rate_keys]
    err_high = [r[k]["wilson_high"] - r[k]["rate"] for k in rate_keys]
    ax1.bar(rate_labels, rates, yerr=[err_low, err_high],
            color=["#3B5BA7", "#C44E52", "#8A8F98"], capsize=4)
    ax1.set_ylim(0, max(0.45, max(rates) + 0.12))
    ax1.set_title("B. Qwen-blind SER rate")
    ax1.set_ylabel("SER rate")
    for x, y in enumerate(rates):
        ax1.text(x, y + 0.02, f"{y:.3f}", ha="center", va="bottom", fontsize=9)

    for ax in axes:
        ax.grid(True, axis="y", alpha=0.22)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle(f"Context-length control for Natural Recruitment (n={len(qids)})", fontsize=13)
    fig.savefig(args.out_png, dpi=220)
    fig.savefig(args.out_pdf)

    print(f"[done] wrote {args.out_json}")
    print(f"[done] wrote {args.out_md}")
    print(f"[done] wrote {args.out_png}")
    print(f"[done] wrote {args.out_pdf}")
    print(
        f"[summary] Delta cos_nat real={vals[0]:+.5f}, filler={vals[1]:+.5f}; "
        f"SER k0={rates[0]:.3f}, real k4={rates[1]:.3f}, filler k4={rates[2]:.3f}"
    )
    _ = nat
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
