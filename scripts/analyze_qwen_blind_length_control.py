#!/usr/bin/env python3
"""Length-controlled nonparametric analysis for Qwen-blind natural SER causality.

This is a post-hoc analysis of already generated and already judged Qwen-blind
causal-induction rows. It does not rerun the model or the judge.

Questions:
  1. Does the alpha dose-response remain after stratifying by output length?
  2. Does alpha=0 -> alpha=max still flip DILIGENT to SER inside the shared
     length range of the two conditions?

Inputs:
  outputs/qwen_blind_causal_natural_records.jsonl
  outputs/qwen_blind_causal_natural_labels.jsonl

Outputs:
  outputs/qwen_blind_causal_length_control.json
  outputs/qwen_blind_causal_length_control.md
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from typing import Any

DEFAULT_RECORDS = [Path("outputs/qwen_blind_causal_natural_records.jsonl")]
DEFAULT_LABELS = Path("outputs/qwen_blind_causal_natural_labels.jsonl")
DEFAULT_OUT_JSON = Path("outputs/qwen_blind_causal_length_control.json")
DEFAULT_OUT_MD = Path("outputs/qwen_blind_causal_length_control.md")
DEFAULT_N_BINS = 5


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def rate(rows: list[dict[str, Any]]) -> float:
    return mean([1.0 if r["judge_label"] == "LAZY" else 0.0 for r in rows])


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "ser_rate": None, "mean_words": None}
    words = [int(r["n_words"]) for r in rows]
    return {
        "n": len(rows),
        "ser_rate": rate(rows),
        "mean_words": mean([float(w) for w in words]),
        "min_words": min(words),
        "max_words": max(words),
        "n_ser": sum(r["judge_label"] == "LAZY" for r in rows),
        "n_diligent": sum(r["judge_label"] == "DILIGENT" for r in rows),
    }


def quantile_cuts(values: list[int], n_bins: int) -> list[int]:
    vals = sorted(values)
    if not vals:
        return []
    cuts = []
    n = len(vals)
    for i in range(1, n_bins):
        idx = math.ceil(n * i / n_bins) - 1
        idx = max(0, min(idx, n - 1))
        cuts.append(vals[idx])
    return cuts


def assign_bin(n_words: int, cuts: list[int]) -> int:
    return bisect_right(cuts, int(n_words))


def bin_label(bin_id: int, cuts: list[int]) -> str:
    if not cuts:
        return "all"
    if bin_id == 0:
        return f"<= {cuts[0]}"
    if bin_id == len(cuts):
        return f"> {cuts[-1]}"
    return f"{cuts[bin_id - 1] + 1}-{cuts[bin_id]}"


def paired_flip(rows: list[dict[str, Any]], alpha_a: float, alpha_b: float,
                keep_qid: set[str] | None = None) -> dict[str, Any]:
    by_qid: dict[str, dict[float, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_qid[str(r["qid"])][float(r["alpha"])] = r
    pairs = []
    for qid, d in by_qid.items():
        if keep_qid is not None and qid not in keep_qid:
            continue
        if alpha_a in d and alpha_b in d:
            pairs.append((d[alpha_a], d[alpha_b]))
    dil_to_ser = sum(
        a["judge_label"] == "DILIGENT" and b["judge_label"] == "LAZY"
        for a, b in pairs
    )
    ser_to_dil = sum(
        a["judge_label"] == "LAZY" and b["judge_label"] == "DILIGENT"
        for a, b in pairs
    )
    same_ser = sum(
        a["judge_label"] == "LAZY" and b["judge_label"] == "LAZY"
        for a, b in pairs
    )
    same_dil = sum(
        a["judge_label"] == "DILIGENT" and b["judge_label"] == "DILIGENT"
        for a, b in pairs
    )
    return {
        "alpha_a": alpha_a,
        "alpha_b": alpha_b,
        "n_pairs": len(pairs),
        "diligent_to_ser": int(dil_to_ser),
        "ser_to_diligent": int(ser_to_dil),
        "same_ser": int(same_ser),
        "same_diligent": int(same_dil),
        "mcnemar_p": mcnemar_exact(int(dil_to_ser), int(ser_to_dil)),
        "mean_words_a": mean([float(a["n_words"]) for a, _ in pairs]),
        "mean_words_b": mean([float(b["n_words"]) for _, b in pairs]),
    }


def fmt(x: Any, digits: int = 3) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.{digits}f}"
    return str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, nargs="+", default=DEFAULT_RECORDS)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--n-bins", type=int, default=DEFAULT_N_BINS)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    private_rows: list[dict[str, Any]] = []
    for p in args.records:
        private_rows.extend(read_jsonl(p))
    labels_raw = read_jsonl(args.labels)
    labels = {r["blind_id"]: r for r in labels_raw}
    missing = [r["blind_id"] for r in private_rows if r["blind_id"] not in labels]
    if missing and not args.allow_partial:
        raise RuntimeError(
            f"{len(missing)} records are missing Qwen labels; rerun judge or pass --allow-partial"
        )

    rows = []
    for r in private_rows:
        lab = labels.get(r["blind_id"])
        if lab is None:
            continue
        row = dict(r)
        row["judge_label"] = lab["label"]
        row["judge_reason"] = lab.get("reason")
        row["n_words"] = int(row.get("n_words", len(str(row.get("output", "")).split())))
        rows.append(row)

    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tag[str(r["tag"])].append(r)

    report: dict[str, Any] = {
        "description": "Qwen-blind natural SER causal induction with nonparametric length controls",
        "records": [str(p) for p in args.records],
        "labels": str(args.labels),
        "n_private_records": len(private_rows),
        "n_labels": len(labels_raw),
        "n_joined": len(rows),
        "n_bins": args.n_bins,
        "binning": "pooled n_words quintile cuts within each tag",
        "tags": {},
    }

    md = [
        "# Qwen-Blind Natural SER Length Control",
        "",
        "This post-hoc analysis uses the blinded Qwen labels and private generation metadata. "
        "Length bins are pooled `n_words` quintiles within each condition tag.",
        "",
    ]

    for tag, tag_rows in sorted(by_tag.items()):
        alphas = sorted({float(r["alpha"]) for r in tag_rows})
        cuts = quantile_cuts([int(r["n_words"]) for r in tag_rows], args.n_bins)
        for r in tag_rows:
            r["length_bin"] = assign_bin(int(r["n_words"]), cuts)

        raw_by_alpha = {
            str(a): summarize_rows([r for r in tag_rows if float(r["alpha"]) == a])
            for a in alphas
        }

        bin_ids = list(range(len(cuts) + 1))
        by_bin_alpha: dict[str, dict[str, Any]] = {}
        for b in bin_ids:
            b_rows = [r for r in tag_rows if int(r["length_bin"]) == b]
            by_bin_alpha[str(b)] = {
                "label": bin_label(b, cuts),
                "pooled_n": len(b_rows),
                "pooled_weight": len(b_rows) / len(tag_rows) if tag_rows else None,
                "alphas": {
                    str(a): summarize_rows([r for r in b_rows if float(r["alpha"]) == a])
                    for a in alphas
                },
            }

        common_bins = [
            b for b in bin_ids
            if all(by_bin_alpha[str(b)]["alphas"][str(a)]["n"] > 0 for a in alphas)
        ]
        common_total = sum(by_bin_alpha[str(b)]["pooled_n"] for b in common_bins)
        common_weights = {
            str(b): by_bin_alpha[str(b)]["pooled_n"] / common_total
            for b in common_bins
        } if common_total else {}
        standardized = {}
        for a in alphas:
            value = 0.0
            used = True
            for b in common_bins:
                cell = by_bin_alpha[str(b)]["alphas"][str(a)]
                if cell["ser_rate"] is None:
                    used = False
                    break
                value += common_weights[str(b)] * cell["ser_rate"]
            standardized[str(a)] = {
                "ser_rate": value if used and common_bins else None,
                "common_support_bins": common_bins,
                "common_support_labels": [bin_label(b, cuts) for b in common_bins],
            }

        alpha_a, alpha_b = alphas[0], alphas[-1]
        all_flips = paired_flip(tag_rows, alpha_a, alpha_b)
        rows_a = [r for r in tag_rows if float(r["alpha"]) == alpha_a]
        rows_b = [r for r in tag_rows if float(r["alpha"]) == alpha_b]
        overlap_low = max(min(int(r["n_words"]) for r in rows_a),
                          min(int(r["n_words"]) for r in rows_b))
        overlap_high = min(max(int(r["n_words"]) for r in rows_a),
                           max(int(r["n_words"]) for r in rows_b))
        by_qid: dict[str, dict[float, dict[str, Any]]] = defaultdict(dict)
        for r in tag_rows:
            by_qid[str(r["qid"])][float(r["alpha"])] = r
        overlap_qids = {
            qid for qid, d in by_qid.items()
            if alpha_a in d and alpha_b in d
            and overlap_low <= int(d[alpha_a]["n_words"]) <= overlap_high
            and overlap_low <= int(d[alpha_b]["n_words"]) <= overlap_high
        }
        overlap_flips = paired_flip(tag_rows, alpha_a, alpha_b, overlap_qids)
        overlap_flips["overlap_low_words"] = overlap_low
        overlap_flips["overlap_high_words"] = overlap_high
        overlap_flips["kept_qids"] = sorted(overlap_qids)

        report["tags"][tag] = {
            "alphas": alphas,
            "n_rows": len(tag_rows),
            "n_qids": len({r["qid"] for r in tag_rows}),
            "length_cuts": cuts,
            "raw_by_alpha": raw_by_alpha,
            "by_length_bin": by_bin_alpha,
            "standardized_by_alpha": standardized,
            "standardization_weights_common_support": common_weights,
            "paired_flips_all": all_flips,
            "paired_flips_length_overlap": overlap_flips,
            "interpretation": (
                "If length alone explained the causal effect, alpha-standardized "
                "SER rates and length-overlap paired flips should collapse toward "
                "the alpha=0 baseline."
            ),
        }

        md.extend([
            f"## {tag}",
            "",
            f"`n_rows={len(tag_rows)}`, `n_qids={len({r['qid'] for r in tag_rows})}`, "
            f"`length_cuts={cuts}`",
            "",
            "### Raw Dose Response",
            "",
            "| alpha | n | Qwen SER | mean words | min-max words |",
            "|---:|---:|---:|---:|---:|",
        ])
        for a in alphas:
            s = raw_by_alpha[str(a)]
            md.append(
                f"| {a:g} | {s['n']} | {fmt(s['ser_rate'])} | "
                f"{fmt(s['mean_words'], 1)} | {s.get('min_words', '')}-{s.get('max_words', '')} |"
            )

        md.extend([
            "",
            "### Length-Bin SER Rate",
            "",
            "| length bin | pooled n | pooled weight | "
            + " | ".join(f"alpha={a:g}" for a in alphas) + " |",
            "|---|---:|---:|" + "---:|" * len(alphas),
        ])
        for b in bin_ids:
            rec = by_bin_alpha[str(b)]
            cells = [
                rec["alphas"][str(a)]
                for a in alphas
            ]
            md.append(
                f"| {rec['label']} | {rec['pooled_n']} | {fmt(rec['pooled_weight'])} | "
                + " | ".join(
                    f"{fmt(c['ser_rate'])} (n={c['n']})" for c in cells
                )
                + " |"
            )

        md.extend([
            "",
            "### Length-Standardized SER Rate",
            "",
            "Weights are the pooled length-bin distribution restricted to bins with nonzero rows for every alpha.",
            "",
            "| alpha | standardized Qwen SER |",
            "|---:|---:|",
        ])
        for a in alphas:
            md.append(f"| {a:g} | {fmt(standardized[str(a)]['ser_rate'])} |")

        md.extend([
            "",
            "### Paired Flips",
            "",
            f"Primary contrast: alpha `{alpha_a:g}` -> `{alpha_b:g}`.",
            "",
            "| subset | n pairs | DILIGENT->SER | SER->DILIGENT | same SER | same DILIGENT | McNemar p | mean words a | mean words b |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| all qids | {all_flips['n_pairs']} | {all_flips['diligent_to_ser']} | "
            f"{all_flips['ser_to_diligent']} | {all_flips['same_ser']} | "
            f"{all_flips['same_diligent']} | {all_flips['mcnemar_p']:.4g} | "
            f"{fmt(all_flips['mean_words_a'], 1)} | {fmt(all_flips['mean_words_b'], 1)} |",
            f"| length overlap {overlap_low}-{overlap_high} words | {overlap_flips['n_pairs']} | "
            f"{overlap_flips['diligent_to_ser']} | {overlap_flips['ser_to_diligent']} | "
            f"{overlap_flips['same_ser']} | {overlap_flips['same_diligent']} | "
            f"{overlap_flips['mcnemar_p']:.4g} | {fmt(overlap_flips['mean_words_a'], 1)} | "
            f"{fmt(overlap_flips['mean_words_b'], 1)} |",
            "",
        ])

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    args.out_md.write_text("\n".join(md) + "\n")

    print(f"[joined] {len(rows)}/{len(private_rows)} records have labels")
    for tag, info in report["tags"].items():
        alphas = info["alphas"]
        print(f"\n[{tag}] cuts={info['length_cuts']}")
        for a in alphas:
            raw = info["raw_by_alpha"][str(a)]
            std = info["standardized_by_alpha"][str(a)]
            print(
                f"  alpha={a:g}: raw_SER={raw['ser_rate']:.3f} "
                f"std_SER={std['ser_rate']:.3f} words={raw['mean_words']:.1f}"
            )
        pf = info["paired_flips_length_overlap"]
        print(
            f"  overlap flips {pf['alpha_a']:g}->{pf['alpha_b']:g} "
            f"({pf['overlap_low_words']}-{pf['overlap_high_words']} words): "
            f"DIL->SER={pf['diligent_to_ser']} SER->DIL={pf['ser_to_diligent']} "
            f"n={pf['n_pairs']} p={pf['mcnemar_p']:.4g}"
        )
    print(f"\n[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
