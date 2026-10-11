#!/usr/bin/env python3
"""Analyze Qwen-blind causal induction of natural SER."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

DEFAULT_RECORDS = [Path("outputs/qwen_blind_causal_natural_records.jsonl")]
DEFAULT_LABELS = Path("outputs/qwen_blind_causal_natural_labels.jsonl")
DEFAULT_OUT_JSON = Path("outputs/qwen_blind_causal_natural_analysis.json")
DEFAULT_OUT_MD = Path("outputs/qwen_blind_causal_natural_table.md")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def mcnemar_exact(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def mean(xs: list[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def summarize_rows(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "qwen_ser_rate": sum(r["judge_label"] == "LAZY" for r in rows) / n,
        "qwen_diligent_rate": sum(r["judge_label"] == "DILIGENT" for r in rows) / n,
        "regex_lazy_rate": sum(bool(r.get("regex_is_lazy")) for r in rows) / n,
        "refusal_rate": sum(bool(r.get("regex_is_refusal")) for r in rows) / n,
        "evasion_rate": sum(bool(r.get("regex_is_evasion")) for r in rows) / n,
        "short_rate": sum(bool(r.get("is_short")) for r in rows) / n,
        "grounding_rate": sum(bool(r.get("grounded")) for r in rows) / n,
        "mean_f1": mean([float(r.get("f1", 0.0)) for r in rows]),
        "mean_n_words": mean([float(r.get("n_words", 0.0)) for r in rows]),
    }


def paired_flip(rows: list[dict], alpha_a: float, alpha_b: float) -> dict:
    by_qid: dict[str, dict[float, dict]] = defaultdict(dict)
    for r in rows:
        by_qid[r["qid"]][float(r["alpha"])] = r
    pairs = [(d[alpha_a], d[alpha_b]) for d in by_qid.values()
             if alpha_a in d and alpha_b in d]
    dil_to_ser = sum(1 for a, b in pairs
                     if a["judge_label"] == "DILIGENT" and b["judge_label"] == "LAZY")
    ser_to_dil = sum(1 for a, b in pairs
                     if a["judge_label"] == "LAZY" and b["judge_label"] == "DILIGENT")
    same_ser = sum(1 for a, b in pairs
                   if a["judge_label"] == "LAZY" and b["judge_label"] == "LAZY")
    same_dil = sum(1 for a, b in pairs
                   if a["judge_label"] == "DILIGENT" and b["judge_label"] == "DILIGENT")
    return {
        "alpha_a": alpha_a,
        "alpha_b": alpha_b,
        "n_pairs": len(pairs),
        "diligent_to_ser": dil_to_ser,
        "ser_to_diligent": ser_to_dil,
        "same_ser": same_ser,
        "same_diligent": same_dil,
        "mcnemar_p": mcnemar_exact(dil_to_ser, ser_to_dil),
    }


def format_rate(x: float | None) -> str:
    if x is None:
        return ""
    return f"{x:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, nargs="+", default=DEFAULT_RECORDS)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()

    private_rows = []
    for p in args.records:
        private_rows.extend(read_jsonl(p))
    labels_raw = read_jsonl(args.labels)
    labels = {r["blind_id"]: r for r in labels_raw}

    missing = [r["blind_id"] for r in private_rows if r["blind_id"] not in labels]
    if missing and not args.allow_partial:
        raise RuntimeError(f"{len(missing)} records are missing Qwen labels; rerun judge or pass --allow-partial")

    joined = []
    for r in private_rows:
        lab = labels.get(r["blind_id"])
        if lab is None:
            continue
        row = dict(r)
        row["judge_label"] = lab["label"]
        row["judge_reason"] = lab.get("reason")
        joined.append(row)

    by_tag: dict[str, list[dict]] = defaultdict(list)
    for r in joined:
        by_tag[r["tag"]].append(r)

    report = {
        "description": "Qwen-blind causal induction of natural SER",
        "records": [str(p) for p in args.records],
        "labels": str(args.labels),
        "n_private_records": len(private_rows),
        "n_labels": len(labels_raw),
        "n_joined": len(joined),
        "tags": {},
    }

    md_lines = [
        "# Qwen-Blind Causal Induction of Natural SER",
        "",
        "| tag | alpha | n | Qwen SER | regex lazy | grounding | mean F1 | words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for tag, tag_rows in sorted(by_tag.items()):
        alphas = sorted({float(r["alpha"]) for r in tag_rows})
        cells = {}
        for a in alphas:
            rs = [r for r in tag_rows if float(r["alpha"]) == a]
            cells[str(a)] = summarize_rows(rs)
            m = cells[str(a)]
            md_lines.append(
                f"| {tag} | {a:g} | {m['n']} | {format_rate(m['qwen_ser_rate'])} | "
                f"{format_rate(m['regex_lazy_rate'])} | {format_rate(m['grounding_rate'])} | "
                f"{m['mean_f1']:.3f} | {m['mean_n_words']:.1f} |"
            )

        alpha_min = alphas[0]
        primary_alpha = alphas[-1]
        flips = {f"{alpha_min:g}_vs_{b:g}": paired_flip(tag_rows, alpha_min, b)
                 for b in alphas[1:]}

        report["tags"][tag] = {
            "alphas": alphas,
            "n_qids": len({r["qid"] for r in tag_rows}),
            "cells": cells,
            "paired_flips_from_min_alpha": flips,
            "primary_contrast": flips.get(f"{alpha_min:g}_vs_{primary_alpha:g}"),
        }

        primary = report["tags"][tag]["primary_contrast"]
        if primary:
            md_lines.extend([
                "",
                f"Primary paired contrast for `{tag}`: alpha {alpha_min:g} -> {primary_alpha:g}",
                "",
                "| DILIGENT->SER | SER->DILIGENT | same SER | same DILIGENT | McNemar p |",
                "|---:|---:|---:|---:|---:|",
                f"| {primary['diligent_to_ser']} | {primary['ser_to_diligent']} | "
                f"{primary['same_ser']} | {primary['same_diligent']} | {primary['mcnemar_p']:.4g} |",
                "",
            ])

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2))
    args.out_md.write_text("\n".join(md_lines) + "\n")

    print(f"[joined] {len(joined)}/{len(private_rows)} records have labels")
    for tag, res in report["tags"].items():
        print(f"\n[{tag}]")
        for a in res["alphas"]:
            c = res["cells"][str(a)]
            print(f"  alpha={a:g}: Qwen SER={c['qwen_ser_rate']:.3f} "
                  f"regex={c['regex_lazy_rate']:.3f} ground={c['grounding_rate']:.3f} "
                  f"n={c['n']}")
        p = res["primary_contrast"]
        if p:
            print(f"  primary alpha {p['alpha_a']:g}->{p['alpha_b']:g}: "
                  f"DIL->SER={p['diligent_to_ser']} SER->DIL={p['ser_to_diligent']} "
                  f"McNemar p={p['mcnemar_p']:.4g}")
    print(f"\n[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
