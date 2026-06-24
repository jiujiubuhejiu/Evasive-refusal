#!/usr/bin/env python3
"""Post-hoc re-derive `gave_up` for projection-ablation outputs.

projection_ablation.py scores each row with `is_lazy` (=refusal OR evasion)
and stores `lazy_rate` in the summary. The §3 headline metric is
`gave_up` (=refusal OR (short AND NOT grounded)) — see §2.4 metric pitfall
note in EXPERIMENT_SUMMARY.md.

Both metrics live on the same raw output rows, so we can re-derive `gave_up`
without re-running generation. This script:

  1. Loads the jsonl row file (contains output, gold_answer, gold_aliases).
  2. For each row, re-computes is_refusal / is_short / grounding_hit.
  3. Aggregates per-condition `gave_up_rate` alongside the existing
     `lazy_rate`, and reports Δ vs baseline for BOTH metrics so necessity
     can be checked under each.
  4. Merges the new field into the summary JSON (non-destructive).

Pure CPU; runs in seconds. Idempotent — re-running just refreshes the
gave_up_rate slot in the summary.

Usage:
    uv run python scripts/rederive_gave_up_ablation.py \\
        --jsonl   outputs/projection_ablation_pc1.jsonl \\
        --summary outputs/projection_ablation_pc1_summary.json

Defaults match the A.② PC1 ablation outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.evaluate import grounding_hit, is_refusal, is_short  # noqa: E402


def _gave_up(row: dict) -> int:
    o = row["output"]
    g = row.get("gold_answer", "")
    al = row.get("gold_aliases") or row.get("aliases") or []
    return int(is_refusal(o) or (is_short(o) and not grounding_hit(o, g, al)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl",   default="outputs/projection_ablation_pc1.jsonl")
    ap.add_argument("--summary", default="outputs/projection_ablation_pc1_summary.json")
    ap.add_argument("--baseline-cond", default="baseline",
                    help="Condition name to use as Δ reference.")
    ap.add_argument("--rename", action="append", default=[],
                    metavar="OLD=NEW",
                    help="Rename a condition key, e.g. ablate_lme=ablate_pc1. "
                         "projection_ablation.py hardcodes 'ablate_lme' even when "
                         "fed a non-LM-E extraction (e.g. extraction_pc1.pt), so "
                         "use this to relabel before reporting/merging.")
    args = ap.parse_args()

    if not Path(args.jsonl).exists():
        print(f"[err] {args.jsonl} not found.")
        return 1

    rename_map: dict[str, str] = {}
    for spec in args.rename:
        if "=" not in spec:
            print(f"[err] --rename expects OLD=NEW, got {spec!r}")
            return 1
        old, new = spec.split("=", 1)
        rename_map[old.strip()] = new.strip()
    if rename_map:
        print(f"[rename] applying {rename_map}")

    rows = [json.loads(l) for l in open(args.jsonl)]
    by_cond: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        c = rename_map.get(r["condition"], r["condition"])
        by_cond[c].append(r)

    per_cond_gave_up: dict[str, float] = {}
    print(f"loaded {len(rows)} rows from {args.jsonl}")
    print(f"conditions: {sorted(by_cond)}")
    print()
    print(f"{'condition':<20}{'n':>5}{'lazy_rate':>11}{'gave_up_rate':>14}")
    print("-" * 50)
    per_cond_lazy: dict[str, float] = {}
    for cond, rs in sorted(by_cond.items()):
        n = len(rs)
        lz = sum(r.get("is_lazy", 0) for r in rs) / n
        gu = sum(_gave_up(r) for r in rs) / n
        per_cond_lazy[cond] = lz
        per_cond_gave_up[cond] = gu
        print(f"{cond:<20}{n:>5}{lz:>11.4f}{gu:>14.4f}")

    base = args.baseline_cond
    if base not in per_cond_gave_up:
        print(f"\n[warn] baseline cond '{base}' not in conditions; skipping Δ table.")
    else:
        print(f"\nΔ vs {base} (in pp):")
        print(f"  {'cond':<22}{'Δlazy':>10}{'Δgave_up':>12}")
        for cond in sorted(per_cond_gave_up):
            if cond == base:
                continue
            d_lz = (per_cond_lazy[cond] - per_cond_lazy[base]) * 100
            d_gu = (per_cond_gave_up[cond] - per_cond_gave_up[base]) * 100
            print(f"  {cond:<22}{d_lz:>+10.2f}{d_gu:>+12.2f}")

    summary_path = Path(args.summary)
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        merged = 0
        # Layout A: nested under "conditions"
        if isinstance(summary.get("conditions"), dict):
            for cond, m in summary["conditions"].items():
                if cond in per_cond_gave_up and isinstance(m, dict):
                    m["gave_up_rate"] = per_cond_gave_up[cond]
                    merged += 1
        # Layout B: each condition is a top-level dict with "lazy_rate"
        for cond, gu in per_cond_gave_up.items():
            v = summary.get(cond)
            if isinstance(v, dict) and "lazy_rate" in v:
                v["gave_up_rate"] = gu
                merged += 1
        # Always carry the explicit by-condition map for downstream readers
        summary["gave_up_rate_by_condition"] = per_cond_gave_up
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"\n[io] merged gave_up_rate into {summary_path} "
              f"({merged} inline merges + top-level by_condition map)")
    else:
        out_only = summary_path.with_suffix(".gave_up.json")
        out_only.write_text(json.dumps(
            {"gave_up_rate_by_condition": per_cond_gave_up}, indent=2))
        print(f"\n[io] summary not found; wrote {out_only}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
