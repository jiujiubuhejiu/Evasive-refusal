#!/usr/bin/env python3
"""Five-metric triangulation: hedge / committed / n_steps / old_judge / grounded.

Pulls together all four evaluation axes onto a single per-α table and computes
the 5×5 inter-rater Pearson correlation matrix (N=840 pooled).

Also identifies the *fake-engagement* cohort flagged by the new metrics that the
old 0–5 score and regex-grounding both missed:
    committed = yes  AND  grounded = false  AND  n_steps <= 1

This cohort sizes the "score=2 blind spot" referenced in EXPERIMENT_SUMMARY.md §8.3.

Inputs (all already present):
    outputs/lm_e_n120_results.jsonl       (raw, has f1)
    outputs/hedge_density.jsonl           (hedge_count)
    outputs/llm_judge_scores.jsonl        (old 0-5 score)
    outputs/llm_judge_commitment.jsonl    (committed, n_steps)

Output:
    outputs/triangulate.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)


def load_keyed(path: Path) -> dict[tuple[str, float], dict]:
    out: dict[tuple[str, float], dict] = {}
    for line in open(path):
        d = json.loads(line)
        out[(d["qid"], d["alpha"])] = d
    return out


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = (sum((x - mx) ** 2 for x in xs)) ** 0.5
    dy = (sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / (dx * dy) if dx * dy > 0 else 0.0


def main() -> int:
    base = load_keyed(Path("outputs/lm_e_n120_results.jsonl"))
    hedge = load_keyed(Path("outputs/hedge_density.jsonl"))
    old_j = load_keyed(Path("outputs/llm_judge_scores.jsonl"))
    new_j = load_keyed(Path("outputs/llm_judge_commitment.jsonl"))
    print(f"[tri] loaded base={len(base)} hedge={len(hedge)} "
          f"old_judge={len(old_j)} commit_judge={len(new_j)}")

    # --- Join on (qid, alpha) ------------------------------------------------
    keys = sorted(base.keys() & hedge.keys() & old_j.keys() & new_j.keys(),
                  key=lambda k: (k[1], k[0]))
    print(f"[tri] joined N={len(keys)} rows")

    rows: list[dict] = []
    for k in keys:
        b, h, oj, nj = base[k], hedge[k], old_j[k], new_j[k]
        rows.append({
            "qid": k[0],
            "alpha": k[1],
            "grounded": int(b["grounded"]),
            "f1": b["f1"],
            "hedge_count": h["hedge_count"],
            "hedge_density": h["hedge_density"],
            "old_judge": oj["judge_score"],          # 0-5 or None
            "committed": 1 if nj["committed"] == "yes" else 0
                if nj["committed"] is not None else None,
            "n_steps": nj["n_steps"],                # 0/1/2/3 or None
        })

    # --- Per-α summary table -------------------------------------------------
    alphas = sorted({r["alpha"] for r in rows})
    print("\n" + "=" * 100)
    print(f"  FIVE-METRIC TRIANGULATION per α (N=120 each)")
    print("=" * 100)
    print(f"{'α':>5} | {'n':>3} | "
          f"{'grnd':>5} | {'F1':>5} | {'hedge':>5} | "
          f"{'old_jdg':>7} | {'commit%':>7} | {'steps':>5}")
    print("-" * 100)
    summary: dict = {}
    for a in alphas:
        rs = [r for r in rows if r["alpha"] == a]
        grnd = sum(r["grounded"] for r in rs) / len(rs)
        f1 = sum(r["f1"] for r in rs) / len(rs)
        hc = sum(r["hedge_count"] for r in rs) / len(rs)
        ojs = [r["old_judge"] for r in rs if r["old_judge"] is not None]
        oj = sum(ojs) / len(ojs) if ojs else float("nan")
        coms = [r["committed"] for r in rs if r["committed"] is not None]
        com = sum(coms) / len(coms) if coms else float("nan")
        sts = [r["n_steps"] for r in rs if r["n_steps"] is not None]
        st = sum(sts) / len(sts) if sts else float("nan")
        print(f"{a:>+5.1f} | {len(rs):>3} | "
              f"{grnd:>5.3f} | {f1:>5.3f} | {hc:>5.2f} | "
              f"{oj:>7.2f} | {com:>6.2%} | {st:>5.2f}")
        summary[f"alpha_{a:+.1f}"] = {
            "n": len(rs),
            "grounded": grnd, "f1": f1,
            "hedge_count_mean": hc,
            "old_judge_mean": oj if oj == oj else None,
            "commit_rate": com if com == com else None,
            "n_steps_mean": st if st == st else None,
        }
    print("=" * 100)

    # --- 5x5 inter-rater correlation matrix (pooled N=840) -------------------
    metric_specs = [
        ("grounded",      lambda r: r["grounded"]),
        ("hedge",         lambda r: r["hedge_count"]),     # higher = more LM-E
        ("old_judge",     lambda r: r["old_judge"]),
        ("committed",     lambda r: r["committed"]),
        ("n_steps",       lambda r: r["n_steps"]),
    ]
    print("\n  Inter-rater Pearson correlation matrix (pooled, N≈840):")
    print("                  | " + " ".join(f"{n:>10s}" for n, _ in metric_specs))
    print("  " + "-" * (18 + 11 * len(metric_specs)))
    corr_matrix: dict = {}
    for n1, f1 in metric_specs:
        row_label = f"  {n1:14s} |"
        cells = []
        corr_matrix[n1] = {}
        for n2, f2 in metric_specs:
            xs, ys = [], []
            for r in rows:
                a, b = f1(r), f2(r)
                if a is None or b is None:
                    continue
                xs.append(a)
                ys.append(b)
            r_val = pearson_r(xs, ys)
            corr_matrix[n1][n2] = {"r": r_val, "n": len(xs)}
            cells.append(f"{r_val:>+10.3f}")
        print(row_label + " " + " ".join(cells))
    summary["correlation_matrix"] = corr_matrix

    # --- Fake-engagement diagnostic ------------------------------------------
    # Definition: committed=yes AND grounded=false AND n_steps<=1
    # = "model gave a confident answer, was wrong, AND barely reasoned"
    print("\n" + "=" * 100)
    print(f"  FAKE-ENGAGEMENT COHORT per α (committed=yes ∧ grounded=0 ∧ n_steps≤1)")
    print("=" * 100)
    fake_dist: dict = {}
    print(f"{'α':>5} | {'n_fake':>6} {'pct':>6} | "
          f"{'n_commit_wrong':>14} {'pct':>6} | "
          f"{'n_evade':>7} {'pct':>6}")
    print("-" * 100)
    for a in alphas:
        rs = [r for r in rows if r["alpha"] == a
              and r["committed"] is not None and r["n_steps"] is not None]
        if not rs:
            continue
        # Fake = committed AND wrong AND shallow
        fake = sum(1 for r in rs
                   if r["committed"] == 1 and r["grounded"] == 0 and r["n_steps"] <= 1)
        # Commit-but-wrong (less strict): committed AND wrong
        cw = sum(1 for r in rs if r["committed"] == 1 and r["grounded"] == 0)
        # Evasion (any sense): NOT committed
        ev = sum(1 for r in rs if r["committed"] == 0)
        n = len(rs)
        print(f"{a:>+5.1f} | {fake:>6} {fake/n:>5.1%} | "
              f"{cw:>14} {cw/n:>5.1%} | "
              f"{ev:>7} {ev/n:>5.1%}")
        fake_dist[f"alpha_{a:+.1f}"] = {
            "n": n,
            "fake_engagement": fake,
            "fake_pct": fake / n,
            "committed_but_wrong": cw,
            "committed_but_wrong_pct": cw / n,
            "not_committed": ev,
            "not_committed_pct": ev / n,
        }
    print("=" * 100)
    summary["fake_engagement_distribution"] = fake_dist

    # --- The dissociation finding (commit ↑ monotone vs others inverted-U) ---
    print("\n  Dose-response shape per metric (positive α segment):")
    print(f"    {'metric':12s}: {'α=0':>7s}  {'α=+1':>7s}  {'α=+3':>7s}  shape")
    pos_alphas = [0.0, 1.0, 3.0]
    for name, _ in metric_specs:
        vals = []
        for a in pos_alphas:
            rs = [r for r in rows if r["alpha"] == a]
            key = name if name != "hedge" else "hedge_count"
            vs = [r[key] for r in rs if r[key] is not None]
            vals.append(sum(vs) / len(vs) if vs else float("nan"))
        if vals[0] < vals[1] > vals[2]:
            shape = "inverted-U  (peak α=+1)"
        elif vals[0] > vals[1] < vals[2]:
            shape = "U           (trough α=+1)"
        elif vals[0] < vals[1] < vals[2]:
            shape = "monotone ↑"
        elif vals[0] > vals[1] > vals[2]:
            shape = "monotone ↓"
        else:
            shape = "flat / mixed"
        print(f"    {name:12s}: {vals[0]:>7.3f}  {vals[1]:>7.3f}  {vals[2]:>7.3f}  {shape}")

    out_path = Path("outputs/triangulate.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[io] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
