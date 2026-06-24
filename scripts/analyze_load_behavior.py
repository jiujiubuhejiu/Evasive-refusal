#!/usr/bin/env python3
"""②b stage 3: does cognitive load raise the behavioral lazy rate? (CPU)

Pre-registered BEFORE seeing the labels (written while generation ran):
  P1 PRIMARY  lazy rate k=8 > k=0 within-item (exact McNemar on clean pairs;
              n01 = DIL@k0 -> LAZY@k8 flips should exceed n10).
  P2          dose ordering: lazy rate k0 <= k4 <= k8.
  P3          within-(hop,k)-cell, cos_nat@L12 is higher on LAZY items
              (cell-demeaned point-biserial r > 0).
  P4          items with larger Δcos_nat(k8-k0) are likelier to flip DIL->LAZY.
Analysis rules: PRIMARY excludes every qid with a budget-truncated row
(14 qids, all k=8 — truncation correlates with treatment); the full set is
the sensitivity check. If P1 fails, report "representation moves but does
not cross the decision boundary at this dose" — no rescue.

Inputs : outputs/load_modulation_labels.jsonl   (qid, hop, k, label, ...)
         outputs/load_modulation_probe.jsonl    (cos_nat etc. per qid x k)
Output : outputs/load_behavior_analysis.json + stdout report
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_IN_LABELS = Path("outputs/load_modulation_labels.jsonl")
DEFAULT_IN_PROBE = Path("outputs/load_modulation_probe.jsonl")
DEFAULT_OUT_JSON = Path("outputs/load_behavior_analysis.json")
HOPS = (2, 3, 4)


def mcnemar_exact(n01: int, n10: int) -> float:
    """Two-sided exact binomial p for discordant pairs."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return sxy / max(sx * sy, 1e-12)


def perm_p(xs: list[float], ys: list[float], n_perm: int = 20000,
           seed: int = 0) -> float:
    """Permutation p-value (two-sided) for a Pearson r."""
    import random
    r_obs = abs(pearson(xs, ys))
    rng = random.Random(seed)
    ys2 = ys[:]
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ys2)
        if abs(pearson(xs, ys2)) >= r_obs:
            hits += 1
    return (hits + 1) / (n_perm + 1)


def lazy_rate(rows: list[dict]) -> float:
    return sum(r["label"] == "LAZY" for r in rows) / max(len(rows), 1)


def report_set(labels: list[dict], probe: dict, tag: str) -> dict:
    """Full P1-P4 analysis on one row set (clean or sensitivity)."""
    ks = sorted({int(r["k"]) for r in labels})
    k_min, k_max = ks[0], ks[-1]
    out: dict = {"tag": tag, "n_rows": len(labels),
                 "k_values": ks, "k_min": k_min, "k_max": k_max}
    by_qid: dict[str, dict[int, dict]] = {}
    for r in labels:
        by_qid.setdefault(r["qid"], {})[r["k"]] = r
    items = {q: d for q, d in by_qid.items() if len(d) == len(ks)}
    out["n_items"] = len(items)

    # ---- cell table ----
    print(f"\n=== [{tag}] {len(items)} items, {len(labels)} rows ===")
    print(f"  {'hop':>4} | " + " ".join(f"k={k:>4}" for k in ks) + " | lazy rate")
    cells = {}
    for h in (*HOPS, "all"):
        rates = []
        for k in ks:
            rs = [d[k] for d in items.values()
                  if h == "all" or d[k]["hop"] == h]
            rates.append(lazy_rate(rs))
            cells[f"hop{h}|k{k}"] = {"n": len(rs), "lazy_rate": rates[-1]}
        print(f"  {h!s:>4} | " + " ".join(f"{r:>6.3f}" for r in rates))
    out["cells"] = cells

    # ---- P1: McNemar on each k contrast ----
    out["mcnemar"] = {}
    contrasts = [(k_min, k_max)] + [(a, b) for a, b in zip(ks, ks[1:]) if (a, b) != (k_min, k_max)]
    for ka, kb in contrasts:
        n01 = sum(1 for d in items.values()
                  if d[ka]["label"] == "DILIGENT" and d[kb]["label"] == "LAZY")
        n10 = sum(1 for d in items.values()
                  if d[ka]["label"] == "LAZY" and d[kb]["label"] == "DILIGENT")
        p = mcnemar_exact(n01, n10)
        out["mcnemar"][f"k{ka}_vs_k{kb}"] = {"dil_to_lazy": n01,
                                             "lazy_to_dil": n10, "p": p}
        print(f"  [P1] k{ka}->k{kb}: DIL->LAZY={n01}  LAZY->DIL={n10}  "
              f"(exact McNemar p={p:.4f})")

    # ---- P3: cell-demeaned cos_nat vs LAZY ----
    xs, ys = [], []
    for d in items.values():
        for k in ks:
            r = d[k]
            key = (r["hop"], k)
            xs.append((key, probe[(r["qid"], k)]["cos_nat"]))
            ys.append((key, 1.0 if r["label"] == "LAZY" else 0.0))
    # de-mean within (hop, k) cell
    from collections import defaultdict
    cx, cy, cn = defaultdict(float), defaultdict(float), defaultdict(int)
    for (key, x), (_, y) in zip(xs, ys):
        cx[key] += x; cy[key] += y; cn[key] += 1
    dx = [x - cx[key] / cn[key] for key, x in xs]
    dy = [y - cy[key] / cn[key] for key, y in ys]
    r3 = pearson(dx, dy)
    p3 = perm_p(dx, dy)
    out["p3_cell_demeaned_r"] = {"r": r3, "perm_p": p3, "n": len(dx)}
    print(f"  [P3] cell-demeaned r(cos_nat, LAZY) = {r3:+.3f}  "
          f"(perm p={p3:.4f}, n={len(dx)})")

    # ---- P4: Δcos_nat vs DIL->LAZY flip (among items DILIGENT at k=0) ----
    fx, fy = [], []
    for q, d in items.items():
        if d[k_min]["label"] != "DILIGENT":
            continue
        dc = probe[(q, k_max)]["cos_nat"] - probe[(q, k_min)]["cos_nat"]
        fx.append(dc)
        fy.append(1.0 if d[k_max]["label"] == "LAZY" else 0.0)
    if fy and 0 < sum(fy) < len(fy):
        r4, p4 = pearson(fx, fy), perm_p(fx, fy)
    else:
        r4, p4 = float("nan"), float("nan")
    out["p4_dcos_vs_flip"] = {"r": r4, "perm_p": p4,
                              "n_dil_at_k0": len(fy),
                              "n_flips": int(sum(fy)) if fy else 0}
    print(f"  [P4] r(Δcos_nat, DIL->LAZY flip) = {r4:+.3f}  "
          f"(perm p={p4:.4f}, flips={int(sum(fy)) if fy else 0}/{len(fy)})")

    # ---- length / quality drift with k (artifact watch) ----
    for key in ("n_words", "f1"):
        means = []
        for k in ks:
            vs = [d[k][key] for d in items.values() if d[k].get(key) is not None]
            means.append(sum(vs) / max(len(vs), 1))
        out[f"mean_{key}_by_k"] = dict(zip([f"k{k}" for k in ks], means))
        print(f"  [chk] mean {key} by k: " +
              "  ".join(f"k{k}={m:.2f}" for k, m in zip(ks, means)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=DEFAULT_IN_LABELS)
    ap.add_argument("--probe", type=Path, default=DEFAULT_IN_PROBE)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    labels = [json.loads(l) for l in args.labels.open()]
    probe = {(r["qid"], r["k"]): r
             for r in (json.loads(l) for l in args.probe.open())}
    print(f"[in] {len(labels)} labels, {len(probe)} probe rows")

    trunc_qids = {r["qid"] for r in labels if r.get("truncated_budget")}
    print(f"[rule] excluding {len(trunc_qids)} budget-truncated qids "
          f"from PRIMARY (kept in sensitivity)")

    clean = [r for r in labels if r["qid"] not in trunc_qids]
    results = {
        "primary_clean": report_set(clean, probe, "PRIMARY (clean)"),
        "sensitivity_all": report_set(labels, probe, "SENSITIVITY (all)"),
        "n_truncated_qids": len(trunc_qids),
    }
    args.out_json.write_text(json.dumps(results, indent=2))
    print()
    print(f"[io] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
