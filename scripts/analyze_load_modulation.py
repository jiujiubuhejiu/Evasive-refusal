#!/usr/bin/env python3
"""Post-hoc analysis of the ②a load-modulation probe (CPU only).

Adds two analyses the probe's inline summary doesn't cover:

1. LAYER PROFILE — paired within-item Δcos(k=8 − k=0) per layer per
   direction. Pre-registration says the load effect for v_nat should be
   meaningful at the causal layer (L12); a profile peaking near L12 would
   mirror the Cohen-d/AUC separation peak found observationally.

2. STRICT BASELINE CONTRAST — the random direction shows a small but
   highly significant positive drift (prompt growth moves the residual
   stream generically). The honest specificity test is therefore the
   per-item DIFFERENCE-OF-DIFFERENCES:
       [Δcos_dir(i)] − [Δcos_random(i)]   across the 150 paired items,
   not Δcos_dir vs zero. Same items → a proper paired t-test.

Inputs : outputs/load_modulation_resid.pt  (resid [32,450,4096], rows, projections)
Outputs: outputs/load_modulation_analysis.json + stdout report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)

DEFAULT_IN_PT = Path("outputs/load_modulation_resid.pt")
DEFAULT_OUT_JSON = Path("outputs/load_modulation_analysis.json")
GOLDEN_LAYER = 12
DIRECTIONS = ("nat", "deconf", "forced", "refusal", "random")


def paired_stats(delta: torch.Tensor) -> dict:
    """Mean, SEM, and t-statistic of a 1-D paired-difference sample."""
    n = len(delta)
    mean = float(delta.mean())
    sem = float(delta.std(unbiased=True) / n ** 0.5)
    return {"mean": mean, "sem": sem, "t": mean / max(sem, 1e-12), "n": n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-pt", type=Path, default=DEFAULT_IN_PT)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()
    in_pt = args.in_pt
    out_json = args.out_json

    print(f"[load] {in_pt}")
    b = torch.load(in_pt, map_location="cpu", weights_only=False)
    resid: torch.Tensor = b["resid"].float()          # [L, N, D]
    rows: list[dict] = b["rows"]
    n_layers, n_rows, _ = resid.shape
    norms = resid.norm(dim=-1)                        # [L, N]

    # Per-direction all-layer cosines from the stored unit-direction dots.
    cos = {name: b["projections"][name]["dot"].float() / norms
           for name in DIRECTIONS}                    # each [L, N]

    ks = sorted({int(r["k"]) for r in rows})
    k_min, k_max = ks[0], ks[-1]

    # Row index pairs: same qid at min-vs-max k.
    by_qid: dict[str, dict[int, int]] = {}
    for i, r in enumerate(rows):
        by_qid.setdefault(r["qid"], {})[r["k"]] = i
    pairs = [(d[k_min], d[k_max]) for d in by_qid.values()
             if k_min in d and k_max in d]
    i0 = torch.tensor([p[0] for p in pairs])
    i8 = torch.tensor([p[1] for p in pairs])
    hop = torch.tensor([rows[int(a)]["hop"] for a in i0])
    print(f"[pairs] {len(pairs)} k{k_min}/k{k_max} pairs  (hops: "
          f"{ {h: int((hop == h).sum()) for h in (2, 3, 4)} })")

    # ---- 1. layer profile of paired Δcos ----
    profile = {name: [] for name in DIRECTIONS}
    for L in range(n_layers):
        for name in DIRECTIONS:
            delta = cos[name][L, i8] - cos[name][L, i0]
            profile[name].append(paired_stats(delta))

    print()
    print(f"[layer profile] paired dcos(k{k_max}-k{k_min}), t-stat per layer")
    print(f"  {'L':>3} | " + " ".join(f"{n:>8}" for n in DIRECTIONS))
    for L in range(n_layers):
        marks = " <- L12 (causal layer)" if L == GOLDEN_LAYER else ""
        print(f"  {L:>3} | " + " ".join(
            f"{profile[n][L]['t']:>+8.1f}" for n in DIRECTIONS) + marks)

    # ---- 2. strict difference-of-differences vs the random baseline ----
    print()
    print(f"[L{GOLDEN_LAYER}] per-item (dcos_dir - dcos_random), k{k_max}-k{k_min}, paired t")
    dod_report = {}
    d_rand = cos["random"][GOLDEN_LAYER, i8] - cos["random"][GOLDEN_LAYER, i0]
    for name in DIRECTIONS[:-1]:
        d_dir = cos[name][GOLDEN_LAYER, i8] - cos[name][GOLDEN_LAYER, i0]
        st = paired_stats(d_dir - d_rand)
        dod_report[name] = st
        print(f"  {name:>8}: ΔΔ={st['mean']:+.5f} ± {st['sem']:.5f}  "
              f"(t≈{st['t']:+.1f}, n={st['n']})")

    # per-hop breakdown for nat (is the k-effect consistent across hops?)
    print(f"\n[L{GOLDEN_LAYER}] nat ΔΔ by hop:")
    nat_by_hop = {}
    d_nat = cos["nat"][GOLDEN_LAYER, i8] - cos["nat"][GOLDEN_LAYER, i0]
    for h in (2, 3, 4):
        st = paired_stats((d_nat - d_rand)[hop == h])
        nat_by_hop[h] = st
        print(f"  hop{h}: ΔΔ={st['mean']:+.5f} ± {st['sem']:.5f}  "
              f"(t≈{st['t']:+.1f}, n={st['n']})")

    out_json.write_text(json.dumps({
        "golden_layer": GOLDEN_LAYER,
        "k_values": ks,
        "k_min": k_min,
        "k_max": k_max,
        "n_pairs": len(pairs),
        "layer_profile_paired_dcos": profile,
        "dod_vs_random_L12": dod_report,
        "nat_dod_by_hop_L12": nat_by_hop,
    }, indent=2))
    print()
    print(f"[io] wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
