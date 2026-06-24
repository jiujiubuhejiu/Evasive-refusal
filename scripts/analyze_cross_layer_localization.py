#!/usr/bin/env python3
"""Cross-layer localization for the NATURAL SER direction (CPU only).

Emotion-paper migration item 1 asks for the analog of "where does the
concept live across layers?"  This script deliberately keeps the scope narrow:

PRIMARY direction:
  - natural SER / evasive-refusal behavior vector (`nat`), derived from
    natural generations and Qwen LAZY/SER labels.

Allowed supporting controls:
  - deconf: natural direction after diligent-PC removal;
  - forced/refusal/random: specificity controls only.

Rejected source class:
  - legacy forced-prefix / v1 layer-ablation artifacts are not read here,
    because they answer a different question and would mix evidence sources.

Inputs:
  outputs/natural_layer_separation.json          observational layer profile
  outputs/load_modulation_finedose_resid.pt      all-layer load projections
  outputs/causal_test_natural.json               natural E2 causal check at L12
  outputs/control_e2_natural_L19.json            natural E2 causal check at L19
  outputs/control_e2_natural_deconf_L12.json     deconf natural E2 control

Output:
  outputs/cross_layer_representation_localization.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch

sys.stdout.reconfigure(line_buffering=True)

DEFAULT_SEPARATION = Path("outputs/natural_layer_separation.json")
DEFAULT_LOAD_PT = Path("outputs/load_modulation_finedose_resid.pt")
DEFAULT_NATURAL_E2 = Path("outputs/causal_test_natural.json")
DEFAULT_NATURAL_L19 = Path("outputs/control_e2_natural_L19.json")
DEFAULT_DECONF_E2 = Path("outputs/control_e2_natural_deconf_L12.json")
DEFAULT_OUT = Path("outputs/cross_layer_representation_localization.json")

PRIMARY_DIRECTION = "nat"
CONTROL_DIRECTIONS = ("deconf", "forced", "refusal")
RANDOM_DIRECTION = "random"
GOLDEN_LAYER = 12


def paired_stats(delta: torch.Tensor) -> dict[str, float | int]:
    """Mean, SEM, and paired t-statistic for a 1-D paired-difference sample."""
    n = int(delta.numel())
    mean = float(delta.mean())
    sem = float(delta.std(unbiased=True) / max(n, 1) ** 0.5) if n > 1 else 0.0
    return {"mean": mean, "sem": sem, "t": mean / max(sem, 1e-12), "n": n}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def alpha_number(key: str) -> float:
    m = re.search(r"alpha=([+-]?\d+(?:\.\d+)?)", key)
    if not m:
        raise ValueError(f"cannot parse alpha key: {key}")
    return float(m.group(1))


def e2_delta(path: Path, *, summary_key: str | None = None) -> dict[str, Any] | None:
    """Extract alpha-max minus alpha-min lazy-rate delta from an E2 JSON file."""
    if not path.exists():
        return None
    obj = read_json(path)
    summary = obj.get("summary") if summary_key is None else obj[summary_key]["summary"]
    alphas = sorted((alpha_number(k), k) for k in summary)
    a0, k0 = alphas[0]
    a1, k1 = alphas[-1]
    m0, m1 = summary[k0], summary[k1]
    layer = obj.get("layer", obj.get("golden_layer"))
    return {
        "path": str(path),
        "layer": int(layer) if layer is not None else None,
        "alpha_min": a0,
        "alpha_max": a1,
        "lazy_rate_min": float(m0["lazy_rate"]),
        "lazy_rate_max": float(m1["lazy_rate"]),
        "lazy_delta": float(m1["lazy_rate"] - m0["lazy_rate"]),
        "refusal_delta": float(m1.get("refusal_rate", 0.0) - m0.get("refusal_rate", 0.0)),
        "evasion_delta": float(m1.get("evasion_rate", 0.0) - m0.get("evasion_rate", 0.0)),
        "n": int(m1.get("n", obj.get("n_prompts", 0))),
    }


def topk(rows: list[dict[str, Any]], key: str, k: int = 5) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: r[key], reverse=True)[:k]


def load_observational_profile(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    obj = read_json(path)
    per_layer = []
    for rec in obj["per_layer"]:
        per_layer.append({
            "layer": int(rec["layer"]),
            "cohen_d": float(rec["cohen_d"]),
            "auc": float(rec["auc"]),
        })
    return per_layer, {
        "path": str(path),
        "n": int(obj["n"]),
        "n_lazy": int(obj["n_lazy"]),
        "n_dil": int(obj["n_dil"]),
        "best_layer_by_cohen_d": int(obj["best_layer_by_cohen_d"]),
        "best_layer_cohen_d": float(obj["best_layer_cohen_d"]),
        "best_layer_auc": float(obj["best_layer_auc"]),
        "L12": obj.get("L12"),
    }


def load_load_profile(path: Path) -> dict[str, Any]:
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    resid: torch.Tensor = bundle["resid"].float()
    rows: list[dict[str, Any]] = bundle["rows"]
    projections: dict[str, dict[str, torch.Tensor]] = bundle["projections"]

    required = {PRIMARY_DIRECTION, RANDOM_DIRECTION, *CONTROL_DIRECTIONS}
    missing = sorted(required - set(projections))
    if missing:
        raise KeyError(f"{path} missing required projection(s): {missing}")

    n_layers, n_rows, _ = resid.shape
    norms = resid.norm(dim=-1).clamp_min(1e-8)
    cos = {
        name: projections[name]["dot"].float() / norms
        for name in sorted(required)
    }

    ks = sorted({int(r["k"]) for r in rows})
    k_min, k_max = ks[0], ks[-1]
    by_qid: dict[str, dict[int, int]] = {}
    for i, row in enumerate(rows):
        by_qid.setdefault(str(row["qid"]), {})[int(row["k"])] = i
    pairs = [(d[k_min], d[k_max]) for d in by_qid.values()
             if k_min in d and k_max in d]
    i0 = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    i1 = torch.tensor([p[1] for p in pairs], dtype=torch.long)

    per_layer: list[dict[str, Any]] = []
    for layer in range(n_layers):
        d_random = cos[RANDOM_DIRECTION][layer, i1] - cos[RANDOM_DIRECTION][layer, i0]
        d_nat = cos[PRIMARY_DIRECTION][layer, i1] - cos[PRIMARY_DIRECTION][layer, i0]
        nat_vs_random = paired_stats(d_nat - d_random)

        control_stats = {}
        control_gaps = {}
        for name in CONTROL_DIRECTIONS:
            d_control = cos[name][layer, i1] - cos[name][layer, i0]
            control_stats[name] = paired_stats(d_control - d_random)
            control_gaps[name] = paired_stats(d_nat - d_control)

        max_control_mean = max(control_stats[n]["mean"] for n in CONTROL_DIRECTIONS)
        min_gap_mean = min(control_gaps[n]["mean"] for n in CONTROL_DIRECTIONS)
        per_layer.append({
            "layer": layer,
            "nat_dod_vs_random": nat_vs_random,
            "controls_dod_vs_random": control_stats,
            "nat_minus_controls": control_gaps,
            "nat_specificity_margin_mean": float(nat_vs_random["mean"] - max_control_mean),
            "nat_min_gap_over_controls_mean": float(min_gap_mean),
        })

    onset = None
    for rec in per_layer:
        st = rec["nat_dod_vs_random"]
        if st["mean"] > 0 and st["t"] >= 3.0 and rec["nat_specificity_margin_mean"] > 0:
            onset = rec["layer"]
            break

    return {
        "path": str(path),
        "n_layers": n_layers,
        "n_rows": n_rows,
        "k_values": ks,
        "k_min": k_min,
        "k_max": k_max,
        "n_pairs": len(pairs),
        "per_layer": per_layer,
        "onset_layer_t_ge_3": onset,
        "top5_by_nat_dod_mean": topk(
            [{"layer": r["layer"], **r["nat_dod_vs_random"],
              "specificity_margin": r["nat_specificity_margin_mean"]}
             for r in per_layer],
            "mean",
        ),
        "top5_by_specificity_margin": topk(
            [{"layer": r["layer"], "specificity_margin": r["nat_specificity_margin_mean"],
              "nat_mean": r["nat_dod_vs_random"]["mean"],
              "nat_t": r["nat_dod_vs_random"]["t"]}
             for r in per_layer],
            "specificity_margin",
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--separation-json", type=Path, default=DEFAULT_SEPARATION)
    ap.add_argument("--load-pt", type=Path, default=DEFAULT_LOAD_PT)
    ap.add_argument("--natural-e2-json", type=Path, default=DEFAULT_NATURAL_E2)
    ap.add_argument("--natural-l19-json", type=Path, default=DEFAULT_NATURAL_L19)
    ap.add_argument("--deconf-e2-json", type=Path, default=DEFAULT_DECONF_E2)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    print("[scope] natural_ser_only")
    print(f"[load] observational profile: {args.separation_json}")
    obs_layers, obs_meta = load_observational_profile(args.separation_json)
    print(f"[load] load profile: {args.load_pt}")
    load = load_load_profile(args.load_pt)

    natural_l12 = e2_delta(args.natural_e2_json, summary_key="e2")
    natural_l19 = e2_delta(args.natural_l19_json)
    deconf_l12 = e2_delta(args.deconf_e2_json)

    obs_peak = int(obs_meta["best_layer_by_cohen_d"])
    load_peak = int(load["top5_by_nat_dod_mean"][0]["layer"])
    load_onset = load["onset_layer_t_ge_3"]
    l12_load = load["per_layer"][GOLDEN_LAYER]["nat_dod_vs_random"]
    l12_margin = load["per_layer"][GOLDEN_LAYER]["nat_specificity_margin_mean"]

    conclusion = {
        "primary_layer": GOLDEN_LAYER,
        "primary_layer_reason": (
            "L12 is the observational peak for natural SER separation, has a "
            "strong natural load effect after random-baseline subtraction, and "
            "has the strongest available natural causal E2 evidence."
        ),
        "load_tracking_region": sorted({load_onset, load_peak, GOLDEN_LAYER} - {None}),
        "observational_peak_layer": obs_peak,
        "load_peak_layer": load_peak,
        "load_onset_layer_t_ge_3": load_onset,
        "natural_l12_lazy_delta": natural_l12["lazy_delta"] if natural_l12 else None,
        "natural_l19_lazy_delta": natural_l19["lazy_delta"] if natural_l19 else None,
        "deconf_l12_lazy_delta": deconf_l12["lazy_delta"] if deconf_l12 else None,
        "do_not_mix_note": (
            "Legacy forced-prefix layer-ablation artifacts are intentionally "
            "excluded. Forced/refusal/random projections are controls only."
        ),
    }

    out = {
        "status": "ok",
        "scope": "natural_ser_only",
        "primary_direction": {
            "name": PRIMARY_DIRECTION,
            "semantic_source": "natural evasive-refusal/SER behavior labels",
            "artifact": "outputs/extraction_natural.pt",
        },
        "control_directions": {
            "deconf": "natural SER direction after diligent-PC removal; control/robustness only",
            "forced": "forced-prefix direction; specificity control only",
            "refusal": "surface safety-refusal direction; specificity control only",
            "random": "seeded Gaussian baseline; baseline subtraction only",
        },
        "inputs": {
            "observational": str(args.separation_json),
            "load_pt": str(args.load_pt),
            "natural_e2_l12": str(args.natural_e2_json),
            "natural_e2_l19": str(args.natural_l19_json),
            "deconf_e2_l12": str(args.deconf_e2_json),
        },
        "observational": {
            "meta": obs_meta,
            "top5_by_cohen_d": topk(obs_layers, "cohen_d"),
            "per_layer": obs_layers,
        },
        "load_modulation": load,
        "causal_hints": {
            "natural_L12": natural_l12,
            "natural_L19": natural_l19,
            "deconf_natural_L12": deconf_l12,
        },
        "conclusion": conclusion,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))

    print()
    print("[summary]")
    print(f"  observational peak layer : L{obs_peak} "
          f"(d={obs_meta['best_layer_cohen_d']:.3f}, auc={obs_meta['best_layer_auc']:.3f})")
    print(f"  load onset / peak        : L{load_onset} / L{load_peak}")
    print(f"  L12 load ΔΔ              : {l12_load['mean']:+.5f} "
          f"(t={l12_load['t']:+.2f}, margin={l12_margin:+.5f})")
    if natural_l12 and natural_l19:
        print(f"  natural E2 lazy Δ        : L12={natural_l12['lazy_delta']:+.3f}, "
              f"L19={natural_l19['lazy_delta']:+.3f}")
    if deconf_l12:
        print(f"  deconf natural E2 lazy Δ : L12={deconf_l12['lazy_delta']:+.3f}")
    print(f"[io] wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
