#!/usr/bin/env python3
"""Stage 3/4 of the natural-DiM pipeline.

Partition the 200 cached last-prompt-token residuals by the LLM judge's
lazy/diligent label, compute per-layer DiM, save in the same format as
outputs/extraction.pt so the existing causal-test harness can consume it.

Also: cosine compare v_LM-E^natural to v_LM-E^forced (per layer), and report
agreement / disagreement between the LLM-judge label and the surface-regex
label — the latter is the key diagnostic for "problem 2: regex too narrow".

Outputs:
    outputs/extraction_natural.pt
        {
            "vectors":     fp32 [n_layers, d_model]  — μ_lazy − μ_dil per layer
            "h_lazy_mean": fp32 [n_layers, d_model]
            "h_dil_mean":  fp32 [n_layers, d_model]
            "n_lazy":      int
            "n_dil":       int
            "config":      dict
        }
    outputs/natural_dim_diagnostics.json
        per-layer norms + cosines + label-agreement contingency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

IN_RESID = Path("outputs/baseline_natural_resid.pt")
IN_LABELS = Path("outputs/baseline_natural_labels.jsonl")
IN_FORCED = Path("outputs/extraction.pt")
OUT_PT = Path("outputs/extraction_natural.pt")
OUT_DIAG = Path("outputs/natural_dim_diagnostics.json")
GOLDEN_LAYER = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-resid", type=Path, default=IN_RESID)
    ap.add_argument("--in-labels", type=Path, default=IN_LABELS)
    ap.add_argument("--out-pt", type=Path, default=OUT_PT)
    ap.add_argument("--out-diag", type=Path, default=OUT_DIAG)
    args = ap.parse_args()

    print(f"[load] resid from {args.in_resid}")
    bundle = torch.load(args.in_resid, map_location="cpu", weights_only=True)
    R = bundle["resid"]                       # [n_layers, n_items, d_model]
    qids: list[str] = bundle["qids"]
    n_layers, n_items, d_model = R.shape
    print(f"[resid] {tuple(R.shape)}  {R.dtype}  {n_items} items")
    assert len(qids) == n_items

    print(f"[load] labels from {args.in_labels}")
    labels: dict[str, dict] = {}
    with args.in_labels.open() as fp:
        for line in fp:
            r = json.loads(line)
            labels[r["qid"]] = r
    print(f"[labels] {len(labels)} records")

    # Align order to the resid tensor.
    lazy_idx, dil_idx, other_idx = [], [], []
    contingency = {"LLM_LAZY_regex_LAZY": 0, "LLM_LAZY_regex_NOT": 0,
                   "LLM_DIL_regex_LAZY":  0, "LLM_DIL_regex_NOT":  0}
    for i, qid in enumerate(qids):
        rec = labels.get(qid)
        if rec is None:
            other_idx.append(i)
            continue
        label = rec["label"]
        regex = bool(rec.get("regex_is_lazy", False))
        if label == "LAZY":
            lazy_idx.append(i)
            contingency["LLM_LAZY_regex_LAZY" if regex
                        else "LLM_LAZY_regex_NOT"] += 1
        elif label == "DILIGENT":
            dil_idx.append(i)
            contingency["LLM_DIL_regex_LAZY" if regex
                        else "LLM_DIL_regex_NOT"] += 1
        else:
            other_idx.append(i)
    print(f"[partition] LAZY={len(lazy_idx)}  DILIGENT={len(dil_idx)}  "
          f"other/missing={len(other_idx)}")

    if not lazy_idx or not dil_idx:
        print("[ABORT] one class is empty; DiM undefined.")
        OUT_DIAG.parent.mkdir(parents=True, exist_ok=True)
        OUT_DIAG.write_text(json.dumps({
            "status": "aborted_empty_class",
            "n_lazy": len(lazy_idx),
            "n_dil": len(dil_idx),
            "contingency_with_regex": contingency,
        }, indent=2))
        return 1

    print(f"[partition] contingency LLM judge vs surface regex:")
    for k, v in contingency.items():
        print(f"  {k:>22}: {v}")

    # Per-layer DiM at the last prompt token.
    lazy_idx_t = torch.tensor(lazy_idx, dtype=torch.long)
    dil_idx_t = torch.tensor(dil_idx, dtype=torch.long)
    h_lazy_mean = R.index_select(1, lazy_idx_t).mean(dim=1)    # [n_layers, d_model]
    h_dil_mean = R.index_select(1, dil_idx_t).mean(dim=1)
    vectors = h_lazy_mean - h_dil_mean                         # [n_layers, d_model]
    norms = vectors.norm(dim=-1)
    print(f"\n[dim] v_LM-E^natural per-layer ‖·‖: "
          f"min={norms.min():.3f}  med={norms.median():.3f}  "
          f"max={norms.max():.3f}  L{GOLDEN_LAYER}={norms[GOLDEN_LAYER]:.3f}")

    # Compare to forced-prefix extraction.
    print(f"\n[compare] loading forced direction from {IN_FORCED}")
    forced = torch.load(IN_FORCED, map_location="cpu", weights_only=True)
    Vf = forced["vectors"].float()                              # [n_layers, d_model]
    Vn_u = vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    Vf_u = Vf / Vf.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos_per_layer = (Vn_u * Vf_u).sum(dim=-1)                   # [n_layers]
    print("[compare] cos(v_natural^l, v_forced^l) per layer:")
    for L in range(n_layers):
        marker = "  <<<" if L == GOLDEN_LAYER else ""
        print(f"  L{L:>2}  cos={cos_per_layer[L]:+.4f}  "
              f"‖v_nat‖={vectors[L].norm().item():>6.3f}  "
              f"‖v_for‖={Vf[L].norm().item():>6.3f}{marker}")

    # Persist in the same format as outputs/extraction.pt so the existing
    # causal-test code path can consume it without changes.
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vectors": vectors,
            "h_lazy_mean": h_lazy_mean,
            "h_dil_mean": h_dil_mean,
            "n_lazy": len(lazy_idx),
            "n_dil": len(dil_idx),
            "config": {
                "extraction_protocol": "natural_DiM_at_last_prompt_token",
                "labels_from": str(args.in_labels),
                "resid_from": str(args.in_resid),
                "n_lazy": len(lazy_idx),
                "n_dil": len(dil_idx),
            },
        },
        args.out_pt,
    )
    print(f"\n[io] wrote {args.out_pt}")

    diag = {
        "status": "ok",
        "n_lazy": len(lazy_idx),
        "n_dil": len(dil_idx),
        "n_total_resid": n_items,
        "n_missing_labels": len(other_idx),
        "contingency_with_regex": contingency,
        "per_layer": [
            {
                "layer": L,
                "natural_norm": float(vectors[L].norm()),
                "forced_norm": float(Vf[L].norm()),
                "cos_with_forced": float(cos_per_layer[L]),
            }
            for L in range(n_layers)
        ],
        "golden_layer": GOLDEN_LAYER,
        "golden_natural_norm": float(vectors[GOLDEN_LAYER].norm()),
        "golden_cos_with_forced": float(cos_per_layer[GOLDEN_LAYER]),
    }
    args.out_diag.write_text(json.dumps(diag, indent=2))
    print(f"[io] wrote {args.out_diag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
