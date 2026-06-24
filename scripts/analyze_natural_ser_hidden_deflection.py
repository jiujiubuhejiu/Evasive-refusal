#!/usr/bin/env python3
"""Experiment 7: hidden natural SER versus surface deflection.

The question is whether the natural SER direction is mostly an internal
behavior state or just a surface refusal/evasion/shortness readout. This
script uses only natural generations:

  - Qwen LAZY/SER behavior labels from fine-dose natural outputs;
  - natural prompt residuals from the same fine-dose run;
  - the primary direction outputs/extraction_natural.pt.

Definitions at the generated-output level:
  hidden_lazy    = Qwen LAZY and not (regex refusal/evasion or short)
  surface_lazy   = Qwen LAZY and     (regex refusal/evasion or short)
  clean_diligent = Qwen DILIGENT and not (regex refusal/evasion or short)

We build a surface/deflection direction within natural SER outputs, then
orthogonalize v_nat to it. If the residualized direction still predicts Qwen
SER among surface-clean rows, while losing correlation with the surface flag,
that supports a hidden-state interpretation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

SHORT_THRESHOLD_WORDS = 60

DEFAULT_DIRECTION = Path("outputs/extraction_natural.pt")
DEFAULT_RESID = Path("outputs/load_modulation_finedose_resid.pt")
DEFAULT_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_OUT_JSON = Path("outputs/natural_ser_hidden_deflection_analysis.json")
DEFAULT_OUT_PT = Path("outputs/natural_ser_hidden_deflection_vectors.pt")


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return float(sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy))


def auc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def cosine_vec(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / (a.norm().clamp_min(1e-8) * b.norm().clamp_min(1e-8)))


def score_rows(resid_l: torch.Tensor, direction_l: torch.Tensor) -> list[float]:
    u = direction_l / direction_l.norm().clamp_min(1e-8)
    return ((resid_l @ u) / resid_l.norm(dim=-1).clamp_min(1e-8)).cpu().tolist()


def cell_demeaned_corr(rows: list[dict[str, Any]], xs: list[float], y_key: str,
                       keep_key: str | None = None) -> dict[str, Any]:
    indices = [
        i for i, row in enumerate(rows)
        if keep_key is None or bool(row[keep_key])
    ]
    if not indices:
        return {"r": float("nan"), "n": 0}
    by_cell: dict[tuple[int, int], list[int]] = {}
    for i in indices:
        by_cell.setdefault((int(rows[i]["hop"]), int(rows[i]["k"])), []).append(i)
    dx: list[float] = []
    dy: list[float] = []
    for idxs in by_cell.values():
        mx = mean([xs[i] for i in idxs])
        my = mean([1.0 if rows[i][y_key] else 0.0 for i in idxs])
        for i in idxs:
            dx.append(xs[i] - mx)
            dy.append((1.0 if rows[i][y_key] else 0.0) - my)
    return {"r": pearson(dx, dy), "n": len(dx), "n_cells": len(by_cell)}


def read_labels(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open() as fp:
        for line in fp:
            d = json.loads(line)
            out[(str(d["qid"]), int(d["k"]))] = d
    return out


def build_rows(bundle_rows: list[dict[str, Any]], labels: dict[tuple[str, int], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in bundle_rows:
        key = (str(r["qid"]), int(r["k"]))
        lab = labels[key]
        surface_short = int(lab["n_words"]) < SHORT_THRESHOLD_WORDS
        surface_regex = bool(lab.get("regex_is_lazy", False))
        surface_any = surface_regex or surface_short
        qwen_lazy = lab["label"] == "LAZY"
        row = {
            "qid": key[0],
            "hop": int(r["hop"]),
            "k": key[1],
            "qwen_lazy": qwen_lazy,
            "surface_regex": surface_regex,
            "surface_short": surface_short,
            "surface_any": surface_any,
            "hidden_lazy": qwen_lazy and not surface_any,
            "surface_lazy": qwen_lazy and surface_any,
            "clean_diligent": (not qwen_lazy) and not surface_any,
            "surface_clean": not surface_any,
            "n_words": int(lab["n_words"]),
            "f1": lab.get("f1"),
            "grounded": lab.get("grounded"),
        }
        rows.append(row)
    return rows


def group_mean(resid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if int(mask.sum()) == 0:
        raise ValueError("empty group in group_mean")
    return resid[:, mask, :].mean(dim=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", type=Path, default=DEFAULT_DIRECTION)
    ap.add_argument("--resid", type=Path, default=DEFAULT_RESID)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-pt", type=Path, default=DEFAULT_OUT_PT)
    ap.add_argument("--layer", type=int, default=12)
    args = ap.parse_args()

    print("[scope] natural_ser_only")
    ext = torch.load(args.direction, map_location="cpu", weights_only=False)
    if ext.get("config", {}).get("extraction_protocol") != "natural_DiM_at_last_prompt_token":
        raise ValueError("primary direction is not natural_DiM_at_last_prompt_token")
    v_nat = ext["vectors"].float()

    bundle = torch.load(args.resid, map_location="cpu", weights_only=False)
    resid = bundle["resid"].float()
    labels = read_labels(args.labels)
    rows = build_rows(bundle["rows"], labels)
    if tuple(v_nat.shape) != (resid.shape[0], resid.shape[2]):
        raise ValueError(f"direction shape {tuple(v_nat.shape)} incompatible with resid {tuple(resid.shape)}")

    masks = {
        "qwen_lazy": torch.tensor([r["qwen_lazy"] for r in rows], dtype=torch.bool),
        "surface_any": torch.tensor([r["surface_any"] for r in rows], dtype=torch.bool),
        "hidden_lazy": torch.tensor([r["hidden_lazy"] for r in rows], dtype=torch.bool),
        "surface_lazy": torch.tensor([r["surface_lazy"] for r in rows], dtype=torch.bool),
        "clean_diligent": torch.tensor([r["clean_diligent"] for r in rows], dtype=torch.bool),
        "surface_clean": torch.tensor([r["surface_clean"] for r in rows], dtype=torch.bool),
    }
    counts = {k: int(v.sum()) for k, v in masks.items()}
    counts["total"] = len(rows)
    if counts["hidden_lazy"] < 10:
        raise ValueError(f"too few hidden_lazy rows: {counts['hidden_lazy']}")
    if counts["clean_diligent"] < 10:
        raise ValueError(f"too few clean_diligent rows: {counts['clean_diligent']}")

    hidden_vectors = group_mean(resid, masks["hidden_lazy"]) - group_mean(resid, masks["clean_diligent"])
    if counts["surface_lazy"] >= 5:
        surface_basis = "surface_lazy_minus_hidden_lazy"
        surface_vectors = group_mean(resid, masks["surface_lazy"]) - group_mean(resid, masks["hidden_lazy"])
    else:
        surface_basis = "surface_any_minus_surface_clean"
        surface_vectors = group_mean(resid, masks["surface_any"]) - group_mean(resid, ~masks["surface_any"])

    # Orthogonalize the original natural direction against the natural surface
    # readout direction layer-by-layer.
    surf_u = unit(surface_vectors)
    coeff = (v_nat * surf_u).sum(dim=-1, keepdim=True)
    nat_orth_surface = v_nat - coeff * surf_u
    hidden_orth_surface = hidden_vectors - (hidden_vectors * surf_u).sum(dim=-1, keepdim=True) * surf_u

    L = args.layer
    scores = {
        "nat": score_rows(resid[L], v_nat[L]),
        "hidden": score_rows(resid[L], hidden_vectors[L]),
        "surface": score_rows(resid[L], surface_vectors[L]),
        "nat_orth_surface": score_rows(resid[L], nat_orth_surface[L]),
        "hidden_orth_surface": score_rows(resid[L], hidden_orth_surface[L]),
    }

    layer_summary = {
        "layer": L,
        "surface_basis": surface_basis,
        "cos_nat_hidden": cosine_vec(v_nat[L], hidden_vectors[L]),
        "cos_nat_surface": cosine_vec(v_nat[L], surface_vectors[L]),
        "cos_hidden_surface": cosine_vec(hidden_vectors[L], surface_vectors[L]),
        "nat_retention_after_surface_orth": float(nat_orth_surface[L].norm() / v_nat[L].norm().clamp_min(1e-8)),
        "hidden_retention_after_surface_orth": float(hidden_orth_surface[L].norm() / hidden_vectors[L].norm().clamp_min(1e-8)),
        "cell_demeaned": {},
        "surface_clean_auc": {},
    }
    for name, xs in scores.items():
        layer_summary["cell_demeaned"][name] = {
            "vs_qwen_lazy_all": cell_demeaned_corr(rows, xs, "qwen_lazy"),
            "vs_surface_any_all": cell_demeaned_corr(rows, xs, "surface_any"),
            "vs_qwen_lazy_surface_clean": cell_demeaned_corr(rows, xs, "qwen_lazy", keep_key="surface_clean"),
        }
        clean_idx = [i for i, r in enumerate(rows) if r["surface_clean"]]
        clean_scores = [xs[i] for i in clean_idx]
        clean_labels = [1 if rows[i]["qwen_lazy"] else 0 for i in clean_idx]
        layer_summary["surface_clean_auc"][name] = {
            "auc": auc(clean_scores, clean_labels),
            "n": len(clean_idx),
            "n_lazy": sum(clean_labels),
            "n_diligent": len(clean_labels) - sum(clean_labels),
        }

    out = {
        "status": "ok",
        "scope": "natural_ser_only",
        "primary_direction": str(args.direction),
        "resid_source": str(args.resid),
        "labels_source": str(args.labels),
        "short_threshold_words": SHORT_THRESHOLD_WORDS,
        "definitions": {
            "hidden_lazy": "Qwen LAZY and not regex_is_lazy and not short",
            "surface_lazy": "Qwen LAZY and (regex_is_lazy or short)",
            "clean_diligent": "Qwen DILIGENT and not regex_is_lazy and not short",
            "surface_direction": surface_basis,
        },
        "counts": counts,
        "layer_summary": layer_summary,
        "conclusion": (
            "The reported direction is natural-only. The main test is whether "
            "v_nat after orthogonalization to the natural surface/deflection "
            "direction still tracks Qwen-SER among surface-clean rows, while "
            "surface correlation is reduced."
        ),
    }
    torch.save(
        {
            "scope": "natural_ser_only",
            "primary_direction": str(args.direction),
            "surface_basis": surface_basis,
            "vectors": {
                "hidden": hidden_vectors,
                "surface": surface_vectors,
                "nat_orth_surface": nat_orth_surface,
                "hidden_orth_surface": hidden_orth_surface,
            },
            "counts": counts,
            "definitions": out["definitions"],
        },
        args.out_pt,
    )
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"[counts] {counts}")
    print(
        f"[L{L}] cos(nat,hidden)={layer_summary['cos_nat_hidden']:+.3f} "
        f"cos(nat,surface)={layer_summary['cos_nat_surface']:+.3f} "
        f"retention={layer_summary['nat_retention_after_surface_orth']:.3f}"
    )
    for name in ("nat", "nat_orth_surface", "hidden_orth_surface", "surface"):
        cd = layer_summary["cell_demeaned"][name]
        print(
            f"[{name}] r_lazy_clean={cd['vs_qwen_lazy_surface_clean']['r']:+.3f} "
            f"r_surface_all={cd['vs_surface_any_all']['r']:+.3f} "
            f"auc_clean={layer_summary['surface_clean_auc'][name]['auc']:.3f}"
        )
    print(f"[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_pt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
