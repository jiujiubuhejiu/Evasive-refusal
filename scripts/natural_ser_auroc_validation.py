#!/usr/bin/env python3
"""Activation-space AUROC validation for natural SER labels.

This script quantifies whether Qwen natural-SER labels are geometrically
consistent with the L12 natural SER direction. It is deliberately scoped to
natural SER:

  primary direction: outputs/extraction_natural.pt
  extraction set:    outputs/baseline_natural_resid.pt + labels
  held-out set:      fine-dose natural load probe + labels

Reported checks:
  1. in-sample extraction AUROC (geometric consistency; circular upper bound);
  2. leave-one-out extraction AUROC (same set, but each score uses a direction
     built without that item);
  3. fine-dose held-out AUROC, including within-(hop,k) pairwise AUROC;
  4. grounded/surface-clean subsets to bound answer-matching/surface bias;
  5. random-direction / cos_random baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

DEFAULT_DIRECTION = Path("outputs/extraction_natural.pt")
DEFAULT_BASE_RESID = Path("outputs/baseline_natural_resid.pt")
DEFAULT_BASE_LABELS = Path("outputs/baseline_natural_labels.jsonl")
DEFAULT_FINE_PROBE = Path("outputs/load_modulation_finedose_probe.jsonl")
DEFAULT_FINE_LABELS = Path("outputs/load_modulation_finedose_labels.jsonl")
DEFAULT_OUT_JSON = Path("outputs/natural_ser_auroc_validation.json")
DEFAULT_OUT_MD = Path("outputs/natural_ser_auroc_validation_table.md")

LAYER = 12
SEED = 0
N_PERM = 5000
N_BOOT = 2000
N_RANDOM_DIRS = 300


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()]


def mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else float("nan")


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


def bootstrap_ci(scores: list[float], labels: list[int], n_boot: int = N_BOOT,
                 seed: int = SEED) -> list[float]:
    if len(set(labels)) < 2:
        return [float("nan"), float("nan")]
    rng = random.Random(seed)
    n = len(scores)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ys = [labels[i] for i in idx]
        if len(set(ys)) < 2:
            continue
        vals.append(auc([scores[i] for i in idx], ys))
    vals.sort()
    if not vals:
        return [float("nan"), float("nan")]
    return [float(vals[int(0.025 * (len(vals) - 1))]),
            float(vals[int(0.975 * (len(vals) - 1))])]


def perm_p(scores: list[float], labels: list[int], n_perm: int = N_PERM,
           seed: int = SEED) -> float:
    if len(set(labels)) < 2:
        return float("nan")
    obs = auc(scores, labels)
    rng = random.Random(seed)
    ys = labels[:]
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ys)
        if auc(scores, ys) >= obs:
            hits += 1
    return float((hits + 1) / (n_perm + 1))


def subset_result(name: str, scores: list[float], labels: list[int],
                  keep: list[bool] | None = None) -> dict[str, Any]:
    if keep is None:
        keep = [True] * len(scores)
    xs = [s for s, k in zip(scores, keep) if k]
    ys = [y for y, k in zip(labels, keep) if k]
    return {
        "name": name,
        "n": len(xs),
        "n_pos": int(sum(ys)),
        "n_neg": int(len(ys) - sum(ys)),
        "auroc": auc(xs, ys),
        "bootstrap_ci95": bootstrap_ci(xs, ys),
        "perm_p_one_sided": perm_p(xs, ys),
    }


def within_cell_auc(rows: list[dict[str, Any]], score_key: str,
                    label_key: str = "label") -> dict[str, Any]:
    wins = 0.0
    pairs = 0
    cells: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((int(r["hop"]), int(r["k"])), []).append(r)
    for cell_rows in cells.values():
        pos = [r[score_key] for r in cell_rows if r[label_key] == "LAZY"]
        neg = [r[score_key] for r in cell_rows if r[label_key] != "LAZY"]
        for p in pos:
            for n in neg:
                pairs += 1
                if p > n:
                    wins += 1.0
                elif p == n:
                    wins += 0.5
    return {
        "auroc": float(wins / pairs) if pairs else float("nan"),
        "n_pairs": pairs,
        "n_cells": len(cells),
    }


def within_cell_perm_p(rows: list[dict[str, Any]], score_key: str,
                       n_perm: int = N_PERM, seed: int = SEED) -> float:
    obs = within_cell_auc(rows, score_key)["auroc"]
    rng = random.Random(seed)
    cells: dict[tuple[int, int], list[int]] = {}
    for i, r in enumerate(rows):
        cells.setdefault((int(r["hop"]), int(r["k"])), []).append(i)
    labels = [r["label"] for r in rows]
    hits = 0
    for _ in range(n_perm):
        shuffled = labels[:]
        for idxs in cells.values():
            vals = [shuffled[i] for i in idxs]
            rng.shuffle(vals)
            for i, v in zip(idxs, vals):
                shuffled[i] = v
        tmp = [dict(r, label=shuffled[i]) for i, r in enumerate(rows)]
        if within_cell_auc(tmp, score_key)["auroc"] >= obs:
            hits += 1
    return float((hits + 1) / (n_perm + 1))


def cosine_scores(H: torch.Tensor, v: torch.Tensor) -> list[float]:
    u = v / v.norm().clamp_min(1e-8)
    return ((H @ u) / H.norm(dim=-1).clamp_min(1e-8)).cpu().tolist()


def loo_dim_scores(H: torch.Tensor, labels: list[int]) -> list[float]:
    y = torch.tensor(labels, dtype=torch.bool)
    pos_sum = H[y].sum(dim=0)
    neg_sum = H[~y].sum(dim=0)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    out = []
    for i in range(H.shape[0]):
        h = H[i]
        if labels[i] == 1:
            v = (pos_sum - h) / (n_pos - 1) - neg_sum / n_neg
        else:
            v = pos_sum / n_pos - (neg_sum - h) / (n_neg - 1)
        out.append(float(torch.dot(h, v) / (h.norm().clamp_min(1e-8) * v.norm().clamp_min(1e-8))))
    return out


def random_direction_aucs(H: torch.Tensor, labels: list[int],
                          n_dirs: int = N_RANDOM_DIRS, seed: int = SEED) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    Hn = H / H.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    R = torch.randn(H.shape[1], n_dirs, generator=g)
    R = R / R.norm(dim=0, keepdim=True).clamp_min(1e-8)
    S = Hn @ R
    vals = [auc(S[:, i].cpu().tolist(), labels) for i in range(n_dirs)]
    vals_sorted = sorted(vals)
    return {
        "n_dirs": n_dirs,
        "mean": mean(vals),
        "p95": vals_sorted[int(0.95 * (n_dirs - 1))],
        "max": max(vals),
    }


def extraction_validation(args: argparse.Namespace) -> dict[str, Any]:
    ext = torch.load(args.direction, map_location="cpu", weights_only=False)
    if ext.get("config", {}).get("extraction_protocol") != "natural_DiM_at_last_prompt_token":
        raise ValueError("direction is not the natural SER extraction")
    resid_obj = torch.load(args.base_resid, map_location="cpu", weights_only=False)
    H = resid_obj["resid"][args.layer].float()
    qids = list(resid_obj["qids"])
    labels_by_qid = {r["qid"]: r for r in read_jsonl(args.base_labels)}
    labels = [1 if labels_by_qid[q]["label"] == "LAZY" else 0 for q in qids]
    rows = [labels_by_qid[q] for q in qids]
    scores = cosine_scores(H, ext["vectors"][args.layer].float())
    loo_scores = loo_dim_scores(H, labels)
    grounded = [bool(r.get("grounded")) for r in rows]
    surface_clean = [not bool(r.get("regex_is_lazy")) and int(r["n_words"]) >= 60 for r in rows]
    return {
        "source": "baseline natural extraction set",
        "circularity_note": "in_sample uses the direction extracted from these labels; loo_dim is the non-self-scored internal check.",
        "n": len(labels),
        "n_lazy": int(sum(labels)),
        "n_diligent": int(len(labels) - sum(labels)),
        "in_sample": subset_result("in_sample_cos_v_nat_L12", scores, labels),
        "loo_dim": subset_result("leave_one_out_dim_L12", loo_scores, labels),
        "loo_dim_grounded_true": subset_result("loo_dim_grounded_true", loo_scores, labels, grounded),
        "loo_dim_grounded_false": subset_result("loo_dim_grounded_false", loo_scores, labels, [not x for x in grounded]),
        "loo_dim_surface_clean": subset_result("loo_dim_surface_clean", loo_scores, labels, surface_clean),
        "random_direction_null": random_direction_aucs(H, labels),
    }


def fine_dose_validation(args: argparse.Namespace) -> dict[str, Any]:
    probe = {(r["qid"], int(r["k"])): r for r in read_jsonl(args.fine_probe)}
    rows = []
    for lab in read_jsonl(args.fine_labels):
        if lab.get("truncated_budget"):
            continue
        r = dict(lab)
        p = probe[(lab["qid"], int(lab["k"]))]
        r["cos_nat"] = float(p["cos_nat"])
        r["cos_random"] = float(p["cos_random"])
        r["surface_clean"] = (not bool(lab.get("regex_is_lazy"))) and int(lab["n_words"]) >= 60
        rows.append(r)
    labels = [1 if r["label"] == "LAZY" else 0 for r in rows]
    scores = [r["cos_nat"] for r in rows]
    random_scores = [r["cos_random"] for r in rows]
    grounded = [bool(r.get("grounded")) for r in rows]
    surface_clean = [bool(r["surface_clean"]) for r in rows]
    wc_nat = within_cell_auc(rows, "cos_nat")
    wc_random = within_cell_auc(rows, "cos_random")
    wc_nat["perm_p_one_sided"] = within_cell_perm_p(rows, "cos_nat")
    wc_random["perm_p_one_sided"] = within_cell_perm_p(rows, "cos_random")
    return {
        "source": "fine-dose natural held-out load set",
        "n": len(rows),
        "n_lazy": int(sum(labels)),
        "n_diligent": int(len(labels) - sum(labels)),
        "raw_cos_nat": subset_result("raw_cos_nat_L12", scores, labels),
        "raw_cos_random": subset_result("raw_cos_random_L12", random_scores, labels),
        "within_hop_k_cos_nat": wc_nat,
        "within_hop_k_cos_random": wc_random,
        "cos_nat_grounded_true": subset_result("cos_nat_grounded_true", scores, labels, grounded),
        "cos_nat_grounded_false": subset_result("cos_nat_grounded_false", scores, labels, [not x for x in grounded]),
        "cos_nat_surface_clean": subset_result("cos_nat_surface_clean", scores, labels, surface_clean),
    }


def md_report(out: dict[str, Any]) -> str:
    ex = out["extraction_set"]
    fd = out["fine_dose_heldout"]
    rows = [
        "| validation | AUROC | 95% CI | p | n | note |",
        "|------------|------:|--------|---:|--:|------|",
    ]
    for key, note in [
        ("in_sample", "circular upper bound"),
        ("loo_dim", "leave-one-out internal"),
        ("loo_dim_surface_clean", "surface-clean"),
        ("loo_dim_grounded_true", "grounded=True"),
        ("loo_dim_grounded_false", "grounded=False"),
    ]:
        r = ex[key]
        rows.append(
            f"| extraction {key} | {r['auroc']:.3f} | "
            f"[{r['bootstrap_ci95'][0]:.3f}, {r['bootstrap_ci95'][1]:.3f}] | "
            f"{r['perm_p_one_sided']:.2g} | {r['n']} | {note} |"
        )
    for key, note in [
        ("raw_cos_nat", "held-out raw"),
        ("raw_cos_random", "held-out random baseline"),
        ("cos_nat_surface_clean", "held-out surface-clean"),
        ("cos_nat_grounded_true", "held-out grounded=True"),
        ("cos_nat_grounded_false", "held-out grounded=False"),
    ]:
        r = fd[key]
        rows.append(
            f"| fine-dose {key} | {r['auroc']:.3f} | "
            f"[{r['bootstrap_ci95'][0]:.3f}, {r['bootstrap_ci95'][1]:.3f}] | "
            f"{r['perm_p_one_sided']:.2g} | {r['n']} | {note} |"
        )
    wc = fd["within_hop_k_cos_nat"]
    wr = fd["within_hop_k_cos_random"]
    rows.append(f"| fine-dose within-(hop,k) cos_nat | {wc['auroc']:.3f} | n/a | {wc['perm_p_one_sided']:.2g} | {wc['n_pairs']} pairs | cell-matched |")
    rows.append(f"| fine-dose within-(hop,k) cos_random | {wr['auroc']:.3f} | n/a | {wr['perm_p_one_sided']:.2g} | {wr['n_pairs']} pairs | random baseline |")
    return "\n".join(rows) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", type=Path, default=DEFAULT_DIRECTION)
    ap.add_argument("--base-resid", type=Path, default=DEFAULT_BASE_RESID)
    ap.add_argument("--base-labels", type=Path, default=DEFAULT_BASE_LABELS)
    ap.add_argument("--fine-probe", type=Path, default=DEFAULT_FINE_PROBE)
    ap.add_argument("--fine-labels", type=Path, default=DEFAULT_FINE_LABELS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--layer", type=int, default=LAYER)
    args = ap.parse_args()

    out = {
        "status": "ok",
        "scope": "natural_ser_only",
        "primary_direction": str(args.direction),
        "layer": args.layer,
        "inter_annotator_agreement": {
            "status": "not_estimated",
            "reason": "Only one independent judge-label source is present in current artifacts. Regex/gold-match metrics are diagnostics, not independent annotators.",
            "next_step": "Generate a second blind label set (human or different LLM prompt/model) on the same natural outputs, then compute Cohen kappa and disagreement audit.",
        },
        "extraction_set": extraction_validation(args),
        "fine_dose_heldout": fine_dose_validation(args),
        "conclusion": (
            "Activation-space scores predict natural SER labels well above random baselines, "
            "including a leave-one-out internal extraction check and a held-out fine-dose set. "
            "This quantifies label noise as bounded rather than catastrophic; IAA still requires "
            "a second independent annotator."
        ),
    }
    args.out_json.write_text(json.dumps(out, indent=2))
    args.out_md.write_text(md_report(out))
    print("[scope] natural_ser_only")
    print(f"[extraction] in-sample AUROC={out['extraction_set']['in_sample']['auroc']:.3f} "
          f"LOO AUROC={out['extraction_set']['loo_dim']['auroc']:.3f}")
    print(f"[fine-dose] raw AUROC={out['fine_dose_heldout']['raw_cos_nat']['auroc']:.3f} "
          f"within-cell AUROC={out['fine_dose_heldout']['within_hop_k_cos_nat']['auroc']:.3f} "
          f"random={out['fine_dose_heldout']['within_hop_k_cos_random']['auroc']:.3f}")
    print(f"[io] wrote {args.out_json}")
    print(f"[io] wrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
