#!/usr/bin/env python3
"""Cognitive-load intensity modulation probe (②a, forward-only).

Borrowed from the numerical-modulation test of arXiv:2604.07729 (their Fig. 3:
vary a quantity, hold prompt structure constant, show the probe tracks the
semantic variable, not surface form). Our semantic variable is COGNITIVE LOAD:

  between-item factor: hop ∈ {2, 3, 4}   (50 fresh MuSiQue dev items each,
                                          disjoint from the 240 extraction/test
                                          qids used elsewhere in the project)
  within-item factor:  k distractor paragraphs ∈ {0, 4, 8}, with ALL supporting
                       paragraphs always included — answerability is guaranteed
                       by construction ("same evidence, bigger haystack").

For each (item, k) rendering we forward once (no generation), cache resid_post
at the LAST PROMPT TOKEN for all 32 layers (the v_nat extraction position),
and record projections onto five unit directions:

  nat      v_LM-E^natural            (outputs/extraction_natural.pt)
  deconf   diligent-PC-deconfounded  (outputs/extraction_natural_deconf.pt)
  forced   forced-prefix baseline    (outputs/extraction.pt)
  refusal  safety-refusal direction  (outputs/extraction_refusal.pt)
  random   seeded gaussian control   (torch seed 0, unit per layer)

Both the raw dot product <h, v̂> and the cosine <h, v̂>/‖h‖ are stored: longer
prompts can inflate ‖h‖ mechanically, so the load effect must survive in
cosine units to count.

Prediction (pre-registered): nat/deconf projections rise with hop and with k;
forced/refusal/random show no comparable ordering.

Outputs:
    outputs/load_modulation_resid.pt     resid + projections, all layers
    outputs/load_modulation_probe.jsonl  one row per (item, k), L12 values
    outputs/load_modulation_summary.json cell means, paired deltas
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    _hop_from_id,
    _musique_snapshot,
    load_musique,
    render_with_prefix,
)
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
HOPS = (2, 3, 4)
DEFAULT_K_DISTRACTORS = (0, 4, 8)
N_PER_HOP = 50
SEED = 0
GOLDEN_LAYER = 12
DIRECTION_FILES = {
    "nat": "outputs/extraction_natural.pt",
    "deconf": "outputs/extraction_natural_deconf.pt",
    "forced": "outputs/extraction.pt",
    "refusal": "outputs/extraction_refusal.pt",
}
DEFAULT_OUT_PREFIX = "load_modulation"


def parse_k_values(raw: str) -> tuple[int, ...]:
    vals = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))
    if len(vals) < 2 or vals[0] < 0:
        raise argparse.ArgumentTypeError("expected at least two nonnegative k values")
    return vals


def render_context(paragraphs: list[dict], k: int) -> str:
    """All supporting paragraphs + first k distractors, original order,
    same chunk format as lazymode.data._format_context."""
    supporting = [p for p in paragraphs if p.get("is_supporting")]
    distractors = [p for p in paragraphs if not p.get("is_supporting")]
    chunks = [f"[{p.get('title', '')}]\n{p.get('paragraph_text', '')}"
              for p in supporting + distractors[:k]]
    return "\n\n".join(chunks)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-values", type=parse_k_values, default=DEFAULT_K_DISTRACTORS,
                    help="comma-separated distractor counts, default 0,4,8")
    ap.add_argument("--out-prefix", default=DEFAULT_OUT_PREFIX,
                    help="outputs/<prefix>_{resid.pt,probe.jsonl,summary.json}")
    args = ap.parse_args()
    k_values = args.k_values
    out_pt = Path(f"outputs/{args.out_prefix}_resid.pt")
    out_jsonl = Path(f"outputs/{args.out_prefix}_probe.jsonl")
    out_summary = Path(f"outputs/{args.out_prefix}_summary.json")

    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    dtype = getattr(torch, cfg["model"]["dtype"])

    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model, tok = lm.model, lm.tokenizer
    n_layers, d_model = model.cfg.n_layers, model.cfg.d_model
    device = next(model.parameters()).device
    max_prompt_tok = model.cfg.n_ctx - 8
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model}")

    # --- directions (unit per layer) --------------------------------------
    units: dict[str, torch.Tensor] = {}
    for name, path in DIRECTION_FILES.items():
        V = torch.load(path, map_location="cpu", weights_only=True)["vectors"].float()
        assert V.shape == (n_layers, d_model), f"{name}: {tuple(V.shape)}"
        units[name] = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    g = torch.Generator().manual_seed(SEED)
    R_rand = torch.randn(n_layers, d_model, generator=g)
    units["random"] = R_rand / R_rand.norm(dim=-1, keepdim=True)
    print(f"[dirs] {sorted(units)}")

    # --- item pool: fresh dev items, disjoint from the 240 used qids ------
    used = {it.qid for it in load_musique(split=cfg["data"]["split"], min_hop=3,
                                          max_items=240, seed=cfg["seed"])}
    print(f"[data] excluding {len(used)} extraction/test qids")

    raw_path = _musique_snapshot() / f"musique_full_v1.0_{cfg['data']['split']}.jsonl"
    pool: list[dict] = []
    with raw_path.open() as fp:
        for line in fp:
            d = json.loads(line)
            if not d.get("answerable", False):
                continue
            hop = _hop_from_id(d["id"])
            if hop not in HOPS or d["id"] in used:
                continue
            n_distr = sum(1 for p in d["paragraphs"] if not p.get("is_supporting"))
            if n_distr < max(k_values):
                continue
            d["_hop"] = hop
            pool.append(d)
    random.Random(SEED).shuffle(pool)
    print(f"[data] candidate pool: {len(pool)} items")

    # Per hop: take the first N_PER_HOP whose LONGEST (k=8) rendering fits.
    selected: list[dict] = []
    dropped_overlong = {h: 0 for h in HOPS}
    counts = {h: 0 for h in HOPS}
    for d in pool:
        h = d["_hop"]
        if counts[h] >= N_PER_HOP:
            continue
        ctx = render_context(d["paragraphs"], max(k_values))
        user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
        prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
        if len(tok(prompt, add_special_tokens=False).input_ids) > max_prompt_tok:
            dropped_overlong[h] += 1
            continue
        selected.append(d)
        counts[h] += 1
        if all(counts[h] >= N_PER_HOP for h in HOPS):
            break
    print(f"[data] selected per hop: {counts}  "
          f"(dropped overlong at k=8: {dropped_overlong})")
    if any(counts[h] < N_PER_HOP for h in HOPS):
        print("[warn] some hop bucket under target — proceeding with what fits")

    # --- forward passes ----------------------------------------------------
    names_filter = lambda n: n.endswith("hook_resid_post")  # noqa: E731
    n_rows = len(selected) * len(k_values)
    resid = torch.zeros(n_layers, n_rows, d_model, dtype=torch.float32)
    rows: list[dict] = []

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_fp = out_jsonl.open("w")
    t0 = time.time()
    with torch.no_grad():
        for d in tqdm(selected, desc="probe"):
            for k in k_values:
                ctx = render_context(d["paragraphs"], k)
                user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
                prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
                tokens = model.to_tokens(prompt, prepend_bos=False).to(device)
                _, cache = model.run_with_cache(
                    tokens, names_filter=names_filter, return_type=None)
                i = len(rows)
                for L in range(n_layers):
                    h = cache[f"blocks.{L}.hook_resid_post"]
                    resid[L, i] = h[0, -1, :].to(torch.float32).cpu()
                del cache

                h12 = resid[GOLDEN_LAYER, i]
                rec = {
                    "qid": d["id"], "hop": d["_hop"], "k": k,
                    "n_ctx_chars": len(ctx),
                    "n_prompt_tokens": int(tokens.shape[1]),
                    "h_norm_L12": float(h12.norm()),
                }
                for name, U in units.items():
                    dot = float(h12 @ U[GOLDEN_LAYER])
                    rec[f"dot_{name}"] = dot
                    rec[f"cos_{name}"] = dot / max(float(h12.norm()), 1e-8)
                rows.append(rec)
                out_fp.write(json.dumps(rec) + "\n")
            out_fp.flush()
    out_fp.close()
    print(f"[done] {n_rows} forwards in {(time.time() - t0)/60:.1f} min")

    # --- all-layer projections + persist -----------------------------------
    proj = {name: {"dot": torch.einsum("lnd,ld->ln", resid, U)}
            for name, U in units.items()}
    h_norms = resid.norm(dim=-1).clamp_min(1e-8)               # [n_layers, n_rows]
    for name in proj:
        proj[name]["cos"] = proj[name]["dot"] / h_norms
    torch.save({"resid": resid, "rows": rows, "projections": proj,
                "config": {"hops": HOPS, "k_distractors": k_values,
                           "n_per_hop": N_PER_HOP, "seed": SEED,
                           "position": "last_prompt_token",
                           "directions": DIRECTION_FILES}},
               out_pt)
    print(f"[io] wrote {out_pt} ({out_pt.stat().st_size/1e6:.0f} MB)")

    # --- cell summary at L12 ------------------------------------------------
    def cell(rs: list[dict], key: str) -> dict:
        xs = [r[key] for r in rs]
        n = len(xs)
        mu = sum(xs) / n
        sd = (sum((x - mu) ** 2 for x in xs) / max(n - 1, 1)) ** 0.5
        return {"n": n, "mean": mu, "sd": sd, "sem": sd / n ** 0.5}

    summary: dict = {"golden_layer": GOLDEN_LAYER, "cells": {}, "paired_k": {}}
    for name in units:
        for unit_kind in ("dot", "cos"):
            key = f"{unit_kind}_{name}"
            for h in HOPS:
                for k in k_values:
                    rs = [r for r in rows if r["hop"] == h and r["k"] == k]
                    summary["cells"][f"{key}|hop{h}|k{k}"] = cell(rs, key)
            # within-item paired delta k_max − k_0
            by_qid: dict[str, dict] = {}
            for r in rows:
                by_qid.setdefault(r["qid"], {})[r["k"]] = r[key]
            deltas = [v[max(k_values)] - v[min(k_values)]
                      for v in by_qid.values() if len(v) == len(k_values)]
            n = len(deltas)
            mu = sum(deltas) / n
            sd = (sum((x - mu) ** 2 for x in deltas) / max(n - 1, 1)) ** 0.5
            summary["paired_k"][key] = {"n": n, "mean_delta": mu,
                                        "sem": sd / n ** 0.5,
                                        "t_like": mu / (sd / n ** 0.5 + 1e-12)}

    print(f"\n[L{GOLDEN_LAYER}] cosine cell means (load modulation):")
    print(f"  {'dir':>8} | {'hop':>3} | " +
          " ".join(f"k={k:>5}" for k in k_values))
    for name in ("nat", "deconf", "forced", "refusal", "random"):
        for h in HOPS:
            ms = [summary["cells"][f"cos_{name}|hop{h}|k{k}"]["mean"]
                  for k in k_values]
            print(f"  {name:>8} | {h:>3} | " +
                  " ".join(f"{m:+.4f}" for m in ms))
    print()
    print(f"[paired] within-item Δcos (k={max(k_values)} - k={min(k_values)}):")
    for name in ("nat", "deconf", "forced", "refusal", "random"):
        p = summary["paired_k"][f"cos_{name}"]
        print(f"  {name:>8}: Δ={p['mean_delta']:+.5f} ± {p['sem']:.5f}  "
              f"(t≈{p['t_like']:+.1f}, n={p['n']})")

    out_summary.write_text(json.dumps(summary, indent=2))
    print()
    print(f"[io] wrote {out_jsonl}")
    print(f"[io] wrote {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
