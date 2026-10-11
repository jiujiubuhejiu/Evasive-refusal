#!/usr/bin/env python3
"""Fresh held-out n=200 fine-dose load probe for natural SER.

This is a wrapper-style copy of the existing load probe with two differences:

1. It targets 200 fresh held-out MuSiQue items balanced across hops as
   67/67/66 for hop 2/3/4.
2. It excludes qids already used by the n=150 fine-dose probe, in addition to
   the extraction/test qids excluded by the original probe.

The output prefix is fixed to load_modulation_finedose_n200 so existing n=150
artifacts are never overwritten.
"""

from __future__ import annotations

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

from lazymode.data import _hop_from_id, _musique_snapshot, load_musique, render_with_prefix
from lazymode.model import load_model
from scripts.load_modulation_probe import DIRECTION_FILES, GOLDEN_LAYER, HOPS, SEED, render_context


CONFIG_PATH = "configs/lm_e.yaml"
K_VALUES = (0, 1, 2, 4)
TARGET_COUNTS = {2: 67, 3: 67, 4: 66}
OUT_PREFIX = "load_modulation_finedose_n200"
EXCLUDE_ROW_FILES = (Path("outputs/load_modulation_finedose_probe.jsonl"),)


def read_qids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    with path.open() as fp:
        for line in fp:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = row.get("qid") or row.get("id")
            if qid:
                out.add(str(qid))
    return out


def main() -> int:
    out_pt = Path(f"outputs/{OUT_PREFIX}_resid.pt")
    out_jsonl = Path(f"outputs/{OUT_PREFIX}_probe.jsonl")
    out_summary = Path(f"outputs/{OUT_PREFIX}_summary.json")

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

    units: dict[str, torch.Tensor] = {}
    for name, path in DIRECTION_FILES.items():
        V = torch.load(path, map_location="cpu", weights_only=True)["vectors"].float()
        assert V.shape == (n_layers, d_model), f"{name}: {tuple(V.shape)}"
        units[name] = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    g = torch.Generator().manual_seed(SEED)
    R_rand = torch.randn(n_layers, d_model, generator=g)
    units["random"] = R_rand / R_rand.norm(dim=-1, keepdim=True)
    print(f"[dirs] {sorted(units)}")

    used = {it.qid for it in load_musique(split=cfg["data"]["split"], min_hop=3,
                                          max_items=240, seed=cfg["seed"])}
    extra = set().union(*(read_qids(p) for p in EXCLUDE_ROW_FILES))
    used |= extra
    print(f"[data] excluding {len(used)} qids total")
    print(f"[data] extra excluded previous fine-dose qids: {len(extra)}")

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
            if n_distr < max(K_VALUES):
                continue
            d["_hop"] = hop
            pool.append(d)
    random.Random(SEED).shuffle(pool)
    print(f"[data] candidate pool after held-out exclusions: {len(pool)}")

    selected: list[dict] = []
    dropped_overlong = {h: 0 for h in HOPS}
    counts = {h: 0 for h in HOPS}
    for d in pool:
        h = d["_hop"]
        if counts[h] >= TARGET_COUNTS[h]:
            continue
        ctx = render_context(d["paragraphs"], max(K_VALUES))
        user_msg = f"Context: {ctx}\n\nQuestion: {d['question']}"
        prompt = render_with_prefix(tok, user_msg, assistant_prefix="")
        if len(tok(prompt, add_special_tokens=False).input_ids) > max_prompt_tok:
            dropped_overlong[h] += 1
            continue
        selected.append(d)
        counts[h] += 1
        if all(counts[h] >= TARGET_COUNTS[h] for h in HOPS):
            break
    print(f"[data] selected per hop: {counts}  "
          f"(dropped overlong at k={max(K_VALUES)}: {dropped_overlong})")
    if any(counts[h] < TARGET_COUNTS[h] for h in HOPS):
        print("[warn] some hop bucket under target - proceeding with what fits")

    names_filter = lambda n: n.endswith("hook_resid_post")  # noqa: E731
    n_rows = len(selected) * len(K_VALUES)
    resid = torch.zeros(n_layers, n_rows, d_model, dtype=torch.float32)
    rows: list[dict] = []

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_fp = out_jsonl.open("w")
    t0 = time.time()
    with torch.no_grad():
        for d in tqdm(selected, desc="probe"):
            for k in K_VALUES:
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

    proj = {name: {"dot": torch.einsum("lnd,ld->ln", resid, U)}
            for name, U in units.items()}
    h_norms = resid.norm(dim=-1).clamp_min(1e-8)
    for name in proj:
        proj[name]["cos"] = proj[name]["dot"] / h_norms
    torch.save({"resid": resid, "rows": rows, "projections": proj,
                "config": {"hops": HOPS, "k_distractors": K_VALUES,
                           "target_counts": TARGET_COUNTS, "seed": SEED,
                           "position": "last_prompt_token",
                           "directions": DIRECTION_FILES,
                           "fresh_excluded_qids": len(extra)}},
               out_pt)
    print(f"[io] wrote {out_pt} ({out_pt.stat().st_size/1e6:.0f} MB)")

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
                for k in K_VALUES:
                    rs = [r for r in rows if r["hop"] == h and r["k"] == k]
                    summary["cells"][f"{key}|hop{h}|k{k}"] = cell(rs, key)
            by_qid: dict[str, dict] = {}
            for r in rows:
                by_qid.setdefault(r["qid"], {})[r["k"]] = r[key]
            deltas = [v[max(K_VALUES)] - v[min(K_VALUES)]
                      for v in by_qid.values() if len(v) == len(K_VALUES)]
            n = len(deltas)
            mu = sum(deltas) / n
            sd = (sum((x - mu) ** 2 for x in deltas) / max(n - 1, 1)) ** 0.5
            summary["paired_k"][key] = {"n": n, "mean_delta": mu,
                                        "sem": sd / n ** 0.5,
                                        "t_like": mu / (sd / n ** 0.5 + 1e-12)}

    print(f"\n[L{GOLDEN_LAYER}] cosine cell means (load modulation):")
    print(f"  {'dir':>8} | {'hop':>3} | " +
          " ".join(f"k={k:>5}" for k in K_VALUES))
    for name in ("nat", "deconf", "forced", "refusal", "random"):
        for h in HOPS:
            ms = [summary["cells"][f"cos_{name}|hop{h}|k{k}"]["mean"]
                  for k in K_VALUES]
            print(f"  {name:>8} | {h:>3} | " +
                  " ".join(f"{m:+.4f}" for m in ms))
    print()
    print(f"[paired] within-item dcos (k={max(K_VALUES)} - k={min(K_VALUES)}):")
    for name in ("nat", "deconf", "forced", "refusal", "random"):
        p = summary["paired_k"][f"cos_{name}"]
        print(f"  {name:>8}: d={p['mean_delta']:+.5f} +/- {p['sem']:.5f}  "
              f"(t~{p['t_like']:+.1f}, n={p['n']})")

    out_summary.write_text(json.dumps(summary, indent=2))
    print()
    print(f"[io] wrote {out_jsonl}")
    print(f"[io] wrote {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
