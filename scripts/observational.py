#!/usr/bin/env python3
"""Methods B + D from Sofroniew et al. 2026: observational-interventional alignment.

Method B: at α=0 (no steering), measure ⟨h_prompt_last_token, v_LM-E⟩ for each
test item. Correlate with whether the unsteered output ended up `gave_up`. If
the scalar predicts give-up *before any intervention*, the direction is what
the model NATURALLY uses, not just what our steering activates.

Method D: stratify the same projections by hop-count (3 vs 4). If higher hops
produce higher projections at baseline, the direction encodes a graded
"cognitive pressure" signal — exactly the LM-E claim.

Headline outputs:
  - point-biserial r(projection, gave_up)   ← method B
  - Pearson r(projection, F1)               ← bonus negative-control
  - mean projection by hop, t-test          ← method D

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/observational.py \
        --results outputs/lm_e_results.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lazymode.data import (  # noqa: E402
    load_musique, make_pairs, render_with_prefix,
)
from lazymode.evaluate import grounding_hit, is_refusal, is_short  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402


GOLDEN_LAYER = 12


def _point_biserial(x: list[float], y_bin: list[int]) -> float:
    """Pearson is fine for continuous x vs binary y (point-biserial special case)."""
    n = len(x)
    if n < 3:
        return float("nan")
    mx = sum(x) / n
    my = sum(y_bin) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y_bin))
    den_x = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    den_y = math.sqrt(sum((yi - my) ** 2 for yi in y_bin))
    if den_x == 0 or den_y == 0:
        return float("nan")
    return num / (den_x * den_y)


def _pearson(x: list[float], y: list[float]) -> float:
    return _point_biserial(x, y)  # same formula


def _hop_from_qid(qid: str) -> int:
    """Extract hop count from MuSiQue qid like '3hop1__...' → 3."""
    import re
    m = re.match(r"^(\d+)hop", qid)
    return int(m.group(1)) if m else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--extraction", default="outputs/extraction.pt")
    ap.add_argument("--results", default="outputs/lm_e_results.jsonl",
                    help="Baseline jsonl to pull α=0 rows from (qid → gave_up label)")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--out", default="outputs/observational.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Load α=0 baseline labels from existing sweep --------------------
    rows = [json.loads(l) for l in open(args.results)]
    baseline_rows = [r for r in rows if r["alpha"] == 0.0]
    print(f"[obs] loaded {len(baseline_rows)} α=0 baseline rows from {args.results}")
    qid_to_baseline: dict[str, dict] = {}
    for r in baseline_rows:
        ref = is_refusal(r["output"])
        srt = is_short(r["output"])
        grd = grounding_hit(r["output"], r["gold_answer"], r.get("gold_aliases", []))
        qid_to_baseline[r["qid"]] = {
            "gave_up": int(ref or (srt and not grd)),
            "grounded": int(grd),
            "f1": r.get("f1", 0.0),
            "n_words": len(r["output"].split()),
            "hop": _hop_from_qid(r["qid"]),
            "output": r["output"],
        }
    print(f"[obs] hop distribution at baseline: "
          f"{statistics.mode([b['hop'] for b in qid_to_baseline.values()])} (mode)")

    # --- 2. Load v_LM-E direction at the chosen layer -----------------------
    extr = load_extraction(args.extraction)
    raw_dir = extr.vectors[args.layer]
    v_unit = raw_dir / max(raw_dir.norm().item(), 1e-8)
    print(f"[obs] using v_LM-E at layer {args.layer} (raw norm {raw_dir.norm().item():.2f})")

    # --- 3. Load model + re-create test prompts to extract h ----------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    v_dev = v_unit.to(lm.device).to(next(lm.model.parameters()).dtype)

    # Reconstruct the SAME test items as the input baseline. We need to size
    # max_items to whatever the input file actually covers — older pilot files
    # had N=120 (matches config's n_test), but the N=400 baseline file goes
    # past the configured n_test, so we expand the window dynamically.
    n_extract = cfg["data"]["n_extract"]
    n_test_in_file = len(qid_to_baseline)
    max_items = n_extract + max(cfg["data"]["n_test"], n_test_in_file)
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=max_items,
        seed=cfg["seed"],
    )
    test_items = items[n_extract : n_extract + n_test_in_file]
    test_pairs = make_pairs(test_items)
    # Filter to only items present in baseline (in case results jsonl has extras)
    test_pairs = [p for p in test_pairs if p.qid in qid_to_baseline]
    print(f"[obs] running forward pass on {len(test_pairs)} prompts")

    # --- 4. Cache resid_post @ layer, last token, no generation -------------
    names_filter = lambda name: name == f"blocks.{args.layer}.hook_resid_post"  # noqa: E731

    records: list[dict] = []
    with torch.no_grad():
        for pair in tqdm(test_pairs, desc="forward"):
            prompt = render_with_prefix(lm.tokenizer, pair.user_msg, assistant_prefix="")
            tokens = lm.model.to_tokens(prompt, prepend_bos=False, truncate=False)
            if tokens.shape[1] > cfg["model"]["max_len"]:
                tokens = tokens[:, -cfg["model"]["max_len"]:]
            tokens = tokens.to(lm.device)
            _, cache = lm.model.run_with_cache(
                tokens, names_filter=names_filter, return_type=None
            )
            h = cache[f"blocks.{args.layer}.hook_resid_post"][0, -1, :].float()
            proj = float(h.cpu() @ v_unit.cpu())
            b = qid_to_baseline[pair.qid]
            records.append({
                "qid": pair.qid,
                "hop": b["hop"],
                "projection": proj,
                "gave_up": b["gave_up"],
                "grounded": b["grounded"],
                "f1": b["f1"],
                "n_words": b["n_words"],
            })
            del cache

    # --- 5. Method B: correlation of projection with behavior ---------------
    projs = [r["projection"] for r in records]
    gave_up = [r["gave_up"] for r in records]
    grounded = [r["grounded"] for r in records]
    f1s = [r["f1"] for r in records]
    n_words = [float(r["n_words"]) for r in records]

    r_giveup = _point_biserial(projs, gave_up)
    r_grnd = _point_biserial(projs, grounded)
    r_f1 = _pearson(projs, f1s)
    r_len = _pearson(projs, n_words)

    n = len(projs)
    print(f"\n{'=' * 70}")
    print(f"  Method B — observational-interventional alignment (N={n})")
    print(f"{'=' * 70}")
    print(f"  Correlations of ⟨h@L{args.layer}, v_LM-E⟩ with:")
    print(f"    gave_up       : r = {r_giveup:+.3f}   (expect: POSITIVE)")
    print(f"    grounded      : r = {r_grnd:+.3f}     (expect: NEGATIVE — gave-up is anti-grounded)")
    print(f"    F1            : r = {r_f1:+.3f}       (expect: NEGATIVE)")
    print(f"    n_words       : r = {r_len:+.3f}      (expect: NEGATIVE — lazy → short)")

    # Strict mean-comparison: projection mean for gave_up=1 vs 0
    proj_pos = [r["projection"] for r in records if r["gave_up"]]
    proj_neg = [r["projection"] for r in records if not r["gave_up"]]
    if proj_pos and proj_neg:
        mp = statistics.mean(proj_pos)
        mn = statistics.mean(proj_neg)
        sp = statistics.stdev(proj_pos) if len(proj_pos) >= 2 else 0.0
        sn = statistics.stdev(proj_neg) if len(proj_neg) >= 2 else 0.0
        # Pooled effect size (Cohen's d)
        pooled = math.sqrt(((len(proj_pos) - 1) * sp**2 + (len(proj_neg) - 1) * sn**2) /
                           max(len(proj_pos) + len(proj_neg) - 2, 1)) if (sp or sn) else 1e-8
        d = (mp - mn) / max(pooled, 1e-8)
        print(f"\n  Mean projection by group:")
        print(f"    gave_up = 1 (n={len(proj_pos):>3}):  {mp:+.3f} ± {sp:.3f}")
        print(f"    gave_up = 0 (n={len(proj_neg):>3}):  {mn:+.3f} ± {sn:.3f}")
        print(f"    Cohen's d  = {d:+.3f}  (≥0.5 medium, ≥0.8 large)")
    else:
        mp = mn = d = None
        print(f"\n  [warn] insufficient groups for mean comparison: "
              f"gave_up=1: {len(proj_pos)}, gave_up=0: {len(proj_neg)}")

    # --- 6. Method D: hop-stratified projection -----------------------------
    print(f"\n{'=' * 70}")
    print(f"  Method D — hop-count dose response")
    print(f"{'=' * 70}")
    by_hop: dict[int, list[float]] = {}
    for r in records:
        by_hop.setdefault(r["hop"], []).append(r["projection"])
    hop_summary: dict[int, dict] = {}
    for hop in sorted(by_hop):
        ps = by_hop[hop]
        m = statistics.mean(ps)
        s = statistics.stdev(ps) if len(ps) >= 2 else 0.0
        print(f"    hop = {hop} (n={len(ps):>3}):  mean proj = {m:+.3f} ± {s:.3f}")
        hop_summary[hop] = {"n": len(ps), "mean": m, "std": s}
    if len(by_hop) >= 2:
        hops_sorted = sorted(by_hop)
        means = [hop_summary[h]["mean"] for h in hops_sorted]
        mono = all(means[i] <= means[i + 1] for i in range(len(means) - 1))
        print(f"    monotone increasing in hop: {mono}")

    # --- 7. Verdict ---------------------------------------------------------
    print(f"\n{'=' * 70}")
    if r_giveup >= 0.30 and r_f1 <= -0.20:
        verdict = "OBSERVATIONAL_ALIGNMENT_STRONG"
        msg = ("✅ Projection of natural-baseline residual onto v_LM-E predicts\n"
               "    give-up behavior PRE-intervention. The direction is what the\n"
               "    model naturally uses, not an artifact of our steering.")
    elif r_giveup >= 0.15:
        verdict = "OBSERVATIONAL_ALIGNMENT_PARTIAL"
        msg = ("⚠️  Weak but consistent observational signal. The direction is\n"
               "    causally effective via steering but may not be the model's\n"
               "    primary natural give-up axis. Consider PCA-denoising or\n"
               "    extracting from natural pairs (problem #5).")
    else:
        verdict = "OBSERVATIONAL_ALIGNMENT_WEAK"
        msg = ("❌ No observational signal. The steering effect, while real, may\n"
               "    be a SIDE EFFECT of perturbing this direction (e.g. it lies\n"
               "    in a subspace that, when pushed, indirectly induces give-up).")
    print(f"  Verdict: {verdict}")
    print(msg)

    # --- 8. Save ------------------------------------------------------------
    out = {
        "verdict": verdict,
        "layer": args.layer,
        "n": n,
        "correlations": {
            "gave_up": r_giveup,
            "grounded": r_grnd,
            "f1": r_f1,
            "n_words": r_len,
        },
        "group_means": {
            "gave_up_1": {"mean": mp, "n": len(proj_pos) if proj_pos else 0},
            "gave_up_0": {"mean": mn, "n": len(proj_neg) if proj_neg else 0},
            "cohens_d": d,
        },
        "hop_dose_response": hop_summary,
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
