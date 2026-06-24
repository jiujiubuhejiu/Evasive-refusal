#!/usr/bin/env python3
"""§16 Tier-1.4 — Observational alignment under the LAZY_PREFIX regime.

The published observational.py runs the natural baseline (no assistant prefix);
its verdict was OBSERVATIONAL_ALIGNMENT_WEAK at α=0. §16 operates in a different
regime — items are forced through LAZY_PREFIX. So the right observational test
for §16's "stress-state axis" reframe is:

    Within the LAZY_PREFIX regime, does ⟨h, v̂_LM-E⟩ at the prefix-last token
    correlate with the natural variation in continuation behavior across items?

Forward pass on the SAME items[n_extract : n_extract+args.n] used by
necessity_lazy_prefix.py, render each with LAZY_PREFIX, cache resid_post @ L12
at the last prefix token, compute projection onto v̂_LM-E, then pair with
A_lazy_nohook outcomes from necessity_lazy_prefix.jsonl (those are the same
items, same regime, no hook).

If the "stress-state axis" reframe is right we expect:
    - higher projection ↔ shorter continuation
    - higher projection ↔ less grounded
    - higher projection ↔ more likely short_cont=1
    - higher projection ↔ more likely evasion_cont=1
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
    LAZY_PREFIX, load_musique, make_pairs, render_with_prefix,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402


GOLDEN_LAYER = 12


def _point_biserial(x: list[float], y_bin: list[int]) -> float:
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


def _spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation (no scipy needed)."""
    def rank(vs: list[float]) -> list[float]:
        ix = sorted(range(len(vs)), key=lambda i: vs[i])
        r = [0.0] * len(vs)
        i = 0
        while i < len(vs):
            j = i
            while j + 1 < len(vs) and vs[ix[j + 1]] == vs[ix[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[ix[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    return _point_biserial(rx, ry)


def _hop_from_qid(qid: str) -> int:
    import re
    m = re.match(r"^(\d+)hop", qid)
    return int(m.group(1)) if m else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--extraction", default="outputs/extraction.pt")
    ap.add_argument("--necessity_jsonl",
                    default="outputs/necessity_lazy_prefix.jsonl",
                    help="Provides A_lazy_nohook outcomes paired by qid")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="outputs/observational_lazy_prefix.json")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))

    # --- 1. Pull A_lazy_nohook outcomes from necessity jsonl ---------------
    a_rows = []
    with open(args.necessity_jsonl) as fp:
        for line in fp:
            r = json.loads(line)
            if r["condition"] == "A_lazy_nohook":
                a_rows.append(r)
    qid_to_a: dict[str, dict] = {}
    for r in a_rows:
        qid_to_a[r["qid"]] = {
            "grounded": int(r["grounded_cont"]),
            "n_words": int(r["n_words_cont"]),
            "f1": float(r["f1_cont"]),
            "short": int(r["is_short_cont"]),
            "refusal": int(r["is_refusal_cont"]),
            "evasion": int(r["is_evasion_cont"]),
            "hop": _hop_from_qid(r["qid"]),
        }
    print(f"[obs-lazy] loaded {len(qid_to_a)} A_lazy_nohook outcomes")

    # --- 2. Load v_LM-E direction at L12 -----------------------------------
    extr = load_extraction(args.extraction)
    raw_dir = extr.vectors[args.layer]
    v_unit = raw_dir / max(raw_dir.norm().item(), 1e-8)
    print(f"[obs-lazy] using v_LM-E at L{args.layer} (raw norm {raw_dir.norm().item():.2f})")

    # --- 3. Load model + items (SAME slice the necessity script used) ------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    v_cpu = v_unit.cpu()

    n_extract = cfg["data"]["n_extract"]
    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=n_extract + args.n,
        seed=cfg["seed"],
    )
    test_items = items[n_extract : n_extract + args.n]
    pairs = make_pairs(test_items)
    pairs = [p for p in pairs if p.qid in qid_to_a]
    print(f"[obs-lazy] forwarding {len(pairs)} items under LAZY_PREFIX")

    # --- 4. Forward pass under LAZY_PREFIX, cache resid_post @ L12 ---------
    names_filter = lambda n: n == f"blocks.{args.layer}.hook_resid_post"  # noqa: E731

    records: list[dict] = []
    with torch.no_grad():
        for pair in tqdm(pairs, desc="forward(LAZY)"):
            prompt = render_with_prefix(lm.tokenizer, pair.user_msg,
                                        assistant_prefix=LAZY_PREFIX)
            tokens = lm.model.to_tokens(prompt, prepend_bos=False, truncate=False)
            if tokens.shape[1] > cfg["model"]["max_len"]:
                tokens = tokens[:, -cfg["model"]["max_len"]:]
            tokens = tokens.to(lm.device)
            _, cache = lm.model.run_with_cache(
                tokens, names_filter=names_filter, return_type=None
            )
            h = cache[f"blocks.{args.layer}.hook_resid_post"][0, -1, :].float().cpu()
            proj = float(h @ v_cpu)
            a = qid_to_a[pair.qid]
            records.append({
                "qid": pair.qid,
                "hop": a["hop"],
                "projection": proj,
                **{k: a[k] for k in ("grounded", "n_words", "f1", "short",
                                     "refusal", "evasion")},
            })
            del cache

    # --- 5. Correlations + group means -------------------------------------
    projs = [r["projection"] for r in records]
    n = len(projs)
    print(f"\n[obs-lazy] projection summary (n={n}):")
    print(f"   mean={statistics.mean(projs):+.3f}  std={statistics.stdev(projs):.3f}  "
          f"min={min(projs):+.3f}  max={max(projs):+.3f}")

    cors_pearson = {}
    cors_spearman = {}
    for key, expected_sign in [
        ("short",    "+ (high proj → short)"),
        ("evasion",  "+ (high proj → evasion)"),
        ("refusal",  "+ (high proj → refusal)"),
        ("grounded", "− (high proj → less grounded)"),
        ("f1",       "− (high proj → worse F1)"),
        ("n_words",  "− (high proj → shorter)"),
    ]:
        y = [float(r[key]) for r in records]
        cors_pearson[key] = _point_biserial(projs, y)
        cors_spearman[key] = _spearman(projs, y)

    print(f"\n{'=' * 78}")
    print(f"  Method-B (lazy-regime) — correlations with ⟨h@L{args.layer}, v̂_LM-E⟩  (n={n})")
    print(f"{'=' * 78}")
    for key, sign in [("short", "+"), ("evasion", "+"), ("refusal", "+"),
                      ("grounded", "−"), ("f1", "−"), ("n_words", "−")]:
        pe = cors_pearson[key]
        sp = cors_spearman[key]
        sig = " *" if abs(pe) >= 0.20 else ""
        print(f"   {key:10s}  Pearson r = {pe:+.3f}   Spearman ρ = {sp:+.3f}   "
              f"(expected {sign}){sig}")

    # --- 6. Tertile split on projection ------------------------------------
    sorted_by_proj = sorted(records, key=lambda r: r["projection"])
    third = n // 3
    bottom = sorted_by_proj[:third]
    middle = sorted_by_proj[third:2 * third]
    top = sorted_by_proj[2 * third:]

    def grp_mean(rs: list[dict], key: str) -> float:
        return float("nan") if not rs else statistics.mean(float(r[key]) for r in rs)

    print(f"\n{'=' * 78}")
    print(f"  Tertile split on projection (low / mid / high)")
    print(f"{'=' * 78}")
    print(f"  {'metric':10s}  {'LOW (n=' + str(len(bottom)) + ')':>14s}   "
          f"{'MID (n=' + str(len(middle)) + ')':>14s}   "
          f"{'HIGH (n=' + str(len(top)) + ')':>14s}    Δ(high-low)")
    tertile_means: dict[str, dict] = {}
    for key in ("grounded", "f1", "short", "evasion", "refusal", "n_words",
                "projection"):
        lo = grp_mean(bottom, key)
        mi = grp_mean(middle, key)
        hi = grp_mean(top, key)
        d = hi - lo
        print(f"  {key:10s}  {lo:>14.3f}   {mi:>14.3f}   {hi:>14.3f}    {d:+.3f}")
        tertile_means[key] = {"low": lo, "mid": mi, "high": hi, "delta": d}

    # --- 7. Hop dose-response ---------------------------------------------
    print(f"\n{'=' * 78}")
    print(f"  Hop-count dose-response on projection")
    print(f"{'=' * 78}")
    by_hop: dict[int, list[float]] = {}
    for r in records:
        by_hop.setdefault(r["hop"], []).append(r["projection"])
    hop_summary: dict[int, dict] = {}
    for hop in sorted(by_hop):
        ps = by_hop[hop]
        m = statistics.mean(ps)
        s = statistics.stdev(ps) if len(ps) >= 2 else 0.0
        print(f"   hop = {hop} (n={len(ps):>3}):  mean projection = {m:+.3f} ± {s:.3f}")
        hop_summary[hop] = {"n": len(ps), "mean": m, "std": s}

    # --- 8. Verdict --------------------------------------------------------
    r_short = cors_pearson["short"]
    r_grnd = cors_pearson["grounded"]
    r_nwords = cors_pearson["n_words"]

    print(f"\n{'=' * 78}")
    sign_ok = (r_short > 0 and r_grnd < 0 and r_nwords < 0)
    strong = (r_short >= 0.25 or r_nwords <= -0.25)
    moderate = (r_short >= 0.15 or r_nwords <= -0.15)
    if sign_ok and strong:
        verdict = "LAZY_REGIME_OBSERVATIONAL_STRONG"
        msg = ("✅ In the LAZY_PREFIX regime, ⟨h, v̂⟩ predicts shorter, less-grounded\n"
               "    continuations BEFORE any hook fires. v̂ tracks natural item-level\n"
               "    stress that the prefix amplifies — direct support for §16.3.2's\n"
               "    'stress-state axis' reframe.")
    elif sign_ok and moderate:
        verdict = "LAZY_REGIME_OBSERVATIONAL_PARTIAL"
        msg = ("⚠️  Signs match the stress-state reframe but magnitudes are modest.\n"
               "    v̂ has *some* observational alignment in this regime, consistent\n"
               "    with direction-specific length collapse (Tier 1.1) but weaker as\n"
               "    a per-item predictor.")
    else:
        verdict = "LAZY_REGIME_OBSERVATIONAL_WEAK"
        msg = ("❌ ⟨h, v̂⟩ at the prefix-last token does NOT linearly predict A-condition\n"
               "    outcomes within the LAZY regime. The §16 causal effect is real but\n"
               "    largely orthogonal to per-item natural variation — v̂ acts more like\n"
               "    a globally-pushable knob than a per-item state read-out.")
    print(f"  Verdict: {verdict}")
    print(msg)
    print(f"{'=' * 78}")

    # --- 9. Save ----------------------------------------------------------
    out = {
        "verdict": verdict,
        "layer": args.layer,
        "n": n,
        "regime": "LAZY_PREFIX (matches necessity_lazy_prefix.py A condition)",
        "lazy_prefix": LAZY_PREFIX,
        "correlations_pearson": cors_pearson,
        "correlations_spearman": cors_spearman,
        "tertile_means": tertile_means,
        "hop_dose_response": hop_summary,
        "projection_stats": {
            "mean": statistics.mean(projs), "std": statistics.stdev(projs),
            "min": min(projs), "max": max(projs),
        },
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n[io] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
