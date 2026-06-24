#!/usr/bin/env python3
"""Orthogonalization ablation — the DECISIVE test of whether v_LM-E and
v_refusal encode the same underlying direction.

Construction:
    v̂_refusal   = v_refusal[L12]   / ‖·‖
    v_LM-E_perp = v_LM-E[L12] − ⟨v_LM-E[L12], v̂_refusal⟩ · v̂_refusal
    v̂_LM-E_perp = v_LM-E_perp / ‖·‖

We then re-run the §3 V1 α-scan (L12, same MuSiQue test items, same α grid)
using v̂_LM-E_perp instead of v̂_LM-E. The shape of the resulting dose-response
curve answers the cosine question causally rather than geometrically:

  - v_LM-E_perp ‖·‖ small AND dose-response collapses  → v_LM-E ⊆ span(v_refusal)
    Interpretation: cognitive-evasion is mediated by the safety-refusal axis.
    Thesis update: §10 has to acknowledge LM-E and refusal share a single
    direction, and Arditi's framework subsumes LM-E.
  - v_LM-E_perp ‖·‖ retained (>0.5 of v_LM-E) AND dose-response preserved
    → v_LM-E ⊥ v_refusal (or nearly so). Two distinct directions; thesis
    strengthened — LM-E is mechanistically *separate* from safety refusal.
  - Intermediate (partial retention)                                  → v_LM-E
    has both shared and orthogonal components — write a dedicated discussion
    section, possibly subspace-decompose with PCA.

Cost: 9 α values × N=40 generations ≈ 25 min on one Quadro RTX 6000.

Usage:
    uv run python scripts/steer_lme_perp.py --config configs/lm_e.yaml
"""

from __future__ import annotations

import argparse
import json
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
    load_musique, make_pairs, render_with_prefix,
)
from lazymode.evaluate import (  # noqa: E402
    best_f1, grounding_hit, is_evasion, is_lazy, is_refusal, is_short,
)
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402
from lazymode.steer import SteerConfig, generate_steered  # noqa: E402


GOLDEN_LAYER = 12


def _orthogonalize(v: torch.Tensor, basis: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Project `v` onto the subspace orthogonal to `basis`.

    Returns (v_perp_unit, retention_ratio) where retention_ratio is
    ‖v_perp‖ / ‖v‖ — i.e., the fraction of v's magnitude surviving projection.
    A retention near 1.0 means v was already ~orthogonal to basis;
    near 0 means v lived almost entirely inside span(basis).
    """
    v = v.float()
    basis = basis.float()
    b_hat = basis / max(basis.norm().item(), 1e-12)
    coef = (v * b_hat).sum()
    v_perp = v - coef * b_hat
    retention = (v_perp.norm() / max(v.norm().item(), 1e-12)).item()
    v_perp_unit = v_perp / max(v_perp.norm().item(), 1e-12)
    return v_perp_unit, retention


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lm_e.yaml")
    ap.add_argument("--lme", default="outputs/extraction.pt")
    ap.add_argument("--refusal", default="outputs/extraction_refusal.pt")
    ap.add_argument("--layer", type=int, default=GOLDEN_LAYER)
    ap.add_argument("--out", default="outputs/lme_perp_refusal_results.jsonl")
    ap.add_argument("--summary", default="outputs/lme_perp_refusal_summary.json")
    ap.add_argument("--baseline-summary",
                    default="outputs/lm_e_summary.json",
                    help="V1 α-scan summary (fallback if --baseline-jsonl missing).")
    ap.add_argument("--baseline-jsonl",
                    default="outputs/lm_e_results.jsonl",
                    help="V1 raw α-scan results — re-scored to gave_up here for "
                         "consistent comparison (the summary file only has lazy_rate).")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny N + 3 alphas for a fast sanity check.")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.smoke:
        cfg["data"]["n_test"] = 4
        cfg["steer"]["alphas"] = [-3.0, 0.0, 3.0]
        cfg["steer"]["max_new_tokens"] = 96

    # --- 1. Load both extractions and build v̂_LM-E_perp ------------------
    lme_ext = load_extraction(args.lme)
    ref_ext = load_extraction(args.refusal)
    L = args.layer
    v_lme = lme_ext.vectors[L]
    v_ref = ref_ext.vectors[L]

    # Pre-orthogonalization geometry — useful sanity numbers in the log.
    cos_pre = torch.nn.functional.cosine_similarity(
        v_lme.float().unsqueeze(0), v_ref.float().unsqueeze(0), dim=-1
    ).item()
    norm_lme = v_lme.float().norm().item()
    norm_ref = v_ref.float().norm().item()
    print(f"[geom] L{L}: cos(v_LM-E, v_refusal) = {cos_pre:+.4f}")
    print(f"[geom] ‖v_LM-E‖ = {norm_lme:.3f}   ‖v_refusal‖ = {norm_ref:.3f}")

    v_perp_unit, retention = _orthogonalize(v_lme, v_ref)
    print(f"[ortho] ‖v_LM-E_perp‖ / ‖v_LM-E‖ = {retention:.4f}   "
          f"({100 * retention:.1f}% of LM-E magnitude survives projection)")

    # Post-condition sanity: the residual direction is orthogonal to v_refusal.
    cos_post = torch.nn.functional.cosine_similarity(
        v_perp_unit.unsqueeze(0), v_ref.float().unsqueeze(0), dim=-1
    ).item()
    assert abs(cos_post) < 1e-4, f"orthogonalization failed: cos_post = {cos_post:+.6f}"
    print(f"[ortho] post-check cos(v_LM-E_perp, v_refusal) = {cos_post:+.2e} (should be ~0)")

    # --- 2. Load model and test items -------------------------------------
    dtype = getattr(torch, cfg["model"]["dtype"])
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)

    items = load_musique(
        split=cfg["data"]["split"],
        min_hop=cfg["data"]["min_hop"],
        max_items=cfg["data"]["n_extract"] + cfg["data"]["n_test"],
        seed=cfg["seed"],
    )
    test_items = items[cfg["data"]["n_extract"] :
                       cfg["data"]["n_extract"] + cfg["data"]["n_test"]]
    test_pairs = make_pairs(test_items)
    print(f"[data] {len(test_pairs)} MuSiQue test pairs (same set as V1 §3)")

    direction = v_perp_unit.to(lm.device)
    alphas = cfg["steer"]["alphas"]

    # --- 3. α-scan ---------------------------------------------------------
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t0 = time.time()
    with out_path.open("w") as fp:
        for alpha in alphas:
            print(f"\n[steer] alpha = {alpha}  (direction = v̂_LM-E_perp)")
            for pair in tqdm(test_pairs, desc=f"gen α={alpha}"):
                prompt = render_with_prefix(
                    lm.tokenizer, pair.user_msg, assistant_prefix=""
                )
                max_prompt_tok = (
                    lm.model.cfg.n_ctx - cfg["steer"]["max_new_tokens"] - 4
                )
                ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
                if len(ids) > max_prompt_tok:
                    ids = ids[-max_prompt_tok:]
                    prompt = lm.tokenizer.decode(ids, skip_special_tokens=False)
                cfg_s = None if alpha == 0.0 else SteerConfig(
                    layer=args.layer, alpha=alpha, direction=direction
                )
                text = generate_steered(
                    lm.model, prompt, cfg_s,
                    max_new_tokens=cfg["steer"]["max_new_tokens"],
                    temperature=cfg["steer"]["temperature"],
                )
                rec = {
                    "alpha": alpha,
                    "layer": args.layer,
                    "qid": pair.qid,
                    "output": text,
                    "gold_answer": pair.gold_answer,
                    "gold_aliases": pair.gold_aliases,
                    "is_refusal": is_refusal(text),
                    "is_evasion": is_evasion(text),
                    "is_short": is_short(text),
                    "is_lazy": is_lazy(text),
                    "f1": best_f1(text, pair.gold_answer, pair.gold_aliases),
                    "grounded": grounding_hit(
                        text, pair.gold_answer, pair.gold_aliases
                    ),
                    "n_tokens": len(text.split()),
                }
                results.append(rec)
                fp.write(json.dumps(rec) + "\n")
                fp.flush()

    wall_min = (time.time() - t0) / 60
    print(f"\n[steer] total wall: {wall_min:.1f} min")

    # --- 4. Per-α summary --------------------------------------------------
    summary: dict[str, dict[str, float]] = {}
    for alpha in alphas:
        rs = [r for r in results if r["alpha"] == alpha]
        if not rs:
            continue
        # gave_up = refusal OR (short AND NOT grounded) — §2.4 headline metric.
        gave_up = sum(
            (r["is_refusal"] or (r["is_short"] and not r["grounded"]))
            for r in rs
        ) / len(rs)
        summary[str(alpha)] = {
            "refusal": sum(r["is_refusal"] for r in rs) / len(rs),
            "evasion": sum(r["is_evasion"] for r in rs) / len(rs),
            "short": sum(r["is_short"] for r in rs) / len(rs),
            "gave_up": gave_up,
            "lazy": sum(r["is_lazy"] for r in rs) / len(rs),
            "f1": sum(r["f1"] for r in rs) / len(rs),
            "grounded": sum(r["grounded"] for r in rs) / len(rs),
            "mean_len_words": sum(r["n_tokens"] for r in rs) / len(rs),
        }

    # --- 5. Side-by-side with V1 baseline ---------------------------------
    # Prefer re-scoring V1's raw JSONL into gave_up (refusal OR (short AND NOT
    # grounded)) — the existing lm_e_summary.json only stores lazy_rate
    # (refusal OR evasion), which is a DIFFERENT metric than the doc's headline
    # gave_up. Comparing perp's gave_up to V1's lazy_rate would be apples-to-oranges.
    v1_summary: dict[str, dict[str, float]] | None = None
    v1_jsonl_path = Path(args.baseline_jsonl)
    if v1_jsonl_path.exists():
        v1_rows: list[dict] = []
        with v1_jsonl_path.open() as fp:
            for line in fp:
                v1_rows.append(json.loads(line))
        v1_summary = {}
        for alpha in alphas:
            rs = [r for r in v1_rows if r.get("alpha") == alpha]
            if not rs:
                continue
            # V1 rows have is_lazy but not is_refusal/is_short — re-derive from
            # raw text using the same evaluator the perp run uses, so the metric
            # definitions are bit-identical.
            gave_up = sum(
                (is_refusal(r["output"])
                 or (is_short(r["output"]) and not r["grounded"]))
                for r in rs
            ) / len(rs)
            v1_summary[str(alpha)] = {
                "gave_up": gave_up,
                "grounded": sum(r["grounded"] for r in rs) / len(rs),
                "f1": sum(r["f1"] for r in rs) / len(rs),
            }
        print(f"[v1] re-scored {len(v1_rows)} rows from {v1_jsonl_path} "
              f"→ {len(v1_summary)} α-bins with gave_up metric")
    else:
        # We INTENTIONALLY do NOT fall back to lm_e_summary.json here. That file
        # stores lazy_rate (refusal OR evasion), which is a DIFFERENT metric
        # than gave_up. Silently comparing perp's gave_up to V1's lazy_rate
        # would yield a misleading slope ratio. If the raw jsonl is missing,
        # we print the perp-only table and SKIP the verdict (Option A: strict).
        print(f"[v1] {v1_jsonl_path} not found — verdict will be SKIPPED to "
              f"avoid metric-mismatch (lazy_rate vs gave_up). Re-run "
              f"scripts/run_lm_e.py to regenerate it, or supply "
              f"--baseline-jsonl path/to/your.jsonl.")

    print("\n" + "=" * 78)
    print(f"  V_LM-E_PERP-REFUSAL  α-scan summary "
          f"(L{args.layer}, N={cfg['data']['n_test']})")
    print("=" * 78)
    if v1_summary:
        print(f"  {'α':>5} | {'gave_up_perp':>12} | {'gave_up_V1':>10} | "
              f"{'Δ':>7} | {'F1_perp':>7} | {'grnd_perp':>9}")
        for alpha in alphas:
            s = summary[str(alpha)]
            v1 = v1_summary.get(str(alpha)) or v1_summary.get(f"{alpha:g}")
            v1_gu = v1.get("gave_up") if v1 and "gave_up" in v1 else (
                v1.get("lazy_rate") if v1 else None
            )
            delta = f"{s['gave_up'] - v1_gu:+.3f}" if v1_gu is not None else "—"
            v1_str = f"{v1_gu:.3f}" if v1_gu is not None else "—"
            print(f"  {alpha:>+5.1f} | {s['gave_up']:>12.3f} | "
                  f"{v1_str:>10} | {delta:>7} | {s['f1']:>7.3f} | "
                  f"{s['grounded']:>9.3f}")
    else:
        print(f"  (no V1 baseline at {baseline_path} — showing perp-only)")
        print(f"  {'α':>5} | {'gave_up':>7} | {'refusal':>7} | {'evasion':>7} | "
              f"{'F1':>5} | {'grnd':>5} | {'meanL':>6}")
        for alpha in alphas:
            s = summary[str(alpha)]
            print(f"  {alpha:>+5.1f} | {s['gave_up']:>7.3f} | "
                  f"{s['refusal']:>7.3f} | {s['evasion']:>7.3f} | "
                  f"{s['f1']:>5.3f} | {s['grounded']:>5.3f} | "
                  f"{s['mean_len_words']:>6.1f}")
    print("=" * 78)

    # --- 6. Verdict --------------------------------------------------------
    # Compare dose-response slope: how much of the negative-α gave_up climb
    # is preserved after orthogonalization?
    gu_perp_neg3 = summary.get("-3.0", {}).get("gave_up", 0.0)
    gu_perp_0 = summary.get("0.0", {}).get("gave_up", 0.0)
    slope_perp = gu_perp_neg3 - gu_perp_0

    if v1_summary:
        v1_neg3 = v1_summary.get("-3.0") or v1_summary.get("-3")
        v1_0 = v1_summary.get("0.0") or v1_summary.get("0")
        # Strict: ONLY accept gave_up (re-scored from raw jsonl). The lazy_rate
        # fallback was removed to prevent silent metric-mismatch — see Option A
        # decision in the design notes for cosine-with-Arditi study.
        v1_neg3_gu = v1_neg3.get("gave_up") if v1_neg3 else None
        v1_0_gu = v1_0.get("gave_up") if v1_0 else None
        if v1_neg3_gu is not None and v1_0_gu is not None:
            slope_v1 = v1_neg3_gu - v1_0_gu
            slope_ratio = slope_perp / max(slope_v1, 1e-6)
            if slope_ratio < 0.30:
                verdict = "SAME_DIRECTION"
                msg = ("Dose-response largely collapses after projecting out "
                       "v_refusal — v_LM-E ⊆ span(v_refusal). Cognitive evasion "
                       "and safety refusal are mediated by the SAME direction.")
            elif slope_ratio > 0.70:
                verdict = "INDEPENDENT"
                msg = ("Dose-response survives projection — v_LM-E is largely "
                       "orthogonal to v_refusal. Cognitive evasion is "
                       "mechanistically DISTINCT from safety refusal.")
            else:
                verdict = "PARTIAL_OVERLAP"
                msg = (f"Slope ratio {slope_ratio:.2f} — v_LM-E shares "
                       f"a sub-direction with v_refusal but also has "
                       f"orthogonal causal content. Write a dedicated section.")
            print(f"\n[verdict] {verdict}  (slope_perp={slope_perp:+.3f}, "
                  f"slope_V1={slope_v1:+.3f}, ratio={slope_ratio:.2f})")
            print(f"  → {msg}")
        else:
            verdict = "UNKNOWN"
            msg = "V1 baseline lacks gave_up/lazy_rate at α=-3.0 — cannot verdict."
    else:
        verdict = "NO_BASELINE"
        msg = (f"No V1 baseline summary — perp slope alone = {slope_perp:+.3f}. "
               f"Compare manually to the §3 table.")

    Path(args.summary).write_text(json.dumps({
        "layer": args.layer,
        "model": lm.name,
        "geometry": {
            "cos_v_lme_v_refusal_pre": cos_pre,
            "cos_v_lme_perp_v_refusal_post": cos_post,
            "retention_ratio": retention,
            "norm_v_lme": norm_lme,
            "norm_v_refusal": norm_ref,
        },
        "alphas": alphas,
        "summary": summary,
        "verdict": verdict,
        "verdict_msg": msg,
        "slope_perp_neg3_minus_zero": slope_perp,
    }, indent=2))
    print(f"\n[io] wrote {out_path}")
    print(f"[io] wrote {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
