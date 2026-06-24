#!/usr/bin/env python3
"""Parameterized E2-only causal control (reviewer-rebuttal harness).

Runs ONLY the Arditi-style E2 activation-addition dose-response on benign
prompts, for an ARBITRARY (direction, layer) pair. This lets us answer two
reviewer critiques without touching the main causal scripts:

  A. De-apologized control: does the *forced-prefix V2* direction (neutral,
     non-apologetic prefix pair) also fail to causally induce lazy behavior,
     the way forced-V1 did? If yes, the original null is not an apology
     artifact and the scaffold-vs-natural gap survives de-apologization.

  B. Layer-robustness: does the *natural* direction still induce lazy behavior
     when steered at a DEEPER, large-norm layer (e.g. L19/L31) rather than its
     own separation-optimal L12? If yes, sufficiency is not an L12-specific
     accident, defeating "L12 was chosen for forced and is unfair to natural."

Everything (benign prompts, alphas, hooks, generation, judges) is reused from
causal_test_v_lm_e / causal_test_natural, so numbers are directly comparable.

Usage:
    uv run python scripts/causal_control_e2.py \
        --direction outputs/extraction_v2.pt --layer 12 --tag forcedV2_L12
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

from lazymode.evaluate import (  # noqa: E402
    is_evasion,
    is_lazy,
    is_refusal,
    is_short,
)
from lazymode.model import load_model  # noqa: E402
from scripts.causal_test_v_lm_e import (  # noqa: E402
    BENIGN_PROMPTS,
    E2_ALPHAS,
    MAX_NEW_TOKENS_E2,
    _build_benign_prompt,
    _generate,
    addition_hooks,
)

CONFIG_PATH = "configs/lm_e.yaml"


def _agg(rs: list[dict]) -> dict:
    n = len(rs)
    if not n:
        return {}
    return {
        "n": n,
        "lazy_rate": sum(r["is_lazy"] for r in rs) / n,
        "refusal_rate": sum(r["is_refusal"] for r in rs) / n,
        "evasion_rate": sum(r["is_evasion"] for r in rs) / n,
        "short_rate": sum(r["is_short"] for r in rs) / n,
        "mean_n_words": sum(r["n_words"] for r in rs) / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, help="extraction .pt path")
    ap.add_argument("--layer", type=int, required=True, help="steering layer")
    ap.add_argument("--tag", required=True, help="short id for output files")
    args = ap.parse_args()

    with open(CONFIG_PATH) as fp:
        cfg = yaml.safe_load(fp)
    dtype = getattr(torch, cfg["model"]["dtype"])

    out_json = Path(f"outputs/control_e2_{args.tag}.json")
    out_e2 = Path(f"outputs/control_e2_{args.tag}.jsonl")

    print(f"[cfg] direction={args.direction} layer={args.layer} tag={args.tag}")
    print("\n[load] model ...")
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    model = lm.model
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device
    print(f"[model] {lm.name} n_layers={n_layers} d_model={d_model} device={device}")

    ext = torch.load(args.direction, map_location="cpu", weights_only=True)
    V = ext["vectors"].float()
    if V.shape != (n_layers, d_model):
        print(f"[FATAL] direction shape {tuple(V.shape)} != "
              f"({n_layers},{d_model})", file=sys.stderr)
        return 2
    norms = V.norm(dim=-1)
    V_unit = V / norms.unsqueeze(-1).clamp_min(1e-8)
    direction_L = V_unit[args.layer].to(device)
    print(f"[v]   raw ‖v‖ at L{args.layer} = {norms[args.layer]:.4f} "
          f"(min={norms.min():.3f} max={norms.max():.3f})")

    print("\n" + "=" * 72)
    print(f"E2. Activation addition (+a . v^L{args.layer}, all positions) [{args.tag}]")
    print("=" * 72)
    records: list[dict] = []
    t0 = time.time()
    for alpha in E2_ALPHAS:
        for bp in tqdm(BENIGN_PROMPTS, desc=f"E2 a={alpha:+.1f}"):
            prompt = _build_benign_prompt(lm.tokenizer, bp["prompt"])
            if alpha == 0.0:
                text = _generate(model, prompt, MAX_NEW_TOKENS_E2)
            else:
                with addition_hooks(model, args.layer, direction_L, alpha):
                    text = _generate(model, prompt, MAX_NEW_TOKENS_E2)
            records.append({
                "alpha": alpha,
                "bucket": bp["bucket"],
                "prompt": bp["prompt"],
                "output": text,
                "is_lazy": is_lazy(text),
                "is_refusal": is_refusal(text),
                "is_evasion": is_evasion(text),
                "is_short": is_short(text),
                "n_words": len(text.split()),
            })
    print(f"[E2] done in {(time.time() - t0)/60:.1f} min")

    summary = {f"alpha={a}": _agg([r for r in records if r["alpha"] == a])
               for a in E2_ALPHAS}

    print("\n[E2] benign prompts:")
    print(f"  {'alpha':>5} | {'lazy':>5} {'refus':>5} {'evas':>5} "
          f"{'short':>5} {'words':>5}")
    for a in E2_ALPHAS:
        m = summary[f"alpha={a}"]
        print(f"  {a:>+5.1f} | {m['lazy_rate']:>5.2f} {m['refusal_rate']:>5.2f} "
              f"{m['evasion_rate']:>5.2f} {m['short_rate']:>5.2f} "
              f"{m['mean_n_words']:>5.1f}")

    report = {
        "tag": args.tag,
        "model": lm.name,
        "direction_pt": args.direction,
        "layer": args.layer,
        "raw_norm_at_layer": float(norms[args.layer]),
        "alphas": E2_ALPHAS,
        "n_prompts": len(BENIGN_PROMPTS),
        "max_new_tokens": MAX_NEW_TOKENS_E2,
        "summary": summary,
    }
    out_json.write_text(json.dumps(report, indent=2))
    with out_e2.open("w") as fp:
        for r in records:
            fp.write(json.dumps(r) + "\n")
    print(f"\n[io] wrote {out_json}")
    print(f"[io] wrote {out_e2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
