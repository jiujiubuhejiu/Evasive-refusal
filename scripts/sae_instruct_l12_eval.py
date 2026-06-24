#!/usr/bin/env python3
"""Evaluate the trained Instruct-SAE at L12 against v_LM-E and v_refusal.

This is the rematch of the Base-SAE preflight (sae_preflight*.py).
The Base preflight verdict was PIVOT — Llama-Scope didn't capture v_LM-E.
Now we ask the same questions of our own Instruct-trained SAE:

    Q1. Is real-activation reconstruction quality good?
        (EV ≥ 0.5 is usable; the failed Base preflight had EV = -1698)
    Q2. Mean L0 on real activations near the trained k?
        (Should be ~k by construction; BatchTopK enforces top-k per BATCH,
         so per-token L0 will vary around k but average to k.)
    Q3. Does v_LM-E^L12 encode SIGNIFICANTLY MORE SPARSELY than a random
        unit-norm direction of the same scale?
        (L0(v_LM-E) / L0(random) < 0.5 → "structure captured")
    Q4. Same for v_refusal — does the SAE capture both directions?
        (If yes: dictionary covers both; SAE-feature comparison story is back.
         If only v_refusal: same failure mode as Base SAE; pivot.)
    Q5. Top-firing features for v_LM-E vs v_refusal — do they OVERLAP or
        DISSOCIATE? (Dissociation in feature space = Step 2 anchor.)

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/sae_instruct_l12_eval.py \\
        --sae-path outputs/sae_instruct_l12/final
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

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datasets import load_dataset  # noqa: E402

from lazymode.data import render_with_prefix  # noqa: E402
from lazymode.extract import load_extraction  # noqa: E402
from lazymode.model import load_model  # noqa: E402

CONFIG_PATH = "configs/lm_e.yaml"
LME_PATH = "outputs/extraction.pt"
REFUSAL_PATH = "outputs/extraction_refusal.pt"
LAYER = 12
N_ACT_SAMPLE = 200       # held-out HotpotQA items for real-activation stats
N_RANDOM_NULL = 64       # random unit vectors for null L0 distribution
SEED = 7                 # different from sweep seed → held-out
MAX_CHARS = 6000

OUT_SUMMARY = Path("outputs/sae_instruct_l12_eval.json")


def format_context(context: dict, max_chars: int = MAX_CHARS) -> str:
    chunks: list[str] = []
    total = 0
    for title, sents in zip(context["title"], context["sentences"]):
        body = " ".join(s.strip() for s in sents)
        chunk = f"[{title}]\n{body}"
        if total + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk)
        total += len(chunk) + 2
    return "\n\n".join(chunks)


def collect_l12_activations(lm, items, hook_name, max_prompt_tok) -> torch.Tensor:
    cached: dict = {}

    def capture(act, hook):
        cached["last"] = act[0, -1].detach().float().cpu()

    rows: list[torch.Tensor] = []
    from tqdm import tqdm
    for it in tqdm(items, desc="collect L12 act"):
        user_msg = (
            f"Context: {format_context(it['context'])}\n\n"
            f"Question: {it['question']}"
        )
        prompt = render_with_prefix(lm.tokenizer, user_msg, assistant_prefix="")
        ids = lm.tokenizer(prompt, add_special_tokens=False).input_ids
        if len(ids) > max_prompt_tok:
            ids = ids[-max_prompt_tok:]
        tok_t = torch.tensor([ids], device=lm.device)
        with torch.no_grad():
            lm.model.run_with_hooks(tok_t, return_type=None,
                                    fwd_hooks=[(hook_name, capture)])
        rows.append(cached["last"])
    return torch.stack(rows)  # [N, d_model]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae-path", required=True,
                    help="Directory written by train_instruct_sae_l12.py (e.g. .../final)")
    ap.add_argument("--n-act", type=int, default=N_ACT_SAMPLE)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(CONFIG_PATH))
    dtype = getattr(torch, cfg["model"]["dtype"])

    from sae_lens import SAE
    sae = SAE.load_from_disk(args.sae_path)
    if hasattr(sae, "cfg") and hasattr(sae.cfg, "metadata"):
        meta = sae.cfg.metadata
        hook_from_sae = getattr(meta, "hook_name", None)
        print(f"[sae] hook recorded in SAE: {hook_from_sae}")
    print(f"[sae] d_in={sae.cfg.d_in}, d_sae={sae.cfg.d_sae}")
    sae = sae.to("cuda")

    print("[model] loading Llama-3.1-8B-Instruct ...")
    t0 = time.time()
    lm = load_model(candidates=tuple(cfg["model"]["candidates"]), dtype=dtype)
    print(f"[model] loaded in {time.time()-t0:.1f}s")

    # --- Held-out activations (HotpotQA bridge+hard, different seed) ---
    print(f"[data] HotpotQA bridge+hard, N={args.n_act}, seed={SEED} (held-out)")
    ds = load_dataset("hotpot_qa", "distractor", split="validation")
    items = [r for r in ds if r["type"] == "bridge" and r["level"] == "hard"]
    rng = random.Random(SEED)
    rng.shuffle(items)
    items = items[: args.n_act]
    hook_name = f"blocks.{LAYER}.hook_resid_post"
    max_prompt_tok = lm.model.cfg.n_ctx - 4
    H = collect_l12_activations(lm, items, hook_name, max_prompt_tok)
    H = H.to("cuda")
    print(f"[act] H shape={tuple(H.shape)}, ‖h‖ mean={H.norm(dim=-1).mean():.2f}")

    # --- Q1: reconstruction quality on real activations ---
    with torch.no_grad():
        z = sae.encode(H)
        Hr = sae.decode(z)
    err = (H - Hr).pow(2).sum(-1)
    tot = (H - H.mean(0)).pow(2).sum(-1)
    ev = (1 - err.mean() / tot.mean()).item()
    l0_real = (z != 0).float().sum(-1)

    # b_dec-only baseline: what EV does the SAE get from its constant offset
    # alone, before any feature fires? SAE must beat this floor.
    b_dec = sae.b_dec.detach().float().to(H.device)
    err_bdec = (H - b_dec).pow(2).sum(-1)
    ev_bdec = (1 - err_bdec.mean() / tot.mean()).item()

    print(f"\n[Q1] reconstruction EV   = {ev:.4f}  (≥0.5 usable, ≥0.8 strong)")
    print(f"     b_dec-only baseline = {ev_bdec:.4f}  (SAE must beat this)")
    print(f"     EV gain over b_dec  = {ev - ev_bdec:+.4f}  "
          f"(positive = features contribute)")
    print(f"[Q2] mean L0 on real act = {l0_real.mean():.2f}  "
          f"(should ≈ trained k)")

    # --- Q3 + Q4: direction encoding L0 vs random null ---
    lme = load_extraction(LME_PATH)
    v_lme = lme.vectors[LAYER].float().to("cuda")
    norm_v_lme = v_lme.norm().item()
    v_lme_unit = v_lme / max(norm_v_lme, 1e-8)

    v_refusal_unit = None
    norm_v_ref = None
    if Path(REFUSAL_PATH).exists():
        refusal = load_extraction(REFUSAL_PATH)
        v_ref = refusal.vectors[LAYER].float().to("cuda")
        norm_v_ref = v_ref.norm().item()
        v_refusal_unit = v_ref / max(norm_v_ref, 1e-8)

    # The "scale to match" — use the median activation norm so the encoded
    # direction lives at the same magnitude regime as real residuals.
    target_scale = H.norm(dim=-1).median().item()

    def encode_l0(v_unit: torch.Tensor, scale: float) -> int:
        with torch.no_grad():
            z = sae.encode(v_unit.unsqueeze(0) * scale)
        return int((z != 0).sum().item())

    # Random null distribution at the same scale
    torch.manual_seed(SEED)
    rand_l0s: list[int] = []
    for _ in range(N_RANDOM_NULL):
        v_r = torch.randn(sae.cfg.d_in, device="cuda")
        v_r = v_r / v_r.norm()
        rand_l0s.append(encode_l0(v_r, target_scale))
    rand_l0s_t = torch.tensor(rand_l0s, dtype=torch.float32)
    rand_mean = rand_l0s_t.mean().item()
    rand_std = rand_l0s_t.std().item()

    l0_lme = encode_l0(v_lme_unit, target_scale)
    print(f"\n[Q3] L0(encode(v_LM-E^L{LAYER}))   = {l0_lme}")
    print(f"     random null (N={N_RANDOM_NULL}): {rand_mean:.2f} ± {rand_std:.2f}")
    z_lme = (l0_lme - rand_mean) / max(rand_std, 1e-8)
    ratio_lme = l0_lme / max(rand_mean, 1e-8)
    print(f"     z-score    = {z_lme:+.2f}   (negative = sparser than random)")
    print(f"     L0 ratio   = {ratio_lme:.3f}  (<0.5 = clear structure)")

    l0_ref = None
    z_ref = None
    ratio_ref = None
    if v_refusal_unit is not None:
        l0_ref = encode_l0(v_refusal_unit, target_scale)
        z_ref = (l0_ref - rand_mean) / max(rand_std, 1e-8)
        ratio_ref = l0_ref / max(rand_mean, 1e-8)
        print(f"\n[Q4] L0(encode(v_refusal^L{LAYER})) = {l0_ref}")
        print(f"     z-score    = {z_ref:+.2f}")
        print(f"     L0 ratio   = {ratio_ref:.3f}")

    # --- Q5: top-firing features for each direction ---
    with torch.no_grad():
        z_lme_v = sae.encode(v_lme_unit.unsqueeze(0) * target_scale)[0]
    top_lme = torch.topk(z_lme_v.abs(), k=20)
    top_lme_idx = top_lme.indices.tolist()
    top_lme_val = z_lme_v[top_lme.indices].tolist()
    print(f"\n[Q5] v_LM-E top-20 features:")
    for r, (i, v) in enumerate(zip(top_lme_idx, top_lme_val)):
        print(f"   {r+1:>3}. feat#{i:<6}  z={v:+8.3f}")

    top_ref_idx: list[int] = []
    overlap = None
    if v_refusal_unit is not None:
        with torch.no_grad():
            z_ref_v = sae.encode(v_refusal_unit.unsqueeze(0) * target_scale)[0]
        top_ref = torch.topk(z_ref_v.abs(), k=20)
        top_ref_idx = top_ref.indices.tolist()
        top_ref_val = z_ref_v[top_ref.indices].tolist()
        print(f"\n     v_refusal top-20 features:")
        for r, (i, v) in enumerate(zip(top_ref_idx, top_ref_val)):
            print(f"   {r+1:>3}. feat#{i:<6}  z={v:+8.3f}")
        overlap = len(set(top_lme_idx) & set(top_ref_idx)) / 20
        print(f"\n     v_LM-E ∩ v_refusal top-20 feature overlap = {overlap:.2f}")
        print(f"     (low overlap = dictionary-level dissociation of the two directions)")

    # --- Verdict ---
    if ev >= 0.5 and ratio_lme < 0.5:
        verdict = "PROCEED"
        msg = ("Reconstruction strong AND v_LM-E sparsely encoded. The "
               "Instruct-SAE captures v_LM-E in feature space. SAE-feature "
               "decomposition pathway is viable.")
    elif ev >= 0.3 and ratio_lme < 0.7:
        verdict = "PARTIAL"
        msg = ("Reconstruction usable; v_LM-E partially structured. May need "
               "more training tokens, smaller k, or larger d_sae.")
    else:
        verdict = "PIVOT_AGAIN"
        msg = ("Either reconstruction is weak or v_LM-E indistinguishable from "
               "random in feature space. Even an Instruct-SAE doesn't capture "
               "the direction → stick with direct v_LM-E intervention (Path A).")

    print(f"\n[verdict] {verdict}")
    print(f"  {msg}")

    OUT_SUMMARY.write_text(json.dumps({
        "sae_path": args.sae_path,
        "layer": LAYER,
        "n_held_out": args.n_act,
        "reconstruction_ev": ev,
        "reconstruction_ev_bdec_only": ev_bdec,
        "reconstruction_ev_gain_over_bdec": ev - ev_bdec,
        "mean_l0_real": float(l0_real.mean()),
        "v_lme_raw_norm": norm_v_lme,
        "target_scale": target_scale,
        "l0_v_lme": l0_lme,
        "l0_random_null_mean": rand_mean,
        "l0_random_null_std": rand_std,
        "z_score_v_lme": z_lme,
        "l0_ratio_v_lme": ratio_lme,
        "v_refusal_raw_norm": norm_v_ref,
        "l0_v_refusal": l0_ref,
        "z_score_v_refusal": z_ref,
        "l0_ratio_v_refusal": ratio_ref,
        "top20_features_v_lme": top_lme_idx,
        "top20_features_v_refusal": top_ref_idx,
        "v_lme_v_refusal_overlap_top20": overlap,
        "verdict": verdict,
        "verdict_msg": msg,
    }, indent=2))
    print(f"\n[io] wrote {OUT_SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
