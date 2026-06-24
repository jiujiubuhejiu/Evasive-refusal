#!/usr/bin/env python3
"""Eval the trailing-32 SAE on held-out UC + HQ trailing-32 activations.

Reports two slices per source:
    - ALL 32 trailing positions
    - LAST position only (offset 31; the position the universal SAEs failed at)

Plus cross-source feature overlap at the last position.

Acceptance bar (set 2026-05-22):
    last-token alive ≥ 4 000  (50× improvement over 87-alive universal SAE)
    EV at last token ≥ 0.5 on both UC and HQ

Usage:
    CUDA_VISIBLE_DEVICES=<gpu> uv run python scripts/eval_trailing32_sae.py \\
        --ckpt outputs/sae_trailing32/<run_id>/final_<n>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sae_lens import TrainingSAE  # noqa: E402

TEST_PATH = Path("data/sae_train_trailing32/test.pt")
META_PATH = Path("data/sae_train_trailing32/test_meta.json")
OUT_JSON = Path("outputs/sae_trailing32_eval.json")
TRAIL_K = 32


def encode_and_stats(sae, H: torch.Tensor, label: str) -> dict:
    with torch.no_grad():
        z = sae.encode(H)
        Hr = sae.decode(z)
        err = (H - Hr).pow(2).sum(-1)
        tot = (H - H.mean(0)).pow(2).sum(-1)
        ev = (1 - err.mean() / tot.mean()).item()
        b_dec = sae.b_dec.detach().float()
        err_bdec = (H - b_dec).pow(2).sum(-1)
        ev_bdec = (1 - err_bdec.mean() / tot.mean()).item()
        l0 = (z != 0).float().sum(-1).mean().item()
        feat_fired = (z != 0).any(dim=0)
        n_dead = int((~feat_fired).sum().item())
        d_sae = z.shape[-1]
        n_alive = d_sae - n_dead
    return {
        "label": label,
        "n_rows": H.shape[0],
        "ev": ev,
        "ev_bdec": ev_bdec,
        "ev_gain": ev - ev_bdec,
        "mean_L0": l0,
        "n_alive": n_alive,
        "n_dead": n_dead,
        "d_sae": d_sae,
        "frac_dead": n_dead / d_sae,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True,
                    help="path to final_<n>/ directory")
    ap.add_argument("--test", default=str(TEST_PATH))
    ap.add_argument("--meta", default=str(META_PATH))
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    print(f"[ckpt] {ckpt}")
    sae = TrainingSAE.load_from_disk(str(ckpt)).to("cuda")
    print(f"[sae] d_sae={sae.cfg.d_sae}  arch={sae.cfg.architecture()}")

    test_path = Path(args.test)
    if not test_path.exists():
        print(f"[err] {test_path} not found")
        return 1
    H = torch.load(test_path, weights_only=False).to("cuda")
    meta = json.loads(Path(args.meta).read_text())
    print(f"[test] H={tuple(H.shape)}  {len(meta)} prompts")

    n_prompts = len(meta)
    assert H.shape[0] == n_prompts * TRAIL_K, f"{H.shape[0]} vs {n_prompts*TRAIL_K}"

    # Per-source row masks ------------------------------------------------
    src_per_prompt = [m["source"] for m in meta]
    src_per_row = [src for src in src_per_prompt for _ in range(TRAIL_K)]
    uc_rows = torch.tensor([s == "uc_test" for s in src_per_row], device="cuda")
    hq_rows = torch.tensor([s == "hq_test" for s in src_per_row], device="cuda")

    H_uc = H[uc_rows]   # [N_uc*32, d_in]
    H_hq = H[hq_rows]
    print(f"[split] UC rows={H_uc.shape[0]}  HQ rows={H_hq.shape[0]}")

    # Last-position rows: every (TRAIL_K - 1 + 32*k) for k in range(n_prompts)
    last_pos_idx_uc = torch.arange(TRAIL_K - 1, H_uc.shape[0], TRAIL_K, device="cuda")
    last_pos_idx_hq = torch.arange(TRAIL_K - 1, H_hq.shape[0], TRAIL_K, device="cuda")
    H_uc_last = H_uc[last_pos_idx_uc]
    H_hq_last = H_hq[last_pos_idx_hq]
    print(f"[last] UC last={H_uc_last.shape[0]}  HQ last={H_hq_last.shape[0]}")

    # --- all-positions stats -------------------------------------------------
    s_uc_all = encode_and_stats(sae, H_uc, "UC all-positions")
    s_hq_all = encode_and_stats(sae, H_hq, "HQ all-positions")
    # --- last-token stats ----------------------------------------------------
    s_uc_last = encode_and_stats(sae, H_uc_last, "UC last-token")
    s_hq_last = encode_and_stats(sae, H_hq_last, "HQ last-token")

    # Cross-source last-token overlap
    with torch.no_grad():
        z_uc_last = sae.encode(H_uc_last)
        z_hq_last = sae.encode(H_hq_last)
        fired_uc = (z_uc_last != 0).any(dim=0)
        fired_hq = (z_hq_last != 0).any(dim=0)
        n_uc_only = int((fired_uc & ~fired_hq).sum().item())
        n_hq_only = int((~fired_uc & fired_hq).sum().item())
        n_shared = int((fired_uc & fired_hq).sum().item())
        n_dead_both = int((~fired_uc & ~fired_hq).sum().item())

    # Last-token L0 ratio per source (the original UC-bias question)
    l0_ratio = s_uc_last["mean_L0"] / max(s_hq_last["mean_L0"], 1e-6)

    print()
    print("=== Per-source stats ===")
    for s in (s_uc_all, s_hq_all, s_uc_last, s_hq_last):
        print(f"  [{s['label']:24s}]  L0={s['mean_L0']:6.2f}  "
              f"EV={s['ev']:+.4f}  b_dec={s['ev_bdec']:+.4f}  "
              f"alive={s['n_alive']:>5} / {s['d_sae']}  "
              f"({s['frac_dead']*100:4.1f}% dead)")
    print()
    print("=== Last-token cross-source overlap ===")
    print(f"  UC-only:    {n_uc_only:>5}")
    print(f"  HQ-only:    {n_hq_only:>5}")
    print(f"  Shared:     {n_shared:>5}")
    print(f"  Dead-both:  {n_dead_both:>5}  ({n_dead_both/sae.cfg.d_sae*100:4.1f}%)")
    print(f"  Alive anywhere (UC ∪ HQ): {n_uc_only + n_hq_only + n_shared}")
    print()
    print("=== Acceptance bar check ===")
    bar_alive = 4000
    bar_ev = 0.5
    last_alive_uc_pass = s_uc_last["n_alive"] >= bar_alive
    last_alive_hq_pass = s_hq_last["n_alive"] >= bar_alive
    last_ev_uc_pass = s_uc_last["ev"] >= bar_ev
    last_ev_hq_pass = s_hq_last["ev"] >= bar_ev
    print(f"  last-token alive (UC) ≥ {bar_alive}: {s_uc_last['n_alive']}  "
          f"{'PASS' if last_alive_uc_pass else 'FAIL'}")
    print(f"  last-token alive (HQ) ≥ {bar_alive}: {s_hq_last['n_alive']}  "
          f"{'PASS' if last_alive_hq_pass else 'FAIL'}")
    print(f"  last-token EV (UC) ≥ {bar_ev}: {s_uc_last['ev']:.3f}  "
          f"{'PASS' if last_ev_uc_pass else 'FAIL'}")
    print(f"  last-token EV (HQ) ≥ {bar_ev}: {s_hq_last['ev']:.3f}  "
          f"{'PASS' if last_ev_hq_pass else 'FAIL'}")
    overall = all([last_alive_uc_pass, last_alive_hq_pass, last_ev_uc_pass, last_ev_hq_pass])
    print(f"  -> {'PASS' if overall else 'FAIL'}")
    print()
    print(f"  UC/HQ last-token L0 ratio = {l0_ratio:.2f}x")

    report = {
        "ckpt": str(ckpt),
        "stats": {
            "uc_all": s_uc_all, "hq_all": s_hq_all,
            "uc_last": s_uc_last, "hq_last": s_hq_last,
        },
        "last_token_overlap": {
            "n_uc_only": n_uc_only, "n_hq_only": n_hq_only,
            "n_shared": n_shared, "n_dead_both": n_dead_both,
            "alive_anywhere": n_uc_only + n_hq_only + n_shared,
        },
        "l0_ratio_uc_hq_last": l0_ratio,
        "acceptance": {
            "bar_alive": bar_alive, "bar_ev": bar_ev,
            "last_alive_uc_pass": last_alive_uc_pass,
            "last_alive_hq_pass": last_alive_hq_pass,
            "last_ev_uc_pass": last_ev_uc_pass,
            "last_ev_hq_pass": last_ev_hq_pass,
            "overall": overall,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[io] wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
