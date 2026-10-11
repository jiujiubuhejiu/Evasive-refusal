#!/usr/bin/env python3
"""Gate-0 diagnostic for the layer-12 trailing-position SAE.

This does not retrain anything.  It evaluates one checkpoint on every one of
the 32 extracted trailing positions, split by source, so a low aggregate score
cannot hide a single-position or source-specific failure.

Example:
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/sae_gate0_position_diagnostic.py \
    --ckpt outputs/sae_trailing32/run_20260522_135426/final_50003968
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


TRAIL_K = 32
DEFAULT_TEST = "data/sae_train_trailing32/test.pt"
DEFAULT_META = "data/sae_train_trailing32/test_meta.json"


def stats(sae, h: torch.Tensor) -> dict:
    with torch.no_grad():
        z = sae.encode(h)
        recon = sae.decode(z)
        err = (h - recon).pow(2).sum(-1)
        total = (h - h.mean(0)).pow(2).sum(-1)
        bdec = sae.b_dec.detach().float()
        bdec_err = (h - bdec).pow(2).sum(-1)
    fired = (z != 0).any(0)
    ev = 1.0 - err.mean() / total.mean().clamp_min(1e-12)
    ev_bdec = 1.0 - bdec_err.mean() / total.mean().clamp_min(1e-12)
    return {
        "n": int(h.shape[0]),
        "ev": float(ev),
        "ev_bdec": float(ev_bdec),
        "ev_gain": float(ev - ev_bdec),
        "mean_l0": float((z != 0).float().sum(-1).mean()),
        "n_alive": int(fired.sum()),
        "frac_dead": float((~fired).float().mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", default=DEFAULT_TEST)
    ap.add_argument("--meta", default=DEFAULT_META)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from sae_lens import TrainingSAE

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[load] checkpoint={args.ckpt}")
    sae = TrainingSAE.load_from_disk(args.ckpt).to(device)
    h = torch.load(args.test, weights_only=False).float()
    meta = json.loads(Path(args.meta).read_text())
    if h.shape[0] != len(meta) * TRAIL_K:
        raise ValueError(f"activation rows {h.shape[0]} != prompts*32 {len(meta)*TRAIL_K}")
    h = h.reshape(len(meta), TRAIL_K, -1).to(device)
    sources = [m["source"] for m in meta]
    source_names = sorted(set(sources))
    print(f"[data] prompts={len(meta)} positions={h.shape[1]} d_in={h.shape[2]}")
    print(f"[sae] d_sae={sae.cfg.d_sae} architecture={sae.cfg.architecture()}")

    report: dict = {
        "checkpoint": args.ckpt,
        "n_prompts": len(meta),
        "trail_k": TRAIL_K,
        "architecture": sae.cfg.architecture(),
        "d_sae": sae.cfg.d_sae,
        "sources": {},
    }
    for source in source_names:
        prompt_mask = torch.tensor([s == source for s in sources], device=device)
        hs = h[prompt_mask]
        rows = []
        for offset in range(TRAIL_K):
            row = stats(sae, hs[:, offset])
            row["offset"] = offset
            rows.append(row)
        all_stats = stats(sae, hs.reshape(-1, hs.shape[-1]))
        report["sources"][source] = {"all": all_stats, "by_offset": rows}
        print(f"\n[{source}] all EV={all_stats['ev']:+.4f} L0={all_stats['mean_l0']:.2f}")
        for row in rows:
            print(f"  offset={row['offset']:2d} EV={row['ev']:+.4f} "
                  f"L0={row['mean_l0']:6.2f} alive={row['n_alive']:5d}")

    out = Path(args.out) if args.out else Path(args.ckpt) / "gate0_position_diagnostic.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
