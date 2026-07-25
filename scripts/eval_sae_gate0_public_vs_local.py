#!/usr/bin/env python3
"""Gate-0 comparison of public FAST L12 and the local trailing-32 SAE.

This diagnostic deliberately avoids loading Llama: it evaluates both SAEs on
the exact same cached L12 residual activations produced by
``extract_trailing32_activations.py``.

For each SAE and data source it reports:
  * all-trailing-position reconstruction statistics;
  * EV/MSE/cosine/L0/alive-feature count at every offset -32..-1;
  * a focused acceptance check at offset -1, token id 271 (``"\\n\\n"`` after
    the assistant header).

The public checkpoint is downloaded narrowly (cfg + SAE weights + sparsity)
from:
  Geaming/Llama-3.1-8B-Instruct_SAEs
  FAST/blocks_12_hook_resid_post_8X_2048_jumprelu

Example:
    CUDA_VISIBLE_DEVICES=1 uv run python \
      scripts/eval_sae_gate0_public_vs_local.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import snapshot_download  # noqa: E402
from sae_lens import SAE, TrainingSAE  # noqa: E402

TRAIL_K = 32
TARGET_OFFSET = TRAIL_K - 1
TARGET_TOKEN_ID = 271

DEFAULT_TEST = Path("data/sae_train_trailing32/test.pt")
DEFAULT_META = Path("data/sae_train_trailing32/test_meta.json")
DEFAULT_LOCAL = Path(
    "outputs/sae_trailing32/run_20260522_135426/final_50003968"
)
DEFAULT_PUBLIC_ROOT = Path("outputs/public_saes/geaming_llama31_8b_instruct")
DEFAULT_PUBLIC_REPO = "Geaming/Llama-3.1-8B-Instruct_SAEs"
DEFAULT_PUBLIC_SUBDIR = (
    "FAST/blocks_12_hook_resid_post_8X_2048_jumprelu"
)
DEFAULT_OUT = Path("outputs/sae_gate0_public_vs_local.json")


def position_label(offset: int) -> str:
    """Human-readable suffix labels for the fixed assistant header."""
    fixed = {
        28: "<|start_header_id|>",
        29: "assistant",
        30: "<|end_header_id|>",
        31: "\\n\\n (token 271)",
    }
    return fixed.get(offset, f"trailing {-TRAIL_K + offset}")


def ensure_public_checkpoint(
    root: Path,
    repo_id: str,
    subdir: str,
    *,
    local_only: bool,
) -> Path:
    ckpt = root / subdir
    required = (
        ckpt / "cfg.json",
        ckpt / "sae_weights.safetensors",
        ckpt / "sparsity.safetensors",
    )
    if all(p.exists() for p in required):
        print(f"[public] using cached checkpoint: {ckpt}")
        return ckpt
    if local_only:
        missing = [str(p) for p in required if not p.exists()]
        raise FileNotFoundError(
            "Public checkpoint is incomplete and --local-only was set: "
            + ", ".join(missing)
        )

    print(f"[public] downloading {repo_id}/{subdir} ...")
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{subdir}/*"],
        local_dir=str(root),
    )
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Hugging Face download completed but files are missing: "
            + ", ".join(missing)
        )
    return ckpt


def architecture_name(sae: Any) -> str:
    arch = getattr(sae.cfg, "architecture", None)
    if callable(arch):
        arch = arch()
    return str(arch or type(sae).__name__)


def sae_metadata(sae: Any, path: Path, label: str) -> dict[str, Any]:
    param = next(sae.parameters())
    return {
        "label": label,
        "path": str(path),
        "class": type(sae).__name__,
        "architecture": architecture_name(sae),
        "d_in": int(sae.cfg.d_in),
        "d_sae": int(sae.cfg.d_sae),
        "parameter_dtype": str(param.dtype).replace("torch.", ""),
        "device": str(param.device),
    }


def encode_features(
    sae: Any,
    x: torch.Tensor,
    *,
    encoding_mode: str,
    topk: int | None,
) -> torch.Tensor:
    if encoding_mode == "native":
        return sae.encode(x)
    if encoding_mode != "topk":
        raise ValueError(f"Unknown encoding mode: {encoding_mode}")
    if topk is None or topk <= 0:
        raise ValueError("topk encoding requires a positive k")

    sae_in = sae.process_sae_in(x)
    hidden_pre = sae_in @ sae.W_enc + sae.b_enc
    base_acts = sae.activation_fn(hidden_pre)
    values, indices = torch.topk(base_acts, k=topk, dim=-1)
    feature_acts = torch.zeros_like(base_acts)
    feature_acts.scatter_(dim=-1, index=indices, src=values)
    return feature_acts


def reconstruct_all(
    sae: Any,
    H: torch.Tensor,
    prompt_sources: list[str],
    *,
    device: torch.device,
    batch_size: int,
    encoding_mode: str,
    topk: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return reconstructions, per-row L0, and [source, offset, feature] fired."""
    param_dtype = next(sae.parameters()).dtype
    d_sae = int(sae.cfg.d_sae)
    source_to_idx = {"uc_test": 0, "hq_test": 1}
    fired = torch.zeros((2, TRAIL_K, d_sae), dtype=torch.bool, device=device)
    recon_chunks: list[torch.Tensor] = []
    l0_chunks: list[torch.Tensor] = []

    n_rows = H.shape[0]
    t0 = time.time()
    with torch.inference_mode():
        for start in range(0, n_rows, batch_size):
            end = min(start + batch_size, n_rows)
            x = H[start:end].to(
                device=device, dtype=param_dtype, non_blocking=True
            )
            z = encode_features(
                sae,
                x,
                encoding_mode=encoding_mode,
                topk=topk,
            )
            recon = sae.decode(z)
            active = z != 0

            recon_chunks.append(recon.float().cpu())
            l0_chunks.append(active.sum(dim=-1).float().cpu())

            global_rows = torch.arange(start, end, device=device)
            prompt_idx = torch.div(global_rows, TRAIL_K, rounding_mode="floor")
            offsets = global_rows.remainder(TRAIL_K)
            source_indices = torch.tensor(
                [
                    source_to_idx[prompt_sources[int(i)]]
                    for i in prompt_idx.cpu().tolist()
                ],
                device=device,
            )
            for source_idx in range(2):
                for offset in range(TRAIL_K):
                    mask = (source_indices == source_idx) & (offsets == offset)
                    if mask.any():
                        fired[source_idx, offset] |= active[mask].any(dim=0)

            done = end
            if done == n_rows or done % max(batch_size * 10, 1) == 0:
                print(
                    f"[eval] {done:>6}/{n_rows} rows "
                    f"({time.time() - t0:.1f}s)"
                )

    return (
        torch.cat(recon_chunks, dim=0),
        torch.cat(l0_chunks, dim=0),
        fired.cpu(),
    )


def finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def subset_stats(
    H: torch.Tensor,
    recon: torch.Tensor,
    l0: torch.Tensor,
    indices: torch.Tensor,
    fired: torch.Tensor,
    b_dec: torch.Tensor,
) -> dict[str, Any]:
    x = H[indices].float()
    xr = recon[indices].float()
    l0_subset = l0[indices].float()

    residual = x - xr
    sse = residual.square().sum().item()
    mean = x.mean(dim=0, keepdim=True)
    sst = (x - mean).square().sum().item()
    mse = residual.square().mean().item()
    centered_mse = (x - mean).square().mean().item()
    ev = 1.0 - sse / sst if sst > 0 else float("nan")
    cosine = F.cosine_similarity(x, xr, dim=-1).mean().item()
    relative_l2 = (
        residual.norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-12)
    ).mean().item()

    b = b_dec.float().reshape(1, -1)
    b_sse = (x - b).square().sum().item()
    ev_bdec = 1.0 - b_sse / sst if sst > 0 else float("nan")

    quantiles = torch.quantile(
        l0_subset, torch.tensor([0.1, 0.5, 0.9])
    ).tolist()
    n_alive = int(fired.sum().item())
    d_sae = int(fired.numel())
    return {
        "n_rows": int(indices.numel()),
        "ev": finite(ev),
        "mse": finite(mse),
        "centered_mse": finite(centered_mse),
        "cosine": finite(cosine),
        "relative_l2": finite(relative_l2),
        "ev_bdec": finite(ev_bdec),
        "ev_gain_over_bdec": finite(ev - ev_bdec),
        "mean_L0": finite(l0_subset.mean().item()),
        "L0_p10": finite(float(quantiles[0])),
        "L0_median": finite(float(quantiles[1])),
        "L0_p90": finite(float(quantiles[2])),
        "n_alive": n_alive,
        "n_dead": d_sae - n_alive,
        "d_sae": d_sae,
        "frac_alive": n_alive / d_sae,
    }


def evaluate_model(
    sae: Any,
    model_meta: dict[str, Any],
    H: torch.Tensor,
    prompt_sources: list[str],
    *,
    device: torch.device,
    batch_size: int,
    encoding_mode: str = "native",
    topk: int | None = None,
) -> dict[str, Any]:
    print(
        f"\n=== {model_meta['label']} ===\n"
        f"[sae] arch={model_meta['architecture']} "
        f"d_sae={model_meta['d_sae']} dtype={model_meta['parameter_dtype']} "
        f"encoding={encoding_mode}"
        + (f"(k={topk})" if encoding_mode == "topk" else "")
    )
    model_meta = {
        **model_meta,
        "encoding_mode": encoding_mode,
        "topk": topk,
    }
    recon, l0, fired = reconstruct_all(
        sae,
        H,
        prompt_sources,
        device=device,
        batch_size=batch_size,
        encoding_mode=encoding_mode,
        topk=topk,
    )
    b_dec = sae.b_dec.detach().float().cpu()

    prompt_sources_t = prompt_sources
    result: dict[str, Any] = {
        "model": model_meta,
        "sources": {},
    }
    for source_idx, source in enumerate(("uc_test", "hq_test")):
        prompt_ids = [
            i for i, value in enumerate(prompt_sources_t) if value == source
        ]
        row_ids = torch.tensor(
            [
                prompt_idx * TRAIL_K + offset
                for prompt_idx in prompt_ids
                for offset in range(TRAIL_K)
            ],
            dtype=torch.long,
        )
        fired_all = fired[source_idx].any(dim=0)
        source_result: dict[str, Any] = {
            "all_positions": subset_stats(
                H, recon, l0, row_ids, fired_all, b_dec
            ),
            "per_offset": [],
        }
        for offset in range(TRAIL_K):
            offset_rows = torch.tensor(
                [prompt_idx * TRAIL_K + offset for prompt_idx in prompt_ids],
                dtype=torch.long,
            )
            stats = subset_stats(
                H,
                recon,
                l0,
                offset_rows,
                fired[source_idx, offset],
                b_dec,
            )
            stats.update(
                {
                    "offset": offset,
                    "relative_position": offset - TRAIL_K,
                    "position_label": position_label(offset),
                    "target_token_id": (
                        TARGET_TOKEN_ID if offset == TARGET_OFFSET else None
                    ),
                }
            )
            source_result["per_offset"].append(stats)
        result["sources"][source] = source_result

    uc_target = result["sources"]["uc_test"]["per_offset"][TARGET_OFFSET]
    hq_target = result["sources"]["hq_test"]["per_offset"][TARGET_OFFSET]
    result["target_gate"] = {
        "offset": TARGET_OFFSET,
        "relative_position": -1,
        "token_id": TARGET_TOKEN_ID,
        "token_text": "\\n\\n",
        "minimum_ev": 0.5,
        "uc_ev_pass": bool(uc_target["ev"] is not None and uc_target["ev"] >= 0.5),
        "hq_ev_pass": bool(hq_target["ev"] is not None and hq_target["ev"] >= 0.5),
    }
    result["target_gate"]["overall"] = (
        result["target_gate"]["uc_ev_pass"]
        and result["target_gate"]["hq_ev_pass"]
    )

    for source in ("uc_test", "hq_test"):
        all_stats = result["sources"][source]["all_positions"]
        target = result["sources"][source]["per_offset"][TARGET_OFFSET]
        print(
            f"[{source}] all: EV={all_stats['ev']:+.4f} "
            f"cos={all_stats['cosine']:.4f} L0={all_stats['mean_L0']:.2f}; "
            f"target: EV={target['ev']:+.4f} cos={target['cosine']:.4f} "
            f"L0={target['mean_L0']:.2f} alive={target['n_alive']}"
        )
    print(
        "[gate] token-271 EV >= 0.5: "
        f"UC={'PASS' if result['target_gate']['uc_ev_pass'] else 'FAIL'} "
        f"HQ={'PASS' if result['target_gate']['hq_ev_pass'] else 'FAIL'}"
    )
    return result


def print_suffix_table(results: dict[str, Any]) -> None:
    print("\n=== Fixed assistant-header suffix, offsets -4..-1 ===")
    labels = list(results)
    header = (
        "model/source".ljust(24)
        + " "
        + " ".join(f"{rel:>10}" for rel in (-4, -3, -2, -1))
    )
    print(header)
    for label in labels:
        model_result = results[label]
        for source in ("uc_test", "hq_test"):
            cells = []
            per_offset = model_result["sources"][source]["per_offset"]
            for offset in range(28, 32):
                cells.append(f"{per_offset[offset]['ev']:+.4f}")
            print(
                f"{label + '/' + source:<24} "
                + " ".join(f"{cell:>10}" for cell in cells)
            )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--local-ckpt", type=Path, default=DEFAULT_LOCAL)
    ap.add_argument("--public-root", type=Path, default=DEFAULT_PUBLIC_ROOT)
    ap.add_argument("--public-repo", default=DEFAULT_PUBLIC_REPO)
    ap.add_argument("--public-subdir", default=DEFAULT_PUBLIC_SUBDIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument(
        "--local-only",
        action="store_true",
        help="do not access Hugging Face; require an already cached public SAE",
    )
    args = ap.parse_args()

    if not args.test.exists():
        raise FileNotFoundError(args.test)
    if not args.meta.exists():
        raise FileNotFoundError(args.meta)
    if not args.local_ckpt.exists():
        raise FileNotFoundError(args.local_ckpt)
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    public_ckpt = ensure_public_checkpoint(
        args.public_root,
        args.public_repo,
        args.public_subdir,
        local_only=args.local_only,
    )

    print(f"[data] loading {args.test}")
    H = torch.load(args.test, map_location="cpu", weights_only=False).float()
    meta = json.loads(args.meta.read_text())
    prompt_sources = [row["source"] for row in meta]
    if H.ndim != 2 or H.shape[1] != 4096:
        raise ValueError(f"Expected [N, 4096] activation tensor, got {tuple(H.shape)}")
    if H.shape[0] != len(prompt_sources) * TRAIL_K:
        raise ValueError(
            f"Rows {H.shape[0]} != prompts {len(prompt_sources)} * {TRAIL_K}"
        )
    unknown = sorted(set(prompt_sources) - {"uc_test", "hq_test"})
    if unknown:
        raise ValueError(f"Unknown prompt sources: {unknown}")
    print(
        f"[data] H={tuple(H.shape)} prompts={len(meta)} "
        f"sources={{uc:{prompt_sources.count('uc_test')}, "
        f"hq:{prompt_sources.count('hq_test')}}}"
    )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    print(f"[load] public SAE: {public_ckpt}")
    public_sae = SAE.load_from_disk(str(public_ckpt)).to(device).eval()
    public_meta = sae_metadata(public_sae, public_ckpt, "public_fast_l12_native")
    public_native_result = evaluate_model(
        public_sae,
        public_meta,
        H,
        prompt_sources,
        device=device,
        batch_size=args.batch_size,
    )
    public_topk_meta = sae_metadata(
        public_sae, public_ckpt, "public_fast_l12_topk64"
    )
    public_topk_result = evaluate_model(
        public_sae,
        public_topk_meta,
        H,
        prompt_sources,
        device=device,
        batch_size=args.batch_size,
        encoding_mode="topk",
        topk=64,
    )
    public_sae.to("cpu")
    del public_sae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[load] local SAE: {args.local_ckpt}")
    local_sae = TrainingSAE.load_from_disk(str(args.local_ckpt)).to(device).eval()
    local_meta = sae_metadata(
        local_sae, args.local_ckpt, "local_trailing32_native"
    )
    local_native_result = evaluate_model(
        local_sae,
        local_meta,
        H,
        prompt_sources,
        device=device,
        batch_size=args.batch_size,
    )
    local_topk_meta = sae_metadata(
        local_sae, args.local_ckpt, "local_trailing32_topk64"
    )
    local_topk_result = evaluate_model(
        local_sae,
        local_topk_meta,
        H,
        prompt_sources,
        device=device,
        batch_size=args.batch_size,
        encoding_mode="topk",
        topk=64,
    )

    results = {
        "public_fast_l12_native": public_native_result,
        "public_fast_l12_topk64": public_topk_result,
        "local_trailing32_native": local_native_result,
        "local_trailing32_topk64": local_topk_result,
    }
    print_suffix_table(results)

    public_hq = public_topk_result["sources"]["hq_test"]["per_offset"][
        TARGET_OFFSET
    ]
    local_hq = local_topk_result["sources"]["hq_test"]["per_offset"][
        TARGET_OFFSET
    ]
    public_uc = public_topk_result["sources"]["uc_test"]["per_offset"][
        TARGET_OFFSET
    ]
    local_uc = local_topk_result["sources"]["uc_test"]["per_offset"][
        TARGET_OFFSET
    ]
    comparison = {
        "target_offset": TARGET_OFFSET,
        "target_relative_position": -1,
        "target_token_id": TARGET_TOKEN_ID,
        "matched_topk64_public_minus_local_ev": {
            "uc_test": public_uc["ev"] - local_uc["ev"],
            "hq_test": public_hq["ev"] - local_hq["ev"],
        },
        "public_native_gate": public_native_result["target_gate"],
        "public_topk64_gate": public_topk_result["target_gate"],
        "local_native_gate": local_native_result["target_gate"],
        "local_topk64_gate": local_topk_result["target_gate"],
        "interpretation": (
            "public_sparse_dictionary_passes_both"
            if public_topk_result["target_gate"]["overall"]
            else (
                "public_only_passes_when_dense"
                if public_native_result["target_gate"]["overall"]
                else "public_also_fails_target"
            )
        ),
    }
    report = {
        "schema_version": 2,
        "test_path": str(args.test),
        "meta_path": str(args.meta),
        "trail_k": TRAIL_K,
        "target": {
            "offset": TARGET_OFFSET,
            "relative_position": -1,
            "token_id": TARGET_TOKEN_ID,
            "token_text": "\\n\\n",
        },
        "results": results,
        "comparison": comparison,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"\n[io] wrote {args.out}")
    print(f"[decision] {comparison['interpretation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
