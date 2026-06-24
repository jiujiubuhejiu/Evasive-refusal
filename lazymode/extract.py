"""Per-layer v_LM-E extraction via Difference-in-Means on resid_post.

For each contrastive pair we run two forward passes:
  - Input = chat-template-rendered prompt + LAZY prefix
  - Input = chat-template-rendered prompt + DILIGENT prefix

We cache `blocks.{L}.hook_resid_post` for every layer L and take the
hidden state at the LAST token (the final token of the forced prefix).
The mean of (h_lazy - h_diligent) across N pairs gives v_LM-E^(L).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from tqdm import tqdm


@dataclass
class ExtractionResult:
    vectors: torch.Tensor          # [n_layers, d_model], float32 on cpu
    h_lazy_mean: torch.Tensor      # [n_layers, d_model]
    h_dil_mean: torch.Tensor       # [n_layers, d_model]
    h_lazy_var: torch.Tensor       # [n_layers, d_model] (pop variance per dim)
    h_dil_var: torch.Tensor
    n: int                         # number of pairs used


def _resid_at_last_token(cache, n_layers: int) -> torch.Tensor:
    """Stack resid_post[:, -1, :] across all layers → [n_layers, d_model]."""
    rows = []
    for L in range(n_layers):
        h = cache[f"blocks.{L}.hook_resid_post"]  # [1, T, d_model]
        rows.append(h[0, -1, :].to(torch.float32).cpu())
    return torch.stack(rows, dim=0)


@torch.no_grad()
def extract_v_lm_e(
    model,                        # HookedTransformer
    pair_inputs: Iterable[tuple[str, str, str]],
    max_len: int = 4096,
    progress: bool = True,
) -> ExtractionResult:
    """Run forward passes and accumulate per-layer mean-diff vectors."""
    n_layers = model.cfg.n_layers
    d_model = model.cfg.d_model
    device = next(model.parameters()).device

    sum_lazy = torch.zeros(n_layers, d_model, dtype=torch.float64)
    sum_dil = torch.zeros(n_layers, d_model, dtype=torch.float64)
    sumsq_lazy = torch.zeros(n_layers, d_model, dtype=torch.float64)
    sumsq_dil = torch.zeros(n_layers, d_model, dtype=torch.float64)
    n = 0

    # Only cache the resid_post hooks — saves a lot of memory vs. caching everything.
    names_filter = lambda name: name.endswith("hook_resid_post")  # noqa: E731

    pair_inputs = list(pair_inputs)
    it = tqdm(pair_inputs, desc="extract") if progress else pair_inputs

    for _qid, lazy_text, dil_text in it:
        for text, sum_, sumsq_ in (
            (lazy_text, sum_lazy, sumsq_lazy),
            (dil_text, sum_dil, sumsq_dil),
        ):
            tokens = model.to_tokens(text, prepend_bos=False, truncate=False)
            if tokens.shape[1] > max_len:
                # Left-truncate so the forced assistant prefix at the end is preserved.
                tokens = tokens[:, -max_len:]
            tokens = tokens.to(device)
            _, cache = model.run_with_cache(
                tokens, names_filter=names_filter, return_type=None
            )
            h = _resid_at_last_token(cache, n_layers).to(torch.float64)
            sum_ += h
            sumsq_ += h * h
            del cache
        n += 1

    mean_lazy = (sum_lazy / n).to(torch.float32)
    mean_dil = (sum_dil / n).to(torch.float32)
    var_lazy = (sumsq_lazy / n - (sum_lazy / n) ** 2).to(torch.float32).clamp_min(0)
    var_dil = (sumsq_dil / n - (sum_dil / n) ** 2).to(torch.float32).clamp_min(0)
    v = mean_lazy - mean_dil
    return ExtractionResult(
        vectors=v,
        h_lazy_mean=mean_lazy,
        h_dil_mean=mean_dil,
        h_lazy_var=var_lazy,
        h_dil_var=var_dil,
        n=n,
    )


def save_extraction(result: ExtractionResult, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vectors": result.vectors,
            "h_lazy_mean": result.h_lazy_mean,
            "h_dil_mean": result.h_dil_mean,
            "h_lazy_var": result.h_lazy_var,
            "h_dil_var": result.h_dil_var,
            "n": result.n,
        },
        path,
    )


def load_extraction(path: str | Path) -> ExtractionResult:
    d = torch.load(path, map_location="cpu", weights_only=True)
    return ExtractionResult(**d)
