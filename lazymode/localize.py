"""Pick the 'golden layer' for steering.

Heuristic (cheap, no extra forwards needed): per layer L, compute a
**normalized class separation** between lazy and diligent means:

    sep(L) = ||μ_lazy − μ_diligent||₂ /
             sqrt( 0.5 * (||σ_lazy||₂² + ||σ_diligent||₂²) )

This is essentially the (squared) Mahalanobis distance under a diagonal-covariance
approximation. The layer with the highest sep(L) is where the lazy/diligent classes
are most linearly separable — i.e., where steering will hit hardest.
"""

from __future__ import annotations

import torch

from .extract import ExtractionResult


def layer_separations(res: ExtractionResult) -> torch.Tensor:
    """Return a [n_layers] tensor of separation scores."""
    diff = res.h_lazy_mean - res.h_dil_mean             # [L, d]
    num = diff.norm(dim=-1)                              # [L]
    pooled_var = 0.5 * (res.h_lazy_var.sum(-1) + res.h_dil_var.sum(-1))  # [L]
    denom = pooled_var.clamp_min(1e-8).sqrt()
    return num / denom


def pick_golden_layer(res: ExtractionResult, search_range: tuple[int, int] | None = None) -> int:
    sep = layer_separations(res)
    if search_range is not None:
        lo, hi = search_range
        mask = torch.full_like(sep, float("-inf"))
        mask[lo:hi + 1] = 0
        sep = sep + mask
    return int(torch.argmax(sep).item())
