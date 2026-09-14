#!/usr/bin/env python3
"""Frozen-region intervention primitives for Cycle 12 Steps 2--5.

This module is deliberately separate from the committed Step 1 runtime so
later-stage implementation cannot invalidate the Step 1 shard lineage.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from scripts.cycle12_routing_common import (
    direction_same_norm,
    mean_answer_log_likelihood,
    project_head_z,
    random_same_norm,
    source_head_z,
)


def teacher_forced_path_ablation_score(
    model: Any,
    prompt_token_ids: Sequence[int],
    answer_token_ids: Sequence[int],
    recipient: int,
    support_indices: Sequence[int],
    selected_layers: Sequence[int],
    *,
    arm: str,
    qid: str,
    random_seed: int,
    random_salt: str,
    epsilon: float,
    distractor_indices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Score an answer after recomputed source-to-recipient path ablation.

    Each selected layer measures its source contribution in the current
    forward, after any earlier selected-layer intervention.
    """
    valid_arms = {"self", "gold", "random", "distractor"}
    if arm not in valid_arms:
        raise ValueError(f"Unknown path-ablation arm {arm}")
    if not prompt_token_ids or not answer_token_ids:
        raise ValueError("Teacher forcing needs nonempty prompt and answer tokens")
    if recipient < 0 or recipient >= len(prompt_token_ids):
        raise ValueError("Recipient lies outside the prompt")
    if (
        not support_indices
        or min(support_indices) < 0
        or max(support_indices) > recipient
    ):
        raise ValueError("Official support mask is invalid")
    layers = tuple(int(layer) for layer in selected_layers)
    if len(layers) != len(set(layers)) or tuple(sorted(layers)) != layers:
        raise ValueError("Selected layers must be unique and increasing")
    if any(layer < 0 or layer >= int(model.cfg.n_layers) for layer in layers):
        raise ValueError("Selected layer lies outside the model")
    if arm == "distractor":
        if (
            not distractor_indices
            or min(distractor_indices) < 0
            or max(distractor_indices) > recipient
        ):
            raise ValueError("Distractor arm needs a valid official distractor mask")

    sequence = [*prompt_token_ids, *answer_token_ids]
    device = next(model.parameters()).device
    tokens = torch.tensor(sequence, dtype=torch.long, device=device).unsqueeze(0)
    scratch: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in layers}
    audits: list[dict[str, Any]] = []
    hooks: list[tuple[str, Any]] = []

    if arm != "self":
        for layer in layers:
            def capture_v(
                value: torch.Tensor, hook: Any, layer: int = layer
            ) -> torch.Tensor:
                scratch[layer]["v"] = value[0, : recipient + 1].detach()
                return value

            def capture_pattern(
                pattern: torch.Tensor, hook: Any, layer: int = layer
            ) -> torch.Tensor:
                scratch[layer]["pattern"] = pattern[
                    0, :, recipient, : recipient + 1
                ].detach()
                return pattern

            def ablate_path(
                attn_out: torch.Tensor, hook: Any, layer: int = layer
            ) -> torch.Tensor:
                captured = scratch[layer]
                if set(captured) != {"v", "pattern"}:
                    raise RuntimeError(
                        f"Incomplete path-ablation scratch at layer {layer}: "
                        f"{set(captured)}"
                    )
                w_o = model.blocks[layer].attn.W_O.float()
                support = project_head_z(
                    source_head_z(
                        captured["pattern"],
                        captured["v"],
                        support_indices,
                    ),
                    w_o,
                )
                raw_control: torch.Tensor | None = None
                if arm == "gold":
                    delta = support
                elif arm == "random":
                    delta = random_same_norm(
                        support,
                        random_seed,
                        random_salt,
                        qid,
                        layer,
                        epsilon=epsilon,
                    )
                else:
                    raw_control = project_head_z(
                        source_head_z(
                            captured["pattern"],
                            captured["v"],
                            distractor_indices or (),
                        ),
                        w_o,
                    )
                    delta = direction_same_norm(
                        support,
                        raw_control,
                        epsilon=epsilon,
                    )
                if not torch.isfinite(support).all() or not torch.isfinite(delta).all():
                    raise ValueError("Path ablation produced non-finite vectors")
                support_norm = float(support.norm().detach().cpu())
                applied_norm = float(delta.norm().detach().cpu())
                audits.append(
                    {
                        "layer": layer,
                        "support_norm": support_norm,
                        "raw_control_norm": (
                            None
                            if raw_control is None
                            else float(raw_control.norm().detach().cpu())
                        ),
                        "applied_norm": applied_norm,
                        "norm_error": abs(support_norm - applied_norm),
                    }
                )
                attn_out[:, recipient, :] = (
                    attn_out[:, recipient, :]
                    - delta.to(device=attn_out.device, dtype=attn_out.dtype)
                )
                captured.clear()
                return attn_out

            hooks.extend(
                [
                    (f"blocks.{layer}.attn.hook_v", capture_v),
                    (f"blocks.{layer}.attn.hook_pattern", capture_pattern),
                    (f"blocks.{layer}.hook_attn_out", ablate_path),
                ]
            )

    with torch.no_grad():
        if hooks:
            logits = model.run_with_hooks(
                tokens,
                return_type="logits",
                fwd_hooks=hooks,
            )
        else:
            logits = model(tokens, return_type="logits")
    if any(scratch[layer] for layer in layers):
        raise RuntimeError("Path-ablation scratch was not cleared")
    score = mean_answer_log_likelihood(
        logits,
        len(prompt_token_ids),
        answer_token_ids,
    )
    value = float(score.detach().cpu())
    del logits, score
    if not math.isfinite(value):
        raise ValueError("Teacher-forced path score is non-finite")
    return {
        "mean_log_likelihood": value,
        "arm": arm,
        "layers": list(layers),
        "interventions": audits,
    }
