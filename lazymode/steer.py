"""Activation-steering generation: subtract α · v_LM-E^(L*) from resid_post.

We hook ONLY the golden layer's `hook_resid_post`. The intervention applies to
ALL token positions at every forward step — this is the standard CAA convention
(Rimsky et al. 2024). During KV-cached generation, the hook still fires on every
new token, so each freshly produced position gets the same shift.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class SteerConfig:
    layer: int
    alpha: float           # magnitude of subtraction
    direction: torch.Tensor   # [d_model] on model device, float32 or matching dtype


def _make_hook(cfg: SteerConfig):
    direction = cfg.direction
    alpha = cfg.alpha

    def hook(resid: torch.Tensor, hook):  # resid: [batch, T, d_model]
        # Subtract alpha * direction from every position (broadcasting over batch & T).
        return resid - alpha * direction.to(resid.dtype).to(resid.device)

    return hook


@contextmanager
def steering_hooks(model, cfg: SteerConfig):
    """Install/remove the resid_post steering hook on the chosen layer."""
    name = f"blocks.{cfg.layer}.hook_resid_post"
    hook = _make_hook(cfg)
    handle = model.add_hook(name, hook, dir="fwd")
    try:
        yield
    finally:
        # TransformerLens stores hooks on the HookPoint object; remove all.
        model.reset_hooks()


@torch.no_grad()
def generate_steered(
    model,
    prompt_text: str,
    cfg: SteerConfig | None,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
) -> str:
    """Greedy / nucleus generation under (optional) steering."""
    tokens = model.to_tokens(prompt_text, prepend_bos=False)
    tokens = tokens.to(next(model.parameters()).device)

    # KV-cached generation: works as long as prompt + max_new_tokens <= cfg.n_ctx
    # (the rotary table is precomputed at fixed n_ctx). Caller is responsible
    # for trimming inputs.
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=temperature > 0,
        verbose=False,
    )
    if cfg is None:
        out = model.generate(tokens, **gen_kwargs)
    else:
        with steering_hooks(model, cfg):
            out = model.generate(tokens, **gen_kwargs)

    new_tokens = out[0, tokens.shape[1]:]
    return model.tokenizer.decode(new_tokens, skip_special_tokens=True)
