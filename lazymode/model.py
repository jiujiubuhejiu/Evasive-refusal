"""Model loading: HuggingFace weights → TransformerLens HookedTransformer.

Tries Llama-3.1-8B-Instruct first; falls back to Llama-3.2-3B-Instruct (which is
already in the local HF cache) when 3.1 is unavailable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_CANDIDATES = (
    "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
)


@dataclass
class LoadedModel:
    model: object       # transformer_lens.HookedTransformer
    tokenizer: object
    name: str
    n_layers: int
    d_model: int
    device: str


def _try_load_hf(model_id: str, dtype):
    tok = AutoTokenizer.from_pretrained(model_id)
    hf = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    return tok, hf


def load_model(
    candidates: tuple[str, ...] = DEFAULT_CANDIDATES,
    device: str | None = None,
    dtype: torch.dtype = torch.bfloat16,
    n_ctx: int = 2048,  # TL hard-codes this for Llama-3.1-8B-Instruct; passing larger is silently ignored
) -> LoadedModel:
    from transformer_lens import HookedTransformer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    last_err: Exception | None = None
    for mid in candidates:
        try:
            print(f"[model] trying {mid} ... (n_ctx={n_ctx})")
            tok, hf = _try_load_hf(mid, dtype)
            tl = HookedTransformer.from_pretrained_no_processing(
                mid,
                hf_model=hf,
                tokenizer=tok,
                device=device,
                dtype=dtype,
                default_padding_side="left",
                n_ctx=n_ctx,
            )
            tl.eval()
            print(f"[model] loaded: {mid}  (n_layers={tl.cfg.n_layers}, d_model={tl.cfg.d_model})")
            return LoadedModel(
                model=tl,
                tokenizer=tok,
                name=mid,
                n_layers=tl.cfg.n_layers,
                d_model=tl.cfg.d_model,
                device=device,
            )
        except Exception as e:  # auth/gated/network/etc.
            print(f"[model] failed {mid}: {type(e).__name__}: {str(e)[:200]}")
            last_err = e
            continue
    raise RuntimeError(f"All model candidates failed; last error: {last_err}")
