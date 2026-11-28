"""Batched HF generation with residual-stream steering, ablation and prefill capture.

Hook semantics match the paper: the output of decoder block L (TransformerLens
`blocks.L.hook_resid_post`, zero-based) receives `+ alpha * v` at every prompt and
generated position. Positive alpha points toward SER.
"""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, LogitsProcessorList

NO_SYSTEM_ROLE = ("gemma",)


def load_hf(model_id: str, max_memory: dict | None = None, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    attn = "eager" if "gemma" in model_id.lower() else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map="auto", max_memory=max_memory,
        attn_implementation=attn, low_cpu_mem_usage=True,
    )
    model.eval()
    return model, tok


def layers_of(model):
    return model.model.layers


def first_device(model):
    return model.model.embed_tokens.weight.device


def render(tok, model_id: str, system: str | None, user: str) -> str:
    if system and any(k in model_id.lower() for k in NO_SYSTEM_ROLE):
        msgs = [{"role": "user", "content": system + "\n\n" + user}]
    elif system:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    else:
        msgs = [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _hs(out):
    return out[0] if isinstance(out, tuple) else out


def _replace(out, hs):
    return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs


@contextlib.contextmanager
def steer(model, layer: int | None, vec: torch.Tensor | None, alpha: float):
    if layer is None or vec is None or alpha == 0:
        yield
        return
    mod = layers_of(model)[layer]
    v = vec.detach().float()

    def fn(_m, _i, out):
        hs = _hs(out)
        return _replace(out, hs + (alpha * v).to(hs.device, hs.dtype))

    h = mod.register_forward_hook(fn)
    try:
        yield
    finally:
        h.remove()


@contextlib.contextmanager
def ablate(model, vec: torch.Tensor | None):
    """Project `vec` out of the embedding output and every block output, at all positions."""
    if vec is None:
        yield
        return
    u = (vec.detach().float() / vec.float().norm())
    handles = []

    def fn(_m, _i, out):
        hs = _hs(out)
        uu = u.to(hs.device, hs.dtype)
        return _replace(out, hs - (hs @ uu).unsqueeze(-1) * uu)

    handles.append(model.model.embed_tokens.register_forward_hook(fn))
    for mod in layers_of(model):
        handles.append(mod.register_forward_hook(fn))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


class PrefillCapture:
    """Records each block's output at the last prompt position during the prefill forward."""

    def __init__(self, model, layers: list[int] | None):
        self.model = model
        self.layers = list(range(len(layers_of(model)))) if layers is None else layers
        self.store: dict[int, torch.Tensor] = {}
        self.handles = []

    def __enter__(self):
        for L in self.layers:
            mod = layers_of(self.model)[L]

            def fn(_m, _i, out, L=L):
                hs = _hs(out)
                if L not in self.store and hs.shape[1] > 1:
                    self.store[L] = hs[:, -1, :].detach().float().cpu()
            self.handles.append(mod.register_forward_hook(fn))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()

    def stacked(self) -> torch.Tensor:  # [batch, n_layers_captured, d]
        return torch.stack([self.store[L] for L in self.layers], dim=1)


class FirstStepRecorder(LogitsProcessor):
    """Records entropy and argmax of the raw next-token distribution at the first decoding step."""

    def __init__(self):
        self.entropy = None
        self.argmax = None

    def __call__(self, input_ids, scores):
        if self.entropy is None:
            lp = torch.log_softmax(scores.float(), -1)
            self.entropy = (-(lp.exp() * lp).sum(-1)).cpu().tolist()
            self.argmax = scores.argmax(-1).cpu().tolist()
        return scores


@dataclass
class GenSpec:
    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None


def gen_config(model, tok, spec: GenSpec) -> GenerationConfig:
    eos = model.generation_config.eos_token_id
    kw = dict(max_new_tokens=spec.max_new_tokens, do_sample=spec.do_sample, eos_token_id=eos,
              pad_token_id=tok.pad_token_id, repetition_penalty=1.0)
    if spec.do_sample:
        kw.update(temperature=spec.temperature, top_p=spec.top_p, top_k=0)
    return GenerationConfig(**kw)


@torch.no_grad()
def generate_batch(model, tok, prompts: list[str], spec: GenSpec, capture: bool = False,
                   capture_layers: list[int] | None = None):
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(first_device(model))
    cfg = gen_config(model, tok, spec)
    if spec.seed is not None:
        torch.manual_seed(spec.seed)
        torch.cuda.manual_seed_all(spec.seed)
    cap = PrefillCapture(model, capture_layers) if capture else contextlib.nullcontext()
    rec = FirstStepRecorder()
    with cap:
        out = model.generate(**enc, generation_config=cfg, return_dict_in_generate=True,
                             logits_processor=LogitsProcessorList([rec]))
    plen = enc.input_ids.shape[1]
    seqs = out.sequences[:, plen:].cpu()
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    texts, ntoks, finished = [], [], []
    for row in seqs.tolist():
        n = len(row)
        fin = False
        for j, t in enumerate(row):
            if t in eos:
                n, fin = j, True
                break
        texts.append(tok.decode(row[:n], skip_special_tokens=True))
        ntoks.append(n)
        finished.append(fin)
    res = {"texts": texts, "n_new_tokens": ntoks, "finished": finished,
           "n_prompt_tokens": enc.attention_mask.sum(1).tolist()}
    if capture:
        res["resid"] = cap.stacked().to(torch.float16)
        res["entropy"] = rec.entropy
        res["first_token"] = [tok.decode([int(i)]) for i in rec.argmax]
    return res


@torch.no_grad()
def generate_from_ids(model, tok, ids: list[list[int]], spec: GenSpec):
    """Continue generation from explicit token-id prefixes (left-padded). Returns only the new tokens.

    Used by Cycle 42 to extend responses cut off at the original budget: prefix = rendered prompt ids + the
    response's own ids, so steering hooks see the same positions as in the original run."""
    L = max(len(x) for x in ids)
    input_ids = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
    attn = torch.zeros((len(ids), L), dtype=torch.long)
    for i, x in enumerate(ids):
        input_ids[i, L - len(x):] = torch.tensor(x, dtype=torch.long)
        attn[i, L - len(x):] = 1
    dev = first_device(model)
    cfg = gen_config(model, tok, spec)
    if spec.seed is not None:
        torch.manual_seed(spec.seed)
        torch.cuda.manual_seed_all(spec.seed)
    out = model.generate(input_ids=input_ids.to(dev), attention_mask=attn.to(dev), generation_config=cfg,
                         return_dict_in_generate=True)
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    new_ids, finished = [], []
    for row in out.sequences[:, L:].cpu().tolist():
        n, fin = len(row), False
        for j, t in enumerate(row):
            if t in eos:
                n, fin = j, True
                break
        new_ids.append(row[:n])
        finished.append(fin)
    return {"new_ids": new_ids, "finished": finished}


@torch.no_grad()
def prefill_logits(model, tok, prompts: list[str]) -> torch.Tensor:
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(first_device(model))
    return model(**enc).logits[:, -1, :].float().cpu()


def iter_batches(items: list, lengths: list[int], token_budget: int, max_bs: int, new_tokens: int):
    """Length-sorted batches whose (max_len + new_tokens) * bs stays within token_budget."""
    order = sorted(range(len(items)), key=lambda i: lengths[i])
    i = 0
    while i < len(order):
        bs = 1
        while (i + bs < len(order) and bs < max_bs
               and (lengths[order[i + bs]] + new_tokens) * (bs + 1) <= token_budget):
            bs += 1
        yield [items[j] for j in order[i:i + bs]]
        i += bs


def run_with_backoff(fn, batch: list, min_bs: int = 1, max_waits: int = 60):
    """Call fn(sub_batch) for the batch, halving on CUDA OOM; at the minimum size wait and retry up to
    `max_waits` times (30 s each), then re-raise. Returns list of per-sub-batch results.

    Note: GenSpec.seed is applied inside generate_batch, so a split sampled batch reuses the seed for
    each half; Cycle 40 E2 had no such split (no duplicated samples)."""
    try:
        return [fn(batch)]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(batch) <= min_bs:
            if max_waits <= 0:
                raise
            time.sleep(30)
            return run_with_backoff(fn, batch, min_bs, max_waits - 1)
        h = math.ceil(len(batch) / 2)
        return run_with_backoff(fn, batch[:h], min_bs, max_waits) + run_with_backoff(fn, batch[h:], min_bs, max_waits)
