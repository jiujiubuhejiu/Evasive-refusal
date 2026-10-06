"""Cycle 30 cached prefix replay and a bounded, observable residual pulse.

Checkpoints count *consumed* generated tokens. Their next-token logits are
already fixed: the first resumed draw is unsteered. No gold enters this module.
"""
from __future__ import annotations

import base64
import hashlib
import time

import numpy as np

from lazymode.gsm8k_answer_contract import COMMITMENT
from lazymode.evidence_steering.contracts import digest, require


def tensor_hash(tensor):
    array = tensor.detach().contiguous().cpu().numpy()
    h = hashlib.sha256()
    h.update(str((array.shape, str(array.dtype))).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def state_hash(logits, cache):
    return {"logits": tensor_hash(logits),
            "cache": digest([[tensor_hash(k), tensor_hash(v)] for k, v in cache])}


class Pulse:
    def __init__(self, direction=None):
        self.direction = direction
        self.index = None
        self.applied = []

    def __call__(self, module, args, output):
        if self.index is None:
            return output
        require(self.direction is not None, "Active pulse without direction")
        h = output[0] if isinstance(output, tuple) else output
        require(h.ndim == 3 and h.shape[:2] == (1, 1), "Pulse outside cached single-token step")
        offset = self.direction.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
        changed = h + offset
        effective = (changed.float() - h.float()).norm().item()
        require(np.isfinite(effective), "Nonfinite residual offset")
        self.applied.append({"consumed_generated_index_1based": self.index,
                             "affected_prediction_index_1based": self.index + 1,
                             "nominal_alpha": 1., "effective_offset_l2": effective})
        return (changed, *output[1:]) if isinstance(output, tuple) else changed


class Decoder:
    def __init__(self, model, tokenizer, model_spec, generation, check_budget=lambda: None):
        import torch
        from transformers import TopPLogitsWarper
        self.torch, self.model, self.tok = torch, model, tokenizer
        self.spec, self.generation = model_spec, generation
        self.device = next(model.parameters()).device
        eos = model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else list(eos)
        self.warper = TopPLogitsWarper(generation["top_p"])
        self.check_budget = check_budget

    def sync(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def forward(self, ids, cache=None):
        tensor = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        out = self.model(input_ids=tensor, past_key_values=cache, use_cache=True, return_dict=True)
        return out.logits[0, -1].float(), out.past_key_values

    def sample(self, logits, generator):
        scores = (logits / self.generation["temperature"]).unsqueeze(0)
        scores = self.warper(None, scores)
        return int(self.torch.multinomial(scores.softmax(-1), 1, generator=generator).item())

    def generate(self, input_ids, seed, checkpoints=(64, 128), resume=None, direction=None, width=32):
        torch = self.torch
        require(direction is None or resume is not None, "Pulse requires a native checkpoint")
        pulse = Pulse(direction)
        handle = self.model.model.layers[self.spec["layer"]].register_forward_hook(pulse)
        self.sync()
        started = time.monotonic()
        overhead = 0.
        generator = torch.Generator(device=self.device).manual_seed(seed)
        tokens, snapshots = [], {}
        marker_at = None
        restored = None
        reconstruction = 0.
        try:
            with torch.inference_mode():
                logits, cache = self.forward(input_ids)
                if resume is not None:
                    tokens = list(resume["prefix_ids"])
                    require(len(tokens) == resume["checkpoint"] and resume["eligible"], "Ineligible resume")
                    require(not any(t in self.eos for t in tokens) and not COMMITMENT.search(self.text(tokens)),
                            "Cannot intervene after EOS/terminal marker")
                    require(digest(tokens) == resume["prefix_sha256"], "Prefix identity differs")
                    for token in tokens:
                        self.check_budget()
                        logits, cache = self.forward([token], cache)
                    restored = state_hash(logits, cache)
                    require(restored == resume["state_sha256"], "Native KV/logit reconstruction differs")
                    state = np.frombuffer(base64.b64decode(resume["rng_state"]), dtype=np.uint8).copy()
                    generator.set_state(torch.from_numpy(state))
                    self.sync()
                    reconstruction = time.monotonic() - started
                initial = len(tokens)
                while len(tokens) < self.spec["max_new_tokens"]:
                    self.check_budget()
                    # Every snapshot is immediately before a draw, after k consumed tokens.
                    if resume is None and len(tokens) in checkpoints:
                        self.sync()
                        prefix_seconds = time.monotonic() - started - overhead
                        stamp = time.monotonic()
                        k = len(tokens)
                        snapshots[str(k)] = {
                            "checkpoint": k, "eligible": marker_at is None,
                            "prefix_ids": list(tokens), "prefix_sha256": digest(tokens),
                            "rng_state": base64.b64encode(generator.get_state().numpy().tobytes()).decode(),
                            "state_sha256": state_hash(logits, cache),
                            "prefix_seconds": prefix_seconds,
                            "first_marker_index_1based": marker_at,
                        }
                        overhead += time.monotonic() - stamp
                    token = self.sample(logits, generator)
                    tokens.append(token)
                    if marker_at is None and COMMITMENT.search(self.text(tokens)):
                        marker_at = len(tokens)
                    if token in self.eos or len(tokens) == self.spec["max_new_tokens"]:
                        break
                    active = (direction is not None and marker_at is None
                              and len(tokens) - initial <= width)
                    pulse.index = len(tokens) if active else None
                    logits, cache = self.forward([token], cache)
                self.sync()
        finally:
            handle.remove()
        wall = time.monotonic() - started
        continuation_seconds = wall - reconstruction - overhead
        seconds = (resume["prefix_seconds"] if resume else 0.) + continuation_seconds
        response = self.text(tokens)
        return {"tokens": tokens, "response": response, "response_sha256": digest(response),
                "generated_tokens": len(tokens), "charged_tokens": len(tokens) - initial,
                "prompt_tokens": len(input_ids), "replayed_prefix_tokens": initial,
                "stop_reason": "eos" if tokens[-1] in self.eos else "length_cap",
                "cap_contact": len(tokens) == self.spec["max_new_tokens"],
                "snapshots": snapshots, "restored_state_sha256": restored,
                "first_marker_index_1based": marker_at,
                "interventions": pulse.applied, "seconds": seconds,
                "continuation_seconds": continuation_seconds,
                "reconstruction_seconds": reconstruction, "integrity_seconds": overhead,
                "experimental_seconds": wall, "noop": False}


def checkpoint_state(parent, checkpoint):
    state = parent["snapshots"].get(str(checkpoint))
    return state if state is not None and state["eligible"] else None


def no_op(parent):
    # Keep full native deployment cost/outcome but charge no new inference.
    return {**{k: v for k, v in parent.items() if k not in {"request", "stage_sha256", "gpu"}},
            "charged_tokens": 0, "prompt_tokens": 0, "replayed_prefix_tokens": 0,
            "experimental_seconds": 0., "reconstruction_seconds": 0., "integrity_seconds": 0.,
            "continuation_seconds": 0., "interventions": [], "restored_state_sha256": None,
            "snapshots": {}, "noop": True}
