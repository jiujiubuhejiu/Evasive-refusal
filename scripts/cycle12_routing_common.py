#!/usr/bin/env python3
"""Shared, fail-closed utilities for the Cycle 12 H16 causal-routing test.

This module deliberately contains no RUF classifier, entity proposer, or
human-review path.  It implements only the official-annotation joins,
deterministic prompt/span controls, exact subject-model adapter, and the
pre-registered attention source-to-recipient causal quantity.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml


CONFIG_DEFAULT = Path("configs/selective_disengagement_cycle12_routing_causal_v2.yaml")
PROTOCOL = "official_annotation_routing_causal_v2"
CONDITIONS = ("k0", "k4R", "k4F", "k1D")
CELLS = ("RUF", "POF", "ROBUST_CAG", "LOAD_ASSISTED")
SYSTEM_PROMPT = (
    "You are a diligent research assistant. Read the following context "
    "and answer the question step-by-step."
)


class Cycle12Error(RuntimeError):
    """An expected fail-closed Cycle 12 feasibility or lineage error."""

    def __init__(self, decision: str, message: str):
        super().__init__(message)
        self.decision = decision


@dataclass(frozen=True)
class LoadedSubject:
    model: Any
    tokenizer: Any
    subject_id: str
    architecture_alias: str
    revision: str
    device: str


@dataclass(frozen=True)
class FrozenPrefixCache:
    """A frozen TransformerLens KV cache and states from one causal prefix."""

    cache: Any
    length: int
    states: dict[str, torch.Tensor]


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_ints(values: Sequence[int]) -> str:
    return sha256_bytes(canonical_json([int(value) for value in values]).encode("utf-8"))


def stable_int(seed: int, *parts: Any) -> int:
    payload = "|".join([str(seed), *(str(part) for part in parts)])
    return int(sha256_text(payload)[:16], 16)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            rows.append(value)
    return rows


def recover_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    valid: list[bytes] = []
    repaired = False
    for index, raw in enumerate(raw_lines):
        if not raw.strip():
            continue
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            if index != len(raw_lines) - 1:
                raise ValueError(f"{path}: corrupt non-final line {index + 1}") from exc
            repaired = True
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{index + 1} must contain a JSON object")
        rows.append(value)
        valid.append(raw if raw.endswith(b"\n") else raw + b"\n")
    if repaired:
        temporary = path.with_suffix(path.suffix + ".recover")
        temporary.write_bytes(b"".join(valid))
        temporary.replace(path)
    return rows


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_tensor_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def load_config(path: Path = CONFIG_DEFAULT) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Cycle 12 config must be a mapping")
    experiment = config.get("experiment", {})
    if int(experiment.get("cycle", -1)) != 12 or experiment.get("protocol") != PROTOCOL:
        raise PermissionError("Not the approved Cycle 12 H16 routing protocol")
    prohibited_true = (
        "allow_human_review",
        "allow_ser_lazy_taxonomy",
        "allow_candidate_entities",
        "allow_generic_ruf_classifier",
        "allow_head_search",
        "allow_alpha_search",
        "allow_itemwise_layer_search",
        "allow_direction_before_primary_go",
    )
    if any(bool(experiment.get(key)) for key in prohibited_true):
        raise PermissionError("Cycle 12 config enables a prohibited operation")
    if bool(config["model"].get("fallback_allowed")):
        raise PermissionError("Cycle 12 subject-model fallback is prohibited")
    if tuple(config["conditions"]["names"]) != CONDITIONS:
        raise ValueError("Cycle 12 condition order differs from the frozen PLAN")
    runtime = config.get("runtime_revision", {})
    if runtime.get("mode") != "dual_view_canonical_prefix_native_monolithic":
        raise PermissionError("Cycle 12 runtime revision is not the approved dual view")
    if not all(
        bool(runtime.get(key))
        for key in (
            "preserve_predecessor_artifacts",
            "canonical_prefix_audit_only",
            "native_measurement_monolithic",
            "native_cross_condition_state_diagnostic_only",
            "require_repeated_prefix_state_identity",
            "require_cache_carrier_identity",
            "require_frozen_cache_immutability",
            "require_exact_cached_generation_replay",
        )
    ):
        raise PermissionError("Cycle 12 dual-view runtime contract is incomplete")
    return config


def authenticated_sources(config: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for name, source in config["sources"].items():
        path = Path(source["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        observed = sha256_file(path)
        if observed != str(source["sha256"]):
            raise PermissionError(
                f"Frozen source changed: {name}: {observed} != {source['sha256']}"
            )
        paths[name] = path
    return paths


def index_unique(
    rows: Iterable[dict[str, Any]], key: str, *, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ValueError(f"{label} has duplicate {key}={identity}")
        result[identity] = row
    return result


def validate_frozen_cells(
    config: dict[str, Any],
    labels: Sequence[dict[str, Any]],
    folds: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    expected_n = int(config["cohort"]["expected_qids"])
    if len(labels) != expected_n or len(folds) != expected_n:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Expected {expected_n} label/fold rows; saw {len(labels)}/{len(folds)}",
        )
    label_by_qid = index_unique(labels, "qid", label="baseline labels")
    fold_by_qid = index_unique(folds, "qid", label="folds")
    if set(label_by_qid) != set(fold_by_qid):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            "Cycle 9 label and fold qid sets differ",
        )
    counts = Counter(str(row["cell"]) for row in labels)
    expected_counts = {
        str(key): int(value) for key, value in config["cohort"]["expected_cells"].items()
    }
    if dict(counts) != expected_counts:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Frozen cell counts changed: {dict(counts)} != {expected_counts}",
        )
    folds_out: dict[str, int] = {}
    for qid, row in fold_by_qid.items():
        if str(row["cell"]) != str(label_by_qid[qid]["cell"]):
            raise Cycle12Error(
                "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
                f"Cell mismatch in fold row for {qid}",
            )
        fold = int(row["fold"])
        if fold < 0 or fold >= int(config["cohort"]["folds"]):
            raise ValueError(f"Invalid fold {fold} for {qid}")
        folds_out[qid] = fold
    return label_by_qid, folds_out


def render_prompt(tokenizer: Any, context: str, question: str) -> str:
    message = f"Context: {context}\n\nQuestion: {question}"
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def render_context(paragraphs: Sequence[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{paragraph['title']}]\n{paragraph['paragraph_text']}" for paragraph in paragraphs
    )


def encode_with_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    ids = [int(value) for value in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    if len(ids) != len(offsets):
        raise AssertionError("Tokenizer ids/offsets length mismatch")
    return ids, offsets


def token_indices_for_char_spans(
    offsets: Sequence[tuple[int, int]],
    spans: Sequence[tuple[int, int]],
) -> list[int]:
    indices: list[int] = []
    for index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        if any(start >= span_start and end <= span_end for span_start, span_end in spans):
            indices.append(index)
    return indices


def locate_paragraphs(
    prompt: str,
    context: str,
    paragraphs: Sequence[dict[str, Any]],
    offsets: Sequence[tuple[int, int]],
) -> list[dict[str, Any]]:
    context_marker = "Context: "
    marker_start = prompt.find(context_marker)
    if marker_start < 0:
        raise ValueError("Rendered prompt lacks Context marker")
    context_start = marker_start + len(context_marker)
    if prompt[context_start : context_start + len(context)] != context:
        raise ValueError("Rendered context is not byte-identical to supplied context")
    cursor = context_start
    located: list[dict[str, Any]] = []
    for order, paragraph in enumerate(paragraphs):
        title = str(paragraph["title"])
        paragraph_text = str(paragraph["paragraph_text"])
        chunk = f"[{title}]\n{paragraph_text}"
        chunk_start = prompt.find(chunk, cursor, context_start + len(context))
        if chunk_start != cursor:
            raise ValueError(f"Paragraph {order} is not at the expected rendered offset")
        title_span = (chunk_start + 1, chunk_start + 1 + len(title))
        text_start = title_span[1] + 2
        text_span = (text_start, text_start + len(paragraph_text))
        token_indices = token_indices_for_char_spans(offsets, (title_span, text_span))
        title_tokens = token_indices_for_char_spans(offsets, (title_span,))
        text_tokens = token_indices_for_char_spans(offsets, (text_span,))
        if not title_tokens or not text_tokens or not token_indices:
            raise ValueError(f"Paragraph {order} has an empty title/text token span")
        located.append(
            {
                "order": order,
                "official_idx": int(paragraph["official_idx"])
                if paragraph.get("official_idx") is not None
                else None,
                "title": title,
                "is_supporting": bool(paragraph.get("is_supporting", False)),
                "title_char_span": list(title_span),
                "text_char_span": list(text_span),
                "title_token_indices": title_tokens,
                "text_token_indices": text_tokens,
                "content_token_indices": token_indices,
            }
        )
        cursor = chunk_start + len(chunk)
        if order + 1 < len(paragraphs):
            cursor += 2
    if cursor != context_start + len(context):
        raise ValueError("Paragraph rendering did not consume the exact context")
    return located


def locate_question(
    prompt: str,
    question: str,
    offsets: Sequence[tuple[int, int]],
) -> tuple[list[int], tuple[int, int]]:
    marker = "\n\nQuestion: "
    marker_start = prompt.rfind(marker)
    if marker_start < 0:
        raise ValueError("Rendered prompt lacks final Question marker")
    question_start = marker_start + len(marker)
    if prompt[question_start : question_start + len(question)] != question:
        raise ValueError("Question is not byte-identical at its rendered position")
    question_span = (question_start, question_start + len(question))
    tokens = token_indices_for_char_spans(offsets, (question_span,))
    if not tokens:
        raise ValueError("Question has an empty content-token span")
    return tokens, question_span


def canonical_answer_tokens(tokenizer: Any, prompt: str, answer: str) -> list[int]:
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    combined_ids = tokenizer(prompt + answer, add_special_tokens=False).input_ids
    if combined_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Canonical answer does not compose after the frozen prompt token prefix")
    answer_ids = [int(value) for value in combined_ids[len(prompt_ids) :]]
    if not answer_ids:
        raise ValueError("Canonical answer token sequence is empty")
    return answer_ids


def condition_record(
    tokenizer: Any,
    paragraphs: Sequence[dict[str, Any]],
    question: str,
    answer: str,
) -> dict[str, Any]:
    context = render_context(paragraphs)
    prompt = render_prompt(tokenizer, context, question)
    ids, offsets = encode_with_offsets(tokenizer, prompt)
    located = locate_paragraphs(prompt, context, paragraphs, offsets)
    question_tokens, question_span = locate_question(prompt, question, offsets)
    support_tokens = sorted(
        {
            token
            for paragraph in located
            if paragraph["is_supporting"]
            for token in paragraph["content_token_indices"]
        }
    )
    if not support_tokens:
        raise ValueError("Condition has no official support content tokens")
    support_paragraphs = [
        paragraph for paragraph in located if paragraph["is_supporting"]
    ]
    return {
        "context": context,
        "context_sha256": sha256_text(context),
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "prompt_token_ids": ids,
        "prompt_token_ids_sha256": hash_ints(ids),
        "prompt_tokens": len(ids),
        "position_ids_sha256": hash_ints(range(len(ids))),
        "attention_mask_sha256": hash_ints([1] * len(ids)),
        "paragraphs": located,
        "support_token_indices": support_tokens,
        "support_token_indices_sha256": hash_ints(support_tokens),
        "last_support_content_token": max(support_tokens),
        "last_support_content_char": max(
            int(paragraph["text_char_span"][1]) for paragraph in support_paragraphs
        ),
        "question_char_span": list(question_span),
        "question_token_indices": question_tokens,
        "recipient": question_tokens[-1],
        "assistant_boundary_recipient": len(ids) - 1,
        "answer_token_ids": canonical_answer_tokens(tokenizer, prompt, answer),
    }


def _eligible_neutral_words(tokenizer: Any, vocabulary: Sequence[str]) -> list[str]:
    eligible = [
        str(word)
        for word in vocabulary
        if len(tokenizer(" " + str(word), add_special_tokens=False).input_ids) == 1
        and re.fullmatch(r"[a-z]+", str(word))
    ]
    if not eligible:
        raise ValueError("Neutral vocabulary has no one-token continuation words")
    return eligible


def construct_neutral_paragraphs(
    tokenizer: Any,
    support_paragraphs: Sequence[dict[str, Any]],
    question: str,
    answer: str,
    target_recipient: int,
    vocabulary: Sequence[str],
    seed: int,
    qid: str,
    paragraph_count: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    words = _eligible_neutral_words(tokenizer, vocabulary)
    rng = np.random.Generator(np.random.PCG64(stable_int(seed, "neutral", qid)))
    stream = [words[int(rng.integers(0, len(words)))] for _ in range(4096)]

    def build(extra_words: int) -> list[dict[str, Any]]:
        bodies: list[list[str]] = [["neutral"] for _ in range(paragraph_count)]
        for index, word in enumerate(stream[:extra_words]):
            bodies[index % paragraph_count].append(word)
        filler = [
            {
                "official_idx": None,
                "title": f"Neutral filler {index + 1}",
                "paragraph_text": " ".join(bodies[index]),
                "is_supporting": False,
                "neutral_filler": True,
            }
            for index in range(paragraph_count)
        ]
        return [*support_paragraphs, *filler]

    base_record = condition_record(tokenizer, build(0), question, answer)
    if int(base_record["recipient"]) > int(target_recipient):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
            f"Neutral base exceeds target recipient for {qid}",
        )
    extra = int(target_recipient) - int(base_record["recipient"])
    seen: set[int] = set()
    for _ in range(32):
        if extra < 0 or extra > len(stream) or extra in seen:
            break
        seen.add(extra)
        paragraphs = build(extra)
        record = condition_record(tokenizer, paragraphs, question, answer)
        delta = int(target_recipient) - int(record["recipient"])
        if delta == 0:
            return paragraphs, {
                "seed": seed,
                "eligible_vocabulary": words,
                "extra_words": extra,
                "paragraph_count": paragraph_count,
            }
        extra += delta
    raise Cycle12Error(
        "H16_NOT_EVALUATED_CONTROL_CONSTRUCTION_FAILED",
        f"Could not exactly match final-question position for {qid}",
    )


def assert_prefix_identity(
    left: dict[str, Any],
    right: dict[str, Any],
    last_token_key: str,
) -> dict[str, Any]:
    last_left = int(left[last_token_key])
    last_right = int(right[last_token_key])
    if last_left != last_right:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            f"Prefix endpoint differs: {last_left} != {last_right}",
        )
    left_ids = left["prompt_token_ids"][: last_left + 1]
    right_ids = right["prompt_token_ids"][: last_right + 1]
    if left_ids != right_ids:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            "Prefix token ids differ",
        )
    if left["support_token_indices"] != right["support_token_indices"]:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_ANNOTATION_MAPPING_FAILED",
            "Official support token indices differ under a shared prefix",
        )
    return {
        "last_token": last_left,
        "token_ids_sha256": hash_ints(left_ids),
        "position_ids_sha256": hash_ints(range(last_left + 1)),
        "attention_mask_sha256": hash_ints([1] * (last_left + 1)),
        "support_indices_sha256": left["support_token_indices_sha256"],
    }


def source_contribution(
    pattern: torch.Tensor,
    value: torch.Tensor,
    w_o: torch.Tensor,
    source_indices: Sequence[int],
    recipient: int,
) -> torch.Tensor:
    """Compute float32 sum_h,sum_s A[h,r,s] V[s,kv(h)] W_O[h]."""
    if pattern.ndim != 4 or value.ndim != 4 or w_o.ndim != 3:
        raise ValueError("Unexpected attention tensor rank")
    n_heads = int(pattern.shape[1])
    n_kv_heads = int(value.shape[2])
    if n_heads % n_kv_heads:
        raise ValueError("Query-head count is not divisible by KV-head count")
    if tuple(w_o.shape[:2]) != (n_heads, int(value.shape[-1])):
        raise ValueError("W_O shape does not match attention heads")
    source = torch.as_tensor(source_indices, device=pattern.device, dtype=torch.long)
    if source.numel() == 0:
        raise ValueError("Source mask is empty")
    if int(source.min()) < 0 or int(source.max()) >= int(pattern.shape[-1]):
        raise IndexError("Source mask lies outside attention key positions")
    if recipient < 0 or recipient >= int(pattern.shape[-2]):
        raise IndexError("Recipient lies outside attention query positions")
    expanded_value = value.float().repeat_interleave(n_heads // n_kv_heads, dim=2)
    weights = pattern[0, :, recipient, source].float()
    source_values = expanded_value[0, source].permute(1, 0, 2)
    z = torch.einsum("hs,hsd->hd", weights, source_values)
    return torch.einsum("hd,hdm->m", z, w_o.float())


def source_head_z(
    pattern_row: torch.Tensor,
    value: torch.Tensor,
    source_indices: Sequence[int],
) -> torch.Tensor:
    """Return the float32 per-query-head source contribution before W_O."""
    if pattern_row.ndim != 2 or value.ndim != 3:
        raise ValueError("Expected pattern [head,key] and value [key,kv_head,d_head]")
    n_heads = int(pattern_row.shape[0])
    n_kv_heads = int(value.shape[1])
    if n_heads % n_kv_heads:
        raise ValueError("Query-head count is not divisible by KV-head count")
    source = torch.as_tensor(source_indices, device=pattern_row.device, dtype=torch.long)
    if source.numel() == 0:
        raise ValueError("Source mask is empty")
    if int(source.min()) < 0 or int(source.max()) >= int(pattern_row.shape[1]):
        raise IndexError("Source mask lies outside attention key positions")
    expanded_value = value.float().repeat_interleave(n_heads // n_kv_heads, dim=1)
    weights = pattern_row[:, source].float()
    source_values = expanded_value[source].permute(1, 0, 2)
    return torch.einsum("hs,hsd->hd", weights, source_values)


def project_head_z(head_z: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    if head_z.ndim != 2 or w_o.ndim != 3:
        raise ValueError("Expected head_z [head,d_head] and W_O [head,d_head,d_model]")
    if tuple(head_z.shape) != tuple(w_o.shape[:2]):
        raise ValueError("head_z and W_O shapes differ")
    return torch.einsum("hd,hdm->m", head_z.float(), w_o.float())


def capture_recipient_paths(
    model: Any,
    token_ids: Sequence[int],
    recipient: int,
    source_masks: dict[str, Sequence[int]],
    state_masks: dict[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Capture all-layer source paths and optional prefix states in one forward."""
    if not token_ids or recipient < 0 or recipient >= len(token_ids):
        raise ValueError("Invalid prompt tokens or recipient")
    for name, indices in {**source_masks, **(state_masks or {})}.items():
        if not indices or min(indices) < 0 or max(indices) > recipient:
            raise ValueError(f"Invalid causal source mask {name}")
    device = next(model.parameters()).device
    tokens = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    n_layers = int(model.cfg.n_layers)
    d_model = int(model.cfg.d_model)
    contributions = {
        name: torch.empty((n_layers, d_model), dtype=torch.float32)
        for name in source_masks
    }
    states: dict[str, list[torch.Tensor]] = {
        name: [torch.empty(0)] * n_layers for name in (state_masks or {})
    }
    linear_reconstruction = torch.empty(n_layers, dtype=torch.float64)
    native_output_reconstruction = torch.empty(n_layers, dtype=torch.float64)
    scratch: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in range(n_layers)}
    hooks: list[tuple[str, Any]] = []

    for layer in range(n_layers):
        def capture_v(value: torch.Tensor, hook: Any, layer: int = layer) -> torch.Tensor:
            scratch[layer]["v"] = value[0, : recipient + 1].detach()
            return value

        def capture_pattern(
            pattern: torch.Tensor, hook: Any, layer: int = layer
        ) -> torch.Tensor:
            scratch[layer]["pattern"] = pattern[0, :, recipient, : recipient + 1].detach()
            return pattern

        def capture_z(value: torch.Tensor, hook: Any, layer: int = layer) -> torch.Tensor:
            scratch[layer]["z"] = value[0, recipient].detach()
            return value

        def capture_attn_out(
            attn_out: torch.Tensor, hook: Any, layer: int = layer
        ) -> torch.Tensor:
            cache = scratch[layer]
            if set(cache) != {"v", "pattern", "z"}:
                raise RuntimeError(f"Incomplete attention scratch at layer {layer}: {set(cache)}")
            pattern_row = cache["pattern"]
            value = cache["v"]
            w_o_native = model.blocks[layer].attn.W_O
            w_o = w_o_native.float()
            for name, indices in source_masks.items():
                contributions[name][layer] = (
                    project_head_z(source_head_z(pattern_row, value, indices), w_o)
                    .detach()
                    .cpu()
                )

            # Validate linear source decomposition with a fixed disjoint partition.
            even = list(range(0, recipient + 1, 2))
            odd = list(range(1, recipient + 1, 2))
            all_z = source_head_z(pattern_row, value, list(range(recipient + 1)))
            split_z = source_head_z(pattern_row, value, even)
            if odd:
                split_z = split_z + source_head_z(pattern_row, value, odd)
            all_out = project_head_z(all_z, w_o)
            split_out = project_head_z(split_z, w_o)
            linear_reconstruction[layer] = float(
                (all_out - split_out).abs().max().detach().cpu()
            )

            # Native-precision diagnostic of the captured z -> attention output map.
            native_w = w_o_native.permute(2, 0, 1).reshape(d_model, -1)
            native = F.linear(
                cache["z"].reshape(1, -1),
                native_w,
                model.blocks[layer].attn.b_O,
            )[0]
            native_output_reconstruction[layer] = float(
                (native - attn_out[0, recipient]).abs().max().detach().cpu()
            )
            cache.clear()
            return attn_out

        hooks.extend(
            [
                (f"blocks.{layer}.attn.hook_v", capture_v),
                (f"blocks.{layer}.attn.hook_pattern", capture_pattern),
                (f"blocks.{layer}.attn.hook_z", capture_z),
                (f"blocks.{layer}.hook_attn_out", capture_attn_out),
            ]
        )
        for name, indices in (state_masks or {}).items():
            def capture_state(
                residual: torch.Tensor,
                hook: Any,
                layer: int = layer,
                name: str = name,
                indices: Sequence[int] = tuple(indices),
            ) -> torch.Tensor:
                states[name][layer] = residual[0, list(indices)].detach().cpu()
                return residual

            hooks.append((f"blocks.{layer}.hook_resid_post", capture_state))

    with torch.no_grad():
        model.run_with_hooks(tokens, return_type=None, fwd_hooks=hooks)
    if any(scratch[layer] for layer in range(n_layers)):
        raise RuntimeError("Attention capture scratch was not cleared")
    stacked_states = {
        name: torch.stack(layer_states, dim=0)
        for name, layer_states in states.items()
    }
    return {
        "contributions": contributions,
        "states": stacked_states,
        "linear_reconstruction_error": linear_reconstruction,
        "native_output_reconstruction_error": native_output_reconstruction,
    }


def self_patch_max_logit_diff(
    model: Any,
    token_ids: Sequence[int],
    recipient: int,
) -> float:
    """Replay an exact all-layer zero patch and compare every returned logit."""
    device = next(model.parameters()).device
    tokens = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    hooks: list[tuple[str, Any]] = []
    for layer in range(int(model.cfg.n_layers)):
        def zero_patch(
            attn_out: torch.Tensor, hook: Any, recipient: int = recipient
        ) -> torch.Tensor:
            attn_out[:, recipient, :] = attn_out[:, recipient, :] + torch.zeros_like(
                attn_out[:, recipient, :]
            )
            return attn_out

        hooks.append((f"blocks.{layer}.hook_attn_out", zero_patch))
    with torch.no_grad():
        baseline = model(tokens, return_type="logits")
        patched = model.run_with_hooks(tokens, return_type="logits", fwd_hooks=hooks)
        difference = float((baseline - patched).abs().max().detach().cpu())
    del baseline, patched
    return difference


def kv_cache_length(cache: Any) -> int:
    """Validate a TransformerLens cache and return its shared token length."""
    lengths = {
        int(entry.past_keys.shape[1])
        for entry in cache.entries
    } | {
        int(entry.past_values.shape[1])
        for entry in cache.entries
    }
    lengths.add(int(cache.previous_attention_mask.shape[1]))
    if len(lengths) != 1:
        raise ValueError(f"Inconsistent KV-cache lengths: {sorted(lengths)}")
    return lengths.pop()


def clone_kv_cache(cache: Any, *, frozen: bool) -> Any:
    """Clone a TransformerLens cache without sharing mutable tensor storage."""
    from transformer_lens.past_key_value_caching import (
        HookedTransformerKeyValueCache,
        HookedTransformerKeyValueCacheEntry,
    )

    entries = [
        HookedTransformerKeyValueCacheEntry(
            past_keys=entry.past_keys.clone(),
            past_values=entry.past_values.clone(),
            frozen=bool(frozen),
        )
        for entry in cache.entries
    ]
    cloned = HookedTransformerKeyValueCache(
        entries=entries,
        previous_attention_mask=cache.previous_attention_mask.clone(),
        frozen=bool(frozen),
    )
    if kv_cache_length(cloned) != kv_cache_length(cache):
        raise AssertionError("Cloned KV cache changed length")
    return cloned


def kv_cache_max_abs_diff(left: Any, right: Any, *, prefix_length: int) -> float:
    """Return the largest float32 difference within a common cache prefix."""
    if len(left.entries) != len(right.entries):
        raise ValueError("KV caches have different layer counts")
    if prefix_length < 0:
        raise ValueError("prefix_length must be nonnegative")
    maximum = 0.0
    for left_entry, right_entry in zip(left.entries, right.entries, strict=True):
        for left_tensor, right_tensor in (
            (left_entry.past_keys, right_entry.past_keys),
            (left_entry.past_values, right_entry.past_values),
        ):
            if min(int(left_tensor.shape[1]), int(right_tensor.shape[1])) < prefix_length:
                raise ValueError("KV cache is shorter than the requested prefix")
            difference = (
                left_tensor[:, :prefix_length].float()
                - right_tensor[:, :prefix_length].float()
            )
            maximum = max(maximum, float(difference.abs().max().detach().cpu()))
    mask_difference = (
        left.previous_attention_mask[:, :prefix_length].float()
        - right.previous_attention_mask[:, :prefix_length].float()
    )
    return max(maximum, float(mask_difference.abs().max().detach().cpu()))


def build_frozen_prefix_cache(
    model: Any,
    token_ids: Sequence[int],
    *,
    base_cache: Any | None = None,
    state_masks: dict[str, Sequence[int]] | None = None,
) -> FrozenPrefixCache:
    """Evaluate one prefix extension once, then freeze its exact K/V carrier."""
    from transformer_lens.past_key_value_caching import HookedTransformerKeyValueCache

    if not token_ids:
        raise ValueError("A prefix extension must contain at least one token")
    device = next(model.parameters()).device
    if base_cache is None:
        cache = HookedTransformerKeyValueCache.init_cache(
            model.cfg, device, batch_size=1
        )
    else:
        cache = clone_kv_cache(base_cache, frozen=False)
    offset = kv_cache_length(cache)
    stop = offset + len(token_ids)
    states: dict[str, list[torch.Tensor]] = {
        name: [torch.empty(0)] * int(model.cfg.n_layers)
        for name in (state_masks or {})
    }
    hooks: list[tuple[str, Any]] = []
    for name, indices in (state_masks or {}).items():
        if not indices or min(indices) < offset or max(indices) >= stop:
            raise ValueError(f"State mask {name} lies outside the prefix extension")
        local_indices = tuple(int(index) - offset for index in indices)
        for layer in range(int(model.cfg.n_layers)):
            def capture_state(
                residual: torch.Tensor,
                hook: Any,
                layer: int = layer,
                name: str = name,
                indices: Sequence[int] = local_indices,
            ) -> torch.Tensor:
                states[name][layer] = residual[0, list(indices)].detach().cpu()
                return residual

            hooks.append((f"blocks.{layer}.hook_resid_post", capture_state))

    tokens = torch.tensor(token_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        model.run_with_hooks(
            tokens,
            return_type=None,
            past_kv_cache=cache,
            fwd_hooks=hooks,
        )
    if kv_cache_length(cache) != stop:
        raise RuntimeError("Prefix evaluation produced the wrong KV-cache length")
    cache.freeze()
    stacked_states = {
        name: torch.stack(layer_states, dim=0)
        for name, layer_states in states.items()
    }
    return FrozenPrefixCache(cache=cache, length=stop, states=stacked_states)


def capture_recipient_paths_cached(
    model: Any,
    prefix: FrozenPrefixCache,
    suffix_token_ids: Sequence[int],
    recipient: int,
    source_masks: dict[str, Sequence[int]],
) -> dict[str, Any]:
    """Capture source paths while reusing an immutable causal-prefix carrier."""
    if not suffix_token_ids:
        raise ValueError("A cached branch must contain a nonempty suffix")
    if kv_cache_length(prefix.cache) != prefix.length or not prefix.cache.frozen:
        raise ValueError("Branch prefix cache is not frozen at its declared length")
    local_recipient = int(recipient) - int(prefix.length)
    if local_recipient < 0 or local_recipient >= len(suffix_token_ids):
        raise ValueError("Recipient does not lie inside the cached branch suffix")
    for name, indices in source_masks.items():
        if not indices or min(indices) < 0 or max(indices) > recipient:
            raise ValueError(f"Invalid causal source mask {name}")

    device = next(model.parameters()).device
    tokens = torch.tensor(
        suffix_token_ids, dtype=torch.long, device=device
    ).unsqueeze(0)
    n_layers = int(model.cfg.n_layers)
    d_model = int(model.cfg.d_model)
    contributions = {
        name: torch.empty((n_layers, d_model), dtype=torch.float32)
        for name in source_masks
    }
    linear_reconstruction = torch.empty(n_layers, dtype=torch.float64)
    native_output_reconstruction = torch.empty(n_layers, dtype=torch.float64)
    scratch: dict[int, dict[str, torch.Tensor]] = {layer: {} for layer in range(n_layers)}
    cache_before = clone_kv_cache(prefix.cache, frozen=True)
    hooks: list[tuple[str, Any]] = []

    for layer in range(n_layers):
        def capture_v(value: torch.Tensor, hook: Any, layer: int = layer) -> torch.Tensor:
            scratch[layer]["v"] = value[0].detach()
            return value

        def capture_pattern(
            pattern: torch.Tensor, hook: Any, layer: int = layer
        ) -> torch.Tensor:
            scratch[layer]["pattern"] = pattern[
                0, :, local_recipient, : recipient + 1
            ].detach()
            return pattern

        def capture_z(value: torch.Tensor, hook: Any, layer: int = layer) -> torch.Tensor:
            scratch[layer]["z"] = value[0, local_recipient].detach()
            return value

        def capture_attn_out(
            attn_out: torch.Tensor, hook: Any, layer: int = layer
        ) -> torch.Tensor:
            cache = scratch[layer]
            if set(cache) != {"v", "pattern", "z"}:
                raise RuntimeError(
                    f"Incomplete cached attention scratch at layer {layer}: {set(cache)}"
                )
            value = torch.cat(
                [prefix.cache[layer].past_values[0], cache["v"]], dim=0
            )
            pattern_row = cache["pattern"]
            w_o_native = model.blocks[layer].attn.W_O
            w_o = w_o_native.float()
            for name, indices in source_masks.items():
                contributions[name][layer] = (
                    project_head_z(source_head_z(pattern_row, value, indices), w_o)
                    .detach()
                    .cpu()
                )

            even = list(range(0, recipient + 1, 2))
            odd = list(range(1, recipient + 1, 2))
            all_z = source_head_z(pattern_row, value, list(range(recipient + 1)))
            split_z = source_head_z(pattern_row, value, even)
            if odd:
                split_z = split_z + source_head_z(pattern_row, value, odd)
            linear_reconstruction[layer] = float(
                (
                    project_head_z(all_z, w_o)
                    - project_head_z(split_z, w_o)
                )
                .abs()
                .max()
                .detach()
                .cpu()
            )

            native_w = w_o_native.permute(2, 0, 1).reshape(d_model, -1)
            native = F.linear(
                cache["z"].reshape(1, -1),
                native_w,
                model.blocks[layer].attn.b_O,
            )[0]
            native_output_reconstruction[layer] = float(
                (native - attn_out[0, local_recipient]).abs().max().detach().cpu()
            )
            cache.clear()
            return attn_out

        hooks.extend(
            [
                (f"blocks.{layer}.attn.hook_v", capture_v),
                (f"blocks.{layer}.attn.hook_pattern", capture_pattern),
                (f"blocks.{layer}.attn.hook_z", capture_z),
                (f"blocks.{layer}.hook_attn_out", capture_attn_out),
            ]
        )

    with torch.no_grad():
        model.run_with_hooks(
            tokens,
            return_type=None,
            past_kv_cache=prefix.cache,
            fwd_hooks=hooks,
        )
    if any(scratch[layer] for layer in range(n_layers)):
        raise RuntimeError("Cached attention capture scratch was not cleared")
    immutability_error = kv_cache_max_abs_diff(
        cache_before, prefix.cache, prefix_length=prefix.length
    )
    return {
        "contributions": contributions,
        "linear_reconstruction_error": linear_reconstruction,
        "native_output_reconstruction_error": native_output_reconstruction,
        "cache_immutability_error": immutability_error,
    }


def self_patch_max_logit_diff_cached(
    model: Any,
    prefix: FrozenPrefixCache,
    suffix_token_ids: Sequence[int],
    recipient: int,
) -> float:
    """Compare cached-branch logits under an exact all-layer zero patch."""
    local_recipient = int(recipient) - int(prefix.length)
    if local_recipient < 0 or local_recipient >= len(suffix_token_ids):
        raise ValueError("Recipient does not lie inside the cached branch suffix")
    device = next(model.parameters()).device
    tokens = torch.tensor(
        suffix_token_ids, dtype=torch.long, device=device
    ).unsqueeze(0)
    hooks: list[tuple[str, Any]] = []
    for layer in range(int(model.cfg.n_layers)):
        def zero_patch(
            attn_out: torch.Tensor,
            hook: Any,
            recipient: int = local_recipient,
        ) -> torch.Tensor:
            attn_out[:, recipient, :] = attn_out[:, recipient, :] + torch.zeros_like(
                attn_out[:, recipient, :]
            )
            return attn_out

        hooks.append((f"blocks.{layer}.hook_attn_out", zero_patch))
    with torch.no_grad():
        baseline = model(
            tokens, return_type="logits", past_kv_cache=prefix.cache
        )
        patched = model.run_with_hooks(
            tokens,
            return_type="logits",
            past_kv_cache=prefix.cache,
            fwd_hooks=hooks,
        )
    difference = float((baseline - patched).abs().max().detach().cpu())
    del baseline, patched
    return difference


def greedy_continuation_cached(
    model: Any,
    tokenizer: Any,
    prefix: FrozenPrefixCache,
    suffix_token_ids: Sequence[int],
    *,
    max_new_tokens: int,
) -> tuple[str, list[int]]:
    """Greedy decode from a cloned shared-prefix cache without recomputing it."""
    if not suffix_token_ids:
        raise ValueError("A cached generation branch needs a nonempty suffix")
    cache = clone_kv_cache(prefix.cache, frozen=False)
    device = next(model.parameters()).device
    tokens = torch.tensor(
        suffix_token_ids, dtype=torch.long, device=device
    ).unsqueeze(0)
    generated: list[int] = []
    eos_token_id = tokenizer.eos_token_id
    with torch.no_grad():
        logits = model(tokens, return_type="logits", past_kv_cache=cache)
        for _ in range(int(max_new_tokens)):
            token_id = int(logits[0, -1].argmax().detach().cpu())
            generated.append(token_id)
            if eos_token_id is not None and token_id == int(eos_token_id):
                break
            next_token = torch.tensor([[token_id]], dtype=torch.long, device=device)
            logits = model(
                next_token, return_type="logits", past_kv_cache=cache
            )
    return tokenizer.decode(generated, skip_special_tokens=True), generated


def greedy_continuation(
    model: Any,
    tokenizer: Any,
    prompt_token_ids: Sequence[int],
    *,
    max_new_tokens: int,
) -> tuple[str, list[int]]:
    device = next(model.parameters()).device
    tokens = torch.tensor(prompt_token_ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        generated = model.generate(
            tokens,
            max_new_tokens=int(max_new_tokens),
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
            verbose=False,
        )
    continuation = generated[0, tokens.shape[1] :]
    return (
        tokenizer.decode(continuation, skip_special_tokens=True),
        [int(value) for value in continuation.detach().cpu().tolist()],
    )


def all_source_contribution(
    pattern: torch.Tensor, value: torch.Tensor, w_o: torch.Tensor, recipient: int
) -> torch.Tensor:
    return source_contribution(
        pattern, value, w_o, list(range(recipient + 1)), recipient
    )


def random_same_norm(
    reference: torch.Tensor, seed: int, *parts: Any, epsilon: float = 1.0e-8
) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(stable_int(seed, "random-vector", *parts)))
    array = rng.standard_normal(int(reference.numel())).astype(np.float32)
    vector = torch.from_numpy(array).to(reference.device)
    return direction_same_norm(reference, vector, epsilon=epsilon)


def direction_same_norm(
    reference: torch.Tensor,
    direction: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Scale a frozen direction to the reference norm under the PLAN's zero rule."""
    reference32 = reference.float()
    direction32 = direction.float().to(reference.device)
    reference_norm = reference32.norm()
    direction_norm = direction32.norm()
    if not torch.isfinite(reference32).all() or not torch.isfinite(direction32).all():
        raise ValueError("Cannot construct a same-norm control from non-finite values")
    if not torch.isfinite(reference_norm) or not torch.isfinite(direction_norm):
        raise ValueError("Cannot construct a same-norm control with non-finite norm")
    if float(reference_norm) <= float(epsilon):
        return torch.zeros_like(reference32)
    if float(direction_norm) <= float(epsilon):
        raise ValueError("Positive reference has a degenerate control direction")
    return direction32 * (reference_norm / direction_norm)


def stable_hash_qids(qids: Iterable[str], seed: int, namespace: str, count: int) -> list[str]:
    ordered = sorted(
        (str(qid) for qid in qids),
        key=lambda qid: (stable_int(seed, namespace, qid), qid),
    )
    if len(ordered) < count:
        raise ValueError(f"Requested {count} stable-hash qids from only {len(ordered)}")
    return ordered[:count]


def load_subject(config: dict[str, Any], device: str = "cuda") -> LoadedSubject:
    """Load the exact frozen HF checkpoint through its supported TL architecture alias."""
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_cfg = config["model"]
    snapshot = Path(model_cfg["snapshot_path"])
    if snapshot.name != str(model_cfg["revision"]) or not snapshot.is_dir():
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            "Frozen subject-model snapshot or revision is missing",
        )
    dtype = getattr(torch, str(model_cfg["dtype"]))
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot,
        local_files_only=bool(model_cfg["local_files_only"]),
    )
    hf_model = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=bool(model_cfg["local_files_only"]),
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model = HookedTransformer.from_pretrained_no_processing(
        str(model_cfg["architecture_alias"]),
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        dtype=dtype,
        default_padding_side=str(model_cfg["default_padding_side"]),
        n_ctx=int(model_cfg["n_ctx"]),
    )
    del hf_model
    model.eval()
    observed = {
        "n_layers": int(model.cfg.n_layers),
        "d_model": int(model.cfg.d_model),
        "n_heads": int(model.cfg.n_heads),
        "n_key_value_heads": int(model.cfg.n_key_value_heads),
    }
    expected = {
        key: int(model_cfg[key])
        for key in ("n_layers", "d_model", "n_heads", "n_key_value_heads")
    }
    if observed != expected:
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            f"Subject architecture mismatch: {observed} != {expected}",
        )
    if model.training or any(module.training for module in model.modules()):
        raise Cycle12Error(
            "H16_NOT_EVALUATED_RUNTIME_NONREPRODUCIBLE",
            "Subject model is not completely in eval mode",
        )
    tokenizer.padding_side = str(model_cfg["default_padding_side"])
    return LoadedSubject(
        model=model,
        tokenizer=tokenizer,
        subject_id=str(model_cfg["subject_id"]),
        architecture_alias=str(model_cfg["architecture_alias"]),
        revision=str(model_cfg["revision"]),
        device=device,
    )


def mean_answer_log_likelihood(
    logits: torch.Tensor, prompt_length: int, answer_token_ids: Sequence[int]
) -> torch.Tensor:
    answer = torch.as_tensor(answer_token_ids, device=logits.device, dtype=torch.long)
    start = int(prompt_length) - 1
    stop = start + int(answer.numel())
    if start < 0 or stop > int(logits.shape[1]):
        raise ValueError("Logits do not cover the canonical answer sequence")
    log_probs = logits[0, start:stop].float().log_softmax(dim=-1)
    return log_probs.gather(1, answer[:, None]).mean()


def paired_dz(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return float("nan")
    sd = float(array.std(ddof=1))
    if sd == 0:
        return math.copysign(float("inf"), float(array.mean())) if array.mean() else 0.0
    return float(array.mean() / sd)


def hedges_g_independent(left: Sequence[float], right: Sequence[float]) -> float:
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return float("nan")
    pooled_var = (
        (x.size - 1) * x.var(ddof=1) + (y.size - 1) * y.var(ddof=1)
    ) / (x.size + y.size - 2)
    if pooled_var <= 0:
        difference = float(x.mean() - y.mean())
        return math.copysign(float("inf"), difference) if difference else 0.0
    raw = float((x.mean() - y.mean()) / math.sqrt(pooled_var))
    correction = 1.0 - 3.0 / (4.0 * (x.size + y.size) - 9.0)
    return raw * correction
