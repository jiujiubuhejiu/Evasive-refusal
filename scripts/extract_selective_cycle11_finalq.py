#!/usr/bin/env python3
"""Prepared final-question-token extractor; real model execution is locked."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from scripts.cycle11_availability_contract import (
        SYNTHETIC_MARKER,
        load_config,
        require_real_execution_unlock,
        validate_preparation_contract,
    )
except ModuleNotFoundError:  # direct ``python scripts/...`` execution
    from cycle11_availability_contract import (
        SYNTHETIC_MARKER,
        load_config,
        require_real_execution_unlock,
        validate_preparation_contract,
    )


def final_overlapping_token_index(
    offsets: list[tuple[int, int]], *, question_start: int, question_end: int
) -> int:
    if not 0 <= question_start < question_end:
        raise ValueError("Question character span must be non-empty")
    candidates = [
        index for index, (start, end) in enumerate(offsets)
        if end > question_start and start < question_end and end > start
    ]
    if not candidates:
        raise ValueError("No token overlaps the question character span")
    return candidates[-1]


def locate_question_span(prompt: str, question: str) -> tuple[int, int]:
    marker = "Question: "
    marker_start = prompt.rfind(marker)
    if marker_start < 0:
        raise ValueError("Rendered prompt does not contain the frozen Question marker")
    start = marker_start + len(marker)
    if not prompt.startswith(question, start):
        raise ValueError("Rendered question text differs from the frozen source question")
    return start, start + len(question)


def locate_final_question_token(tokenizer: Any, prompt: str, question: str) -> tuple[int, tuple[int, int]]:
    question_start, question_end = locate_question_span(prompt, question)
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    index = final_overlapping_token_index(
        offsets, question_start=question_start, question_end=question_end
    )
    return index, offsets[index]


def synthetic_check() -> dict[str, Any]:
    prompt = "<user>Context: alpha beta\n\nQuestion: who won?</user><assistant>"
    question = "who won?"
    start, end = locate_question_span(prompt, question)
    offsets = [(index, index + 1) for index in range(len(prompt))]
    index = final_overlapping_token_index(offsets, question_start=start, question_end=end)
    return {
        "marker": SYNTHETIC_MARKER,
        "scientific_evidence": False,
        "question_span": [start, end],
        "selected_offset": list(offsets[index]),
        "selected_character": prompt[index],
        "pass": index == end - 1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--input", type=str)
    parser.add_argument("--output", type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    validate_preparation_contract(config)
    if args.synthetic:
        print(json.dumps(synthetic_check(), sort_keys=True))
        return

    # Must precede input Path construction and all torch/model imports.
    require_real_execution_unlock(config)

    # This block is intentionally unreachable under the preparation contract.
    # The formal Cycle 11 PLAN must bind the input schema, layer region, output
    # hashes, and model loader before enabling it.
    if not args.input or not args.output:
        raise ValueError("Unlocked real mode requires --input and --output")
    raise NotImplementedError(
        "Formal Cycle 11 PLAN must supply the hash-bound extraction manifest before real execution"
    )


if __name__ == "__main__":
    main()
