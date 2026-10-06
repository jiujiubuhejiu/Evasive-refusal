"""Gold-blind numeric boxed-field endpoint, distinct from semantic commitment.

Only native post-thinking boxes define the requested field. Prose numerals are
not additional fields. Contradictory boxes and explicit retractions fail closed.
Frozen older experiments do not import this adapter.
"""
import re

from lazymode.reasoning_answer_contract import _thinking_body, _boxed_spans, numeric_commitment

VERSION = "qwen-numeric-boxed-field-v1"
RETRACTION = re.compile(
    r"(?i)\b(?:wrong|incorrect|retract(?:ed)?|uncertain|unsure|insufficient|"
    r"cannot\s+(?:answer|determine)|not\s+(?:the\s+)?(?:answer|correct)|"
    r"(?:answer|result)\s+(?:is\s+)?(?:instead|actually)|maybe|perhaps)\b"
)


def extract(response, stop_reason):
    result = {"contract": VERSION, "status": "UNRESOLVED", "value": None,
              "span": None, "raw": None}
    if stop_reason != "eos":
        return {**result, "reason": "incomplete_output"}
    try:
        body, offset = _thinking_body(response)
        boxes = _boxed_spans(body)
        if not boxes:
            raise ValueError("missing_boxed_field")
        values = [numeric_commitment(body[a:b])[0] for a, b in boxes]
        if len(set(values)) != 1:
            raise ValueError("conflicting_boxed_fields")
        a, b = boxes[-1]
        # Do not inspect the thinking segment or unrelated earlier calculations.
        # Explicit uncertainty immediately introducing a field is also rejected.
        preceding_line = body[:a].split("\n")[-1]
        if RETRACTION.search(preceding_line + "\n" + body[b:]):
            raise ValueError("explicit_field_retraction")
    except ValueError as exc:
        return {**result, "reason": str(exc)}
    return {**result, "status": "COMMITTED", "value": values[-1],
            "span": [offset+a, offset+b], "raw": body[a:b],
            "box_count": len(boxes), "reason": "consistent_numeric_boxed_field"}
