"""Versioned, gold-blind dollar-format repair; the frozen legacy parser is untouched.

This is a narrow extension, not a new general answer or reasoning verifier.
Previously resolved legacy answers retain their exact historical interpretation.
New recoveries require one explicit terminal field containing only a dollar scalar.
"""
from __future__ import annotations

import re

from lazymode import gsm8k_tasks as legacy
from lazymode.evidence_steering.contracts import GuardError

VERSION = "gsm8k-terminal-dollar-v1"
# ASCII digits and conventional three-digit grouping, with exact rational arithmetic.
NUMBER = r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?(?:/[+-]?[0-9]+)?"
DOLLAR = re.compile(r"\$[ \t]*(?P<number>" + NUMBER + r")[.]?\Z")
FIELD = re.compile(
    r"(?im)^[ \t]*(?:(?:FINAL|Final answer|Answer)[ \t]*:[ \t]*"
    r"|(?:The[ \t]+)?(?:final[ \t]+)?answer[ \t]+is[ \t]*:?[ \t]*"
    r"|####[ \t]*)(?P<value>[^\r\n]+)"
)
# Also notice other explicitly formatted commitments before a prospective recovery.
COMMITMENT = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:(?:FINAL|Final answer|Answer)[ \t]*:"
    r"|(?:The[ \t]+)?(?:final[ \t]+)?answer[ \t]+is\b|####"
    r"|(?:\$[ \t]*)?\\boxed\{)"
)


def extract_answer(response: str, stop_reason: str) -> dict:
    """No reference/question argument: extract a literal value before grading it."""
    old = legacy.parse_answer(response, stop_reason)
    result = {"parsed": old, "method": "legacy", "value_span": None,
              "repair_decision": "already_resolved"}
    if old["status"] != "UNRESOLVED":
        return result
    result["repair_decision"] = "unsupported_format"
    if stop_reason != "eos":
        result["repair_decision"] = "incomplete_output"
        return result
    fields = list(FIELD.finditer(response))
    if not fields:
        result["repair_decision"] = "no_explicit_terminal_field"
        return result
    # A new recovery must not silently choose among multiple commitments.
    if len(fields) != 1 or len(list(COMMITMENT.finditer(response))) != 1:
        result["repair_decision"] = "multiple_terminal_fields"
        return result
    field = fields[0]
    if response[field.end():].strip() or field.start() != old["final_start"]:
        result["repair_decision"] = "nonterminal_or_misaligned_field"
        return result
    raw = field.group("value")
    stripped = raw.strip()
    match = DOLLAR.fullmatch(stripped)
    if match is None:
        result["repair_decision"] = "not_single_dollar_scalar"
        return result
    try:
        value = legacy.numeric_value(match.group("number"))
    except GuardError:
        result["repair_decision"] = "invalid_exact_number"
        return result
    start = field.start("value") + len(raw) - len(raw.lstrip())
    return {
        "parsed": {"status": "COMMITTED", "value": value,
                   "final_start": old["final_start"], "reason": "exact_terminal_dollar_value"},
        "method": VERSION,
        "value_span": {"start": start, "stop": start + len(stripped), "text": stripped},
        "repair_decision": "recovered_explicit_dollar_scalar",
    }


def parse_answer(response: str, stop_reason: str) -> dict:
    """Drop-in, opt-in parser for future versioned callers; does not patch legacy."""
    return extract_answer(response, stop_reason)["parsed"]
