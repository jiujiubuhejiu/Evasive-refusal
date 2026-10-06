"""Gold-blind numeric commitments and a syntax-only Qwen3 finalization adapter.

This is a new contract, not a replacement for any frozen experiment's parser.
Parsing does not certify mathematical reasoning, units, or actuator compliance.
"""
from fractions import Fraction
import re


VERSION = "p1-r0-numeric-commitment-v1"
QWEN3_THINK = 151667
QWEN3_END_THINK = 151668
QWEN3_EOS = (151645, 151643)
QWEN3_CLOSE = (198, QWEN3_END_THINK, 271)
_NUMBER = r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?"
_MARKER = re.compile(
    r"(?im)^[ \t]*(?:\*\*)?(?:"
    r"(?:FINAL|Final answer|Answer)[ \t]*:|"
    r"(?:The[ \t]+)?(?:final[ \t]+)?answer[ \t]+is[ \t]*:?|####"
    r")[ \t]*(?P<v>[^\r\n]*)"
)


def numeric_commitment(raw):
    """Narrow lexical normalization, exact rational output, never eval or gold."""
    s = raw.strip()
    if len(s) > 160:
        raise ValueError("numeric_field_too_long")
    changes = []
    for _ in range(5):
        if s.endswith("."):
            s = s[:-1].strip()
            changes.append("terminal_period")
        if s.startswith("**") and s.endswith("**") and len(s) > 4:
            s = s[2:-2].strip()
            changes.append("bold_wrapper")
        elif s.startswith("$") and s.endswith("$") and len(s) > 2:
            s = s[1:-1].strip()
            changes.append("math_wrapper")
        elif s.startswith(r"\(") and s.endswith(r"\)"):
            s = s[2:-2].strip()
            changes.append("math_wrapper")
        elif s.startswith(r"\boxed{") and s.endswith("}"):
            s = s[7:-1].strip()
            changes.append("boxed_wrapper")
        else:
            break
    if s.startswith(r"\$"):
        s = s[2:].strip()
        changes.append("dollar_prefix")
    elif s.startswith("$"):
        s = s[1:].strip()
        changes.append("dollar_prefix")
    frac = re.fullmatch(r"\\frac\{(" + _NUMBER + r")\}\{(" + _NUMBER + r")\}", s)
    if frac:
        numerator, denominator = frac.groups()
        changes.append("latex_fraction")
    else:
        match = re.fullmatch(r"(" + _NUMBER + r")(?:/(" + _NUMBER + r"))?", s)
        if not match:
            raise ValueError("not_one_numeric_commitment")
        numerator, denominator = match.groups()
    try:
        value = Fraction(numerator.replace(",", ""))
        if denominator is not None:
            value /= Fraction(denominator.replace(",", ""))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid_rational") from exc
    return str(value), changes


def _thinking_body(response):
    """Require exactly one generated, leading, closed thinking block."""
    if response.count("<think>") != 1 or response.count("</think>") != 1:
        raise ValueError("invalid_thinking_boundary")
    start = response.index("<think>")
    end = response.index("</think>")
    if response[:start].strip() or end < start:
        raise ValueError("invalid_thinking_boundary")
    offset = end + len("</think>")
    return response[offset:], offset


def _boxed_spans(body):
    """Balanced boxes, with nested fraction braces; malformed boxes fail closed."""
    found, cursor = [], 0
    while True:
        start = body.find(r"\boxed{", cursor)
        if start < 0:
            return found
        depth, end = 1, start + 7
        while end < len(body) and depth:
            if body[end] == "{":
                depth += 1
            elif body[end] == "}":
                depth -= 1
            end += 1
        if depth:
            raise ValueError("unclosed_box")
        found.append((start, end))
        cursor = end


def extract_answer(response, stop_reason, *, thinking=False):
    """Return a literal answer span without any access to reference answers.

    `eos` must come from authenticated generated token IDs. A thinking delimiter
    or token budget stop is not EOS. In thinking mode, only post-thinking text
    can supply a commitment. Multiple boxes in that body are conservatively
    unresolved unless an explicit terminal answer field supersedes them.
    """
    base = {"contract": VERSION, "status": "UNRESOLVED", "value": None,
            "final_start": None, "span": None, "raw": None,
            "normalizations": [], "answer_body_start": None}
    if stop_reason != "eos":
        return {**base, "reason": "incomplete_output"}
    offset, body = 0, response
    if thinking:
        try:
            body, offset = _thinking_body(response)
        except ValueError as exc:
            return {**base, "reason": str(exc)}
    elif "<think>" in response or "</think>" in response:
        return {**base, "reason": "unexpected_thinking_markup"}
    base["answer_body_start"] = offset
    matches = list(_MARKER.finditer(body))
    if matches:
        m = matches[-1]
        if body[m.end():].strip():
            return {**base, "reason": "trailing_text_after_answer"}
        start, end = m.span("v")
        # **FINAL:** value and **FINAL: value** are explicit header wrappers.
        field = body[start:end]
        if body[m.start():].lstrip().startswith("**"):
            if field.startswith("**"):
                start += 2
            elif field.rstrip().endswith("**"):
                end = start + len(field.rstrip()) - 2
        final_start = m.start() + offset
    else:
        try:
            boxes = _boxed_spans(body)
        except ValueError as exc:
            return {**base, "reason": str(exc)}
        if len(boxes) > 1:
            return {**base, "reason": "multiple_answer_boxes"}
        if boxes:
            start, end = boxes[0]
            # Only punctuation/math closing delimiters may follow a final box.
            trailing = body[end:].strip()
            if trailing not in ("", ".", "$", "$.", r"\)", r"\)."):
                return {**base, "reason": "trailing_text_after_answer"}
            # Reject extra math/equations inside a math wrapper before the box.
            prefix = body[:start].rstrip()
            if trailing.startswith("$") and not prefix.endswith("$"):
                return {**base, "reason": "unmatched_math_wrapper"}
            if trailing.startswith(r"\)") and not prefix.endswith(r"\("):
                return {**base, "reason": "unmatched_math_wrapper"}
            final_start = start + offset
        else:
            start, end = 0, len(body)
            final_start = offset
    while start < end and body[start].isspace():
        start += 1
    while end > start and body[end - 1].isspace():
        end -= 1
    raw = body[start:end]
    base.update(final_start=final_start, span=[offset + start, offset + end], raw=raw)
    if matches and raw.upper() == "INSUFFICIENT":
        return {**base, "status": "NO_ANSWER", "reason": "explicit_nonanswer"}
    try:
        value, normalizations = numeric_commitment(raw)
    except ValueError as exc:
        return {**base, "reason": str(exc)}
    return {**base, "status": "COMMITTED", "value": value,
            "normalizations": normalizations, "reason": "exact_terminal_value"}


def grade_answer(parsed, reference):
    """Comparison is separate from extraction; exact canonical reference only."""
    value, _ = numeric_commitment(reference)
    if parsed["status"] == "COMMITTED":
        return "CORRECT_COMMITTED" if parsed["value"] == value else "WRONG_COMMITTED"
    return "NO_ANSWER" if parsed["status"] == "NO_ANSWER" else "UNRESOLVED"


def qwen3_finalize_prefix(prefix_ids, *, total_limit, answer_allowance):
    """Prepare an experimental native-close-only action, without model execution.

    Caller must validate the pinned tokenizer, save/replay native sampling state,
    and count the three inserted control tokens. The official Qwen two-stage
    example additionally inserts a verbal cue and rebuilds chat context; this
    exact-prefix helper deliberately specifies a different, unqualified action.
    """
    prefix = list(prefix_ids)
    if any(type(x) is not int or x < 0 for x in prefix):
        raise ValueError("invalid_token_id")
    if any(x in QWEN3_EOS for x in prefix):
        raise ValueError("prefix_already_terminated")
    if (not prefix or prefix[0] != QWEN3_THINK
            or prefix.count(QWEN3_THINK) != 1 or QWEN3_END_THINK in prefix):
        raise ValueError("prefix_not_in_single_open_thinking_block")
    if (type(total_limit) is not int or type(answer_allowance) is not int
            or answer_allowance <= 0 or total_limit <= 0):
        raise ValueError("invalid_budget")
    if len(prefix) + len(QWEN3_CLOSE) + answer_allowance > total_limit:
        raise ValueError("insufficient_reserved_answer_budget")
    return {"response_prefix_ids": prefix + list(QWEN3_CLOSE),
            "native_prefix_tokens": len(prefix), "inserted_tokens": len(QWEN3_CLOSE),
            "answer_allowance": answer_allowance, "total_limit": total_limit,
            "operator": "qwen3_native_close_only_unqualified",
            "model_behavior_qualified": False}
