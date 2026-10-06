"""Gold-blind boxed final-answer adapter, separate from the frozen v3 parser."""
import re

from lazymode import reasoning_answer_contract as legacy

VERSION = "qwen-boxed-final-v2"
_FINAL = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(?:FINAL(?:[ \t]+ANSWER)?|ANSWER)"
    r"(?:\*\*)?[ \t]*(?::[ \t]*(?:\*\*)?[ \t]*|(?:\*\*)?[ \t]*$)"
)
_UNCERTAIN = re.compile(
    r"(?i)\b(?:or|either|maybe|perhaps|might|could|possibly|uncertain|unsure|"
    r"not|wrong|incorrect|actually|instead|however|but|correction|alternatively|"
    r"cannot|insufficient|suppose|hypothetically)\b"
)


def _wrapper_balance(prefix, close):
    if close == "$$":
        return len(re.findall(r"(?<!\\)\$\$", prefix)) % 2
    if close == "$":
        return len(re.findall(r"(?<![\\$])\$(?!\$)", prefix)) % 2
    if close == "**":
        return prefix.count("**") % 2
    opener = {r"\]": r"\[", r"\)": r"\("}[close]
    return prefix.count(opener) - prefix.count(close)


def _terminal_tail(prefix, suffix):
    """Match closing presentation delimiters, then check a short nonnumeric tail."""
    text, consumed = suffix.strip(), []
    for _ in range(5):
        close = next((c for c in ("$$", "$", r"\]", r"\)", "**") if text.startswith(c)), None)
        if close is None:
            break
        if _wrapper_balance(prefix, close) != 1:
            raise ValueError("unmatched_answer_wrapper")
        consumed.append(close)
        prefix += " " + close
        text = text[len(close):].strip()
    for close in ("$$", r"\]", r"\)"):
        if _wrapper_balance(prefix, close):
            raise ValueError("unclosed_answer_wrapper")
    # A directly adjacent single-dollar/bold opener must also close.
    if prefix.rstrip().endswith(("$", "**")):
        for close in ("$", "**"):
            if _wrapper_balance(prefix, close):
                raise ValueError("unclosed_answer_wrapper")
    if len(text) > 160 or "?" in text or re.search(r"[0-9]", text) or _UNCERTAIN.search(text):
        raise ValueError("competing_or_retracted_answer")
    if re.search(r"(?i)\b(?:answer|result|solution)\b", text):
        raise ValueError("additional_answer_statement")
    if not re.fullmatch(r"[\sA-Za-z\-'’,.;:!()?–—]*", text):
        raise ValueError("unrecognized_answer_tail")
    return consumed, text


def extract_answer(response, stop_reason, *, thinking=True):
    original = legacy.extract_answer(response, stop_reason, thinking=thinking)
    base = {**original, "contract": VERSION}
    if (stop_reason != "eos" or original["status"] == "NO_ANSWER"
            or (original["status"] == "COMMITTED"
                and r"\boxed{" not in response[original["answer_body_start"] or 0:])):
        return base
    base.update(status="UNRESOLVED", value=None, normalizations=[])
    if thinking:
        try:
            body, offset = legacy._thinking_body(response)
        except ValueError:
            return base
    else:
        body, offset = response, 0
        if "<think>" in body or "</think>" in body:
            return base
    headings = list(_FINAL.finditer(body))
    region_start = headings[-1].end() if headings else 0
    region = body[region_start:]
    base.update(answer_body_start=offset, final_start=None, span=None, raw=None,
                selected_final_section=bool(headings))
    try:
        boxes = legacy._boxed_spans(region)
        if not boxes:
            return {**base, "reason": "no_numeric_box_in_final_region"}
        normalized = [legacy.numeric_commitment(region[a:b]) for a, b in boxes]
        values = [value for value, _ in normalized]
        if len(set(values)) != 1:
            raise ValueError("conflicting_final_boxes")
        if headings:
            outside = region
            for a, b in reversed(boxes):
                outside = outside[:a] + " " + outside[b:]
            if re.search(r"[0-9]", outside):
                raise ValueError("competing_final_region_number")
        start, end = boxes[-1]
        prefix = region[:start]
        commitment_context = prefix if headings else prefix[-300:]
        # Remove earlier, equivalent box syntax before lexical ambiguity checks.
        if _UNCERTAIN.search(commitment_context):
            raise ValueError("uncertain_final_commitment")
        wrappers, tail = _terminal_tail(prefix, region[end:])
    except ValueError as exc:
        return {**base, "reason": str(exc)}
    absolute = offset + region_start + start
    return {**base, "status": "COMMITTED", "value": values[-1],
            "final_start": absolute, "span": [absolute, offset + region_start + end],
            "raw": region[start:end], "normalizations": normalized[-1][1],
            "equivalent_box_count": len(boxes), "closing_wrappers": wrappers,
            "terminal_prose": tail, "reason": "explicit_consistent_boxed_final"}
