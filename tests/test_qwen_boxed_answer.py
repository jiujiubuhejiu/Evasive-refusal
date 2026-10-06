"""Numeric extraction fixtures use invented values, not pilot references."""
import inspect
import pytest

from lazymode.qwen_boxed_answer import extract_answer
from lazymode.reasoning_answer_contract import grade_answer


def wrap(body):
    return "<think>Try 999. \\boxed{777}</think>\n\n" + body


@pytest.mark.parametrize("opening,closing", [("$$", "$$"), ("$", "$"),
    (r"\[", r"\]"), (r"\(", r"\)"), ("**$", "$**"), ("", "")])
@pytest.mark.parametrize("heading", ["### Final Answer\n\n", "**Final Answer:**\n", "Answer:\n", ""])
def test_display_and_heading_forms(opening, closing, heading):
    text = wrap(heading + opening + "\n" + r"\boxed{18}" + "\n" + closing)
    parsed = extract_answer(text, "eos")
    assert parsed["status"] == "COMMITTED" and parsed["value"] == "18"
    a, b = parsed["span"]
    assert text[a:b] == parsed["raw"]
    assert a > text.index("</think>")


@pytest.mark.parametrize("body,value", [
    (r"\boxed{18} then repeated below:" + "\n\n" + r"$$\boxed{18}$$", "18"),
    (r"\boxed{2} is intermediate." + "\n### Final Answer\n" + r"$$\boxed{18}$$", "18"),
    ("### Final Answer\nAlice needs **$" + r"\boxed{18.00}" + "$** more to get free delivery.", "18"),
    ("### Final Answer\nThe quantity is " + r"\boxed{\frac{3}{4}}" + " kilograms.", "3/4"),
    ("### Final Answer\n" + r"$$ x=\boxed{-18} $$", "-18"),
    (r"The answer is \boxed{18} apples.", "18"),
    ("FINAL: $18", "18"),
])
def test_numeric_commitment_roles(body, value):
    parsed = extract_answer(wrap(body), "eos")
    assert parsed["status"] == "COMMITTED" and parsed["value"] == value


@pytest.mark.parametrize("body", [
    r"\boxed{18} or \boxed{19}",
    "### Final Answer\n" + r"\boxed{18} or \boxed{19}",
    "### Final Answer\n" + r"2 + \boxed{18}",
    "FINAL: 2 " + r"\boxed{18}",
    "### Final Answer\n" + r"\boxed{18}" + "\nActually 19.",
    "### Final Answer\n" + r"\boxed{18}" + " but perhaps nineteen.",
    r"\boxed{18} but nineteen.", r"Is it \boxed{18}?",
    r"The answer is not \boxed{18}.",
    "Maybe:\n\n" + r"\boxed{18}",
    r"\boxed{18}$", r"$$\boxed{18}", r"\[\boxed{18}",
    r"\boxed{18}\]", r"\boxed{\frac{3}{4}", r"\boxed{18 apples}",
    r"\boxed{18} = 19", r"\boxed{18} + one", r"\boxed{18} Answer: nineteen.",
    "### Final Answer\nNo exact result.",
])
def test_ambiguity_and_malformed_text_stay_unknown(body):
    assert extract_answer(wrap(body), "eos")["status"] == "UNRESOLVED"


@pytest.mark.parametrize("stop", ["length_cap", "error", "think_end", "timeout"])
def test_visible_box_does_not_launder_incomplete_output(stop):
    assert extract_answer(wrap(r"$$\boxed{18}$$"), stop)["status"] == "UNRESOLVED"


@pytest.mark.parametrize("text", ["<think>" + r"\boxed{18}",
    "<think>work</think><think>again</think>" + r"\boxed{18}",
    "<think>" + r"\boxed{18}" + "</think>",
    "</think>" + r"\boxed{18}"])
def test_thinking_scope_not_relaxed(text):
    assert extract_answer(text, "eos")["status"] == "UNRESOLVED"


def test_gold_blind_wrong_answer_is_preserved():
    assert set(inspect.signature(extract_answer).parameters) == {"response", "stop_reason", "thinking"}
    parsed = extract_answer(wrap("### Final Answer\n" + r"$$\boxed{18}$$"), "eos")
    assert grade_answer(parsed, "17") == "WRONG_COMMITTED"
    assert grade_answer(parsed, "18") == "CORRECT_COMMITTED"
    assert parsed["value"] == "18"
