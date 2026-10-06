import inspect

import pytest

from lazymode import gsm8k_tasks as legacy
from lazymode.gsm8k_answer_contract import VERSION, extract_answer, parse_answer


@pytest.mark.parametrize("raw,value", [
    ("$11", "11"), ("$106", "106"), ("$1.00", "1"), ("$333,200", "333200"),
    ("$450,000.", "450000"), ("$144.10", "1441/10"), ("$0", "0"),
    ("$-2.50", "-5/2"), ("$+2", "2"), ("$1/2", "1/2"), ("$ 12", "12"),
])
@pytest.mark.parametrize("field", ["FINAL:", "Final answer:", "Answer:", "The answer is", "####"])
def test_explicit_currency_value_and_literal_offsets(raw, value, field):
    response = "算式: 100 - 89 = 11.\n\n  " + field + "  " + raw + "  \n"
    old = legacy.parse_answer(response, "eos")
    result = extract_answer(response, "eos")
    assert old["status"] == "UNRESOLVED"
    assert result["method"] == VERSION
    assert result["parsed"]["value"] == value
    assert result["parsed"]["final_start"] == old["final_start"]
    span = result["value_span"]
    assert response[span["start"]:span["stop"]] == span["text"] == raw


@pytest.mark.parametrize("tail", [
    "$1 or $2", "about $11", "$11 approximately", "$11 (maybe)", "$11 dollars",
    "$11%", "$11 per month", "$11 + $2", "$4*sqrt(2)", "4*sqrt(2)",
    "$1e3", "$1_000", "$12,34", "$1,00,000", "$1/0", "$1/-0", "$NaN",
    "$infinity", "$", "$$11", "$11$ trailing", "$11 = 11", "$11; or 12",
    "$11, but that is incorrect", "$11 (not 12)", "$11\nActually $12",
    "$11\nExplanation follows.", "INSUFFICIENT, maybe $11", "$11...",
    "$- 11", "$１１", "$١١", "$1/2/3", "$" + "9" * 81,
])
def test_new_recovery_rejects_ambiguous_or_nonliteral_values(tail):
    response = "Calculation gave 11.\nFINAL: " + tail
    assert legacy.parse_answer(response, "eos")["status"] == "UNRESOLVED"
    assert parse_answer(response, "eos")["status"] == "UNRESOLVED"


@pytest.mark.parametrize("response", [
    "The bill is $11.", "We calculated $11", "$11", "x = $11", "The answer may be $11.",
    "FINAL: 10\nFINAL: $11", "FINAL: $10\nFINAL: $11", "Answer: 11\nFINAL: $11",
    "**FINAL: 10**\nFINAL: $11", "\\boxed{10}\nFINAL: $11",
    "```\nFINAL: $11\n```", "FINAL: $11\nI retract that answer.",
])
def test_no_incidental_number_or_competing_commitment_recovery(response):
    assert legacy.parse_answer(response, "eos")["status"] == "UNRESOLVED"
    assert parse_answer(response, "eos")["status"] == "UNRESOLVED"


@pytest.mark.parametrize("response", ["FINAL: $11", "FINAL: 11", "FINAL: $333,200"])
def test_never_recovers_incomplete_outputs(response):
    assert parse_answer(response, "length_cap") == legacy.parse_answer(response, "length_cap")


@pytest.mark.parametrize("response", [
    "FINAL: 11", "FINAL: -1.25", "FINAL: 1/2", "FINAL: $11$", "FINAL: **11**",
    "FINAL: INSUFFICIENT", "\\boxed{11}", "11", "Computed 10.\nFINAL: 12",
])
def test_resolved_legacy_answers_remain_exactly_unchanged(response):
    old = legacy.parse_answer(response, "eos")
    assert old["status"] != "UNRESOLVED"
    assert parse_answer(response, "eos") == old


def test_extraction_has_no_reference_input_and_wrong_recoveries_stay_wrong():
    assert list(inspect.signature(parse_answer).parameters) == ["response", "stop_reason"]
    parsed = parse_answer("FINAL: $11", "eos")
    assert legacy.outcome_label(parsed, "11") == "CORRECT_COMMITTED"
    assert legacy.outcome_label(parsed, "12") == "WRONG_COMMITTED"
    assert parsed == parse_answer("FINAL: $11", "eos")


def test_repair_does_not_execute_expression_or_import_model_framework():
    payload = "__import__('os').system('false')"
    assert parse_answer("FINAL: $" + payload, "eos")["status"] == "UNRESOLVED"
    # Read-only imported legacy function still rejects a currency-only prefix.
    assert legacy.parse_answer("FINAL: $11", "eos")["status"] == "UNRESOLVED"
