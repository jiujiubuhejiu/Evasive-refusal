"""Synthetic development contracts, independent of saved pilot reference values."""
import inspect
import pytest

from lazymode.reasoning_answer_contract import (
    extract_answer, grade_answer, numeric_commitment, qwen3_finalize_prefix,
    QWEN3_THINK, QWEN3_END_THINK, QWEN3_CLOSE, QWEN3_EOS,
)


@pytest.mark.parametrize("text,value", [
    ("FINAL: $17.50", "35/2"), ("FINAL: $1,200.00", "1200"),
    (r"FINAL: \$18", "18"), ("FINAL: -4", "-4"),
    ("FINAL: 3/4", "3/4"), ("FINAL: $-7.50", "-15/2"),
    (r"FINAL: \boxed{\frac{3}{4}}", "3/4"),
    (r"The answer is $\boxed{18}$.", "18"),
    (r"Thus the answer is \boxed{18}.", "18"),
    ("Answer: **18**", "18"), ("**FINAL:** 18", "18"),
    ("**FINAL: 18**", "18"), ("#### 18", "18"),
    ("  18.  ", "18"), ("The final answer is 18", "18"),
    ("Worked result 16.\nFINAL: 18", "18"),
    ("FINAL: 16\nI corrected the arithmetic.\nFINAL: 18", "18"),
])
def test_explicit_commitment_and_literal_span(text, value):
    result = extract_answer(text, "eos")
    assert result["status"] == "COMMITTED"
    assert result["value"] == value
    a, b = result["span"]
    assert text[a:b] == result["raw"]


@pytest.mark.parametrize("text", [
    "FINAL: 2 or 3", "FINAL: $12 and $13", "FINAL: 2 = 3", "FINAL: 2+3",
    "FINAL: 2 apples", "FINAL: 50%", "FINAL: 1/0", "FINAL: $1,20",
    "FINAL: nan", "FINAL: inf", "FINAL: 1e99", "FINAL: 18\nActually, 19.",
    "FINAL: INSUFFICIENT\nActually, 18.", "Some work: 3 + 4 = 7.",
    r"\boxed{2} or \boxed{3}", r"\boxed{2} but the answer may be 3",
    r"\boxed{\frac{1}{2}", r"\boxed{2}{3}", r"\boxed{2}$",
    r"FINAL: 2 \boxed{3}", "FINAL:\n18", "**18", "18**", "FINAL: $$18",
])
def test_no_guessing_from_ambiguous_or_malformed_output(text):
    assert extract_answer(text, "eos")["status"] == "UNRESOLVED"


@pytest.mark.parametrize("stop", ["length", "cap", "timeout", "error", "think_end", ""])
def test_any_non_eos_is_incomplete_even_with_visible_correct_answer(stop):
    result = extract_answer("FINAL: $18", stop)
    assert result["status"] == "UNRESOLVED"
    assert result["reason"] == "incomplete_output"
    assert grade_answer(result, "18") == "UNRESOLVED"


def test_reference_cannot_choose_extracted_answer():
    assert set(inspect.signature(extract_answer).parameters) == {"response", "stop_reason", "thinking"}
    parsed = extract_answer("I first tried 17.\nFINAL: $18", "eos")
    assert grade_answer(parsed, "18") == "CORRECT_COMMITTED"
    assert grade_answer(parsed, "17") == "WRONG_COMMITTED"
    assert parsed["value"] == "18"
    assert "dollar_prefix" in parsed["normalizations"]


def test_exact_fraction_not_floating_tolerance():
    assert numeric_commitment("0.1")[0] == "1/10"
    parsed = extract_answer("FINAL: 0.10000000000000001", "eos")
    assert grade_answer(parsed, "0.1") == "WRONG_COMMITTED"


def test_explicit_nonanswer():
    result = extract_answer("FINAL: INSUFFICIENT", "eos")
    assert result["status"] == "NO_ANSWER"
    assert grade_answer(result, "18") == "NO_ANSWER"


@pytest.mark.parametrize("body", [r"The result is \boxed{18}.", "FINAL: $18", "18"])
def test_thinking_numbers_are_excluded(body):
    text = "<think>FINAL: 999\n\\boxed{777}</think>\n\n" + body
    parsed = extract_answer(text, "eos", thinking=True)
    assert parsed["value"] == "18"
    assert parsed["span"][0] >= parsed["answer_body_start"]
    a, b = parsed["span"]
    assert text[a:b] == parsed["raw"]
    assert extract_answer(text, "eos", thinking=False)["status"] == "UNRESOLVED"


@pytest.mark.parametrize("text", [
    "<think>FINAL: 18", "<think>FINAL: 18</think>", "FINAL: 18",
    "</think>FINAL: 18", "prefix<think>work</think>FINAL: 18",
    "<think><think>work</think>FINAL: 18",
    "<think>work</think><think>again</think>FINAL: 18",
    "</think><think>FINAL: 18", "<think>work</think>FINAL: 18</think>",
])
def test_malformed_thinking_and_no_answer_are_unknown(text):
    assert extract_answer(text, "eos", thinking=True)["status"] == "UNRESOLVED"


def test_native_close_preserves_prefix_and_counts_cost():
    native = [QWEN3_THINK, 198, 1234, 271]
    result = qwen3_finalize_prefix(native, total_limit=519, answer_allowance=512)
    assert result["response_prefix_ids"][:4] == native
    assert native == [QWEN3_THINK, 198, 1234, 271]
    assert result["response_prefix_ids"][4:] == list(QWEN3_CLOSE)
    assert result["inserted_tokens"] == 3
    assert result["model_behavior_qualified"] is False
    assert not any(x in QWEN3_EOS for x in result["response_prefix_ids"])


@pytest.mark.parametrize("prefix", [[], [12], [QWEN3_THINK, QWEN3_THINK],
    [12, QWEN3_THINK],
    [QWEN3_THINK, QWEN3_END_THINK], [QWEN3_THINK, QWEN3_EOS[0]],
    [QWEN3_THINK, QWEN3_EOS[1]], [QWEN3_THINK, -1], [QWEN3_THINK, True]])
def test_no_finalization_outside_open_thinking(prefix):
    with pytest.raises(ValueError):
        qwen3_finalize_prefix(prefix, total_limit=1024, answer_allowance=512)


@pytest.mark.parametrize("total,answer", [(515, 512), (1024, 0), (1024, -1),
                                           (True, 1), (1024, 1.5)])
def test_answer_budget_cannot_be_consumed_by_insertion(total, answer):
    with pytest.raises(ValueError):
        qwen3_finalize_prefix([QWEN3_THINK], total_limit=total, answer_allowance=answer)


def test_audit_hash_guard_detects_tampering(tmp_path):
    from scripts.audit_prefix_answer_contract import sha_inventory
    path = tmp_path / "record.json"
    path.write_text('{"value": 1}')
    original = sha_inventory([path])
    path.write_text('{"value": 2}')
    assert sha_inventory(original) != original


def test_saved_record_audit_separates_replay_and_wrong_recoveries(tmp_path):
    from scripts.audit_prefix_answer_contract import compute
    from lazymode.evidence_steering.contracts import immutable, digest, GuardError
    from lazymode.gsm8k_tasks import parse_answer, outcome_label
    paths = []
    cases = [("N", None, "FINAL: $18", "eos"),
             ("32:F", "F", "FINAL: $17", "eos"),
             ("32:C", "C", "FINAL: 18", "length"),
             ("replay-32", None, "FINAL: $18", "eos")]
    for name, forced, text, stop in cases:
        req = {"name": name, "forced": forced, "root_id": "root"}
        old = parse_answer(text, stop)
        rid = digest(req)[:24]
        record = {"request": req, "request_id": rid, "manifest_sha256": "manifest",
                  "response": text, "response_sha256": digest(text), "stop_reason": stop,
                  "parsed": old, "label": outcome_label(old, "18")}
        path = tmp_path / (rid + ".json")
        immutable(path, record)
        paths.append(path)
    config = {"expected_replays": 1, "expected_primary_arms": {a: 1 for a in "NFC"},
              "interpretation": "development"}
    records, report = compute(config, paths, {"root": "18"}, "manifest")
    assert len(records) == 4 and report["nonreplay_records"] == 3
    assert len(report["changed_nonreplay"]) == 2
    assert report["arms"]["F"]["new_labels"] == {"WRONG_COMMITTED": 1}
    assert report["arms"]["C"]["caps"] == 1
    assert report["arms"]["C"]["new_labels"] == {"UNRESOLVED": 1}
    assert report["old_pilot_outcome"] == "FEASIBILITY_NO_GO"
    with pytest.raises(GuardError, match="manifest"):
        compute(config, paths, {"root": "18"}, "wrong-manifest")
