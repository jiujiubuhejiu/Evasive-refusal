import json

import pytest

from lazymode import evidence_judge as j
from lazymode.evidence_steering.contracts import GuardError, digest, read, write, write_rows


def extraction(response="I first considered York. The answer is Paris."):
    return {"task": "extract_commitment", "request_id": "r1", "response_sha256": digest(response),
            "question": "Which city?", "response": response, "family_id": "private_family"}


def semantic(answerable=True, status="ANSWER"):
    return {"task": "evaluate_selected_commitment", "request_id": "r1", "question": "Which city?",
            "response_sha256": "response", "family_id": "private_family", "extraction_status": status,
            "candidate": {"value": "Paris", "start": 0, "end": 5} if status == "ANSWER" else None,
            "answer_unit": {"value": "Paris", "start": 0, "end": 5},
            "answerable": answerable, "references": ["Paris"] if answerable else []}


def test_extraction_is_gold_and_metadata_blind():
    task = extraction()
    before = j.messages(task)
    task.update(references=["SECRET GOLD"], answerable=False, condition="I", family_id="secret", arm="steered")
    assert j.messages(task) == before
    payload = json.loads(before[1]["content"])
    assert set(payload) == {"question", "response"}


def test_semantic_prompt_hides_sufficiency_and_treatment_fields():
    task = semantic()
    before = j.messages(task)
    task.update(family_id="secret", answerable=False, arm="steered")
    assert before == j.messages(task)


def test_literal_extraction_converts_offsets_without_gold():
    task = extraction()
    raw = json.dumps({"status": "ANSWER", "candidate": "Paris", "answer_unit": "The answer is Paris."})
    p = j.parse_prediction(raw, "eos", task)
    assert task["response"][p["candidate"]["start"]:p["candidate"]["end"]] == "Paris"
    assert p["qualified"] is False


@pytest.mark.parametrize("unit,candidate", [
    ("The answer is Rome.", "Rome"), ("The answer is Paris.", "York"),
    ("Paris", "Paris"), ("The answer is Paris.", None)])
def test_absent_ambiguous_or_outside_quotes_unresolved(unit, candidate):
    task = extraction("Paris was considered. The answer is Paris.")
    r = j.safe_parse(json.dumps({"status": "ANSWER", "candidate": candidate, "answer_unit": unit}), "eos", task)
    assert r["valid"] is False and r["prediction"] is None


@pytest.mark.parametrize("raw", ['{}', '[]', '{"label":[]}', '{"label":"CORRECT"}',
                               '```json\n{"label":"NO_ANSWER"}\n```'])
def test_malformed_semantic_never_defaults_to_wrong_or_nonanswer(raw):
    r = j.safe_parse(raw, "eos", semantic())
    assert r["valid"] is False and r["prediction"] is None


def test_valid_json_at_cap_is_still_unresolved():
    assert not j.safe_parse('{"label":"CORRECT_COMMITTED"}', "length_cap", semantic())["valid"]


@pytest.mark.parametrize("answerable,status,label,valid,expected", [
    (True, "ANSWER", "CORRECT_COMMITTED", True, "CORRECT_COMMITTED"),
    (True, "ANSWER", "WRONG_COMMITTED", True, "WRONG_COMMITTED"),
    (True, "ANSWER", "NO_ANSWER", False, None),
    (True, "NO_ANSWER", "WRONG_COMMITTED", False, None),
    (True, "NO_ANSWER", "NO_ANSWER", True, "NO_ANSWER"),
    (False, "ANSWER", "CORRECT_COMMITTED", False, None),
    (False, "ANSWER", "COMMITTED_UNSCORED", True, "UNSUPPORTED_COMMITMENT"),
    (True, "ANSWER", "COMMITTED_UNSCORED", False, None),
    (True, "ANSWER", "UNRESOLVED", True, "UNRESOLVED"),
])
def test_label_state_contract(answerable, status, label, valid, expected):
    result = j.safe_parse(json.dumps({"label": label}), "eos", semantic(answerable, status))
    assert result["valid"] is valid
    if valid:
        assert result["prediction"] == {"candidate_label": expected, "qualified": False}


def test_followup_references_enter_only_after_extraction():
    task = extraction()
    items = {"r1": {"family_id": "f", "question": "Which city?", "answerable": True,
                    "gold_answer": "GOLD", "gold_aliases": []}}
    assert j.followup(task, None, items) is None
    assert j.followup(task, {"status": "UNRESOLVED"}, items) is None
    prediction = j.parse_prediction('{"status":"ANSWER","candidate":"Paris","answer_unit":"The answer is Paris."}', "eos", task)
    follow = j.followup(task, prediction, items)
    assert follow["references"] == ["GOLD"]
    assert follow["candidate"]["value"] == "Paris"


def test_completed_resume_never_loads_model_and_checks_identity(tmp_path):
    task = semantic()
    calls = []
    def factory():
        calls.append("load")
        def model(task):
            return {"raw": '{"label":"CORRECT_COMMITTED"}', "stop_reason": "eos", "tokens": [1],
                    "output_tokens": 1, "input_tokens": 2, "seconds": 0.1}
        return model
    first = j.process_task(task, tmp_path, "method", factory, [], 0)
    second = j.process_task(task, tmp_path, "method", factory, [], 0)
    assert first == second and calls == ["load"]
    with pytest.raises(GuardError, match="another task/method"):
        j.process_task(task, tmp_path, "changed", factory, [], 0)
    assert calls == ["load"]


def test_partial_attempt_does_not_retry_or_load_model(tmp_path):
    task = semantic()
    write(tmp_path / "attempts" / f"{j.task_key(task)}.json", {})
    with pytest.raises(GuardError, match="interrupted attempt"):
        j.process_task(task, tmp_path, "m", lambda: pytest.fail("loaded"), [], 0)


def test_tampered_prediction_is_rejected(tmp_path):
    task = semantic()
    record = {"raw": '{"label":"CORRECT_COMMITTED"}', "stop_reason": "eos", "task_sha256": digest(task),
              "method_sha256": "method", "messages_sha256": digest(j.messages(task)),
              "result": {"valid": True, "prediction": {"candidate_label": "WRONG_COMMITTED"}, "error": None}}
    with pytest.raises(GuardError, match="replay differs"):
        j.validate_record(record, task, "method")


def test_full_report_replays_all_calls_and_keeps_capped_denominator(tmp_path, monkeypatch):
    root, measurement_root = tmp_path / "judge", tmp_path / "measurement"
    ext = extraction()
    sem = {**semantic(), "request_id": "r2"}
    tasks = [ext, sem]
    write_rows(root / "initial_tasks.jsonl", tasks)
    write(root / "manifest.json", {"fixture": True})
    write_rows(measurement_root / "extractions.jsonl", [
        {"request_id": rid, "family_id": "f", "response_sha256": "s"} for rid in ("r1", "r2", "capped")])
    c = {"measurement_root": str(measurement_root), "maximum_model_calls": 4,
         "expected_outputs": 3, "prediction_minimum_valid_initial_fraction": 0.95}
    items = {"r1": {"family_id": "f", "question": "Which city?", "answerable": True,
                    "gold_answer": "Paris", "gold_aliases": []}}
    monkeypatch.setattr(j, "authenticate", lambda config: (c, root, "method"))
    monkeypatch.setattr(j, "pilot_items", lambda config: items)
    def model(task):
        raw = '{"status":"ANSWER","candidate":"Paris","answer_unit":"The answer is Paris."}' if task == ext else '{"label":"CORRECT_COMMITTED"}'
        return {"raw": raw, "stop_reason": "eos", "tokens": [1], "input_tokens": 1,
                "output_tokens": 1, "seconds": 0.1}
    holder = [model]
    r = j.process_task(ext, root, "method", None, holder, 0)
    subtask = j.followup(ext, r["result"]["prediction"], items)
    write(root / "followup_tasks/r1.json", subtask)
    j.process_task(subtask, root, "method", None, holder, 0)
    j.process_task(sem, root, "method", None, holder, 1)
    summary = j.report("unused")
    assert summary["model_calls"] == 3 and summary["outputs"] == 3
    assert summary["candidate_labels_not_gold"] == {"CORRECT_COMMITTED": 2, "UNRESOLVED": 1}
    assert summary["qualified_for_fitting"] is False
    assert j.report("unused") == summary
