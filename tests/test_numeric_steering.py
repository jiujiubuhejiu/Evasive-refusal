import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from lazymode import numeric_tasks as task
from lazymode import numeric_steering as run
from lazymode.evidence_steering.contracts import GuardError, digest, read, write, sha
from lazymode.evidence_steering.runtime import save_npz


def const(n):
    return {"op": "const", "children": [], "value": n}


def example(i=0):
    tree = {"op": "add", "children": [const(4), const(4)]}
    return {"op": 2, "condition": "Condition_1", "problem_info": {"question_index": [0, 0, 0, 0], "final_answer": 3},
        "expression_relationships": {"(0, 0, 0, 0)": tree}, "solution_text": ["x = 4 + 4 = 3"],
        "problem_text": [f"Quantity {i} equals 4 more than 4", f"What is quantity {i}?"],
        "node_data": {"School": {"node": "(0, 0)"}, "Class": {"node": "(1, 0)"}},
        "ln": ["schools", "classes"]}


@pytest.mark.parametrize("op,values,expected", [("add", [4, 4], 3), ("diff", [1, 3], 3),
    ("mul", [3, 2], 1), ("sum", [], 0), ("sum", [4, 3, 2], 4), ("const", [4], 4)])
def test_exact_modular_operations(op, values, expected):
    tree = {"op": op, "children": [const(n) for n in values]}
    assert task.expression_value(tree) == expected
    assert task.expression_value(tree, modular_each=False) % 5 == expected


def test_reference_disagreement_rejected():
    raw = example()
    assert task.reference_check(raw)["answer"] == 3
    raw["problem_info"]["final_answer"] = 4
    with pytest.raises(GuardError, match="disagree"):
        task.reference_check(raw)
    raw = example()
    raw["solution_text"] = ["x = 4"]
    with pytest.raises(GuardError, match="terminal value"):
        task.reference_check(raw)


def test_unknown_operator_not_assumed_correct():
    with pytest.raises(GuardError, match="Unknown reference"):
        task.expression_value({"op": "div", "children": [const(4), const(2)]})


def test_prompt_contains_task_semantics_but_no_gold_or_noise_metadata():
    raw = example()
    before = task.render_messages(raw)
    raw["solution_text"] = ["SECRET_SOLUTION"]
    raw["expression_relationships"] = {"SECRET_TREE": 8}
    raw["problem_info"]["final_answer"] = "SECRET_GOLD"
    raw["condition"] = "SECRET_CONDITION"
    assert before == task.render_messages(raw)
    assert "modulo 5" in before[0]["content"]


@pytest.mark.parametrize("text,value", [
    ("There are 4 and 4.\nFINAL: 3", 3), ("FINAL: 2.0", 2), ("FINAL: 6/2", 3),
    ("FINAL: 1\nI correct that.\nFINAL: 3", 3), ("The final answer is <<4>>.", 4),
    ("#### 2", 2), (r"\boxed{0}", 0), ("3", 3), ("**FINAL: 3**", 3)])
def test_declared_terminal_formats(text, value):
    parsed = task.parse_answer(text, "eos")
    assert parsed["status"] == "COMMITTED" and parsed["value"] == value
    assert task.outcome_label(parsed, value) == "CORRECT_COMMITTED"
    assert task.outcome_label(parsed, (value + 1) % 5) == "WRONG_COMMITTED"


@pytest.mark.parametrize("text", ["First 3, then 4", "FINAL: 3 or 4", "FINAL: 3\nActually I cannot answer",
    "FINAL: 8", "FINAL: 1/2", "FINAL: 1/0", "FINAL: probably 3", "No, the answer is not 3",
    "I do not know", "FINAL:", "FINAL: 3 apples"])
def test_unknown_never_becomes_wrong_or_nonanswer(text):
    parsed = task.parse_answer(text, "eos")
    assert parsed["status"] == "UNRESOLVED"
    assert task.outcome_label(parsed, 3) == "UNRESOLVED"


def test_cap_and_explicit_nonanswer_separate():
    assert task.parse_answer("FINAL: 3", "length_cap")["status"] == "UNRESOLVED"
    p = task.parse_answer("FINAL: INSUFFICIENT", "eos")
    assert p["status"] == "NO_ANSWER" and task.outcome_label(p, 3) == "NO_ANSWER"


def test_role_selection_is_gold_blind_deduplicated_and_reproducible():
    c = {"seed": 12, "dataset": {"operations": [2], "conditions": ["Condition_1"],
        "per_cell": {"pilot": 2, "construct": 4, "test": 2}}}
    raw = [example(i) for i in range(10)]
    raw.append(copy.deepcopy(raw[0]))
    selected = task.choose_families(raw, c)
    assert len(selected) == len({r["family_id"] for r in selected}) == 8
    for r in raw:
        r["problem_info"]["final_answer"] = 999
    assert task.choose_families(raw, c) == selected
    assert set(r["family_id"] for r in selected if r["role"] == "construct").isdisjoint(
        r["family_id"] for r in selected if r["role"] == "test")


def synthetic_record(tmp_path, key, fid, label, vector, n=32, capped=False):
    path = tmp_path / f"{key}.npz"
    save_npz(path, states=np.tile(vector, (64, 1)), prompt=np.asarray(vector))
    return {"request": {"family_id": fid}, "label": label, "features_path": str(path),
        "prefinal_states": n, "stop_reason": "eos", "cap_contact": capped, "generated_tokens": 40}


def test_contrast_within_input_equal_family_weight_and_no_abstention(tmp_path):
    c = {"generation": {"minimum_states": 8}}
    records = [synthetic_record(tmp_path, "a", "f1", "CORRECT_COMMITTED", [5., 0.]),
        synthetic_record(tmp_path, "b", "f1", "WRONG_COMMITTED", [2., 0.]),
        synthetic_record(tmp_path, "c", "f1", "WRONG_COMMITTED", [0., 0.]),
        synthetic_record(tmp_path, "d", "f1", "NO_ANSWER", [100., 0.]),
        synthetic_record(tmp_path, "e", "f2", "CORRECT_COMMITTED", [10., 0.]),
        synthetic_record(tmp_path, "f", "f2", "WRONG_COMMITTED", [2., 0.]),
        synthetic_record(tmp_path, "g", "unpaired", "CORRECT_COMMITTED", [999., 0.]),
        synthetic_record(tmp_path, "h", "unpaired", "WRONG_COMMITTED", [0., 0.], n=2),
        synthetic_record(tmp_path, "i", "unpaired", "WRONG_COMMITTED", [0., 0.], capped=True)]
    ids, diffs = run.contrast(records, c, 32)
    assert ids == ["f1", "f2"]
    np.testing.assert_array_equal(diffs, [[4., 0.], [8., 0.]])
    assert run.split_cosine(ids, diffs, 1) == 1.


def test_paired_request_seeds_ignore_arm():
    c = {"seed": 23}
    item = {"item_id": "f", "family_id": "f", "prompt_sha256": "p"}
    a = run.request(c, item, "test", sample=9101, paired_seed=9101)
    b = run.request(c, item, "test", "v_C", sample=9101, paired_seed=9101, direction="d", alpha=1.)
    assert a["seed"] == b["seed"] and a["request_id"] != b["request_id"]


@pytest.mark.parametrize("support,passes", [(2, True), (5, False)])
def test_fit_produces_exact_task_vector_without_human_file(tmp_path, monkeypatch, support, passes):
    old = tmp_path / "old.pt"
    torch.save({"vectors": {12: torch.tensor([0., 1.])}}, old)
    c = {"seed": 4, "model": {"layer": 12}, "generation": {"windows": [32, 64], "primary_window": 32,
        "minimum_states": 8, "minimum_mixed_questions": support, "minimum_split_cosine": .25, "minimum_label_coverage": .9},
        "evaluation": {"old_direction": str(old), "random_seeds": [1]}}
    config_path = tmp_path / "config.json"
    write(config_path, c)
    write(tmp_path / "reports/construct.json", {"label_coverage": 1.})
    write(tmp_path / "reports/construct.completed.json", {})
    records = []
    for i in range(4):
        records += [synthetic_record(tmp_path, f"p{i}", f"f{i}", "CORRECT_COMMITTED", [2., 0.]),
                    synthetic_record(tmp_path, f"n{i}", f"f{i}", "WRONG_COMMITTED", [0., 0.])]
    monkeypatch.setattr(run, "stage_records", lambda cfg, stage: (c, tmp_path, {}, records))
    monkeypatch.setattr(run, "authenticate_completed", lambda root, stage: None)
    if not passes:
        with pytest.raises(GuardError, match="guard failed"):
            run.fit(config_path)
        assert read(tmp_path / "reports/fit.json")["passed"] is False
        assert not (tmp_path / "directions/manifest.json").exists()
        return
    result = run.fit(config_path)
    assert result["passed"] and result["reference_kind"] == "exact_modular_task"
    with np.load(result["vectors"]["v_C"]) as f:
        np.testing.assert_array_equal(f["direction"], [1., 0.])
    assert run.fit(config_path) == result


def test_unresolved_bounds_and_repairs_do_not_impute_wrong():
    b = {"a": {"label": "UNRESOLVED", "generated_tokens": 100},
         "b": {"label": "WRONG_COMMITTED", "generated_tokens": 100}}
    t = {"a": {"label": "CORRECT_COMMITTED", "generated_tokens": 80},
         "b": {"label": "CORRECT_COMMITTED", "generated_tokens": 90}}
    result = run.paired_stats(b, t, 1, 50)
    assert result["verified_repairs"] == 1
    assert result["true_accuracy_delta_bounds"] == [.5, 1.]
    assert result["token_ratio"] == .85


def test_completed_record_identity_and_state_tamper(tmp_path):
    req = {"stage": "pilot", "request_id": "id"}
    manifest = {"method": "fixed"}
    feature = tmp_path / "features/pilot/id.npz"
    save_npz(feature, states=np.zeros((2, 3)), prompt=np.zeros(3))
    record = {"request": req, "stage_sha256": digest(manifest), "response": "FINAL: 3",
        "response_sha256": digest("FINAL: 3"), "stop_reason": "eos",
        "features_path": str(feature), "features_sha256": sha(feature),
        "parsed": task.parse_answer("FINAL: 3", "eos")}
    write(tmp_path / "records/pilot/id.json", record)
    write(tmp_path / "attempts/pilot/id.json", {"request_sha256": digest(req), "stage_sha256": digest(manifest)})
    assert run.saved_record(tmp_path, req, manifest) == record
    with pytest.raises(GuardError, match="request differs"):
        run.saved_record(tmp_path, req, {"method": "different"})
    save_npz(feature, states=np.ones((2, 3)), prompt=np.zeros(3))
    with pytest.raises(GuardError, match="states changed"):
        run.saved_record(tmp_path, req, manifest)
