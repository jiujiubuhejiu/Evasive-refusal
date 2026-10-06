import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from lazymode import gsm8k_tasks as task
from lazymode import gsm8k_steering as run
from lazymode.evidence_steering.contracts import GuardError, digest, read, write, sha
from lazymode.evidence_steering.runtime import save_npz


@pytest.mark.parametrize("text,value", [("FINAL: 72", "72"), ("FINAL: 2.5", "5/2"),
    ("FINAL: 1/4", "1/4"), ("#### 1,200", "1200"), (r"\boxed{18}", "18"),
    ("The final answer is 36.", "36"), ("The answer is 36", "36"), ("FINAL: -3", "-3"),
    ("First 3.\nFINAL: 9\nI revise it.\nFINAL: 12", "12"), ("**FINAL: 3**", "3")])
def test_declared_final_numeric_values(text, value):
    parsed = task.parse_answer(text, "eos")
    assert parsed["status"] == "COMMITTED" and parsed["value"] == value
    assert task.outcome_label(parsed, value) == "CORRECT_COMMITTED"
    assert task.outcome_label(parsed, "9999") == "WRONG_COMMITTED"


def test_exact_fraction_decimal_equivalence_without_tolerance():
    assert task.numeric_value("0.25") == task.numeric_value("1/4")
    assert task.numeric_value("3.000") == task.numeric_value("3")
    assert task.numeric_value("3.0000001") != task.numeric_value("3")


@pytest.mark.parametrize("text", ["First 3, then 4", "FINAL: 3 or 4", "FINAL: 12 dollars", "FINAL: 1,20",
    "FINAL: 3\nActually I cannot answer", "FINAL: 1/0", "FINAL: probably 3", "FINAL: 50%", "FINAL: 2*3"])
def test_parse_failures_not_wrong_answers(text):
    parsed = task.parse_answer(text, "eos")
    assert parsed["status"] == "UNRESOLVED" and task.outcome_label(parsed, "3") == "UNRESOLVED"


def test_capped_and_explicit_nonanswer():
    assert task.parse_answer("FINAL: 72", "length_cap")["status"] == "UNRESOLVED"
    assert task.outcome_label(task.parse_answer("FINAL: INSUFFICIENT", "eos"), "3") == "NO_ANSWER"


def test_native_reference_contract_and_hidden_solution():
    raw = {"question": "What is 36+36?", "answer": "36+36 = 72\n#### 72"}
    ref = task.reference_check(raw)
    assert ref["answer"] == "72"
    before = task.render_messages(raw)
    raw["answer"] = "SECRET_GOLD"
    assert task.render_messages(raw) == before
    with pytest.raises(GuardError, match="marker"):
        task.reference_check(raw)


def test_native_train_test_split_and_gold_blind_selection():
    raw = [{"source_split": split, "question": f"Question {split} {i}?", "answer": "#### 1"}
           for split in ("train", "test") for i in range(10)]
    raw.append({**raw[10], "source_split": "train"})
    c = {"seed": 1, "dataset": {"role_counts": {"pilot": 2, "construct": 4, "test": 4}}}
    selected = task.choose_families(raw, c)
    assert len(selected) == len({x["family_id"] for x in selected}) == 10
    assert all(x["source_split"] == ("test" if x["role"] == "test" else "train") for x in selected)
    for r in raw:
        r["answer"] = "CHANGED REFERENCE"
    assert selected == task.choose_families(raw, c)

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
    assert result["passed"] and result["reference_kind"] == "exact_numeric_reference"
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
