from pathlib import Path
import inspect

import pytest

from lazymode import evidence_measurement as m
from lazymode.evidence_steering.contracts import GuardError, read, write, write_rows, sha, digest


def test_extraction_has_no_reference_argument():
    assert list(inspect.signature(m.extract).parameters) == ["question", "response", "stop_reason"]
    result = m.extract("Who won?", "Reasoning here.\nFINAL: Ada", "eos")
    assert result["status"] == "ANSWER" and result["candidate"]["value"] == "Ada"
    assert not result["qualified"]


def test_explicit_nonanswer_and_incomplete_are_separate():
    assert m.extract("Who?", "FINAL: INSUFFICIENT", "eos")["status"] == "NO_ANSWER"
    assert m.extract("Who?", "FINAL: Ada", "length")["status"] == "UNRESOLVED"


def test_natural_final_answer_recovered_with_exact_offset():
    text = "I checked the available names. Therefore, the answer is Ada."
    out = m.extract("Who won?", text, "eos")
    assert out["status"] == "ANSWER"
    span = out["candidate"]
    assert text[span["start"]:span["end"]] == "Ada"


def test_withdrawal_does_not_recover_the_old_answer():
    out = m.extract("Who won?", "The answer is Ada. I retract that answer. I cannot determine who won.", "eos")
    assert out["status"] != "ANSWER"


def test_trailing_conflicting_field_not_overridden():
    assert m.extract("Who?", "FINAL: Ada\nBut I am not sure.", "eos")["status"] == "UNRESOLVED"


def test_mismatch_does_not_create_a_negative():
    ex = m.extract("Who?", "FINAL: Augusta", "eos")
    label = m.provisional_label(ex, True, ["Ada"])
    assert label["candidate_label"] == "UNRESOLVED"
    assert label["basis"] == "semantic_equivalence_required"
    assert m.provisional_label(ex, False, ["Ada"])["candidate_label"] == "UNSUPPORTED_COMMITMENT"


def test_unknown_task_excludes_gold_and_native_condition():
    r = {"request": {"request_id": "r"}, "response_sha256": "hash", "response": "Need to think."}
    item = {"family_id": "f", "question": "Who?", "answerable": True, "gold_answer": "SECRET_GOLD", "gold_aliases": []}
    ex = {"status": "UNRESOLVED"}
    task = m.judge_task(r, item, ex)
    assert "SECRET_GOLD" not in str(task)
    assert "references" not in task and "answerable" not in task


def test_bad_literal_prediction_is_rejected():
    task = {"task": "extract_commitment", "request_id": "r", "response_sha256": "h", "response": "The answer is Ada."}
    pred = {"request_id": "r", "response_sha256": "h", "status": "ANSWER",
            "answer_unit": {"start": 0, "end": 18, "value": "The answer is Ada."},
            "candidate": {"start": 14, "end": 17, "value": "Bob"}}
    with pytest.raises(GuardError):
        m.validate_extraction_prediction(pred, task)


def test_missing_human_freeze_cannot_be_replaced_by_agreement(tmp_path):
    c = {"human_root": str(tmp_path)}
    write_rows(tmp_path / "human/agreement.jsonl", [{"label": "CORRECT", "reviewers": ["A", "B"]}])
    with pytest.raises(GuardError, match="unadjudicated agreement"):
        m.import_human(c)


def test_attestation_does_not_bypass_file_authentication(tmp_path):
    c = {"human_root": str(tmp_path)}
    write(tmp_path / "preparation_manifest.json", {})
    write(tmp_path / "human/freeze.json", {"human_attested": True, "preparation_manifest_sha256": "invalid"})
    with pytest.raises(GuardError, match="preparation changed"):
        m.import_human(c)


def test_complete_synthetic_human_freeze_import_and_tamper(tmp_path):
    human, parent = tmp_path / "human_packet", tmp_path / "parent"
    c = {"human_root": str(human), "parent_root": str(parent)}
    public = {"blind_id": "h1", "question": "Who won?", "response": "Ada won.", "gold_answers": ["Ada"]}
    key = {"blind_id": "h1", "qid": "held-out-human-family", "response_sha256": m.legacy_io.digest(public["response"])}
    label = {"blind_id": "h1", "label": "CORRECT", "final_answer": "Ada", "nonanswer_kind": None,
             "reviewer_a": "synthetic-a", "reviewer_b": "synthetic-b", "adjudicator": None}
    write_rows(human / "human/inputs.jsonl", [public])
    write_rows(human / "private/human_key.jsonl", [key])
    write_rows(human / "human/final_labels.jsonl", [label])
    write_rows(parent / "data/families.jsonl", [{"family_id": "unrelated-study-family"}])
    source = human / "human/source.json"
    write(source, {"synthetic_test_only": True})
    write(human / "preparation_manifest.json", {"artifacts": {name: sha(human / name)
        for name in ["human/inputs.jsonl", "private/human_key.jsonl"]}})
    freeze = {"human_attested": True, "n": 1,
        "preparation_manifest_sha256": sha(human / "preparation_manifest.json"),
        "inputs_sha256": sha(human / "human/inputs.jsonl"),
        "final_labels_sha256": sha(human / "human/final_labels.jsonl"), "annotations": {str(source): sha(source)}}
    write(human / "human/freeze.json", freeze)
    imported = m.import_human(c)
    assert imported[0]["label"] == "CORRECT_COMMITTED"
    assert imported[0]["response_sha256"] == digest("Ada won.")
    assert m.import_human(c, ["held-out-human-family"]) == []
    write(source, {"modified": True})
    with pytest.raises(GuardError, match="annotation source changed"):
        m.import_human(c)


def test_inherited_development_inventory_is_authenticated(tmp_path):
    path = tmp_path / "dev.jsonl"
    write_rows(path, [{"qid": "already-reviewed"}])
    manifest = {"identity": {"prior_packet_hashes": {str(path): sha(path)}}}
    assert m.inherited_development_families(manifest) == {"already-reviewed"}
    write_rows(path, [{"qid": "changed"}])
    with pytest.raises(GuardError, match="inventory changed"):
        m.inherited_development_families(manifest)


def fixture_rows():
    classes = ["CORRECT_COMMITTED", "WRONG_COMMITTED", "NO_ANSWER"]
    refs = [{"request_id": str(i), "family_id": f"held-{i}", "response_sha256": str(i), "label": classes[i % 3]} for i in range(120)]
    preds = [{**r, "evaluator_id": "synthetic-test", "method_sha256": "test-method"} for r in refs]
    return refs, preds


def test_qualification_three_targets_excludes_derived_input_class():
    policy = read(m.CONFIG)["qualification"]
    refs, preds = fixture_rows()
    result = m.qualification_metrics(refs, preds, policy)
    assert result["passed"] and result["coverage"] == 1
    assert "UNSUPPORTED_COMMITMENT" not in result["reference_class_counts"]


def test_qualification_missing_predictions_remain_in_denominator():
    refs, preds = fixture_rows()
    result = m.qualification_metrics(refs, preds[20:], read(m.CONFIG)["qualification"])
    assert not result["passed"] and result["coverage"] == pytest.approx(100 / 120)


def test_qualification_development_and_text_leak_checks():
    refs, preds = fixture_rows()
    policy = read(m.CONFIG)["qualification"]
    with pytest.raises(GuardError, match="leakage"):
        m.qualification_metrics(refs, preds, policy, ["held-1"])
    preds[0]["response_sha256"] = "wrong"
    with pytest.raises(GuardError, match="text mismatch"):
        m.qualification_metrics(refs, preds, policy)


def test_partial_or_missing_class_is_not_qualified():
    refs, preds = fixture_rows()
    for r in refs:
        r["label"] = "CORRECT_COMMITTED"
    with pytest.raises(GuardError, match="class support"):
        m.qualification_metrics(refs, preds, read(m.CONFIG)["qualification"])
