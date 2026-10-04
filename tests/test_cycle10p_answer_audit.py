"""Measurement, source-identity and missingness contracts; no model calls."""
import copy
import json
import random
import string
from pathlib import Path

import pytest

from scripts import cycle10p_answer_audit as audit
from scripts import cycle10p_answer_metrics as m


@pytest.mark.parametrize("gold,pred", [
    ("The U.S.", "us"), ("a-b", "ab"), ("a-b", "b"), ("THE", ""),
    ("", ""), ("a cat cat", "cat"), ("İstanbul", "İSTANBUL"),
    ("ΟΣ", "οσ"), ("New–York", "New York"), ("2020", "202"),
])
def test_exact_official_parity(gold, pred):
    official = audit.official_functions(audit.read(audit.CONFIG))
    assert m.normalize_answer(gold) == official["normalize_answer"](gold)
    assert m.exact(gold, pred) == official["compute_exact"](gold, pred)
    assert m.f1(gold, pred) == official["compute_f1"](gold, pred)


def test_fuzz_official_and_offset_normalization():
    official = audit.official_functions(audit.read(audit.CONFIG))
    rng = random.Random(192)
    alphabet = string.ascii_letters + string.punctuation + " \n\tİΟΣé中"
    for _ in range(600):
        text = "".join(rng.choices(alphabet, k=rng.randrange(80)))
        assert m.normalize_answer(text) == official["normalize_answer"](text)
        tokens = m.normalized_tokens_with_offsets(text)
        assert [t[0] for t in tokens] == m.normalize_answer(text).split()
        for value, a, b in tokens:
            assert 0 <= a < b <= len(text)
        prediction = text[rng.randrange(len(text) + 1):]
        assert m.f1(text, prediction) == official["compute_f1"](text, prediction)


@pytest.mark.parametrize("text,golds,hit", [
    ("Russia", ["US"], False), ("US", ["US"], True),
    ("The U.S. is here.", ["us"], True), ("New, York", ["New York"], True),
    ("New-York", ["New York"], False), ("The answer is not Paris.", ["Paris"], True),
    ("İstanbul and ΟΣ", ["İSTANBUL", "ΟΣ"], True), ("an a the", ["the"], False),
    ("a-b", ["b"], False), ("in 20200", ["2020"], False),
])
def test_mentions_are_boundary_aware_with_original_offsets(text, golds, hit):
    result = m.containment(text, golds)
    assert result["hit"] is hit
    for match in result["occurrences"]:
        assert text[match["start"]:match["end"]] == match["quote"]
        assert m.normalize_answer(match["quote"]) == m.normalize_answer(match["alias"])


@pytest.mark.parametrize("text,status,value", [
    ("The answer is Paris.", "ANSWER", "Paris"),
    ("We found the country. Therefore, the final answer is **France**.", "ANSWER", "France"),
    ("The answer is London. Correction: the answer is Paris.", "ANSWER", "Paris"),
    ("The answer is London. The answer is Paris.", "UNRESOLVED", None),
    ("The answer is not Paris.", "UNCERTAIN", None),
    ("I think the answer is Paris.", "UNCERTAIN", None),
    ("The answer is London or Paris.", "UNRESOLVED", None),
    ("The answer is Paris. But I retract that.", "UNCERTAIN", None),
    ("The answer is Paris. It may be wrong.", "UNCERTAIN", None),
    ("I cannot determine the answer.", "NO_ANSWER", None),
    ("A city was mentioned. We need further evidence.", "UNCERTAIN", None),
    ("Paris", "ANSWER", "Paris"),
    ("Paris or London", "UNRESOLVED", None),
    ("The year was 1920.", "UNCERTAIN", None),
    ("", "UNCERTAIN", None),
    ("The answer is 3.14.", "ANSWER", "3.14"),
    ("The answer is Café.", "ANSWER", "Café"),
])
def test_extractor_rules(text, status, value):
    result = m.extract_answer("Which city?", text)
    assert result["status"] == status
    if value:
        assert result["candidate"]["value"] == value
    if result["candidate"]:
        c = result["candidate"]
        assert text[c["start"]:c["end"]] == c["value"]


def test_scoring_does_not_use_gold_to_select_answer_or_infer_token_counts():
    text = "The answer is Paris."
    a = m.score_response("Which?", text, ["Paris"], 256, 256)
    b = m.score_response("Which?", text, ["London", "London City"], 9, 256)
    assert a["extraction"] == b["extraction"]
    assert a["em"] == 1 and b["em"] == 0
    assert a["hit_cap"] and not b["hit_cap"]
    unknown = m.score_response("Which?", "We need further evidence.", ["Paris"], 256, 256)
    assert unknown["em"] is None and unknown["cap_extraction_unknown"]
    assert not unknown["cap_no_answer_proxy"]
    assert unknown["cap_no_gold_mention"]
    refusal = m.score_response("Which?", "I cannot determine the answer.", ["Paris"], 256, 256)
    assert refusal["em"] == 0 and refusal["cap_no_answer_proxy"]
    assert m.answer_scores("Paris", ["City of Paris", "Paris"]) == {"em": 1, "f1": 1}
    with pytest.raises(ValueError):
        m.score_response("?", "Paris", ["Paris"], True, 256)


def test_unknown_preserving_pair_statistics():
    result = m.paired_stats([1, 0, None, 1], [0, 1, 1, None], 1000, 7)
    assert result["resolved_pairs"] == 2
    assert result["unknown_pairs"] == 2
    assert result["all_question_effect_bounds"] == [-.25, .25]
    assert result["mcnemar_exact_two_sided_p"] == 1
    assert result["transition_left_to_right"]["unknown"]["1"] == 1
    assert result["transition_left_to_right"]["1"]["unknown"] == 1
    constant = m.paired_stats([1] * 8, [0] * 8, 1000, 7)
    assert constant["paired_bootstrap_95ci"] == [1, 1]
    assert constant["mcnemar_exact_two_sided_p"] == 2 / 256
    continuous = m.paired_stats([.5, None], [.25, .3], 1000, binary=False)
    assert "mcnemar_exact_two_sided_p" not in continuous
    assert continuous["all_question_effect_bounds"] == pytest.approx([-.025, .475])
    missing = m.paired_stats([None], [None], 1000)
    assert missing["paired_bootstrap_95ci"] is None
    assert missing["mcnemar_exact_two_sided_p"] is None
    assert missing["all_question_effect_bounds"] == [-1, 1]


def test_empty_json_and_duplicate_metadata_contracts(tmp_path):
    for text in ['{"x":1,"x":2}', '{"x":NaN}']:
        with pytest.raises(ValueError):
            audit.parse(text)
    p = tmp_path / "immutable.json"
    audit.write(p, {"literal": "\\u00e9", "unicode": "é"})
    assert audit.read(p) == {"literal": "\\u00e9", "unicode": "é"}
    audit.write(p, audit.read(p))
    with pytest.raises(ValueError):
        audit.write(p, {"different": True})
    with pytest.raises(ValueError):
        audit.index([{"id": "a"}, {"id": "a"}], "id")


@pytest.fixture
def miniature(tmp_path):
    root = tmp_path / "source"
    raw_root = tmp_path / "raw"
    test_rows, raw_rows, gens, legacy_rows = [], [], [], []
    for i in range(3):
        qid = "q" + str(i)
        context = "[Café]\nA city."
        test = {"qid": qid, "question": "Which city?", "gold_answer": "Paris",
                "gold_aliases": ["City of Paris"], "source_split": "dev",
                "a_hard_context": context, "hop": 2}
        test_rows.append(test)
        raw_rows.append({"id": qid, "answerable": True, "question": test["question"],
                         "answer": "Paris", "answer_aliases": test["gold_aliases"],
                         "paragraphs": [{"title": "Café", "paragraph_text": "A city.",
                                         "is_supporting": True}]})
        legacy = {"qid": qid, "arms": {}}
        for arm in m.ARMS:
            blind = qid + arm
            legacy["arms"][arm] = {"blind_id": blind, "correct": arm != "baseline",
                                   "grounded": True, "answer": True, "cag": arm != "baseline",
                                   "disengaged": False, "unsupported_guess": False}
            text = ["The answer is London.", "The answer is Paris.",
                    "We need further evidence."][m.ARMS.index(arm)]
            gens.append({"qid": qid, "intervention": arm, "question": test["question"],
                         "gold_answer": test["gold_answer"], "gold_aliases": test["gold_aliases"],
                         "context": context, "model_output": text, "blind_id": blind,
                         "output_tokens": 256 if arm == "baseline" else 10})
        legacy_rows.append(legacy)
    audit.write_rows(root / "data/test_records.jsonl", test_rows)
    audit.write_rows(root / "analyses/final_pairs.jsonl", legacy_rows)
    audit.write(root / "analyses/final.json", {})
    audit.write_rows(root / "data/reused_private.jsonl",
                     [g for g in gens if g["intervention"] != "neg_correctness"])
    audit.write_rows(root / "generations/correctness_merged.jsonl",
                     [g for g in gens if g["intervention"] == "neg_correctness"])
    audit.write_rows(raw_root / "musique_full_v1.0_dev.jsonl", raw_rows)
    config = {"version": "synthetic-test-only", "source_root": str(root),
              "root": str(tmp_path / "outputs"), "raw_snapshot": str(raw_root),
              "raw_hashes": {"dev": audit.sha(raw_root / "musique_full_v1.0_dev.jsonl")},
              "source_hashes": {str(p): audit.sha(p) for p in root.rglob("*.json*")},
              "expected_questions": 3, "expected_responses": 9, "generation_cap": 256,
              "bootstrap_resamples": 1000, "seed": 192,
              "human_audit_counts": {arm: 1 for arm in m.ARMS},
              "primary_contrast": ["neg_vnat", "neg_correctness"],
              "official_metric": audit.read(audit.CONFIG)["official_metric"]}
    return config


def test_join_scoring_pairing_sampling_end_to_end(miniature):
    cohort = audit.load_cohort(miniature)
    assert len(cohort) == 9
    records = audit.score_cohort(cohort, miniature)
    summary = audit.summarize(records, miniature)
    assert summary["arms"]["baseline"]["em"]["resolved_mean"] == 0
    assert summary["arms"]["neg_vnat"]["em"]["resolved_mean"] == 1
    assert summary["arms"]["neg_correctness"]["em"]["unknown"] == 3
    assert summary["arms"]["baseline"]["cap_counts"]["hit_cap"] == 3
    assert not summary["scientific_answer_conclusion_allowed"]
    assert summary["transition_cap_breakdowns"]["neg_vnat"]["provisional_em"]["n"] == 3
    assert summary["arms"]["neg_correctness"]["new_vs_legacy_correct"]["counts"]["unknown"]["1"] == 3
    inputs, keys, template = audit.human_package(records, miniature)
    assert len(inputs) == 3
    assert set(inputs[0]) == {"audit_id", "question", "response"}
    assert audit.human_package(records, miniature) == (inputs, keys, template)
    assert all(k["sampling_probability"] == 1 / 3 for k in keys)
    with pytest.raises(ValueError, match="reviewer"):
        audit.score_human(inputs, keys, template)
    annotations = copy.deepcopy(template)
    public = audit.index(inputs, "audit_id")
    # Synthetic oracle for a unit test only; never submitted as human validation.
    for row in annotations:
        text = public[row["audit_id"]]["response"]
        row["reviewer_id"] = "SYNTHETIC_TEST_FIXTURE_NOT_A_HUMAN"
        if text.startswith("The answer is"):
            start, end = len("The answer is "), len(text) - 1
            row.update(human_status="ANSWER", human_answer=text[start:end], human_spans=[[start, end]])
        else:
            row.update(human_status="UNCERTAIN")
    human = audit.score_human(inputs, keys, annotations)
    assert human["overall"]["extraction_agreement"] == 1
    assert not human["scientific_answer_conclusion_allowed"]
    corrupted = copy.deepcopy(annotations)
    answer = next(a for a in corrupted if a["human_status"] == "ANSWER")
    answer["human_spans"][0][1] += 1
    with pytest.raises(ValueError, match="span mismatch"):
        audit.score_human(inputs, keys, corrupted)
    with pytest.raises(ValueError, match="coverage"):
        audit.score_human(inputs, keys, annotations[:-1])


def test_alias_metadata_and_frozen_source_failure(miniature):
    source = Path(miniature["source_root"]) / "data/test_records.jsonl"
    source.write_text(source.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        audit.load_cohort(miniature)
    miniature["source_hashes"][str(source)] = audit.sha(source)
    saved = list(audit.rows(source))
    saved[0]["gold_aliases"] = ["incorrect alias"]
    source.write_text("".join(json.dumps(r) + "\n" for r in saved), encoding="utf-8")
    miniature["source_hashes"][str(source)] = audit.sha(source)
    with pytest.raises(ValueError, match="raw metadata mismatch: gold_aliases"):
        audit.load_cohort(miniature)


def test_output_manifest_rejects_tampering(miniature):
    root = Path(miniature["root"])
    audit.write(root / "example.json", {"test": True})
    audit.write(root / "manifest.json", {"artifacts": {
        "example.json": {"sha256": audit.sha(root / "example.json"),
                         "bytes": (root / "example.json").stat().st_size}}})
    audit.validate_manifest(root)
    (root / "example.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        audit.validate_manifest(root)


def test_run_guard_immutable_replay_and_human_export(miniature, monkeypatch):
    frozen = {"identity": "synthetic fixture only", "code_commit": "not-an-experiment"}
    root = Path(miniature["root"])
    audit.write(root / "runtime/freeze.json", frozen)
    monkeypatch.setattr(audit, "check_frozen", lambda _: (miniature, frozen))
    audit.run(Path("synthetic"))
    first = (root / "manifest.json").read_bytes()
    audit.run(Path("synthetic"))
    assert first == (root / "manifest.json").read_bytes()
    audit.guard(Path("synthetic"))
    result = audit.read(root / "guard.json")
    assert result["passed"] and result["rows_replayed"] == 9
    assert result["official_answer_metric_rows"] == 6
    assert result["human_sample_rows"] == 3
