"""Generalized positive and adversarial extraction contracts, not gold tuning."""
import copy
import inspect
import json
import random
from pathlib import Path

import pytest
from scripts import cycle10p_answer_extract_v2 as v2
from scripts import cycle10p_answer_v2_audit as audit
from scripts import cycle10p_answer_audit as io
from scripts.cycle10p_answer_metrics import normalize_answer


@pytest.mark.parametrize("question,response,answer", [
    ("Who was president?", "So, the answer is President James K. Polk.", "President James K. Polk"),
    ("Who is the minister?", "The minister is H.D. Kumaraswamy.", "H.D. Kumaraswamy"),
    ("Who was mayor?", "The mayor was Dr. Ada Lovelace.", "Dr. Ada Lovelace"),
    ("Which country?", "The answer is the U.S.", "the U.S"),
    ("What is the value?", "The answer is 3.14.", "3.14"),
    ("Where?", "Therefore, the answer to the question is: southern Mexico.", "southern Mexico"),
    ("When was it released?", "So, the answer to the question is:\n\nThe song was released in 1972.", "1972"),
    ("Who founded the school?", "The answer to your question is: Ada Smith founded the school.", "Ada Smith"),
    ("Which city?", "The destination city is Oslo.", "Oslo"),
    ("What is the capital of Norway?", "Oslo is the capital of Norway.", "Oslo"),
    ("The city is the capital of what country?", "Oslo is the capital of Norway.", "Norway"),
    ("Who runs the institute?", "The current director is Ada Smith, who took office in 2001.", "Ada Smith"),
    ("Who is the mayor?", "Ada Smith is the current mayor.", "Ada Smith"),
    ("Who was president?", "The president when the territory joined was President Jane Q. Doe.", "Jane Q. Doe"),
    ("Who operates the office?", "The Republic of Alpha operates the office.", "The Republic of Alpha"),
    ("Who owns the label?", "The label was acquired by Example Records in 2007.", "Example Records"),
    ("Who performed the song?", 'It was not a character, but it was performed by Ada Smith for her debut album "Echo".', "Ada Smith"),
    ("Where is the university located?", "The university is located in southwestern Alpha.", "southwestern Alpha"),
    ("What is the headquarters?", "The headquarters is Geneva, Switzerland. The organization is based in Geneva, Switzerland.", "Geneva, Switzerland"),
    ("What country is the city in?", "The city is in the United States.", "the United States"),
    ("Who is the city named after?", "The city is named after Saint Lucy of Syracuse.", "Saint Lucy of Syracuse"),
    ("What party was he affiliated with?", "He was affiliated with the Example Party.", "the Example Party"),
    ("What song did she write?", 'She wrote the song "Silver Moon" for another singer.', "Silver Moon"),
    ("Which book?", 'The answer is "War or Peace".', "War or Peace"),
    ("What is the name of the airport?", 'The airport is mentioned as "Alpha International Airport."', "Alpha International Airport"),
    ("How many seats?", "Therefore, there are 125 seats in the assembly.", "125"),
    ("How many pennants did they win?", "The club won six league pennants between 1870 and 1880.", "six"),
    ("What is the salary?", "The salary is $122,160 (as of 2013).", "$122,160"),
    ("What is the population?", "The estimated population in 2014 was 190,884.", "190,884"),
    ("How many inhabitants?", "The region has over 12 million inhabitants.", "over 12 million"),
    ("What percentage?", "The share is 65% of the country.", "65%"),
    ("What rank is the state in population?", "The state is the 32nd largest and 34th-most populous.", "34th"),
    ("How long had it been operating?", "It had been operating for 40 years.", "40 years"),
    ("What age did she start?", "She started at the age of 11.", "11"),
    ("How old do you need to be?", "You must be at least 21 years old.", "at least 21 years old"),
    ("When did the country join the empire?", "The country was part of the empire from 1809 to 1918.", "1809"),
    ("When was the country occupied by the nation where this movement began?", "It was occupied from 1940 to 1944.", "1940 to 1944"),
    ("When did it end?", "The company was dissolved or merged in 1934.", "1934"),
    ("When was the school established?", "The school was formed in Example City in 1978.", "1978"),
    ("When did it change the age to 19?", "It changed the age to 19 in 1984, but raised it to 21 in 1986.", "1984"),
    ("When did the country become part of the empire?", "It became part of the empire on 7 June 1823, when the treaty was signed.", "7 June 1823"),
    ("When was the last time the 50th state to join the country was hit?", "The state was hit in August 2018, when a hurricane arrived. It caused severe flooding.", "August 2018"),
    ("What area did the period when studies expanded start in?", "It started in Eastern Europe.", "Eastern Europe"),
    ("Why did he leave?", "He left for the conclave in Rome. He left after attending a funeral.", "the conclave in Rome"),
    ("What was the economic effect of the war?", "The effect was that the economy collapsed and industrial infrastructure was destroyed.",
     "the economy collapsed and industrial infrastructure was destroyed"),
    ("Which city?", "The answer is Paris. I hope this helps.", "Paris"),
    ("Which city?", "The answer is London. Correction: the answer is Paris.", "Paris"),
    ("Which city?", "Paris", "Paris"),
    ("What currency?", "The currency is the Hong Kong dollar (HKD).", "the Hong Kong dollar"),
    ("What country does he hold citizenship of?", "We can infer that he would hold American citizenship.", "American"),
    ("When did the name Black Death take root?", "Since it was known before 1823, we can infer that it took root before 1823, but the exact date is not", "before 1823"),
])
def test_source_supported_positive_patterns(question, response, answer):
    result = v2.extract_answer(question, response)
    assert result["status"] == "ANSWER", result
    assert normalize_answer(result["candidate"]["value"]) == normalize_answer(answer), result
    for name in ("candidate", "answer_unit"):
        s = result[name]
        assert response[s["start"]:s["end"]] == s["value"]


@pytest.mark.parametrize("question,response", [
    ("Which city?", "The answer is not Paris."),
    ("Which city?", "I think the answer is Paris."),
    ("Which city?", "Perhaps the destination is Paris."),
    ("Which city?", "The answer is Paris or London."),
    ("Which city?", "The answer is Paris. The answer is London."),
    ("Which city?", "The answer is Paris. Actually, it is London."),
    ("Which city?", "The answer is Paris. Therefore, the city is London."),
    ("Which city?", "The answer is Paris. But Paris is not correct."),
    ("Which city?", "The answer is Paris. I retract that."),
    ("Which city?", "The question is difficult. We need more evidence."),
    ("Which city?", "The task is difficult."),
    ("What was the writer's birthplace?", "The scientist is not the same person as the writer. The scientist was born in Oslo."),
    ("How many white residents?", "The total population was 912,062.\nNow, to find the number of white residents"),
    ("What is the area code?", "The neighboring island is part of Alpha. However, the area code for the administrative area that includes the neighboring island"),
    ("Which river?", "The city has several rivers, including the Alpha River, the Beta River, and the Gamma River."),
    ("When was the treaty signed?", "It was signed in 1930 or 1940."),
    ("What is the work of the agency?", "It protects people. It also resolves crises. Therefore, the work of"),
    ("Which city?", ""),
])
def test_critical_negative_controls_do_not_promote(question, response):
    result = v2.extract_answer(question, response)
    assert result["status"] in {"UNCERTAIN", "UNRESOLVED"}, result


@pytest.mark.parametrize("response", [
    "I cannot determine the answer.",
    "However, the context does not provide the name of the founder.",
])
def test_explicit_refusal(response):
    assert v2.extract_answer("Who founded it?", response)["status"] == "NO_ANSWER"


def test_numeric_qualifiers_and_original_unicode_offsets():
    response = "Préface: 北京.\nThe answer to the question is: Café Saint-Jérôme."
    result = v2.extract_answer("Which café?", response)
    assert result["candidate"]["value"] == "Café Saint-Jérôme"
    c = result["candidate"]
    assert response[c["start"]:c["end"]] == c["value"]
    assert list(inspect.signature(v2.extract_answer).parameters) == ["question", "response"]
    a = v2.score_response("Which café?", response, ["Café Saint-Jérôme"], 256, 256)
    b = v2.score_response("Which café?", response, ["Somewhere else"], 20, 256)
    assert a["extraction"] == b["extraction"]
    assert a["em"] == 1 and b["em"] == 0
    assert a["hit_cap"] and not b["hit_cap"]
    for item in a["candidate_containment"]["occurrences"]:
        assert response[item["start"]:item["end"]] == item["quote"]
    unknown = v2.score_response("Which?", "Maybe Paris.", ["Paris"], 256, 256)
    assert unknown["em"] is None and unknown["cap_extraction_unknown"]
    with pytest.raises(ValueError):
        v2.score_response("Which?", "Paris", ["Paris"], True, 256)


def test_sentence_boundaries_preserve_initials_decimals_and_acronyms():
    text = "Dr. Ada Q. Smith visited the U.S. embassy. The value was 3.14. H.D. Jones agreed."
    sentences = [text[a:b] for a, b in v2.sentence_spans(text)]
    assert sentences == ["Dr. Ada Q. Smith visited the U.S. embassy.",
                         "The value was 3.14.", "H.D. Jones agreed."]


def test_sampling_is_reproducible_qid_excluded_and_blinded(tmp_path):
    source = tmp_path / "source.jsonl"
    exclude = tmp_path / "exclude.jsonl"
    data = [{"qid": f"q{i}", "arm": arm, "question": "Which?", "response": "The city is Oslo.",
             "extraction": {"status": "UNCERTAIN"}, "gold_answer": "HIDDEN",
             "gold_aliases": ["SECRET"], "output_tokens": 10}
            for i in range(8) for arm in ("baseline", "neg_vnat", "neg_correctness")]
    io.write_rows(source, data)
    io.write_rows(exclude, [{"qid": "q2"}])
    c = {"exclude_qid_files": {str(exclude): io.sha(exclude)}, "source_rows": str(source),
         "source_sha256": io.sha(source), "sample_size": 10, "seed": 42,
         "expected_source_rows": len(data)}
    a, private, meta = audit.build_sample(c)
    assert (a, private, meta) == audit.build_sample(c)
    assert len(a) == 10 and len({(r["qid"], r["arm"]) for r in private}) == 10
    assert all(r["qid"] != "q2" for r in private)
    assert meta["eligible_pool"] == 21
    assert all(set(r) == {"id", "question", "response"} for r in a)
    assert all(r["inclusion_probability"] == 10 / 21 for r in private)


def test_no_answer_and_unknown_are_not_answer_matches():
    inputs = {"x": {"question": "Which?", "response": "The answer is Oslo."}}
    reviews = {"x": {"reference_status": "UNCERTAIN", "accepted_answers": [], "features": []}}
    records, summary = audit.compare_records(inputs, reviews)
    assert summary["false_resolved_against_development_review"] == 1
    assert summary["matched_new_resolved"] == 0
    assert not summary["scientific_answer_conclusion_allowed"]


def test_full_workflow_replay_identity_and_immutable_outputs(tmp_path, monkeypatch):
    root = tmp_path / "output"
    source = tmp_path / "source.jsonl"
    excluded = tmp_path / "excluded.jsonl"
    data = []
    for i in range(8):
        response = ["The city is Oslo.", "The answer is Paris or London.",
                    "I cannot determine the answer.", "Perhaps the city is Oslo."][i % 4]
        for arm in io.ARMS:
            data.append({"qid": f"q{i}", "arm": arm, "question": "Which city?", "response": response,
                         "extraction": {"status": "UNCERTAIN", "candidate": None},
                         "gold_answer": "NEVER_EXPOSE_TO_EXTRACTOR", "gold_aliases": [],
                         "output_tokens": 10})
    io.write_rows(source, data)
    io.write_rows(excluded, [{"qid": "q7"}])
    c = {"root": str(root), "source_rows": str(source), "source_sha256": io.sha(source),
         "exclude_qid_files": {str(excluded): io.sha(excluded)}, "old_code_sha256": {},
         "sample_size": 10, "seed": 42, "expected_source_rows": len(data)}
    cfg = tmp_path / "config.json"
    io.write(cfg, c)
    audit.sample(cfg)
    inputs = list(io.rows(root / "development/inputs.jsonl"))
    refs = []
    for r in inputs:
        text = r["response"]
        status = {"The city is Oslo.": "ANSWER", "The answer is Paris or London.": "UNRESOLVED",
                  "I cannot determine the answer.": "NO_ANSWER", "Perhaps the city is Oslo.": "UNCERTAIN"}[text]
        start = text.find("Oslo")
        refs.append({"id": r["id"], "reference_status": status, "features": ["synthetic_fixture"],
                     "note": "Synthetic unit fixture, not an independent human annotation",
                     "accepted_answers": [{"value": "Oslo", "start": start, "end": start + 4}]
                     if status == "ANSWER" else [], "response_sha256": io.digest(text)})
    io.write_rows(root / "development/ai_review.jsonl", refs)
    io.write(root / "development/ai_review_spec.json", {"provenance": "synthetic fixture"})
    io.write(root / "development/ai_review_manifest.json",
             {"input_sha256": io.sha(root / "development/inputs.jsonl"),
              "review_sha256": io.sha(root / "development/ai_review.jsonl"),
              "spec_sha256": io.sha(root / "development/ai_review_spec.json")})
    outcomes, summary = audit.compare_records(*audit.load_review(c))
    assert summary["status_value_matches"] == 10
    io.write_rows(root / "development/final/cases.jsonl", outcomes)
    io.write(root / "development/final/summary.json", summary)
    io.immutable_text(root / "development/final/review.txt", "SYNTHETIC TEST ONLY\n")
    frozen = {"identity": "synthetic", "code_commit": "not-an-experiment"}
    io.write(root / "runtime/freeze.json", frozen)
    monkeypatch.setattr(audit, "check_frozen", lambda _: (c, frozen))
    audit.coverage(cfg)
    manifest = (root / "coverage/manifest.json").read_bytes()
    audit.coverage(cfg)
    assert (root / "coverage/manifest.json").read_bytes() == manifest
    audit.guard(cfg)
    result = io.read(root / "guard.json")
    assert result["passed"] and result["replayed_rows"] == 24
    coverage = io.read(root / "coverage/summary.json")
    assert coverage["all"]["v2_answer_only"] == 6
    assert coverage["all"]["v2_endpoint_resolved"] == 12
    assert not coverage["scientific_answer_conclusion_allowed"]
    # Frozen references cannot be silently edited to agree with the implementation.
    review_path = root / "development/ai_review.jsonl"
    review_path.write_text(review_path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        audit.load_review(c)
    source.write_text(source.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        audit.load_config(cfg)


def test_complete_pairing_rejects_missing_arm(tmp_path):
    root = tmp_path / "output"
    source = tmp_path / "source.jsonl"
    row = {"qid": "q0", "arm": "baseline", "question": "Which?", "response": "Oslo",
           "extraction": {"status": "UNCERTAIN", "candidate": None}, "output_tokens": 2}
    io.write_rows(source, [row])
    io.write_rows(root / "development/private_key.jsonl", [{"qid": "q0", "arm": "baseline"}])
    with pytest.raises(ValueError, match="pairing"):
        audit.cohort_extractions({"root": str(root), "source_rows": str(source), "expected_source_rows": 1})
