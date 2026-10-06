from pathlib import Path

import pytest

from lazymode import gsm8k_answer_audit as audit
from lazymode import gsm8k_tasks as legacy
from lazymode.evidence_steering.contracts import GuardError, digest, read, rows, sha, write, write_rows


def record(rid, text, reference, stop="eos", tokens=20):
    parsed = legacy.parse_answer(text, stop)
    return {"request": {"request_id": rid, "family_id": rid}, "response": text,
            "response_sha256": digest(text), "parsed": parsed,
            "label": legacy.outcome_label(parsed, reference), "stop_reason": stop,
            "generated_tokens": tokens}


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path/"audit"; root.mkdir()
    parent = tmp_path/"parent"
    records = [record('a', 'FINAL: $11', '11'), record('b', 'FINAL: $12', '11'),
               record('c', 'FINAL: 9', '9'), record('d', 'FINAL: $11', '11', 'length_cap', 1024),
               record('e', 'Some computation ended at 11.', '11')]
    references = [{'family_id': r['request']['family_id'], 'role': 'replication',
                   'reference': {'answer': '9' if r['request']['request_id'] == 'c' else '11'}} for r in records]
    write_rows(parent/'data/references.jsonl', references)
    write(root/'manifest.json', {'test_manifest': True})
    c = {'root': str(root), 'parent_root': str(parent), 'expected_records': len(records),
         'predicted_coverage': .95, 'maximum_artifact_bytes': 1_000_000}
    return c, root, records


def test_all_question_denominators_and_correct_wrong_recovery(fixture):
    c, root, records = fixture
    extracted = audit.extract_records(records)
    report, outcomes = audit.grade(records, extracted, audit.load_references(c), c)
    assert report['original_coverage'] == pytest.approx(.2)
    assert report['revised_coverage'] == pytest.approx(.6)
    assert report['recovered_labels']['CORRECT_COMMITTED'] == 1
    assert report['recovered_labels']['WRONG_COMMITTED'] == 1
    assert report['generated_tokens'] == 1104
    assert report['mean_generated_tokens'] == 1104/5
    assert report['remaining_stop_reasons'] == {'length_cap': 1, 'eos': 1}
    assert report['old_resolved_labels_changed'] == 0
    assert not report['causal_test_unlocked'] and not report['new_independent_confirmation']
    assert not report['prediction_met']


def test_sealed_extraction_precedes_reference_loading_and_exact_replay(fixture, monkeypatch):
    c, root, records = fixture
    original_loader = audit.load_references
    calls = []
    def guarded_loader(cfg):
        assert (root/'extraction.completed.json').exists()
        audit.validate_seal(root/'extraction.completed.json')
        assert len(list(rows(root/'extraction.jsonl'))) == len(records)
        calls.append('reference-read')
        return original_loader(cfg)
    monkeypatch.setattr(audit, 'load_references', guarded_loader)
    report = audit.audit(c, root, records)
    monkeypatch.setattr(audit, 'authenticate', lambda _: (c, root, records))
    verified = audit.verify('synthetic')
    assert verified['verified'] and verified['model_calls'] == 0
    assert verified['recovered'] == 2 and len(calls) == 2
    assert read(root/'report.json') == report
    assert len(list(rows(root/'remaining.jsonl'))) == 2
    # Reverification is read-only apart from an identical immutable verification.
    before = sha(root/'verification.json')
    assert audit.verify('synthetic') == verified
    assert sha(root/'verification.json') == before


def test_completed_report_tampering_is_rejected(fixture, monkeypatch):
    c, root, records = fixture
    audit.audit(c, root, records)
    monkeypatch.setattr(audit, 'authenticate', lambda _: (c, root, records))
    report = read(root/'report.json'); report['revised_coverage'] = 1.
    write(root/'report.json', report)
    with pytest.raises(GuardError, match='Sealed artifact changed'):
        audit.verify('synthetic')


def test_extraction_cannot_be_silently_overwritten(fixture):
    c, root, records = fixture
    audit.audit(c, root, records)
    records[0] = record('a', 'FINAL: $99', '11')
    with pytest.raises(GuardError, match='Immutable rows differ'):
        audit.audit(c, root, records)


def test_reference_mismatch_and_record_misalignment_are_rejected(fixture):
    c, root, records = fixture
    extracted = audit.extract_records(records)
    refs = audit.load_references(c); refs['c']['reference']['answer'] = '123'
    with pytest.raises(GuardError, match='Original reference label differs'):
        audit.grade(records, extracted, refs, c)
    with pytest.raises(GuardError, match='Extraction alignment differs'):
        audit.grade(records, list(reversed(extracted)), refs, c)


def test_source_seal_hash_and_bytes_are_both_bound(tmp_path):
    p = tmp_path/'data.json'; write(p, {'x': 1})
    seal = tmp_path/'seal.json'; write(seal, {'artifacts': {str(p): sha(p)}})
    old = sha(seal)
    audit.validate_seal(seal, old)
    write(p, {'x': 2})
    with pytest.raises(GuardError, match='Sealed artifact changed'):
        audit.validate_seal(seal, old)
    write(seal, {'artifacts': {str(p): sha(p)}})
    with pytest.raises(GuardError, match='Source seal identity changed'):
        audit.validate_seal(seal, old)
