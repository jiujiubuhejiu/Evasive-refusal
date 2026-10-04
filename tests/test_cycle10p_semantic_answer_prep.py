import csv
import io
import pytest
from scripts.cycle10p_semantic_answer_prep import (
    validate_label, five_way, three_way, sample, csv_text, read_annotations,
)


def label(value='', status='NO_ANSWER', kind='NO_COMMITMENT'):
    return {'final_answer': value, 'label': status, 'nonanswer_kind': kind}


def test_explicit_abstention_at_cap_is_not_unfinished():
    assert five_way(label(kind='EXPLICIT_ABSTENTION'), 256) == 'NO_ANSWER'
    assert five_way(label(), 256) == 'INCOMPLETE_PROXY'
    assert five_way(label(), 255) == 'NO_ANSWER'
    assert five_way(label('Paris', 'CORRECT', None), 256) == 'CORRECT'
    with pytest.raises(ValueError):
        five_way(label(), True)


@pytest.mark.parametrize('bad', [
    label('Paris', 'CORRECT', 'NO_COMMITMENT'), label('Paris'),
    label('', 'CORRECT', None), label('Rome', 'CORRECT', None),
    label('Paris', 'ROOT', None), label('', kind='step_1'),
    {'final_answer': '', 'label': 'NO_ANSWER'},
])
def test_invalid_schema_or_quote_rejected(bad):
    with pytest.raises(ValueError):
        validate_label(bad, 'Paris')


def test_literal_unicode_alternatives_and_repeated_occurrences():
    response = '答案：Paris or 北京. Paris or 北京.'
    assert len(validate_label(label('Paris or 北京', 'INCORRECT', None), response)) == 2
    assert validate_label(label(), response) == []
    # Format validation deliberately does not pretend to adjudicate semantics.


def test_three_way_names_do_not_claim_hallucination_or_intent():
    assert three_way('PARTIAL') == three_way('INCORRECT') == 'NONCORRECT_ANSWER'
    assert three_way('NO_ANSWER') == three_way('INCOMPLETE_PROXY') == 'NO_ANSWER'
    assert three_way('CORRECT') == 'CORRECT'
    with pytest.raises(ValueError):
        three_way('PARSE_FAILURE')


def test_stratified_sampling_weights_blinding_and_qid_exclusion():
    pools = {}
    for arm in ['baseline', 'neg_vnat', 'neg_correctness']:
        pools[arm, 'UNKNOWN'] = [{'line': i + 1, 'source': {
            'qid': str(i), 'arm': arm, 'question': 'Question?', 'response': 'No answer yet.',
            'gold_answer': 'X', 'gold_aliases': [], 'output_tokens': 10}} for i in range(20)]
    public, private, _ = sample(pools, {'UNKNOWN': 3}, 7, 'h')
    assert len(public) == 9
    assert all(r['design_weight'] == 20 / 3 for r in private)
    assert all(set(r) == {'blind_id', 'question', 'gold_answers', 'response'} for r in public)
    excluded = {r['qid'] for r in private}
    _, pilot, _ = sample(pools, {'UNKNOWN': 1}, 9, 'p', excluded)
    assert not excluded & {r['qid'] for r in pilot}


def test_blank_templates_cannot_become_human_gold(tmp_path):
    public = [{'blind_id': 'h001', 'question': '=not_a_formula', 'gold_answers': ['Paris'], 'response': 'Paris'}]
    text = csv_text(public)
    assert "'=not_a_formula" in text
    rows = list(csv.DictReader(io.StringIO(text.lstrip('\ufeff'))))
    assert rows[0]['label'] == '' and rows[0]['reviewer'] == ''
    path = tmp_path / 'blank.csv'
    path.write_text(text, encoding='utf-8')
    with pytest.raises(ValueError):
        read_annotations(path, {'h001': public[0]})


def test_pending_human_reference_issue_can_remain_unforced(tmp_path):
    public = [{'blind_id': 'h001', 'question': 'Which Paris?', 'gold_answers': ['Paris'], 'response': 'Paris, Texas'}]
    text = csv_text(public)
    rows = list(csv.DictReader(io.StringIO(text.lstrip('\ufeff'))))
    rows[0].update(reviewer='human_A', needs_adjudication='true', note='reference identity ambiguous')
    path = tmp_path / 'pending.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert read_annotations(path, {'h001': public[0]})['h001']['needs_adjudication']
    rows[0]['gold_answers'] = '["Paris, Texas"]'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match='metadata changed'):
        read_annotations(path, {'h001': public[0]})
