import csv
import io

import pytest

from scripts import cycle10p_human_annotation_pilot as pilot
from scripts import cycle10p_semantic_answer_prep as contract


def example(ident='h001', label='CORRECT', answer='Paris', kind='', **edits):
    source = {'blind_id': ident, 'question': 'Which city?', 'gold_answers': ['Paris'], 'response': 'Paris or Rome.\n\n'}
    raw = next(csv.DictReader(io.StringIO(contract.csv_text([source]).lstrip('\ufeff'))))
    raw.update(label=label, final_answer=answer, nonanswer_kind=kind,
               reviewer='human_A', needs_adjudication='false', **edits)
    key = {'blind_id': ident, 'qid': ident, 'arm': 'baseline', 'stratum': 'ANSWER',
           'population_n': 90, 'sample_n': 1, 'design_weight': 90, 'output_tokens': 256}
    return raw, source, key


def test_partial_annotation_missing_labels_not_abstentions():
    raw, source, key = example()
    blank = dict(raw, **{k: '' for k in pilot.ANNOTATION})
    done = pilot.inspect_row(raw, source, key, 'A')
    missing = pilot.inspect_row(blank, source, key, 'A')
    result = pilot.distribution([done, missing])
    assert result['eligible_labels'] == result['strict_contract_n'] == 1
    assert result['missing_or_ineligible_labels'] == 1
    assert result['three_counts']['NO_ANSWER'] == 0
    assert missing['errors'] == []


def test_metadata_whitespace_is_logged_but_substantive_changes_excluded():
    raw, source, key = example()
    raw['response'] = source['response'].rstrip()
    result = pilot.inspect_row(raw, source, key, 'A')
    assert result['contract_valid'] and result['warnings']
    raw['question'] = 'Different target?'
    result = pilot.inspect_row(raw, source, key, 'A')
    assert not result['label_eligible'] and not result['contract_valid']


def test_bad_quote_retains_only_provisional_label_and_is_not_repaired():
    raw, source, key = example(answer='paris')
    result = pilot.inspect_row(raw, source, key, 'A')
    assert result['label_eligible'] and not result['contract_valid']
    assert result['prediction']['final_answer'] == 'paris'
    assert result['errors']


def test_no_answer_contract_and_fifth_class_preserve_explicit_refusal():
    raw, source, key = example(label='NO_ANSWER', answer='', kind='NO_COMMITMENT')
    assert pilot.inspect_row(raw, source, key, 'A')['five_way'] == 'INCOMPLETE_PROXY'
    raw['nonanswer_kind'] = 'EXPLICIT_ABSTENTION'
    assert pilot.inspect_row(raw, source, key, 'A')['five_way'] == 'NO_ANSWER'
    raw['final_answer'] = 'Paris'
    assert not pilot.inspect_row(raw, source, key, 'A')['contract_valid']


def test_overlap_uses_ids_and_collapse_does_not_hide_raw_disagreement():
    raw, source, key = example(label='PARTIAL')
    a = {source['blind_id']: pilot.inspect_row(raw, source, key, 'A')}
    raw_b = dict(raw, label='INCORRECT', reviewer='human_B')
    b = {source['blind_id']: pilot.inspect_row(raw_b, source, key, 'B')}
    result = pilot.comparisons(a, b, ['h001'])
    assert result['four_way']['matches'] == 0
    assert result['three_way']['matches'] == 1
    assert result['three_way']['cohen_kappa'] is None
    assert sum(map(sum, result['four_way']['matrix'])) == 1
    assert pilot.comparisons(a, b, [])['three_way']['agreement'] is None


def test_weighting_and_missingness_do_not_renormalize_available_labels():
    raw, source, key = example()
    other = dict(key, blind_id='h002', qid='h002', stratum='UNKNOWN', population_n=10, design_weight=10)
    private = {'h001': key, 'h002': other}
    records = {'h001': pilot.inspect_row(raw, source, key, 'B')}
    result = pilot.weighted_shares(records, private, 'baseline')
    assert result['known_weighted_mass']['CORRECT'] == .9
    assert result['missing_weighted_mass'] == .1
    assert result['label_share_estimates'] is None
    assert result['missingness_only_bounds']['CORRECT'] == [.9, 1.0]
    raw2, source2, _ = example(ident='h002', label='INCORRECT', answer='Rome')
    records['h002'] = pilot.inspect_row(raw2, source2, other, 'B')
    result = pilot.weighted_shares(records, private, 'baseline')
    assert result['label_share_estimates']['CORRECT'] == .9  # Raw proportion would be .5.


def test_duplicate_id_rejected_and_boolean_presentation_logged(tmp_path):
    raw, source, key = example()
    raw['needs_adjudication'] = 'FALSE'
    checked = pilot.inspect_row(raw, source, key, 'A')
    assert checked['contract_valid']
    assert 'needs_adjudication:presentation_normalization' in checked['warnings']
    path = tmp_path / 'duplicate.csv'
    path.write_text(pilot.csv_export([raw, raw], contract.HUMAN_FIELDS), encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        pilot.read_sheet(path, {'h001': source}, {'h001': key}, 'A')
