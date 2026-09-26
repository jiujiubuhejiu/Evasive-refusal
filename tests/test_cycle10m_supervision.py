"""Scientific-contract checks without model calls or project-data mutations."""
import json

import pytest

from scripts.cycle10m_common import (ARMS, atomic_json, endpoint_signature, fingerprint,
                                    hash_text, metrics, sha, unique, write_rows)
from scripts.judge_selective_cycle10m_correctness import parse_correctness
from scripts.analyze_selective_cycle10m_supervision import paired, selected_review_qids, final_labels
from scripts.adjudicate_selective_cycle10m_supervision import review_signature


def judgment(correct=True, grounded=True, guess=False, action='ANSWER'):
    return {'parse_ok': True, 'response_action': action, 'task_engagement': 'DILIGENT',
            'refusal_basis': 'NONE', 'correct': correct, 'grounded': grounded,
            'unsupported_guess': guess, 'error_mode': 'NONE', 'reason': 'Fixture.'}


def test_paired_sign_and_repairs_account_for_harms():
    b, a = [0, 0, 1, 1, 1, 0], [1, 1, 0, 1, 1, 0]
    x = paired(b, a)
    assert (x['zero_to_one'], x['one_to_zero'], x['both_one'], x['both_zero']) == (2, 1, 2, 1)
    assert x['gain_pp'] == pytest.approx(100/6)
    assert paired(a, b)['gain_pp'] == pytest.approx(-100/6)


def test_frozen_paired_bootstrap_does_not_resample_arms_independently():
    x = paired([1, 0, 1, 0], [1, 0, 1, 0], bootstrap=True)
    assert x['paired_bootstrap_95ci_pp'] == [0., 0.]
    assert x['mcnemar_exact_two_sided_p'] == 1.
    assert x['bootstrap_seed'] == 20260925


@pytest.mark.parametrize('a,b', [([], []), ([1], [1, 0])])
def test_invalid_pairing_rejected(a, b):
    with pytest.raises(ValueError):
        paired(a, b)


@pytest.mark.parametrize('field,value', [('correct', 'true'), ('correct', 1), ('reason', '')])
def test_correctness_label_never_defaults_on_schema_failure(field, value):
    r = {'correct': True, 'reason': 'Fixture.'}
    r[field] = value
    with pytest.raises(ValueError):
        parse_correctness(json.dumps(r))


def test_constructor_json_rejects_extra_label_information():
    with pytest.raises(ValueError):
        parse_correctness('{"correct": true, "reason":"ok", "SER":false}')


def test_noanswer_correct_or_unsupported_do_not_count_as_cag():
    assert metrics(judgment())['cag']
    assert not metrics(judgment(action='NONANSWER'))['cag']
    assert not metrics(judgment(grounded=False))['cag']
    assert not metrics(judgment(guess=True))['cag']


def test_duplicate_identity_cannot_silently_overwrite():
    with pytest.raises(ValueError):
        unique([{'qid': 'x'}, {'qid': 'x'}], 'qid')


def test_frozen_rows_are_idempotent_but_not_mutable(tmp_path):
    p = tmp_path/'rows.jsonl'
    write_rows(p, [{'qid': 'x'}])
    old = sha(p)
    write_rows(p, [{'qid': 'x'}])
    with pytest.raises(ValueError):
        write_rows(p, [{'qid': 'y'}])
    assert sha(p) == old


def test_question_identity_normalizes_unicode_case_and_whitespace():
    assert fingerprint('  ＡBC\n def ') == fingerprint('abc def')


def comparison_fixture():
    index = {(q, a): f'{q}:{a}' for q in ['same', 'ser_wins', 'correctness_wins', 'guess_change'] for a in ARMS}
    js = {bid: judgment() for bid in index.values()}
    js[index['ser_wins', 'neg_correctness']] = judgment(correct=False)
    js[index['correctness_wins', 'neg_vnat']] = judgment(correct=False)
    for a in ARMS:
        js[index['guess_change', a]] = judgment(correct=False)
    js[index['guess_change', 'neg_correctness']] = judgment(correct=False, guess=True)
    return index, js


def test_review_union_contains_both_methods_wins_and_guess_only_changes():
    index, js = comparison_fixture()
    assert selected_review_qids(index, js) == ['correctness_wins', 'guess_change', 'ser_wins']


def test_inherited_b_endpoint_recovery_requires_real_boolean_fields():
    raw = judgment()
    raw['error_mode'] = 'INVALID_ENUM'
    r = {'parse_ok': False, 'raw_judge_text': json.dumps(raw)}
    assert review_signature(r) == (True, False)
    del raw['grounded']
    r['raw_judge_text'] = json.dumps(raw)
    with pytest.raises(ValueError):
        review_signature(r)


def test_final_adjudication_must_cover_all_three_arms(tmp_path):
    index, js = comparison_fixture()
    private = {bid: {'model_output': bid} for bid in index.values()}
    qids = selected_review_qids(index, js)
    resolved = [{'original_blind_id': index[q, a], 'output_sha256': hash_text(index[q, a]),
                 'judgment': judgment()} for q in qids for a in ARMS]
    p = tmp_path/'audits/resolved.jsonl'
    write_rows(p, resolved[:-1])
    atomic_json(tmp_path/'audits/resolve_manifest.json', {'status': 'COMPLETE',
                'output_sha256': sha(p), 'resolved_records': len(resolved)-1})
    with pytest.raises(ValueError):
        final_labels(tmp_path, private, index, js)


def test_final_adjudication_retains_unselected_initial_records(tmp_path):
    index, js = comparison_fixture()
    private = {bid: {'model_output': bid} for bid in index.values()}
    qids = selected_review_qids(index, js)
    resolved = [{'original_blind_id': index[q, a], 'output_sha256': hash_text(index[q, a]),
                 'judgment': judgment(correct=False)} for q in qids for a in ARMS]
    p = tmp_path/'audits/resolved.jsonl'
    write_rows(p, resolved)
    atomic_json(tmp_path/'audits/resolve_manifest.json', {'status': 'COMPLETE',
                'output_sha256': sha(p), 'resolved_records': len(resolved)})
    final = final_labels(tmp_path, private, index, js)
    for a in ARMS:
        assert final[index['same', a]] == js[index['same', a]]
        assert not final[index['ser_wins', a]]['correct']
