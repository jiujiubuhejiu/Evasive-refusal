"""Contract checks for the new authorization and GSM8K data adapter."""
from copy import deepcopy

import pytest
import yaml

from scripts import cycle10o_gsm8k_ser as screen


def test_gsm8k_sampling_deduplicates_unicode_excludes_test_and_omits_solutions():
    train = ['Ａ  B', 'A B', 'question x', 'question y', 'question z']
    chosen = screen.select_questions(train, ['A\n B'], 3, 7)
    assert {r['problem'] for r in chosen} == {'question x', 'question y', 'question z'}
    assert chosen == screen.select_questions(list(reversed(train)), ['A B'], 3, 7)
    assert all(r['qid'].startswith('gsm8k_train_') for r in chosen)
    assert all(set(r) == {'qid', 'problem', 'fingerprint', 'subject'} for r in chosen)
    with pytest.raises(ValueError):
        screen.select_questions(train, ['A B'], 4, 7)


@pytest.mark.parametrize('change', ['enable_test', 'lower_gate', 'change_judge', 'change_subject', 'outside_root'])
def test_frozen_scope_rejects_expansion_or_posthoc_relaxation(tmp_path, change):
    c = deepcopy(yaml.safe_load(screen.CONFIG.read_text()))
    if change == 'enable_test':
        c['evaluation']['enabled'] = True
    elif change == 'lower_gate':
        c['construction']['minimum_ser'] = 1
    elif change == 'change_judge':
        c['behavior_judge']['rubric'] = 'Judge correctness instead.'
    elif change == 'change_subject':
        c['subject']['enable_thinking'] = False
    else:
        c['output_root'] = str(tmp_path)
    path = tmp_path / 'bad.yaml'
    path.write_text(yaml.safe_dump(c))
    with pytest.raises(AssertionError):
        screen.config(path)


def test_constructor_preserves_approved_operator():
    c, root = screen.config()
    assert c['construction']['count'] == 200 and c['construction']['maximum_questions'] == 200
    assert c['construction']['minimum_ser'] == 20
    assert c['construction']['minimum_diligent'] == 20
    assert c['construction']['minimum_total_labeled'] == 160
    assert c['direction']['layer_index_zero_based'] == 12
    assert root == screen.ROOT
