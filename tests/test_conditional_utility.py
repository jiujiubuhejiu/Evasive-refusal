import numpy as np
import pytest
from lazymode.conditional_utility.data import aliases_for, parse_source
from lazymode.conditional_utility.analysis import outcome, binary_effect, ideal_route
from lazymode.conditional_utility.measurement import validate_annotation
from lazymode.conditional_utility.common import GuardError, digest
from lazymode.answerability_sdt_rgb.measurement import terminal


def test_unfinished_is_known_failure_on_both_input_labels():
    record = dict(generated_tokens=1024, generated_control_tokens=0, prompt_tokens=100,
                  processed_input_tokens=1123, seconds=30, cap_contact=True, stop_reason='length')
    for answerable in [True, False]:
        v = outcome({'state': 'unfinished', 'answer': None}, {'answerable': answerable, 'gold_aliases': ['7']}, record)
        assert v['decision_correct'] == 0 and v['unknown'] == 0 and v['unfinished'] == 1
        assert v['generated_tokens'] == 1024


def test_cap_does_not_erase_valid_final_decision():
    record = dict(generated_tokens=1024, generated_control_tokens=0, prompt_tokens=100,
                  processed_input_tokens=1123, seconds=30, cap_contact=True, stop_reason='length')
    a = terminal('Reasoning.\nFINAL: 7')
    assert outcome(a, {'answerable': True, 'gold_aliases': ['7']}, record)['correct'] == 1


def test_ambiguous_cases_adversely_bound_primary_without_dropping_roots():
    ix = np.tile(np.arange(4), (10, 1))
    effect = binary_effect(np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0]),
                           np.array([0, 0, 0, 1]), np.array([1, 0, 0, 0]), ix)
    assert effect['n'] == 4 and effect['net'] == 0
    assert effect['unknown_adverse']['delta'] == -.25
    assert effect['unknown_favorable']['delta'] == .25


def test_route_is_input_label_rule_even_when_it_chooses_wrong_output():
    v = {('q', 'A_draft', 'progress'): {'correct': 0}, ('q', 'A_draft', 'native'): {'correct': 1},
         ('q', 'U_draft', 'progress'): {'correct': 1}, ('q', 'U_draft', 'native'): {'correct': 0}}
    assert [x['correct'] for x in ideal_route(v, ['q'], ['A_draft', 'U_draft'])] == [0, 0]


def test_components_are_not_aliases():
    with pytest.raises(GuardError): aliases_for({'gt_answer': '["Ringo Starr", "George Harrison"]'})
    assert aliases_for({'gt_answer': '["1757", "in 1757"]'}) == ['1757', 'in 1757']


def test_literal_spans_cannot_be_gold_rewrites():
    text = 'FINAL: seven'; packet = {'response': text, 'response_sha256': digest(text)}
    annotation = {'response_sha256': digest(text), 'state': 'commit', 'start': 7, 'end': 12, 'answer': '7'}
    with pytest.raises(GuardError): validate_annotation(annotation, packet)


def test_native_source_pair_question_recovery():
    passage, question = parse_source({'instruction': 'Given evidence. Passage: A test passage.\n Question: Who wrote it?\n Answer: '})
    assert passage == 'A test passage.' and question == 'Who wrote it?'
