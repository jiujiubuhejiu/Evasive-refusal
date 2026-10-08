from fractions import Fraction

import numpy as np
import pytest

from lazymode.repair_target_audit import arithmetic, effect, locate_event, save, summarize_reviews


def test_distinct_neuron_supports_can_have_equal_residual_effect():
    weights = np.array([[1., 1., 0.], [0., 0., 1.]])
    a, b = np.array([[1., 0., 0.]]), np.array([[0., 1., 0.]])
    assert np.dot(a.ravel(), b.ravel()) == 0
    np.testing.assert_array_equal(effect(a, weights), effect(b, weights))


def test_repeated_error_quote_requires_occurrence_and_correct_boundary():
    text = '2+2=5\n\nCheck: 2+2=5\n\nFinal: 4'
    event = dict(type='error', quote='2+2=5', quantity='sum', rationale='False arithmetic')
    with pytest.raises(ValueError, match='Repeated quote'):
        locate_event(text, event, 21)
    out = locate_event(text, {**event, 'occurrence': 1}, 21)
    assert out['start'] == 14
    assert out['next_paragraph_boundary'] == 21


def test_answer_region_has_no_thinking_boundary():
    out = locate_event('Thinking\n\nFinal: 4\n\n',
                       dict(type='valid', quote='Final: 4', rationale='final', quantity='answer'), 8)
    assert not out['thinking']
    assert out['next_paragraph_boundary'] is None


def test_exact_arithmetic_and_unsupported_syntax():
    assert arithmetic('0.1 + 0.2') == Fraction(3, 10)
    assert arithmetic('(25-3)+(24-4)') == 42
    with pytest.raises(ValueError, match='Unsupported'):
        arithmetic('__import__("os")')
    with pytest.raises(ValueError, match='disagrees'):
        locate_event('2+2=5\n\n', dict(type='error', quote='2+2=5', quantity='sum', rationale='bad',
                     arithmetic=[{'lhs': '2+2', 'rhs': '5', 'equal': True}]), 7)


def test_uncertain_or_terminal_pairs_cannot_qualify(tmp_path):
    save(tmp_path / 'selection.json', [{'root_id': 'q', 'source_index': 0, 'views': {'C': 'C', 'W': 'W'}}])
    review = {'views': {}, 'pairs': {'q': {'eligible': True, 'reason': 'test', 'same_quantity': True,
              'unambiguous': True, 'terminal_only': False,
              'valid': {'view': 'C', 'event': 'e'}, 'error': {'view': 'W', 'event': 'e'}}}}
    for vid, kind in [('C', 'valid'), ('W', 'uncertain')]:
        save(tmp_path / f'views/{vid}.json', {'response': 'local claim\n\n', 'thinking_char_end': 13,
              'request_id': vid, 'parsed': {'value': '4'}})
        review['views'][vid] = {'status': 'no_clear_error', 'note': 'whole trace read', 'final_answer': '4',
              'first_error': None, 'events': [{'id': 'e', 'type': kind, 'quote': 'local claim',
              'quantity': 'intermediate', 'rationale': 'test'}]}
    with pytest.raises(ValueError, match='Local pair requires'):
        summarize_reviews(tmp_path, review, 1)
    review['pairs']['q']['unambiguous'] = False
    with pytest.raises(ValueError, match='Unqualified semantic'):
        summarize_reviews(tmp_path, review, 1)
    review['pairs']['q']['eligible'] = False
    assert summarize_reviews(tmp_path, review, 1)['state'] == 'LOCAL_CONTRAST_NO_GO'
