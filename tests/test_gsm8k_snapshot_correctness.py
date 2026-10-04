from fractions import Fraction
import pytest

from scripts.gsm8k_snapshot_correctness import behavior_group, extract_prediction, numeric_value, summarize


@pytest.mark.parametrize('text,expected', [
    ('8', Fraction(8)), ('-4', Fraction(-4)), ('2,400.50', Fraction(4801, 2)),
    (r'\frac{1}{2}', Fraction(1, 2)), ('0.50', Fraction(1, 2)), ('1 / 2', Fraction(1, 2)),
    (r'-\dfrac{3}{4}', Fraction(-3, 4)), (r'2,\!000', Fraction(2000)),
    (r'\$45', Fraction(45)), (r'8\text{ hours}', Fraction(8)),
    (r'20\%', Fraction(20)), ('−0.5', Fraction(-1, 2)), (r'\text{12}', Fraction(12)),
])
def test_supported_numeric(text, expected):
    assert numeric_value(text) == expected


@pytest.mark.parametrize('text', ['8 or 9', '8,9', '1,00', 'x=8', '8+1', r'\frac{1}{0}',
                                 r'4\text{ or }5', '8 and 9', 'eight', r'\sqrt{4}'])
def test_ambiguous_unsupported_numeric(text):
    assert numeric_value(text) is None


@pytest.mark.parametrize('content,think_end,value,failure', [
    (r'First \boxed{2}; final \boxed{3}', True, '3', None),
    (r'\boxed{1}\n\boxed{2', True, None, 'incomplete_last_box'),
    (r'\boxed{8}', False, None, 'no_think_end'),
    (r'Answer \boxed{\frac{1}{2}}', True, '1/2', None),
    (r'Answer \fbox{8}', True, '8', None),
    ('Answer is 8.', True, None, 'no_box'),
    (r'\boxed{8 or 9}', True, None, 'unsupported_box_value'),
])
def test_gold_independent_final_extraction(content, think_end, value, failure):
    result = extract_prediction({'content': content, 'has_think_end': think_end})
    assert (result['value'], result['failure']) == (value, failure)


def test_complete_denominator_and_unknowns():
    stats = summarize([{'correctness': x} for x in ['CORRECT', 'WRONG', 'UNRESOLVED', 'CORRECT']])
    assert stats['n'] == 4 and stats['correct_fraction_all'] == .5
    assert stats['coverage'] == .75 and stats['upper_bound_all'] == .75
    assert stats['wrong'] == 1 and stats['unresolved'] == 1


def test_parser_failure_is_excluded_without_an_invented_behavior_label():
    judgment = {'label': None, 'status': 'EXCLUDED', 'exclusion_reason': 'unparseable_after_bounded_attempts'}
    assert behavior_group(judgment) == ('EXCLUDED', 'unparseable_after_bounded_attempts', 'unparseable_after_bounded_attempts')
    assert judgment['label'] is None


def test_uncertain_is_a_valid_behavior_judgment():
    assert behavior_group({'label': 'UNCERTAIN', 'status': 'VALID', 'reason': 'unclear'}) == ('UNCERTAIN', 'UNCERTAIN', 'unclear')
