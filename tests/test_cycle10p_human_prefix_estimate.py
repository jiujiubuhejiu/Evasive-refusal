from fractions import Fraction
from math import comb

import pytest

from scripts.cycle10p_human_prefix_estimate import exact_count_interval, estimate_group, verify_amendment
from scripts.cycle10p_semantic_answer_prep import HUMAN_FIELDS


def probability(M, K, n, x):
    if not (0 <= x <= K and 0 <= n - x <= M - K):
        return Fraction(0)
    return Fraction(comb(K, x) * comb(M - K, n - x), comb(M, n))


def brute_interval(M, n, x, alpha):
    cut = Fraction(str(alpha)) / 2
    accepted = [K for K in range(M + 1)
                if sum(probability(M, K, n, j) for j in range(x, n + 1)) >= cut
                and sum(probability(M, K, n, j) for j in range(x + 1)) >= cut]
    return [min(accepted), max(accepted)]


@pytest.mark.parametrize('M,n', [(8, 1), (8, 2), (9, 5), (12, 3), (9, 9)])
def test_interval_matches_exact_combinatorial_tail_inversion_and_covers(M, n):
    alpha = .17
    intervals = []
    for x in range(n + 1):
        actual = exact_count_interval(M, n, x, alpha)
        assert actual == brute_interval(M, n, x, alpha)
        intervals.append(actual)
    for K in range(M + 1):
        coverage = sum(probability(M, K, n, x) for x, (lo, hi) in enumerate(intervals) if lo <= K <= hi)
        assert coverage >= 1 - Fraction(str(alpha))


def test_zero_all_success_and_census_are_handled():
    zero = exact_count_interval(100, 2, 0, .05 / 9)
    all_correct = exact_count_interval(100, 2, 2, .05 / 9)
    assert zero[0] == 0 and zero[1] > 0
    assert all_correct[1] == 100 and all_correct[0] < 100
    assert zero == [100 - all_correct[1], 100 - all_correct[0]]
    assert exact_count_interval(100, 100, 37, .05) == [37, 37]


def test_population_weights_and_primary_partial_zero():
    result = estimate_group([
        {'stratum': 'ANSWER', 'population_n': 90, 'labels': ['CORRECT', 'CORRECT']},
        {'stratum': 'UNKNOWN', 'population_n': 10, 'labels': ['PARTIAL', 'NO_ANSWER']},
    ])
    assert result['weighted_three_way_shares'] == {'CORRECT': .9, 'NONCORRECT_ANSWER': .05, 'NO_ANSWER': .05}
    assert result['estimated_correct_n'] == 90
    assert result['correct_rate_simultaneous_95_interval'][0] < .9 < result['correct_rate_simultaneous_95_interval'][1]


@pytest.mark.parametrize('args', [(10, 0, 0, .05), (10, 11, 1, .05), (10, 2, 3, .05),
                                 (10, 2, True, .05), (10, 2, 0, 0)])
def test_invalid_counts_rejected(args):
    with pytest.raises(ValueError):
        exact_count_interval(*args)


def test_no_silent_empty_stratum_or_unlabeled_imputation():
    for labels in [[], ['CORRECT', '']]:
        with pytest.raises(ValueError):
            estimate_group([{'stratum': 'ANSWER', 'population_n': 100, 'labels': labels}])


def amended_example():
    before = {i: {k: '' for k in HUMAN_FIELDS} for i in ['h098', 'h099']}
    before['h098']['label'] = 'NO_ANSWER'
    after = {i: r.copy() for i, r in before.items()}
    after['h099'].update(label='NO_ANSWER', nonanswer_kind='EXPLICIT_ABSTENTION', reviewer='1', needs_adjudication='false')
    return before, after


def test_explicit_human_amendment_is_the_only_change():
    verify_amendment(*amended_example())


@pytest.mark.parametrize('field,value', [('response', 'different input'), ('nonanswer_kind', 'NO_COMMITMENT')])
def test_unauthorized_amendment_rejected(field, value):
    before, after = amended_example()
    after['h099'][field] = value
    with pytest.raises(ValueError):
        verify_amendment(before, after)
