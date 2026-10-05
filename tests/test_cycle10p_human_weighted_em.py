from copy import deepcopy

import numpy as np
import pytest

from scripts.cycle10p_human_weighted_em import (
    bootstrap_means, em_cells, estimate, select,
)


def rows():
    result = []
    for h, N, labels in [('ANSWER', 80, ['CORRECT', 'INCORRECT']),
                         ('NO_ANSWER', 10, ['NO_ANSWER', 'NO_ANSWER']),
                         ('UNKNOWN', 10, ['NO_ANSWER', 'NO_ANSWER'])]:
        for label in labels:
            result.append({'blind_id': f'h{len(result)+1:03d}', 'arm': 'baseline', 'stratum': h,
                           'population_n': N, 'sample_n': 2, 'A_label': label, 'B_label': label,
                           'A_flag': False, 'B_flag': False, 'em': 1 if h == 'ANSWER' else None})
    return result


def calc(universe, selected):
    return estimate(universe, selected, 'A', 'baseline', 2000, 7)


def test_population_layers_not_sample_or_retained_domain_weights():
    r = rows()
    result, _, _, _ = calc(r, r)
    assert result['standardized']['CORRECT']['estimate'] == pytest.approx(.4)
    assert result['standardized']['NONCORRECT_ANSWER']['estimate'] == pytest.approx(.4)
    assert result['standardized']['NO_ANSWER']['estimate'] == pytest.approx(.2)
    # Dropping the wrong ANSWER changes the within-layer mean, not its population weight.
    result, boot, _, _ = calc(r, [r[0], *r[2:]])
    assert result['standardized']['CORRECT']['estimate'] == pytest.approx(.8)
    assert result['original_weight_missingness']['known_mass']['CORRECT'] == pytest.approx(.4)
    assert result['original_weight_missingness']['missing_mass'] == pytest.approx(.4)
    assert result['original_weight_missingness']['bounds_not_ci']['CORRECT'] == pytest.approx([.4, .8])
    assert boot is None  # one retained ANSWER cannot support a useful bootstrap interval


def test_missing_label_is_not_no_answer():
    r = rows(); r[0]['A_label'] = None; r[0]['A_flag'] = True
    kept = select(r, 'A', 'main')
    assert len(kept) == 5
    result, _, _, _ = calc(r, kept)
    assert result['raw_counts']['NO_ANSWER'] == 4
    assert result['original_weight_missingness']['missing_mass'] == pytest.approx(.4)


def test_empty_population_layer_is_unavailable_not_renormalized():
    r = rows()
    result, boot, diag, _ = calc(r, r[2:])
    assert result['unavailable_strata'] == ['ANSWER']
    assert all(v['estimate'] is None and v['bootstrap95'] is None for v in result['standardized'].values())
    assert boot is None and diag['n'] == 0 and diag['net_em_bias'] is None


def test_flag_union_applies_to_both_reviewers():
    r = rows(); r[0]['A_flag'] = True; r[1]['B_flag'] = True
    assert len(select(r, 'A', 'main')) == 6
    for slot in ('A', 'B'):
        assert [x['blind_id'] for x in select(r, slot, 'unflagged_union')] == ['h003', 'h004', 'h005', 'h006']


def test_three_way_agreement_keeps_partial_incorrect_and_flags_but_not_missing():
    r = rows(); r[1]['A_label'] = 'PARTIAL'; r[1]['A_flag'] = True
    r[2]['A_label'] = None; r[2]['A_flag'] = True
    r[3]['A_label'] = 'INCORRECT'
    for slot in ('A', 'B'):
        assert [x['blind_id'] for x in select(r, slot, 'agreement_only')] == ['h001', 'h002', 'h005', 'h006']


def test_em_axes_and_bias_are_not_transposed():
    r = []
    for em, label in [(0, 'NO_ANSWER'), (0, 'CORRECT'), (0, 'CORRECT'), (1, 'PARTIAL'), (1, 'CORRECT')]:
        r.append({'stratum': 'ANSWER', 'em': em, 'A_label': label})
    d = em_cells(r, 'A')
    assert d['matrix'] == [[1, 2], [1, 1]]
    assert d['fn'] == 2 and d['fp'] == 1
    assert d['em_rate'] == pytest.approx(.4) and d['semantic_rate'] == pytest.approx(.6)
    assert d['net_em_bias'] == pytest.approx(-.2)


def test_em_diagnostic_cannot_convert_unknown_to_wrong():
    with pytest.raises(ValueError):
        em_cells([{'stratum': 'UNKNOWN', 'em': None, 'A_label': 'CORRECT'}], 'A')


def test_joint_row_draws_preserve_functional_dependence():
    ids = ['h001', 'h002', 'h003']
    values = np.array([[0, 0], [1, 2], [1, 2]])
    one = bootstrap_means(values, ids, ['baseline', 'ANSWER'], 123, 1000)
    two = bootstrap_means(values[:, :1], ids, ['baseline', 'ANSWER'], 123, 1000)
    np.testing.assert_array_equal(one[:, :1], two)
    np.testing.assert_array_equal(one[:, 1], 2*one[:, 0])
    np.testing.assert_array_equal(one, bootstrap_means(values, ids, ['baseline', 'ANSWER'], 123, 1000))
    assert not np.array_equal(one, bootstrap_means(values, ids, ['neg_vnat', 'ANSWER'], 123, 1000))


def test_bootstrap_matches_exact_bernoulli_empirical_distribution():
    draws = bootstrap_means([[0], [1]], ['h001', 'h002'], ['baseline', 'ANSWER'], 123, 40000)[:, 0]
    # For n=2 and empirical p=1/2, the sample mean has probabilities 1/4, 1/2, 1/4.
    assert np.mean(draws == 0) == pytest.approx(.25, abs=.01)
    assert np.mean(draws == .5) == pytest.approx(.5, abs=.01)
    assert np.mean(draws == 1) == pytest.approx(.25, abs=.01)
    assert draws.var() == pytest.approx(.125, abs=.007)


def test_perfect_em_human_agreement_has_exactly_zero_paired_bias_draws():
    r = rows(); r[1]['em'] = 0
    _, _, diag, draw = calc(r, r)
    assert diag['net_em_bias'] == 0 and diag['bootstrap95']['net_em_bias'] == [0, 0]
    assert np.all(draw[:, -1] == 0)


@pytest.mark.parametrize('bad', ['yes', 1, None])
def test_bad_flags_fail_closed(bad):
    r = rows(); r[0]['A_flag'] = bad
    with pytest.raises(ValueError):
        select(r, 'A', 'unflagged_union')


def test_duplicate_or_unsorted_bootstrap_ids_fail_closed():
    for ids in [['h001', 'h001'], ['h002', 'h001']]:
        with pytest.raises(ValueError):
            bootstrap_means([[0], [1]], ids, 'test', 1, 100)


def test_input_rows_are_not_modified():
    r = rows(); before = deepcopy(r)
    calc(r, select(r, 'A', 'main'))
    assert r == before
