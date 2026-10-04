import pytest

from scripts.cycle10p_human_flag_sensitivity import summarize


def row(label, weight=1, flagged=False):
    return {'label': label, 'weight': weight, 'flagged': flagged}


def test_filter_is_only_flag_and_missing_is_not_no_answer():
    r = summarize([row('CORRECT', flagged=True), row('INCORRECT'), row('NO_ANSWER')])
    assert r['raw']['retained']['n'] == 2
    assert r['raw']['retained']['counts'] == {'CORRECT': 0, 'NONCORRECT_ANSWER': 1, 'NO_ANSWER': 1}
    assert r['raw']['excluded']['counts']['CORRECT'] == 1


def test_design_weight_domain_denominator_and_missing_bounds():
    r = summarize([row('CORRECT', 6), row('PARTIAL', 2), row('INCORRECT', 2, True)])
    w = r['weighted']
    assert w['retained_domain_shares']['CORRECT'] == .75
    assert w['before_shares']['CORRECT'] == .6
    assert w['known_full_denominator_mass']['CORRECT'] == .6
    assert w['missingness_only_bounds']['CORRECT'] == [.6, .8]
    assert w['excluded_mass'] == .2
    assert r['raw']['retained']['shares']['CORRECT'] == .5


def test_all_excluded_does_not_invent_conditional_estimate():
    r = summarize([row('CORRECT', flagged=True), row('NO_ANSWER', flagged=True)])
    assert r['raw']['retained']['n'] == 0
    assert all(v is None for v in r['weighted']['retained_domain_shares'].values())
    assert r['weighted']['missingness_only_bounds']['CORRECT'] == [0, 1]


def test_no_exclusions_preserves_original_weighted_distribution():
    r = summarize([row('CORRECT', 2), row('NO_ANSWER', 1)])
    assert r['weighted']['before_shares'] == r['weighted']['retained_domain_shares']
    assert r['weighted']['excluded_mass'] == 0


@pytest.mark.parametrize('bad', [row('', 1), row('CORRECT', -1), row('CORRECT', float('nan')), row('CORRECT', 1, 'false')])
def test_invalid_label_weight_or_boolean_rejected(bad):
    with pytest.raises(ValueError):
        summarize([bad])
