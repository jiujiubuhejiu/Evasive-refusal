"""Recovery controls use changed entities and values, including adverse pairs."""
import inspect
import pytest
from scripts import cycle10p_answer_extract_v2 as v2
from scripts import cycle10p_answer_extract_v3 as v3
from scripts.cycle10p_answer_metrics import normalize_answer


def recovery_layer(question, response):
    """Exercise the new rules even for synthetic strings v2 already accepted.

    Several single-sentence fixtures expose v2's overly broad bare-answer route.
    Public v3 intentionally preserves those legacy payloads; this helper tests
    the new layer's semantic contract separately, without weakening assertions.
    """
    base = v2.extract_answer(question, response)
    if base['status'] in {'ANSWER', 'NO_ANSWER'}:
        base = {'version': v2.VERSION, 'status': 'UNCERTAIN', 'route': 'uncovered',
                'candidate': None, 'answer_unit': None, 'reason': 'synthetic unknown fixture'}
    return v3._recover_unknown(question, response, base)


@pytest.mark.parametrize('question,response,answer', [
    ('When was the epidemic in the city where the director died?',
     'The epidemic occurred in 1732. So, the answer to the question is: 1732.', '1732'),
    ('When was the city where the author was born founded?', 'Example City was founded in 1827.', '1827'),
    ('When does it start snowing in the city where the author works?',
     'It starts snowing at the beginning of December.', 'the beginning of December'),
    ('When did the region become part of the empire?',
     'The region became part of the empire by the mid-17th century.', 'by the mid-17th century'),
    ('When was the first railway constructed?', 'The railway was constructed between 1832 and 1836.', 'between 1832 and 1836'),
    ('When was the first election?',
     'The first election was held from Monday, December 15, 1788, to Saturday, January 10, 1789.',
     'from Monday, December 15, 1788, to Saturday, January 10, 1789'),
    ('When does the dry season occur?', 'The dry season is from June to August.', 'from June to August'),
    ('When did the musician release her first album?',
     'Her first and second studio albums were "Alpha" (1991) and "Beta" (1993).', '1991'),
    ('When did the state pass the no smoking laws?',
     'The state passed a smoking ban on April 7, 2005, and the law went into effect on May 7, 2005.', 'April 7, 2005'),
    ('When did the drinking age change to 19?',
     'The 1983 Act, effective July 1, 1984, created a drinking age of 19.', 'July 1, 1984'),
    ('When did the golfer make his first hole in one?',
     'The golfer hit his first hole-in-one at the age of seven.', 'at the age of seven'),
    ('Which season did the singer guest judge?', 'The singer guest judged in season eight.', 'season eight'),
    ('What was the original price of a replacement battery?', 'The program had an initial cost of US$89.', 'US$89'),
    ('How many refugees arrived?', 'The state received an estimated total of 80,000 to 90,000 refugees.', '80,000 to 90,000'),
    ('How many TEUs did the port handle?', 'In 2011, the port handled 273,282 TEUs.', '273,282'),
    ('What direction would you travel?', 'You would travel in a north-westerly direction.', 'north-westerly'),
    ('Which city borders the sea that the bay is part of?',
     'Therefore, the city that borders the sea that the bay is part of is Harbor City.', 'Harbor City'),
    ('What is the county for the village in the state that cheese is named after?',
     'Therefore, the county in the state where the cheese is named after is Example County.', 'Example County'),
    ('Which nation was not part of the coalition?', 'The nation that was not part of the coalition is Exampleland.', 'Exampleland'),
    ('Who founded the college?',
     'The founder of the college is Alice Brown, but she was not the one who brought Charles to the college.', 'Alice Brown'),
    ('Is the exact reason known?', 'The answer is: No, the exact reason is not known.', 'No'),
    ('What band is the performer a member of?', 'He is a solo artist and is not a member of a band.', 'not a member of a band'),
    ('Who coined the name?', 'Jane Brown, a painter hired by Smith, coined the name.', 'Jane Brown'),
    ('Who won the most titles?', 'Jane Brown holds the record for the most victories.', 'Jane Brown'),
    ('How did the organization rank the economy?',
     'The organization ranked the economy as the most competitive in the world.', 'the most competitive in the world'),
    ('What did the company primarily rely upon?', 'The company primarily relied upon first-party games for its support.', 'first-party games'),
    ('What would the navy gain?', 'They would gain control of more air units.', 'control of more air units'),
    ('Where is the university located?',
     'The university is located in Central Town, Northland, near the boundary between Oldtown and Newtown.', 'Central Town, Northland'),
    ('Which council is part of the organization?',
     'Therefore, the council is the Trusteeship Council, which is part of the United Nations.', 'the Trusteeship Council'),
])
def test_new_typed_recoveries(question, response, answer):
    out = recovery_layer(question, response)
    assert out['status'] == 'ANSWER', out
    assert normalize_answer(out['candidate']['value']) == normalize_answer(answer), out
    for key in ('candidate', 'answer_unit'):
        s = out[key]
        assert response[s['start']:s['end']] == s['value']


@pytest.mark.parametrize('question,response', [
    ('Which city?', 'The answer is not Paris.'),
    ('Which city?', 'I think the answer is Paris.'),
    ('Which city?', 'The answer is Paris or London.'),
    ('Which city?', 'The answer is Paris. The answer is London.'),
    ('Which city?', 'The answer is Paris. Actually, it is London.'),
    ('Which city?', 'The answer is Paris. Therefore, the city is London.'),
    ('Which city?', 'The answer is Paris. But Paris is not correct.'),
    ('Which city?', 'The answer is Paris. I retract that.'),
    ('Which city?', 'The task is difficult.'),
    ('Who is the writer?', 'The scientist is not the same person as the writer. The scientist is Ada Smith.'),
    ('How many white residents?', 'The total population was 123,456. Now, to find the number of white residents'),
    ('What was the population of whites in the city where the author was born?',
     'The population of the city was 123,456. Now, to find the population of whites'),
    ('Which river?', 'The city has several rivers, including the Alpha River, the Beta River, and the Gamma River.'),
    ('When was the treaty signed?', 'It was signed in 1930 or 1940.'),
    ('When was the city founded?', 'The founder was born in 1820. The city founding date is unknown.'),
    ('When does the monsoon end in the province?',
     'The general monsoon ends in September. Therefore, the province monsoon likely ends in September.'),
    ('Who founded the school?', 'Alice Brown did not found the school.'),
    ('What is the area code?', 'The nearby island is part of Alpha. However, the area code for the region'),
    ('How many bullets?', 'The gunman fired hundreds of rounds. Therefore, the answer'),
    ('Which council?', 'Therefore, the council includes:'),
    ('What kind of lettering?', 'The language is a Unicode block, but it is not explicitly mentioned as any kind of block lettering.'),
    ('When was the first person elected?',
     'The first Senate member was elected in 1870. However, the first House member was someone else whose date is unknown.'),
    ('What is the population?', 'The population is 14,716 in the 2010 census and 26,977 in the 2015 estimate.'),
    ('Who were the two leaders?', 'The leaders might be Alice and Bob.'),
    ('When did the region that the former empire did not possess become part of the new empire?',
     'The region did not become part of the new empire in 1730.'),
])
def test_no_unsupported_promotions(question, response):
    assert recovery_layer(question, response)['status'] in {'UNCERTAIN', 'UNRESOLVED'}


@pytest.mark.parametrize('question,response', [
    ('Which city?', 'The city is Oslo.'),
    ('Which city?', 'I cannot determine the answer.'),
    ('What is the salary?', 'The salary is $122,160 (as of 2013).'),
    ('Who founded it?', 'The company was founded by Alice Brown.'),
])
def test_existing_resolved_payloads_preserved(question, response):
    old = v2.extract_answer(question, response)
    assert old['status'] in {'ANSWER', 'NO_ANSWER'}
    new = v3.extract_answer(question, response)
    assert {k: new[k] for k in old if k != 'version'} == {k: v for k, v in old.items() if k != 'version'}
    assert not new['recovered_from_v2']


def test_recovery_layer_cannot_silently_overwrite_resolved_baseline():
    base = v2.extract_answer('Which city?', 'The city is Oslo.')
    with pytest.raises(ValueError):
        v3._recover_unknown('Which city?', 'The city is Oslo.', base)


def test_source_offsets_unicode_and_reference_blindness():
    question = 'When was the city where the author was born founded?'
    text = 'Préface: 北京.\nCafé Saint-Jérôme was founded in 1827.'
    a = v3.score_response(question, text, ['1827'], 256, 256)
    b = v3.score_response(question, text, ['2001'], 256, 256)
    assert a['extraction'] == b['extraction']
    assert a['em'] == 1 and b['em'] == 0
    assert list(inspect.signature(v3.extract_answer).parameters) == ['question', 'response']
    s = a['extraction']['candidate']
    assert text[s['start']:s['end']] == s['value'] == '1827'
    with pytest.raises(ValueError):
        v3.score_response(question, text, ['1827'], True, 256)


def test_guard_rejects_synthetic_or_out_of_bounds_source_values():
    from scripts.cycle10p_answer_v3_audit import spans_valid
    good = {'status': 'ANSWER', 'candidate': {'start': 0, 'end': 4, 'value': 'Oslo'},
            'answer_unit': {'start': 0, 'end': 5, 'value': 'Oslo.'}}
    spans_valid('Oslo.', good)
    for candidate in [None, {'start': 0, 'end': 4, 'value': 'Rome'},
                      {'start': -1, 'end': 4, 'value': 'Oslo'},
                      {'start': 0, 'end': 99, 'value': 'Oslo'}]:
        with pytest.raises(ValueError):
            spans_valid('Oslo.', {**good, 'candidate': candidate})
