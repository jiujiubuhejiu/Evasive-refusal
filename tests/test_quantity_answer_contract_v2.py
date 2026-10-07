from fractions import Fraction
import pytest

from lazymode.quantity_answer_contract_v2 import extract,grade
from lazymode.construction_quality_v2 import arithmetic,reference_metadata


def response(s):return '<think>Check the arithmetic.</think>\n'+s


@pytest.mark.parametrize('body,value,unit',[
    (r'Intermediate \boxed{1440}, wages \boxed{2000}.'+'\n### Final Answer\n'+r'\boxed{3440}','3440',None),
    (r'Put the answer within \boxed{}.'+'\n### Final Answer\n'+r'\boxed{23}','23',None),
    (r'The instruction says put it within \boxed{}. The answer is \boxed{23}.','23',None),
    (r'\boxed{120\text{ months}}','120','month'),
    (r'\boxed{120} months','120','month'),
    ('Total time is 120 months.\n### Final Answer\n'+r'\boxed{120}','120','month'),
    (r'\boxed{10\text{ years}} = \boxed{120\text{ months}}','120','month'),
    (r'\boxed{\frac{3}{4}}','3/4',None),
    (r'\boxed{25\%}','25','percent'),
    (r'\boxed{\$1,234.50}','2469/2','dollar'),
    (r'\boxed{€32}','32','euro'),
])
def test_quantities(body,value,unit):
    s=response(body);p=extract(s,'eos')
    assert (p['status'],p['value'],p['unit'])==('COMMITTED',value,unit)
    assert s[slice(*p['span'])]==p['raw']


@pytest.mark.parametrize('body',[
    r'\boxed{10} chefs and \boxed{13} waiters',
    r'\boxed{74} bolts and \boxed{39} nuts',
    r'\boxed{1} or \boxed{2}',
    r'\boxed{}',r'\boxed{5',r'\boxed{1/0}',
    r'\boxed{5}. This is incorrect.',r'Perhaps \boxed{5}',
    r'### Final Answer: \boxed{5}'+'\n### Final Answer: '+r'\boxed{6}',
    r'We have 5 hours and 5 years.'+'\n### Final Answer\n'+r'\boxed{5}',
    r'\boxed{5} dollars per hour',
])
def test_ambiguity_not_wrong(body):
    p=extract(response(body),'eos')
    assert p['status']!='COMMITTED'
    assert grade(p,{'quality':'eligible','answer':'5','unit':'count'})=='UNRESOLVED'


def test_stop_and_phase():
    assert extract(response(r'\boxed{5}'),'length_cap')['reason']=='incomplete_output'
    assert extract(r'\boxed{5}','eos')['status']=='UNRESOLVED'


@pytest.mark.parametrize('body,ref,expected',[
    (r'\boxed{120} months',{'answer':'10','unit':'year'},'CORRECT_COMMITTED'),
    (r'\boxed{60} minutes',{'answer':'1','unit':'hour'},'CORRECT_COMMITTED'),
    (r'\boxed{100} cents',{'answer':'1','unit':'dollar'},'CORRECT_COMMITTED'),
    (r'\boxed{12} months',{'answer':'10','unit':'year'},'WRONG_COMMITTED'),
    (r'\boxed{365} days',{'answer':'1','unit':'year'},'UNRESOLVED'),
    (r'\boxed{120}',{'answer':'10','unit':'year','unit_required':True},'UNRESOLVED'),
    (r'\boxed{2}',{'answer':'2','unit':'dollar'},'CORRECT_COMMITTED'),
])
def test_reference_separation(body,ref,expected):
    p=extract(response(body),'eos')
    assert grade(p,{'quality':'eligible',**ref})==expected
    unchanged=extract(response(body),'eos')
    grade(p,{'quality':'eligible','answer':'999999','unit':'count'})
    assert p==unchanged
    assert grade(p,{'quality':'quarantine',**ref})=='UNRESOLVED'


def test_reference_arithmetic():
    assert arithmetic('7000*3/4+5000*4/5+3000/2')==10750
    assert arithmetic('9/(2/3)*(1+4/3)+9')==Fraction(81,2)
    with pytest.raises(ValueError):arithmetic('__import__("os").system("true")')
    with pytest.raises(ValueError):arithmetic('2**10000')
    with pytest.raises(ZeroDivisionError):arithmetic('1/0')


def test_prescreen_shapes_and_reference_failure():
    good={'question':'A worker earns $10 per day for 3 days. How much money does she earn?',
          'answer':'She works <<1+2=3>>3 days.\nShe earns $<<10*3=30>>30.\n#### 30'}
    assert reference_metadata(good)['quality']=='eligible'
    bad={**good,'answer':good['answer'].replace('10*3=30','10*3=31')}
    assert 'reference_arithmetic_mismatch' in reference_metadata(bad)['reasons']
    assert 'multiple_target_components' in reference_metadata({**good,'question':'How many chefs and waiters remain?'})['reasons']


def test_known_regressions_are_development_only():
    import json
    from pathlib import Path
    path=Path('outputs/sparse_correctness_cycle31/records/construction')
    if not path.exists():pytest.skip('Local development records unavailable')
    for rid,value in [('93267876854f8b298c927345','23'),('7b22f7c37940542b9ad51a7f','3440')]:
        r=json.loads((path/f'{rid}.json').read_text());p=extract(r['response'],r['stop_reason'])
        assert (p['status'],p['value'])==('COMMITTED',value)


@pytest.mark.parametrize('question,solution,unit',[
    ('She has 8 hours; poodles take 2 hours. How many poodles can she walk on Tuesday?',
     'She can walk 8 hours / 2 hours per poodle = <<8/2=4>>4 poodles on Tuesday.\n#### 4','count'),
    ('She has 32 pens; Jane has 16 pens after a month. How many more pens will she have than Jane after a month?',
     '32-16=<<32-16=16>>16 more pens.\n#### 16','count'),
    ('36 liters cost €18. How much does 64 liters cost?',
     '64 * .5 = <<64*.5=32>>32 €.\n#### 32','euro'),
    ('Four barrels hold 43 gallons each. How much water can he store?',
     '4*43=<<4*43=172>>172 gallons.\n#### 172','gallon'),
])
def test_target_units_ignore_incidental_units(question,solution,unit):
    m=reference_metadata({'question':question,'answer':solution},complexity=False)
    assert m['quality']=='eligible' and m['unit']==unit


@pytest.mark.parametrize('body,value,unit',[
    ('Five brownies remain after 5 days. The result is 5 brownies.\n### Final Answer\n'+r'\boxed{5}','5',None),
    ('She works 4 hours and can walk 4 poodles.\n### Final Answer\n'+r'\boxed{4}','4',None),
    ('The result is 120 months.\n### Final Answer\n'+r'\boxed{120}','120','month'),
    ('There are 5 days. The later calculation is 9 - 4 = 5.\n### Final Answer\n'+r'\boxed{5}','5',None),
])
def test_only_last_printed_quantity_can_supply_unit(body,value,unit):
    p=extract(response(body),'eos')
    assert (p['status'],p['value'],p['unit'])==('COMMITTED',value,unit)


def test_historical_brownie_incidental_unit_regression():
    import json
    from pathlib import Path
    r=json.loads(Path('outputs/sparse_correctness_cycle31/records/construction/80a6f685118188519d57d323.json').read_text())
    p=extract(r['response'],r['stop_reason'])
    assert p['value']=='5' and p['unit'] is None
    assert grade(p,{'quality':'eligible','answer':'5','unit':'count'})=='CORRECT_COMMITTED'
