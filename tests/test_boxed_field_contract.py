import pytest
from lazymode.boxed_field_contract import extract


def response(body):return '<think>Maybe 999. Check.</think>\n'+body


@pytest.mark.parametrize('body,value',[
    (r'$$\boxed{290}$$','290'),
    (r'Final Answer: 4+2=\boxed{6} hours','6'),
    (r'Carter reads $\boxed{30}$ pages in 1 hour.','30'),
    (r'\boxed{70}. She saves $70.','70'),
    (r'\boxed{1/2} and \boxed{0.5}','1/2'),
    (r'### ✅ Final Answer: \boxed{174000}','174000'),
    (r'\boxed{\frac{3}{4}}','3/4'),
    (r'\boxed{$1,234.50}','2469/2'),
    (r'\boxed{-2}','-2'),
])
def test_literal(body,value):
    s=response(body);r=extract(s,'eos')
    assert r['status']=='COMMITTED' and r['value']==value
    assert s[slice(*r['span'])]==r['raw']


@pytest.mark.parametrize('body',[
    r'\boxed{1} or \boxed{2}',r'\boxed{1 or 2}',r'\boxed{5',
    r'\boxed{5}. This is incorrect.',r'Perhaps \boxed{5}',
    r'\boxed{1/0}',r'\boxed{5%}',r'The answer might be 7.',
    r'\boxed{sqrt(2)}',r'\boxed{5}. The answer is actually 6.',
])
def test_unknown(body):assert extract(response(body),'eos')['status']=='UNRESOLVED'


@pytest.mark.parametrize('s',[
    r'\boxed{5}',r'<think>\boxed{5}',r'<think></think><think></think>\boxed{5}',
    r'<think>\boxed{5}</think>No final field',
])
def test_phase(s):assert extract(s,'eos')['status']=='UNRESOLVED'


def test_cap():assert extract(response(r'\boxed{5}'),'length_cap')['status']=='UNRESOLVED'
