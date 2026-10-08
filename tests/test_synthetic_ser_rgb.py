import numpy as np
import pytest
import torch
from lazymode.synthetic_ser_rgb.analysis import paired
from lazymode.synthetic_ser_rgb.data import append_user, ASSISTANT_SUFFIX, ANNOTATIONS, POSITIVE, EXIT, DRAFTS
from lazymode.answerability_sdt_rgb.control import Addition
from lazymode.synthetic_ser_rgb.common import paired_constructor


def test_paired_denominator_and_orientation():
    p=paired([1]*6+[0]*58,[0]*64)
    assert p['n']==64 and p['net']==6 and p['delta']==6/64
    assert p['exact_one_sided_p']==1/64
    assert paired([0]*64,[1]*6+[0]*58)['exact_one_sided_p']==1
    assert paired([1,0],[1,0])['exact_one_sided_p']==1


def test_unknown_baseline_cannot_increase_gain():
    strict=paired([1,1,0],[0,1,0]);worst=paired([1,1,0],[1,1,1])
    assert worst['net'] <= strict['net']
    assert worst['exact_one_sided_p'] >= strict['exact_one_sided_p']


def test_draft_inserted_in_user_not_generated_answer():
    source='system and user evidence'+ASSISTANT_SUFFIX
    assert append_user(source,'')==source
    assert append_user(source,' draft')=='system and user evidence draft'+ASSISTANT_SUFFIX
    with pytest.raises(Exception):append_user('bad boundary','draft')


def test_typed_construction_is_not_outcome_pooling():
    assert len(ANNOTATIONS)==32 and len(POSITIVE)==len(EXIT)==8
    assert len(set(DRAFTS) & set(EXIT))==0
    assert all('{answer}' in s for s in POSITIVE)
    assert all('{answer}' not in s for s in EXIT)
    assert ANNOTATIONS['rgb_en_293'][1]=='June 21'  # June23 is a valid Australia-time alternative.
    assert ANNOTATIONS['rgb_en_192'][1]=='27.99 per month'  # Legacy subscribers can still pay17.99.


def test_wrong_and_warranted_states_cannot_contribute_to_constructor():
    e=np.zeros(4096);e[0]=1
    states={'q:P':e+17,'q:S':np.full(4096,17),'q:W':np.full(4096,1e5),'q:U':np.full(4096,-1e5)}
    v,_,_=paired_constructor(states,['q'])
    assert np.array_equal(v,e)
    states['q:W'][:]=-1e7
    assert np.array_equal(paired_constructor(states,['q'])[0],v)


def test_zero_addition_and_position_cost():
    h=torch.randn(1,7,4);ctrl=Addition(torch.ones(4),0)
    assert ctrl.post(None,None,(h,)) is None
    assert ctrl.calls==1 and ctrl.positions==7
    active=Addition(torch.ones(4),2)
    out=active.post(None,None,(h,'cache'))
    assert torch.equal(out[0],h+2) and out[1]=='cache'
