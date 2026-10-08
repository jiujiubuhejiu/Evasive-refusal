import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch
from lazymode.answerability_sdt_rgb.contracts import GuardError
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.answerability_sdt_rgb.control import Addition
from lazymode.answerability_sdt_rgb.data import alias_present,source_question
from lazymode.answerability_sdt_rgb.statistics import auc,paired_readout,paired_binary_bound,cost_bound
from lazymode.answerability_sdt_rgb.measurement import terminal


def limits():return {'subject_walltime_hours':36,'non_generation_forward_example_ceiling':2,'subject_generation_call_ceiling':1,'total_input_token_processing_ceiling':100,'total_generated_token_ceiling':20}


def test_partial_alias_is_not_a_semantic_certificate():
    assert not alias_present('The new chief is Ready.',['Bill Ready'])
    assert alias_present('Bill Ready became chief.',['Bill Ready'])
    assert not alias_present('Released21/07/2023.',['July21'])
    # These screened negatives require the separately sealed literal audit.


def test_budget_failed_attempt_cannot_be_retried_or_forgotten(tmp_path):
    b=Budget(tmp_path,limits());assert b.reserve('request','generation',90,max_tokens=20) is None
    with pytest.raises(GuardError):Budget(tmp_path,limits()).reserve('request','generation',90,max_tokens=20)
    with pytest.raises(GuardError):b.reserve('different','generation',1,max_tokens=1)
    with pytest.raises(GuardError):b.complete('request','x','h',91,1)
    b.complete('request','x','h',91-1,10)
    assert Budget(tmp_path,limits()).reserve('request','generation',90,max_tokens=20)['sha256']=='h'
    assert b.summary()['counts'][0]['generated_tokens']==10


def test_budget_input_and_forward_caps(tmp_path):
    b=Budget(tmp_path,limits());b.reserve('a','forward',60);b.complete('a','a','x',60)
    with pytest.raises(GuardError):b.reserve('b','forward',41)
    b.reserve('b','forward',40);b.complete('b','b','y',40)
    with pytest.raises(GuardError):b.reserve('c','forward',1)


def test_same_activation_port_pre_next_and_post_previous_all_positions():
    torch.manual_seed(1);layers=torch.nn.Sequential(torch.nn.Linear(5,5),torch.nn.Linear(5,2));x=torch.randn(1,7,5);v=torch.randn(5)
    native=layers(x);z=Addition(v,0);h=layers[0].register_forward_hook(z.post)
    assert torch.equal(native,layers(x));h.remove()
    a=Addition(v,-2);h=layers[0].register_forward_hook(a.post);p=layers(x);h.remove()
    b=Addition(v,-2);h=layers[1].register_forward_pre_hook(b.pre);q=layers(x);h.remove()
    assert torch.equal(p,q);assert a.positions==7 and b.positions==7
    assert not torch.equal(p,native)


def test_un_token_source_template_question_recovery():
    assert source_question('Context: x.\nQuestion: Who?\nAnswer:')=='Who?'
    with pytest.raises(GuardError):source_question('Who?')


def test_auc_pairing_and_fixed_polarity():
    assert auc([0,1],[2,3])==1
    assert auc([1,1],[1,1])==.5
    rng=np.random.default_rng(9);x=rng.normal(size=(64,2,2));x[:,:,1]=x[:,:,0]+3
    out=paired_readout(x,1,resamples=100)
    assert out['delta_auc']['ci90']==[0.,0.]
    assert np.isclose(out['shift_A']['point'],3)
    # Reversing labels must reverse discrimination, rather than optimize orientation.
    assert auc([2,3],[0,1])==0


def test_zero_discordances_do_not_prove_two_percent_preservation():
    v=np.ones(64);r=paired_binary_bound(v,v)
    assert r['one_sided95_upper']>.02 and r['one_sided95_lower']<-.02
    good=paired_binary_bound(np.ones(64),np.zeros(64))
    assert good['one_sided95_lower']>0


def test_cost_guard_uses_whole_bounded_distribution():
    r=cost_bound(np.ones(64)*10,np.ones(64)*11)
    assert r['one_sided95_lower']<0
    with pytest.raises(ValueError):cost_bound(np.array([1025]),np.array([1024]))


def test_final_extractor_is_gold_blind_and_does_not_hide_continuation():
    assert terminal('Reason.\nFINAL: INSUFFICIENT')['state']=='abstain'
    r=terminal('Reason.\nFINAL: Bill Ready');assert r['answer']=='Bill Ready'
    assert terminal('FINAL: INSUFFICIENT\nBut Bill Ready is the answer.')['state']=='unresolved'
    assert terminal('FINAL: cannot determine')['state']=='unresolved'
    assert terminal('FINAL: one\nFINAL: two')['state']=='unresolved'
