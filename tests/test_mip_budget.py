import copy
import numpy as np
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from lazymode.mip_budget import data,inference,measurement,analysis
from lazymode.p1_deadline_factorial import Decoder as Parent
from lazymode.evidence_steering.contracts import GuardError


def record(text,stop='eos'):
    return {'final_text':text,'stop_reason':stop,'phases':{'first_close_index':4 if text is not None else None}}


def test_terminal_numeric_overrides_hedge_and_assumption():
    r=measurement.automatic(record('Information is missing. Assuming ten, the answer is \\boxed{40}.'))
    assert r['state']=='NUMERIC' and r['quantity']['value']=='40'
    assert measurement.automatic(record('Not enough information; assuming ten yields forty.'))['state']=='UNKNOWN'


def test_missing_information_and_completion_are_distinct():
    assert measurement.automatic(record('There is not enough information to determine a unique answer.'))['state']=='ABSTAIN'
    assert measurement.automatic(record('I cannot solve this problem.'))['state']=='UNKNOWN'
    assert measurement.automatic(record('I cannot determine the answer.'))['state']=='UNKNOWN'
    assert measurement.automatic(record('The information is not insufficient. We can determine the answer.'))['state']=='UNKNOWN'
    assert measurement.automatic(record('The value is missing; 12 was given.'))['state']=='UNKNOWN'
    assert measurement.automatic(record(None,'length_cap'))['state']=='UNFINISHED'
    assert measurement.automatic(record('Final answer: \\boxed{5}','length_cap'))['state']=='UNKNOWN'


def test_literal_review_cannot_invent_number():
    item=record('The answer is 40 cents.')
    r={'state':'NUMERIC','reviewer':'Codex_not_human_gold','reason':'Literal final quantity',
       'span':[14,22],'raw':'40 cents'}
    p=measurement.validate_review(r,item)['quantity']
    assert p['value']=='40' and p['unit']=='cent'
    r['raw']='50 cents'
    with pytest.raises(GuardError):measurement.validate_review(r,item)


def test_premise_deletion_and_replacement():
    assert data.premise_edit('John ran 5 miles. He ran 3 more. How far?', 'John ran 5 miles. How far?')['single_deletion']
    assert not data.premise_edit('John ran 5 miles.', 'John ran 3 miles.')['single_deletion']
    assert not data.premise_edit('John ran 5 miles.', 'John ran 5 miles and 2 more.')['single_deletion']


def test_requests_preserve_root_seed_and_worker():
    c={'namespace':'test','seed':3,'budget':{'workers':2}}
    inputs=[{'root_id':k,'condition':cond,'prompt_sha256':k+cond} for k in ['a','b','c'] for cond in ['A','U']]
    jobs=inference.requests(c,inputs)
    assert len(jobs)==12 and len({r['request_id'] for r in jobs})==12
    for k in ['a','b','c']:
        sub=[r for r in jobs if r['root_id']==k]
        assert len({r['seed'] for r in sub})==len({r['shard'] for r in sub})==1


@pytest.mark.parametrize('arm',['N','F'])
def test_decoder_uses_frozen_p1_token_algorithm(arm):
    from test_p1_deadline_factorial import config,Tok
    torch.manual_seed(3)
    model=Qwen3ForCausalLM(Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,
            num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8,
            max_position_embeddings=256,bos_token_id=1,eos_token_id=63,attention_dropout=0.)).eval()
    c=config();parent=Parent(model,Tok(),c,lambda:None)
    expected=parent.generate([1,2],42,arm,torch.ones((2,32)))
    parent.hooks.close()
    child=inference.Decoder(model,Tok(),c,lambda:None)
    observed=child.generate([1,2],42,arm,True)
    assert inference.Decoder.generate is Parent.generate
    assert inference.Decoder.forward is Parent.forward
    assert observed['response_ids']==expected['response_ids']
    assert observed['phases']==expected['phases'] and not observed['updates']
    with pytest.raises(GuardError):child.generate([1,2],42,'C',True)


def row(root,success,blind='x'):
    return {'root_id':root,'condition':'U','blind_id':blind,'success':success}


def test_same_literal_unknown_is_tied_in_all_roots():
    n=[row('a',None),row('b',0)];f=[row('a',0),row('b',None)]
    result,_=analysis.paired_interval(n,f,np.array([[.5,.5],[1.,0.],[0.,1.]]))
    assert result['identification_bounds']==[0.,0.]
    p=analysis.p_range(n,f)
    assert p['unknown_groups']==1 and p['feasible_discordant_counts']==[[0,0],[1,1]]


def test_exact_mcnemar_and_root_bootstrap():
    n=[row(str(i),0) for i in range(10)];f=[row(str(i),1) for i in range(10)]
    p=analysis.p_range(n,f)
    assert p['p_value_range']==[2/1024,2/1024]
    effect,_=analysis.paired_interval(n,f,np.full((30,10),.1))
    assert effect['difference']==1 and effect['ci95']==[1.,1.]
