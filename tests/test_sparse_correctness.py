import copy
import numpy as np
import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM
from lazymode.sparse_correctness import (
    construct,random_control,SparseHooks,Decoder,paired_estimate,token_ratio,
    stage_requests,budget_reservation,finish_charge,
)
from lazymode.evidence_steering.contracts import GuardError,write,write_rows,read


def test_polarity_and_tie_order():
    pos=np.array([[[2.,-3.,4.,1.]],[[2.,-1.,4.,1.]]])
    neg=np.array([[[-2.,1.,2.,-3.]], [[-2.,3.,2.,-3.]]])
    v,report=construct(pos,neg,2)
    assert report['selected_flat_indices']==[0,1]
    np.testing.assert_array_equal(v,[[4.,-4.,0.,0.]])
    with pytest.raises(GuardError):construct(pos,neg,4)


def test_random_layer_geometry():
    v=np.zeros((4,30));v[1,[2,5]]=[3,-4];v[3,8]=2
    for seed in [3101,3102,3103]:
        r=random_control(v,seed)
        np.testing.assert_array_equal(np.count_nonzero(r,axis=1),np.count_nonzero(v,axis=1))
        np.testing.assert_allclose(np.linalg.norm(r,axis=1),np.linalg.norm(v,axis=1))
        np.testing.assert_array_equal(r,random_control(v,seed))


def tiny_model():
    torch.manual_seed(3)
    cfg=Qwen3Config(vocab_size=64,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
        num_attention_heads=2,num_key_value_heads=1,head_dim=8,max_position_embeddings=256,
        bos_token_id=1,eos_token_id=2,attention_dropout=0.)
    cfg._attn_implementation='sdpa'
    return Qwen3ForCausalLM(cfg).eval()


def test_hook_exact_coordinate_no_input_mutation():
    model=tiny_model();h=SparseHooks(model,[2,3]);x=torch.randn(1,1,32);before=x.clone()
    v=torch.zeros((2,32));v[0,7]=.25
    h.reset(True,v);f=h.hook(0)
    for pos,thinking,active in [(0,True,False),(1,True,False),(2,True,True),(3,False,False),(4,True,False)]:
        h.position=pos;h.thinking=thinking;out=f(None,(x,))
        if active:
            np.testing.assert_allclose((out[0]-x)[0,0].numpy(),v[0].numpy(),atol=1e-7)
        else:assert out is None
    torch.testing.assert_close(x,before);assert h.count==1 and h.updates==[2]
    h.close()


class Tok:
    def decode(self,ids,skip_special_tokens=True):return ' '.join(map(str,ids))


def test_tiny_cached_same_prefix_and_replay():
    c={'window':[2,3],'generation':{'temperature':.6,'top_k':20,'top_p':.95},
       'model':{'max_new_tokens':8,'context_limit':128,'answer_tokens':10},
       'thinking':{'open_id':7,'close_id':61,'eos_ids':[63]}}
    d=Decoder(tiny_model(),Tok(),c,lambda:None)
    # Force first draw to a trained-phase stand-in without changing paired RNG.
    # Production does not force any token; use a large fixed output bias here.
    original=d.forward
    def forward(ids,cache=None):
        logits,cache=original(ids,cache)
        if len(ids)>1:logits[:]=-100;logits[7]=100
        return logits,cache
    d.forward=forward
    a,_=d.generate([1,2],42,collect=True)
    b,_=d.generate([1,2],42,collect=True)
    assert a['response_ids']==b['response_ids'] and a['collected_states']==2
    v=torch.ones((2,32))*.3
    t,_=d.generate([1,2],42,vector=v)
    assert t['response_ids'][:2]==a['response_ids'][:2]
    assert t['updates']==[2,3]
    d.hooks.close()


def test_clustered_stats_and_full_cost():
    c={'bootstrap_seed':2,'bootstrap_resamples':200}
    a=np.array([[1.,1.],[0.,0.]]);b=np.ones((2,2))
    assert paired_estimate(a,b,c)['estimate']==.5
    assert token_ratio(np.ones((2,2))*100,np.array([[100,100],[50,50]]),c)['estimate']==.75


def test_request_roles_seeds_and_replay_bound(tmp_path):
    c={'namespace':'test','samples':{'validation':2},'gpus':[1,2,3,4,5,6]}
    data=[{'root_id':str(i),'prompt_sha256':str(i)} for i in range(8)]
    write_rows(tmp_path/'data/validation.inputs.jsonl',data)
    write_rows(tmp_path/'data/validation.references.jsonl',[{'root_id':str(i),'reference':{'answer':'1'}} for i in range(8)])
    native=stage_requests(c,tmp_path,'native');treated=stage_requests(c,tmp_path,'validation')
    replay=stage_requests(c,tmp_path,'replay')
    assert len(native)==16 and len(treated)==80 and len(replay)==8
    keyed={(r['root_id'],r['sample']):r for r in native}
    for r in treated+replay:
        n=keyed[r['root_id'],r['sample']]
        assert (r['seed'],r['shard'])==(n['seed'],n['shard'])


def test_budget_reserves_before_start_and_no_retry(tmp_path):
    import time
    c={'max_requests':2,'max_generated_tokens':100,'max_seconds':1000}
    write(tmp_path/'runtime/budget.json',{'requests':0,'tokens':0,'reserved':0,
        'subject_seconds':0,'stage_start':time.time()})
    r={'stage':'qualification','request_id':'a'}
    budget_reservation(tmp_path,c,r,60)
    with pytest.raises(GuardError):budget_reservation(tmp_path,c,{**r,'request_id':'b'},60)
    finish_charge(tmp_path,60,20)
    assert read(tmp_path/'runtime/budget.json')['tokens']==20
    with pytest.raises(GuardError):budget_reservation(tmp_path,c,r,60)
    budget_reservation(tmp_path,c,{**r,'request_id':'b'},60)
