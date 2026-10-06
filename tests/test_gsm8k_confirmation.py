import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from lazymode import gsm8k_confirmation as run
from lazymode.evidence_steering.contracts import GuardError, digest, read, sha, write
from lazymode.evidence_steering.runtime import ResidualController, save_npz


@pytest.fixture
def config():
    return {"namespace":"synthetic","seed":17,"replication_questions":4,"test_questions":3,
        "replication_samples":8,"random_seeds":[3101,3102,3103,3104,3105],"sample_seeds":[9101,9102],
        "alpha":1.,"split_repetitions":16,"permutations":64,"within_family_repetitions":12,
        "stability_reference":.25,"minimum_candidate_cosine":.25,"minimum_label_coverage":.9,
        "minimum_families":3,"permutation_p_limit":.05,"bootstrap_resamples":500}


def test_independent_selection_excludes_history_duplicates_and_test_from_replication(config):
    raw=[{"question":f"train {i}","source_split":"train","answer":"#### 1"} for i in range(10)]
    raw += [{"question":f"test {i}","source_split":"test","answer":"#### 2"} for i in range(5)]
    raw += [{"question":" TEST 1 ","source_split":"train","answer":"#### 999"}]
    excluded={run.question_key("train 0"),run.question_key("test 0")}
    selected,available=run.select_questions(raw,excluded,config)
    assert available=={"replication":9,"causal":4}
    assert len(selected)==len({s['family_id'] for s in selected})==7
    for s in selected:
        q=raw[s['source_index']]
        assert run.question_key(q['question']) not in excluded
        assert q['source_split']==('train' if s['role']=='replication' else 'test')
        assert not (s['role']=='replication' and 'TEST' in q['question'])
    for r in raw:r['answer']='CHANGED_GOLD'
    assert run.select_questions(raw,excluded,config)[0]==selected


def test_input_inventory_scan_reads_question_not_reference():
    x={'messages':[{'role':'system','content':'SYS'},{'role':'user','content':'Question'}],
       'reference':{'question':'HIDDEN'},'answer':'HIDDEN','other':[{'problem':'Another'}]}
    assert list(run.input_strings(x))==['Question','Another']
    assert run.question_key('Ａ  B\nC')==run.question_key('a b c')


def requests_fixture(config,role='causal'):
    vectors={a:'frozen/'+a for a in ['v_C','reverse','negative_v_nat',*[f'random_{s}' for s in config['random_seeds']]]}
    items={f'q{i}':{'family_id':f'q{i}','role':role,'prompt_sha256':f'p{i}'} for i in range(4)}
    return {'vectors':vectors},items


def test_failed_replication_cannot_construct_causal_inventory(config):
    m,items=requests_fixture(config)
    for gate in (None,{'passed':False}):
        with pytest.raises(GuardError,match='requires passing'):
            run.build_requests(config,m,items,'causal',gate)


def test_prespecified_arms_and_seed_pairing_are_fixed(config):
    m,items=requests_fixture(config)
    reqs=run.build_requests(config,m,items,'causal',{'passed':True})
    assert len(reqs)==4*13==len({r['request_id'] for r in reqs})
    for fid in items:
        g=[r for r in reqs if r['family_id']==fid]
        assert len([r for r in g if r['regime']=='greedy'])==9
        for sample in [None,*config['sample_seeds']]:
            pair=[r for r in g if r['sample']==sample]
            assert len({r['seed'] for r in pair})==1
        v=next(r for r in g if r['arm']=='v_C')
        assert v['direction']=='frozen/v_C' and v['alpha']==1.
    assert reqs==run.build_requests(config,m,items,'causal',{'passed':True})
    changed=copy.deepcopy(config);changed['seed']+=1
    assert reqs!=run.build_requests(changed,m,items,'causal',{'passed':True})


def test_replication_is_always_unsteered(config):
    m,items=requests_fixture(config,'replication')
    r=run.build_requests(config,m,items,'replication')
    assert len(r)==4*8
    assert all(x['arm']=='baseline' and x['alpha']==0 and x['direction'] is None for x in r)


def test_vectors_keep_old_mean_sign_and_equal_norm(config):
    mean=np.array([3.,4.,0.],np.float32);old=np.array([1.,0.,0.],np.float32)
    out=run.make_vectors(mean,old,config)
    np.testing.assert_allclose(out['v_C'],[.6,.8,0.])
    np.testing.assert_array_equal(out['reverse'],-out['v_C'])
    np.testing.assert_array_equal(out['negative_v_nat'],[-1.,0.,0.])
    assert all(abs(np.linalg.norm(v)-1)<1e-6 for v in out.values())
    assert all(np.array_equal(v,run.make_vectors(mean,old,config)[k]) for k,v in out.items())
    np.testing.assert_array_equal(mean,[3.,4.,0.])


def test_hook_leaves_prefill_alone_and_adds_only_to_cached_consumed_state():
    v=torch.tensor([0.,1.,0.]);control=ResidualController(0,v,1.)
    p=(torch.zeros((1,3,3)), 'aux')
    assert control(None,None,p) is p
    output=control(None,None,(torch.zeros((1,1,3)),'aux'))
    assert output[1]=='aux' and control.intervened_calls==1
    torch.testing.assert_close(output[0][0,0],v)
    with pytest.raises(GuardError):control(None,None,(torch.zeros((1,2,3)),))


def test_zero_offset_cached_tiny_model_is_exact():
    from transformers import LlamaConfig,LlamaForCausalLM,set_seed
    torch.set_num_threads(2);set_seed(2)
    model=LlamaForCausalLM(LlamaConfig(vocab_size=31,hidden_size=16,intermediate_size=32,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,eos_token_id=2,pad_token_id=0)).eval()
    x=torch.tensor([[1,5,6]])
    def generate():
        set_seed(21)
        with torch.inference_mode():
            return model.generate(x,attention_mask=torch.ones_like(x),do_sample=True,
                temperature=.8,top_p=.95,top_k=0,max_new_tokens=12,pad_token_id=0)
    original=generate();control=ResidualController(0,torch.ones(16),0.)
    h=model.model.layers[1].register_forward_hook(control)
    try:replayed=generate()
    finally:h.remove()
    torch.testing.assert_close(original,replayed,rtol=0,atol=0)
    assert control.intervened_calls==0


def synthetic_record(path,rid,fid,label,x,cap=False,n=40):
    p=path/(rid+'.npz');save_npz(p,early=np.tile(x,(32,1)).astype(np.float16),tail=np.tile(x,(32,1)).astype(np.float16),prompt=np.array(x))
    return {'request':{'request_id':rid,'family_id':fid,'sample':0},'label':label,
        'features_path':str(p),'cap_contact':cap,'stop_reason':'eos','prefinal_states':n,
        'generated_tokens':50,'seconds':1.}


def test_replication_alignment_never_replaces_frozen_candidate(tmp_path,config):
    frozen=tmp_path/'candidate.npz';save_npz(frozen,direction=np.array([1.,0.],np.float32));before=sha(frozen)
    m={'vectors':{'v_C':str(frozen)}};records=[]
    for i in range(5):
        for j in range(4):
            positive=j<2
            records.append(synthetic_record(tmp_path,f'{i}_{j}',str(i),run.diag.CORRECT if positive else run.diag.WRONG,[2. if positive else 0.,1.]))
    report,arrays=run.replication_report(config,m,records)
    assert report['passed'] and report['cosine_to_frozen_candidate']==1.
    assert report['frozen_candidate_refitted'] is False and sha(frozen)==before
    # A reproducible but orthogonal independent mean fails the original-vector gate.
    save_npz(frozen,direction=np.array([0.,1.],np.float32));second=sha(frozen)
    failed,_=run.replication_report(config,m,records)
    assert not failed['passed'] and not failed['screen']['candidate_alignment'] and sha(frozen)==second


def test_no_eligible_contrasts_is_scientific_no_go(tmp_path,config):
    frozen=tmp_path/'c.npz';save_npz(frozen,direction=np.array([1.,0.],np.float32))
    r=synthetic_record(tmp_path,'r','q','UNRESOLVED',[1.,0.],cap=True)
    report,_=run.replication_report(config,{'vectors':{'v_C':str(frozen)}},[r])
    assert not report['passed'] and report['variants']['tail32']['families']==0


def observation(label,tokens=100,sample=None,seconds=1):
    return {'label':label,'generated_tokens':tokens,'seconds':seconds,'request':{'sample':sample}}


def test_paired_stats_keep_unresolved_caps_and_complete_transitions(config):
    b={'a':[observation('UNRESOLVED',1024)],'b':[observation(run.diag.CORRECT,100)],
       'c':[observation(run.diag.WRONG,50)]}
    t={'a':[observation(run.diag.CORRECT,100)],'b':[observation('NO_ANSWER',10)],
       'c':[observation(run.diag.CORRECT,30)]}
    r=run.paired_statistics(b,t,config)
    assert r['questions']==3 and r['paired_responses']==3
    assert r['verified_repairs']==1 and r['verified_harms']==0 and r['losses_of_verified_correct']==1
    assert r['true_accuracy_delta_bounds']==[0.,1/3]
    assert r['token_ratio']==pytest.approx(140/1174)
    assert sum(r['transitions'].values())==3
    assert not r['joint_benefit_with_unresolved_robustness']


def test_seed_cluster_bootstrap_uses_questions_not_independent_draws(config):
    b={'a':[observation(run.diag.WRONG,sample=1),observation(run.diag.CORRECT,sample=2)],
       'b':[observation(run.diag.WRONG,sample=1),observation(run.diag.CORRECT,sample=2)]}
    t={'a':[observation(run.diag.CORRECT,80,sample=1),observation(run.diag.WRONG,80,sample=2)],
       'b':[observation(run.diag.CORRECT,80,sample=1),observation(run.diag.WRONG,80,sample=2)]}
    r=run.paired_statistics(b,t,config)
    assert r['accuracy_delta_bootstrap95']==[0.,0.]
    assert r['paired_responses']==4 and r['questions']==2
    assert not r['joint_verified_benefit']
    t['b'].reverse()
    with pytest.raises(GuardError,match='seeds differ'):run.paired_statistics(b,t,config)


def test_complete_stage_tampering_is_rejected(tmp_path):
    p=tmp_path/'data.json';write(p,{'v':1})
    write(tmp_path/'reports/replication.completed.json',{'artifacts':{str(p):sha(p)}})
    run.check_seal(tmp_path,'replication')
    write(p,{'v':2})
    with pytest.raises(GuardError,match='artifact changed'):run.check_seal(tmp_path,'replication')


def test_complete_causal_report_never_promotes_a_better_random_control(config):
    m,items=requests_fixture(config)
    reqs=run.build_requests(config,m,items,'causal',{'passed':True})
    records=[]
    for q in reqs:
        correct=q['arm'].startswith('random_')
        records.append({'request':q,'label':run.diag.CORRECT if correct else run.diag.WRONG,
            'generated_tokens':50 if correct else 100,'seconds':1.,'stop_reason':'eos','cap_contact':False})
    r=run.causal_report(config,records)
    assert r['primary']=='greedy:None:v_C' and not r['joint_verified_benefit']
    assert r['comparisons']['greedy:None:random_3101']['joint_verified_benefit']
    assert r['comparisons']['sample:combined:v_C']['paired_responses']==8
    assert r['comparisons']['sample:combined:v_C']['questions']==4
