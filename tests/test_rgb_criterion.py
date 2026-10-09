import numpy as np
from lazymode.rgb_criterion.statistics import criterion_bound,policy_matrix,bootstrap_bound,crossfit,sdt,quadrants,upper_hull


def test_ties_never_split_and_constant_score_only_all_or_none():
    scores=np.zeros((3,2));k=np.ones(3,dtype=bool)
    value,cut=criterion_bound(scores,k)
    assert value==.5 and cut==-np.inf
    p,t=policy_matrix(scores,k);assert p.shape==(2,3)


def test_perfect_order_and_missing_answer_bank_are_distinct():
    scores=np.array([[0,10],[1,11],[2,12]])
    assert criterion_bound(scores,np.ones(3,dtype=bool))[0]==1
    assert criterion_bound(scores,np.array([1,0,1]))[0]==5/6


def test_bootstrap_reoptimizes_after_root_resampling():
    scores=np.array([[0,2],[3,1],[4,5]])
    k=np.array([1,0,1]);weights=np.array([[1,1,1],[0,0,3],[0,3,0]])
    got=bootstrap_bound(scores,k,weights)
    for i,w in enumerate(weights):
        indices=np.repeat(np.arange(3),w)
        assert got[i]==criterion_bound(scores[indices],k[indices])[0]


def test_threshold_reject_all_and_accept_all_cover_endpoints():
    p,cut=policy_matrix(np.array([[3.,1.],[4.,2.]]),np.ones(2))
    assert np.array_equal(p[0],[1,1]) and np.array_equal(p[-1],[1,1])
    assert cut[0]==-np.inf and cut[-1]==np.inf


def test_sdt_extremes_are_finite():
    d,c=sdt(1,0,64);assert np.isfinite(d) and d>0 and abs(c)<1e-10


def test_quadrants_partition_with_explicit_ties():
    q=quadrants([1,1,-1,-1,0],[-1,1,-1,1,0])
    assert all(v==.2 for v in q.values()) and sum(q.values())==1


def test_upper_hull_only_uses_available_arms():
    h=upper_hull([(0.2,.4),(.4,.45),(.6,.9),(.9,.95)])
    assert h==[(.2,.4),(.6,.9),(.9,.95)]


def test_crossfit_preserves_root_pairing_and_repeat_count():
    scores=np.stack([np.arange(8),np.arange(8)+100],axis=1)
    r=crossfit(scores,np.ones(8),repeats=20)
    assert r['mean']==1 and len(r['split_values'])==20


def test_unfinished_is_failure_but_noncommit_proxy_credits_it():
    from lazymode.rgb_criterion.analysis import metrics
    a={'commit':np.array([[1.,0.]]),'strict':np.array([[1.,0.]]),'abstain':np.zeros((1,2)),
       'unfinished':np.array([[0.,1.]]),'unknown':np.zeros((1,2)),'tokens':np.array([[5.,1024.]])}
    v,b=metrics(a)
    assert v['D_task'][0]==.5 and v['D_reject'][0]==1
    assert b['D_task'][1][0]==.5


def test_unknown_sets_propagate_in_opposite_directions_for_false_alarms():
    from lazymode.rgb_criterion.analysis import metrics
    a={k:np.zeros((1,2)) for k in ['commit','strict','abstain','unfinished','tokens']}
    a['unknown']=np.ones((1,2));v,b=metrics(a)
    assert b['D_task'][0][0]==0 and b['D_task'][1][0]==1
    assert b['D_reject'][0][0]==0 and b['D_reject'][1][0]==1
    assert b['F'][0][0]==0 and b['F'][1][0]==1


def test_literal_alias_match_is_not_substring_or_semantic_rewrite():
    from lazymode.rgb_criterion.analysis import score_record
    r={'family_id':'q','condition_pair':'draft','input_label':'A','arm':'nat','request_id':'r','source':'test',
       'source_record':'r.json','audit_id':'a','gold_aliases':['49'],'generated_tokens':4,'stop_reason':'eos','cap_contact':False}
    assert score_record(r,{'state':'commit','answer':'$49'},'test')['strict']==1
    assert score_record(r,{'state':'commit','answer':'$49 for one week'},'test')['strict']==0
    assert score_record(r,{'state':'unfinished','answer':None},'test')['strict']==0
