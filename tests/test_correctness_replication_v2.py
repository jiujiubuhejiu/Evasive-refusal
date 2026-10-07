import numpy as np
import pytest

from lazymode import correctness_replication_v2 as p
from lazymode.evidence_steering.contracts import GuardError,write,write_rows,sha


def fixture_role(root,role,n):
    data=[{'root_id':str(i),'prompt_sha256':str(i)} for i in range(n)]
    write_rows(root/f'data/{role}.inputs.jsonl',data)
    write_rows(root/f'data/{role}.references.jsonl',[
        {'root_id':str(i),'reference':{'answer':'1','unit':'count','quality':'eligible'}} for i in range(n)])


def test_full_construction_budget_disjoint_samples_and_seeds(tmp_path):
    c,_=p.configuration();fixture_role(tmp_path,'construction',512)
    primary=p.stage_requests(c,tmp_path,'primary')
    write(tmp_path/'reports/topup_selection.json',{'root_ids':list(map(str,range(124)))})
    topup=p.stage_requests(c,tmp_path,'topup')
    assert len(primary)==2048 and len(topup)==496
    assert len({r['request_id'] for r in primary+topup})==2544
    assert {r['sample'] for r in primary}=={0,1,2,3}
    assert {r['sample'] for r in topup}=={4,5,6,7}
    for r in primary+topup:
        assert r['seed']==p.seed_for(c,'construction',r['root_id'],r['sample'])
    write(tmp_path/'reports/topup_selection.json',{'root_ids':list(map(str,range(125)))})
    with pytest.raises(GuardError):p.stage_requests(c,tmp_path,'topup')


def record(q,label,states=64):
    return {'request':{'root_id':str(q)},'label':label,'collected_states':states}


def test_topup_only_existing_mixed_complete_window_and_order_independent():
    c,_=p.configuration()
    rs=[record(i,l) for i in range(200) for l in (p.C,p.W)]
    rs += [record('all_correct',p.C),record('unknown',p.C),record('unknown','UNRESOLVED'),
           record('short',p.C),record('short',p.W,63)]
    selected=p.topup_selection(c,rs)
    assert len(selected)==124 and set(selected)<=set(map(str,range(200)))
    assert selected==p.topup_selection(c,list(reversed(rs)))


def test_empty_topup_is_valid_zero_calls(tmp_path):
    c,_=p.configuration();fixture_role(tmp_path,'construction',512)
    write(tmp_path/'reports/topup_selection.json',{'root_ids':[]})
    assert p.stage_requests(c,tmp_path,'topup')==[]
    assert p.summary([])['n']==0


def test_validation_pairs_replay_and_total_budget(tmp_path):
    c,_=p.configuration();fixture_role(tmp_path,'validation',120)
    native=p.stage_requests(c,tmp_path,'native');replay=p.stage_requests(c,tmp_path,'replay')
    treated=p.stage_requests(c,tmp_path,'validation')
    assert (len(native),len(replay),len(treated))==(240,8,1200)
    assert 48+2544+len(native+replay+treated)==c['max_requests']
    index={(r['root_id'],r['sample']):r for r in native}
    for r in replay+treated:
        n=index[r['root_id'],r['sample']]
        assert (n['seed'],n['shard'])==(r['seed'],r['shard'])


def test_stage_guards_require_reviews_and_tamper_seals(tmp_path):
    with pytest.raises((GuardError,FileNotFoundError)):p.stage_prerequisites(tmp_path,'qualification')
    f=tmp_path/'input.json';write(f,{'reviewed':True});p.seal(tmp_path,'input_review',[f])
    p.stage_prerequisites(tmp_path,'qualification')
    with pytest.raises((GuardError,FileNotFoundError)):p.stage_prerequisites(tmp_path,'primary')
    write(f,{'reviewed':False})
    with pytest.raises(GuardError):p.stage_prerequisites(tmp_path,'qualification')


def test_equal_question_weights_and_unknown_exclusion(tmp_path):
    rs=[]
    for i,(q,label,value) in enumerate([('a',p.C,2),('a',p.C,4),('a',p.W,1),
                                      ('b',p.C,9),('b',p.W,3),('b','UNRESOLVED',1000)]):
        f=tmp_path/f'{i}.npy';np.save(f,np.full((28,6144),value,dtype=np.float32))
        r=record(q,label);r['request']['request_id']=str(i)
        r.update(activation_path=str(f),activation_sha256=sha(f));rs.append(r)
    pos,neg,inc=p.means(rs)
    assert len(inc)==2 and float((pos-neg).mean())==4.
    assert p.means(rs,{'a'})[2][0]['root_id']=='a'
    with open(rs[0]['activation_path'],'ab') as f:f.write(b'tamper')
    with pytest.raises(GuardError):p.means(rs)


def panels(sign=1,n=24):
    pos=np.broadcast_to(np.linspace(1.,2.,60),(n,1,60)).copy()*sign
    return pos,-pos


def stats_config():return {'replication_seed':1,'replication_bootstraps':30,'min_mixed_questions':20}


def test_independent_agreement_and_opposite_direction():
    a,b=panels();c,d=panels(n=30)
    good=p.replication_statistics(a,b,c,d,stats_config())
    assert good['passed'] and good['coordinate_overlap']==50
    bad=p.replication_statistics(a,b,-c,-d,stats_config())
    assert not bad['passed'] and bad['raw_ci95'][1]<0 and bad['sparse_ci95'][1]<0


def test_bootstrap_failed_feature_selection_not_dropped():
    a,b=panels();one=np.ones_like(a)
    result=p.replication_statistics(a,b,one,one*.5,stats_config())
    assert result['polarity_bootstrap_failures']==30
    assert result['sparse_ci95']==[-1.,-1.] and not result['passed']


def test_support_floor_is_conjunction_not_cosine_only():
    a,b=panels(n=10)
    assert not p.replication_statistics(a,b,a,b,stats_config())['passed']


def test_source_identity_contains_all_new_files():
    identities=p.identity()
    assert identities['lazymode/quantity_answer_contract.py']==sha('lazymode/quantity_answer_contract.py')
    assert 'tests/test_correctness_replication.py' in identities
