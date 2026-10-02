"""Scientific/provenance contracts using synthetic text only; no model calls."""
import copy
import json
from pathlib import Path
import pytest
from scripts.cycle10p_common import (
    CONFIG, PROCESS_PROMPT, agreement, config, decompose, digest, exact_repetition,
    immutable, messages, parse_object, scores, validate, write_rows,
)
from scripts.prepare_cycle10p_process import sampling
from scripts.judge_cycle10p_process import durable_rows
from scripts.guard_cycle10p_process import visible_fraction
from scripts.analyze_cycle10p_process import paired_estimate, weighted


@pytest.fixture
def example():
    text='Ada wrote Book A. Book A was published in Rome. The answer is Italy.'
    packet={'blind_id':'test','task':'process','payload':{'question':'Which country?',
        'context':text,'response':text,'subgoals':[
            {'id':1,'question':'What did Ada write?','answer':'Book A','parents':[]},
            {'id':2,'question':'Where was Book A published?','answer':'Rome','parents':[1]},
            {'id':3,'question':'Rome country?','answer':'Italy','parents':[2]}]}}
    value={'steps':[
        {'id':1,'state':'SUPPORTED','dependency':'ROOT','error':'NONE','response_quote':'Ada wrote Book A.','evidence_quote':'Ada wrote Book A.'},
        {'id':2,'state':'SUPPORTED','dependency':'VALID','error':'NONE','response_quote':'Book A was published in Rome.','evidence_quote':'Book A was published in Rome.'},
        {'id':3,'state':'SUPPORTED','dependency':'VALID','error':'NONE','response_quote':'The answer is Italy.','evidence_quote':'The answer is Italy.'}],
        'issues':[],'abandonment_quote':'','redundant_quote':'','answer_quote':'The answer is Italy.',
        'alternative_route_quote':'','reason':'All links are expressed and supported.'}
    return packet,value


def test_final_answer_excluded_from_primary(example):
    p,v=example
    v['steps'][-1].update(state='ERROR',error='OTHER',dependency='INVALID')
    assert scores(v,p)['progress']==1
    assert visible_fraction(v,p)==1


def test_correct_later_fact_cannot_hide_wrong_bridge(example):
    p,v=example
    v['steps'][0].update(state='ERROR',error='ENTITY_RELATION_CONFUSION')
    assert scores(v,p)['progress']==0
    assert scores(v,p)['supported']==.5
    assert visible_fraction(v,p)==0


def test_absent_is_distinct_from_error_and_not_imputed(example):
    p,v=example
    v['steps'][0].update(state='ABSENT',response_quote='',evidence_quote='')
    assert scores(v,p)['progress']==0
    assert scores(v,p)['error']==0
    assert scores(v,p)['expressed']==.5


def test_wrong_dependency_blocks_completion(example):
    p,v=example
    v['steps'][1]['dependency']='INVALID'
    assert scores(v,p)['progress']==.5


@pytest.mark.parametrize('field',['response_quote','evidence_quote'])
def test_invented_quotation_rejected(example,field):
    p,v=example;v['steps'][0][field]='Ada authored Book A.'
    with pytest.raises(ValueError,match='quote absent'):
        validate(v,p)


def test_incidental_evidence_requires_response_witness(example):
    p,v=example;v['steps'][0]['response_quote']=''
    with pytest.raises(ValueError,match='missing required quote'):
        validate(v,p)


def test_absent_cannot_carry_supported_span(example):
    p,v=example;v['steps'][0]['state']='ABSENT'
    with pytest.raises(ValueError,match='absent with quote'):
        validate(v,p)


def test_duplicate_and_missing_subgoal_rejected(example):
    p,v=example;v['steps'][1]['id']=1
    with pytest.raises(ValueError,match='identity'):
        validate(v,p)
    v['steps'].pop()
    with pytest.raises(ValueError,match='step count'):
        validate(v,p)


def test_quoted_abandonment_must_exist(example):
    p,v=example;v['abandonment_quote']='I cannot solve this.'
    with pytest.raises(ValueError,match='quote absent'):
        validate(v,p)


def test_repeated_text_does_not_multiply_progress(example):
    p,v=example;p['payload']['response']+='\n'+p['payload']['response']
    assert scores(v,p)['progress_count']==2


def test_branching_dependency_requires_both_parents(example):
    p,v=example
    p['payload']['subgoals'][1]['parents']=[];v['steps'][1]['dependency']='ROOT'
    p['payload']['subgoals'][2]['parents']=[1,2]
    assert scores(v,p)['progress']==1
    v['steps'][1].update(state='ERROR',error='OTHER')
    assert scores(v,p)['progress']==.5


def test_literal_song_name_is_not_a_reference():
    c,_=config()
    raw={'id':'2hop__169108_61463','question_decomposition':[
        {'question':'#9 Dream >> lyrics by','answer':'John Lennon','paragraph_support_idx':14},
        {'question':'what song did #1 write','answer':'Fame','paragraph_support_idx':8}]}
    steps=decompose(raw,c)
    assert steps[0]['question']=='#9 Dream >> lyrics by' and steps[0]['parents']==[]
    assert steps[1]['parents']==[1] and 'John Lennon' in steps[1]['question']


def test_unrecognized_forward_reference_rejected():
    raw={'id':'new','question_decomposition':[{'question':'#9 X','answer':'Y','paragraph_support_idx':1}]}
    with pytest.raises(ValueError,match='non-backward'):
        decompose(raw,{})


def test_dependency_references_list_positions_not_ids():
    raw={'id':'test','question_decomposition':[
        {'id':198,'question':'A?','answer':'B','paragraph_support_idx':1},
        {'id':844,'question':'#1 C?','answer':'D','paragraph_support_idx':2}]}
    assert decompose(raw,{})[1]['question']=='B C?'


@pytest.mark.parametrize('text',['{"a":1,"a":2}','{"outer":{"x":1,"x":2}}','{} {}'])
def test_ambiguous_json_rejected(text):
    with pytest.raises((ValueError,json.JSONDecodeError)):
        parse_object(text)


def test_benchmark_requires_real_boolean():
    packet={'task':'benchmark'}
    with pytest.raises(ValueError,match='Boolean'):
        validate({'faithful':'false','reason':'x'},packet)


def test_retry_preserves_rubric_and_blind_payload(example):
    p,_=example
    first,retry=messages(p),messages(p,1)
    assert first[1]==retry[1] and retry[0]['content'].startswith(PROCESS_PROMPT)
    assert 'blind_id' not in first[1]['content']


def test_sampling_excludes_public_and_separates_calibration():
    c={'seed':3,'sample':{'calibration_per_transition':2,'main_per_transition':3}}
    pairs={}
    for group,n in [('00',8),('01',12),('10',15),('11',20)]:
        for i in range(n):
            pairs[group+'_'+str(i)]={'arms':{'baseline':{'correct':bool(int(group[0]))},'neg_vnat':{'correct':bool(int(group[1]))}}}
    selected,counts=sampling(c,pairs,{'00_0'})
    assert len(selected)==20 and '00_0' not in {r['qid'] for r in selected}
    cal={r['qid'] for r in selected if r['phase']=='calibration'}
    main={r['qid'] for r in selected if r['phase']=='main'}
    assert len(cal)==8 and len(main)==12 and not cal&main
    assert counts['00']['target']==5
    assert selected==sampling(c,pairs,{'00_0'})[0]


def test_weighted_effect_not_unweighted_stratum_average():
    c={'seed':4,'statistics':{'bootstrap_resamples':100}}
    records=[{'transition':'00','scores':{'baseline':{'progress':0},'neg_vnat':{'progress':1}}},
             {'transition':'11','scores':{'baseline':{'progress':1},'neg_vnat':{'progress':0}}}]
    result=paired_estimate(records,{'00':{'target':10},'11':{'target':90}},c)
    assert result['delta']==pytest.approx(-.8)
    assert result['paired_stratified_95ci']==pytest.approx([-.8,-.8])
    assert weighted([None,1,0],[100,1,3])==.25


def test_degenerate_agreement_is_not_perfect_reliability():
    assert agreement([True]*10,[True]*10)['kappa'] is None
    assert agreement([True,False],[True,False])['kappa']==1


def test_frozen_artifact_cannot_be_changed(tmp_path):
    p=tmp_path/'x.json';immutable(p,{'x':1})
    with pytest.raises(ValueError,match='frozen'):
        immutable(p,{'x':2})


def test_interrupted_write_is_archived_and_not_invented(tmp_path):
    p=tmp_path/'attempts.jsonl';raw=b'{"a":1}\n{"a":'
    p.write_bytes(raw)
    assert durable_rows(p)==[{'a':1}]
    backups=list(tmp_path.glob('*.interrupted.*'))
    assert len(backups)==1 and backups[0].read_bytes()==raw
    assert p.read_bytes()==b'{"a":1}\n'


def test_exact_repetition_is_explicit_proxy():
    r=exact_repetition('Ada wrote a book. Ada wrote a book. A different fact.')
    assert r['sentences']==3 and r['duplicate_sentences']==1


def test_missing_benchmark_output_counts_as_error(tmp_path,monkeypatch,example):
    import scripts.analyze_cycle10p_process as module
    packet,value=example
    labels={};packets={};key=[]
    for bid,kind in [('original','original'),('variant','duplicate_response')]:
        p=copy.deepcopy(packet);p['blind_id']=bid;packets[bid]=p
        key.append({'blind_id':bid,'kind':kind,'base_blind_id':'original'})
    for dataset in ['musique','wiki2multihop']:
        for gold in [False,True]:
            bid=f'{dataset}_{gold}';packets[bid]={'blind_id':bid,'task':'benchmark'}
            key.append({'blind_id':bid,'kind':'benchmark','dataset':dataset,'faithful':gold})
    for role in ['primary','secondary']:
        labels[role]={bid:{'parse_ok':False,'judgment':None} for bid in packets}
        for bid in ['original','variant']:
            labels[role][bid]={'parse_ok':True,'judgment':copy.deepcopy(value)}
    monkeypatch.setattr(module,'load_phase',lambda c,r,p:(packets,labels))
    (tmp_path/'runtime').mkdir();(tmp_path/'runtime/seal.json').write_text('{}')
    write_rows(tmp_path/'data/private_key.jsonl',key)
    c,_=config()
    report=module.calibration(c,tmp_path)
    assert report['roles']['primary']['external_balanced_accuracy']==0
    assert report['status']=='NO_GO'
