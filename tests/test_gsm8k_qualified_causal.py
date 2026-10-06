import copy

import pytest

from lazymode import gsm8k_qualified_causal as run
from lazymode import gsm8k_confirmation as base
from lazymode import gsm8k_answer_contract as parser
from lazymode import gsm8k_tasks as legacy
from lazymode.evidence_steering.contracts import GuardError, read


@pytest.mark.parametrize('text,value', [
    ('Calculation 99\nFINAL: $1,234.50', '2469/2'),
    ('FINAL: -3/2', '-3/2'), ('FINAL: $1/3.', '1/3'),
    ('**FINAL:** **7**', '7'), ('FINAL: $7$', '7'),
    ('FINAL: \\boxed{7}', '7'), ('\\boxed{7}.', '7'),
    ('  7\n', '7'), ('The answer is 7', '7'), ('#### 7', '7'),
    ('Answer: 1\nCorrection\nFINAL: 7', '7'),
])
def test_independent_literal_normalization(text,value):
    parsed = parser.parse_answer(text,'eos')
    assert parsed['value'] == value
    assert run.literal_audit(text,'eos',parsed)['agrees'] is True
    forged = {**parsed,'value':'999'}
    assert run.literal_audit(text,'eos',forged)['agrees'] is False


def test_literal_audit_never_substitutes_intermediate_or_gold():
    text = 'The correct answer is 99.\nFINAL: $7'
    assert run.literal_audit(text,'eos',parser.parse_answer(text,'eos'))['agrees']
    bad = {'status':'COMMITTED','value':'99','final_start':0}
    assert not run.literal_audit(text,'eos',bad)['agrees']
    for text in ('FINAL: $7 or $9','FINAL: 4*sqrt(2)','Reasoning contains 7','FINAL: 7\nMore prose'):
        assert parser.parse_answer(text,'eos')['status'] == 'UNRESOLVED'
        assert not run.literal_audit(text,'eos',parser.parse_answer(text,'eos'))['checked']
    committed = parser.parse_answer('FINAL: 7','eos')
    assert not run.literal_audit('FINAL: 7','length_cap',committed)['agrees']


def test_explicit_nonanswer_is_not_parse_failure():
    text = 'FINAL: INSUFFICIENT'
    assert run.literal_audit(text,'eos',parser.parse_answer(text,'eos'))['agrees']
    assert not run.literal_audit('INSUFFICIENT','eos',{'status':'NO_ANSWER','value':None,'final_start':0})['agrees']


def test_binding_is_process_local_and_restores_after_error():
    oldtask, oldinventory = base.task, base.stage_inventory
    assert legacy.parse_answer('FINAL: $7','eos')['status'] == 'UNRESOLVED'
    with pytest.raises(RuntimeError):
        with run.bindings():
            assert base.task.parse_answer('FINAL: $7','eos')['value'] == '7'
            assert legacy.parse_answer('FINAL: $7','eos')['status'] == 'UNRESOLVED'
            raise RuntimeError('intentional')
    assert base.task is oldtask and base.stage_inventory is oldinventory


def test_fresh_selection_is_reference_blind_and_excludes_history_test_duplicates():
    c = {'qualification_questions':3,'namespace':'test'}
    raw = [{'question':f'q{i}','source_split':'train','answer':'secret'} for i in range(9)]
    raw += [{'question':'Q0','source_split':'test','answer':'secret'},
            {'question':' Q2 ','source_split':'train','answer':'secret'}]
    x = run.select_qualification(raw,{'q1'},c)
    assert len({p['family_id'] for p in x}) == 3
    assert all(run.base.question_key(raw[p['source_index']]['question']) not in {'q0','q1'} for p in x)
    for r in raw:
        r['answer'] = 'DIFFERENT'
    assert x == run.select_qualification(raw,{'q1'},c)


def test_fixed_original_causal_requests_and_closed_gate():
    c = read(run.CONFIG)
    orig = read(c['original_config'])
    vectors = {a:'old/'+a for a in ['v_C','reverse','negative_v_nat',*[f'random_{s}' for s in orig['random_seeds']]]}
    m = {'original_causal_config':orig,'vectors':vectors}
    items = {'x':{'role':'causal','family_id':'x','prompt_sha256':'px'},
             'q':{'role':'qualification','family_id':'q','prompt_sha256':'pq'}}
    for gate in (None, {'passed':False}):
        with pytest.raises(GuardError,match='Qualification must pass'):
            run.build_requests(c,m,items,'causal',gate)
    got = run.build_requests(c,m,items,'causal',{'passed':True})
    assert got == base.build_requests(orig,m,items,'causal',{'passed':True})
    assert len(got) == 13 and all(r['family_id']=='x' for r in got)
    q = run.build_requests(c,m,items,'qualification')
    assert len(q) == 5 and all(r['alpha']==0 and r['direction'] is None for r in q)
    assert sum(r['regime']=='greedy' for r in q)==1


def record(i, regime, text='FINAL: $7'):
    parsed = parser.parse_answer(text,'eos')
    return {'request':{'regime':regime,'request_id':str(i)},'response':text,'stop_reason':'eos',
            'parsed':parsed,'label':legacy.outcome_label(parsed,'7'),'generated_tokens':20,
            'seconds':1.,'cap_contact':False}


def test_gate_requires_both_regimes_not_aggregate_and_literal_fidelity():
    c = {'qualification_questions':10,'qualification_samples':4,'minimum_label_coverage':.9}
    rs = [record(i,'greedy' if i<10 else 'sample') for i in range(50)]
    assert run.qualification_report(c,rs)['passed']
    # Aggregate coverage 96% must not hide greedy coverage 80%.
    bad = copy.deepcopy(rs)
    bad[:2] = [record(i,'greedy','Unformatted narrative') for i in range(2)]
    rep = run.qualification_report(c,bad)
    assert not rep['passed'] and not rep['screen']['greedy_coverage']
    forged = copy.deepcopy(rs)
    forged[0]['parsed']['value'] = '999'
    assert not run.qualification_report(c,forged)['screen']['greedy_literal_fidelity']
    # Wrong answers do not disqualify faithful extraction.
    for r in rs:
        r['label']='WRONG_COMMITTED'
    assert run.qualification_report(c,rs)['passed']
