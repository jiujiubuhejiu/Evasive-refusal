"""Measurement information boundaries, offsets, semantic controls and restart."""
import copy
import json
from pathlib import Path
import pytest
from scripts import cycle10p_process_v4 as v4,cycle10p_v4_smoke as smoke
from scripts import cycle10p_process_v3 as v3,cycle10p_common as v1
from scripts import cycle10p_v2_artifacts as io
from scripts import judge_cycle10p_process_v4 as worker
from test_cycle10p_process_v2 import real_tokenizer,feed_tokens


@pytest.fixture(scope='module',autouse=True)
def dependencies():
    v4.load_dependencies()


@pytest.fixture(scope='module')
def cases():
    return {c['id']:c for c in io.read('configs/cycle10p_v4_audit.json')['cases']}


@pytest.fixture(scope='module')
def subject():
    return smoke.subject_tokenizer()


def oracle(case):
    e=case['expected'];cats=v3.catalogs(case['packet'])['response']
    units={r:'OTHER' for r in cats};matches={r:'NO_ANSWER' for r in cats}
    first=e['first_answer_ref'];correct=e['first_correct_ref']
    if first:units[first]='ANSWER';matches[first]='DIFFERENT'
    if correct:units[correct]='ANSWER';matches[correct]='MATCH'
    if e['final_answer_status']=='UNRESOLVED':units['R2']='CANDIDATE'
    final=correct if e['final_answer_status']=='CORRECT' else first if e['final_answer_status']=='INCORRECT' else 'NONE'
    return {'answer_units':{'units':units},'answer_equivalence':{'matches':matches,'final_status':e['final_answer_status'],'final_ref':final},
        'target_expression':{'steps':{str(i+1):{'state':s,'response_refs':e['response_ref_any'][i][:1],
            'link_status':e['links'][i]} for i,s in enumerate(e['states'])}}}


def test_information_boundaries_and_no_expected_labels(cases):
    for case in cases.values():
        observed=v4.packet(case,'answer_units')['payload']
        assert set(observed)=={'kind','question','response_spans'}
        expression=v4.packet(case,'target_expression')['payload']
        assert set(expression)=={'kind','question','response_spans','targets'}
        endpoint=v4.packet(case,'answer_equivalence')['payload']
        assert set(endpoint)=={'kind','question','response_spans','accepted_answers'}
        for kind in v4.KINDS:
            p=v4.packet(case,kind)
            assert 'context' not in p['payload'] and 'expected' not in p['payload']
            assert 'source_metadata' not in p['payload']
            assert 'validation_corrections' not in json.loads(v4.messages(p)[1]['content'])


def test_canonical_input_preserves_numeric_catalog_order(cases):
    p=v4.packet(cases['v4_challenge_4'],'answer_units')
    reordered=json.loads(v1.canonical(p))
    assert v4.messages(p)==v4.messages(reordered)
    data=json.loads(v4.messages(reordered)[1]['content'])['data']['response_spans']
    assert list(data)==[f'R{i}' for i in range(1,11)]
    assert list(v4.output_schema(reordered)['properties']['units']['properties'])==list(data)


@pytest.mark.parametrize('text,expected',[
    ('Tokyo is in Japan. Tokyo is in Japan.',1),
    ('Tokyo is in Japan. Tokyo is not in Japan.',0),
    ('In 2008 it began. In 2018 it began.',0),
    ('Mira wrote Atlas. Mira wrote Beacon.',0),
    ('東京 is in Japan.\n東京 is in Japan.',1),
    ('"one"\\two is here.\n"one"\\two is here.',1),
    ('Japan. Japan.',1),('1.\n1.',0),
    ('Words '+('many '*180)+'here.',0),
])
def test_literal_occurrences_are_nonoverlapping_and_exact(text,expected):
    found=v4.literal_duplicates(text);assert len(found)==expected
    for pair in found:
        for span in pair.values(): assert text[span['start']:span['end']]==span['text']
        assert pair['prior']['end']<=pair['repeated']['start']


def test_frozen_oracle_metrics_and_witnesses(cases,subject):
    for case in cases.values():
        values=oracle(case)
        for kind,value in values.items():assert v4.parse_validate(v1.canonical(value),v4.packet(case,kind))==value
        measured=v4.metrics(case,values,subject)
        assert smoke.audit_case(case,measured,values)['pass']
        assert measured['literal_duplicate_tokens']<=measured['retokenized_response_tokens']
        assert measured['semantic_redundancy_status']=='NOT_MEASURED'
    assert v4.metrics(cases['v3_control_1'],oracle(cases['v3_control_1']),subject)['progress_count']==1
    assert v4.metrics(cases['v3_control_2'],oracle(cases['v3_control_2']),subject)['progress_count']==3


def test_first_and_first_correct_and_correction_are_distinct(cases,subject):
    c=cases['v4_challenge_7'];value=v4.metrics(c,oracle(c),subject)
    assert value['first_answer_ref']=='R2' and value['first_correct_ref']=='R3'
    assert value['final_answer_status']=='CORRECT'
    assert value['first_answer_position']['tokens_before_unit']<value['first_correct_position']['tokens_before_unit']
    c=cases['v4_challenge_4'];m=v4.metrics(c,oracle(c),subject)
    assert m['first_answer_position']['char']==0 and len(m['literal_duplicates'])==5


def test_unknown_earlier_answer_prevents_false_first(cases,subject):
    c=cases['v4_challenge_7'];values=oracle(c);values['answer_units']['units']['R1']='UNCERTAIN'
    m=v4.metrics(c,values,subject)
    assert m['first_answer_ref']=='UNCERTAIN' and m['first_answer_position'] is None


def test_cross_stage_disagreement_is_visible(cases,subject):
    c=cases['v4_challenge_3'];values=oracle(c);values['answer_units']['units']['R1']='OTHER'
    assert not v4.metrics(c,values,subject)['answer_stages_consistent']


def test_feedback_all_inconsistencies_and_source_enum(cases):
    c=cases['v4_challenge_1'];p=v4.packet(c,'target_expression');value=oracle(c)['target_expression']
    value['steps']['1']['response_refs']=[]
    value['steps']['4']['response_refs']=['R1'];value['steps']['4']['link_status']='VALID'
    with pytest.raises(v4.ContractError) as caught:v4.validate(value,p)
    assert len(caught.value.feedback['errors'])==3
    correction=json.loads(v4.messages(p,1,caught.value.feedback)[1]['content'])['validation_corrections']
    assert len(correction['errors'])==3
    value['steps']['1']['response_refs']=['E1']
    with pytest.raises(v4.ContractError,match='enum'):v4.validate(value,p)


def test_quarantine_and_identity_guards(cases):
    c=copy.deepcopy(cases['v4_challenge_1'])
    c['packet']['payload']['context']+=' changed'
    with pytest.raises(ValueError,match='source changed'):smoke.old.reference_check(c['packet'],c['reference_audit'])
    c=copy.deepcopy(cases['v4_challenge_1']);c['reference_audit']['status']='QUARANTINED'
    with pytest.raises(ValueError,match='quarantined'):smoke.old.reference_check(c['packet'],c['reference_audit'])


def test_completed_resume_can_be_repeated_without_replacing_runtime_evidence(tmp_path,monkeypatch):
    manifests={r:{'identity_sha256':'id','output_sha256':'out','attempts_sha256':'ledger','elapsed_seconds':10}
               for r in ('primary','secondary')}
    for role in manifests:
        for suffix in ('.jsonl','.attempts.jsonl'):
            path=tmp_path/f'judgments/calibration_{role}_0{suffix}';path.parent.mkdir(exist_ok=True)
            path.write_text('unchanged\n')
    monkeypatch.setattr(smoke,'load',lambda cfg: (None,tmp_path,None,None,None,None,copy.deepcopy(manifests),None))
    def resumed(cfg,role):manifests[role]['elapsed_seconds']=0
    monkeypatch.setattr(smoke,'run',resumed)
    assert smoke.resume_check()['new_attempts']==0
    assert smoke.resume_check()['new_attempts']==0
    assert io.read(tmp_path/'runtime/first_completion.json')['primary']['elapsed_seconds']==10


def test_real_tokenizer_grammar_accepts_staged_outputs(real_tokenizer,cases):
    tokenizer,data=real_tokenizer;c=cases['v4_challenge_7']
    values=oracle(c)
    for kind in v4.KINDS:
        packet=v4.packet(c,kind)
        prompt,_=v4.render_prompt(packet,0,None,tokenizer)
        callback=v4.batch_constraint(data,[packet])
        # Schema order is fixed by the decoder; serialize oracle in schema order.
        text=json.dumps(values[kind],ensure_ascii=False,separators=(',',':'))
        feed_tokens(callback,0,tokenizer,tokenizer(prompt,add_special_tokens=False).input_ids,text)
