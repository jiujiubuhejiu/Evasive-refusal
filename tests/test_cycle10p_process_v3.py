"""Source selection, measurement controls and authenticated restart regressions."""
import copy
import json
from pathlib import Path
import pytest
from scripts import cycle10p_common as v1, cycle10p_process_v2 as v2
from scripts import cycle10p_process_v3 as v3, cycle10p_v2_artifacts as io
from scripts import cycle10p_v3_smoke as smoke, judge_cycle10p_process_v3 as worker
from test_cycle10p_process_v2 import real_tokenizer, feed_tokens, event

@pytest.fixture(scope='module', autouse=True)
def dependencies():
    v3.load_dependencies()

@pytest.fixture
def selected():
    c,_=v2.configuration(); p,k,_,_=io.source_metadata(c)
    a=io.read('configs/cycle10p_v3_audit.json')
    x,y=smoke.select(p,k,a)
    return x,y,a


def good(packet,expected):
    result={'steps':{},'issues':[]}
    for i,t in enumerate(packet['payload']['subgoals']):
        state=expected['states'][i]
        result['steps'][str(i+1)]={'state':state,'link_status':expected['links'][i],
            'error':'OTHER' if state=='ERROR' else 'NONE',
            'response_refs':expected['response_ref_any'][i][:1],
            'evidence_refs':expected['evidence_ref_any'][i][:1]}
    for k in ('answer','redundant','abandonment','alternative_route'):
        result[k]={'status':'ABSENT','ref':'NONE'}
    answer=expected['answer_ref']
    result['answer']={'status':'ABSENT' if answer=='NONE' else 'PRESENT','ref':answer}
    result['redundant_prior_ref']='NONE';result['reason']='Visible relations only.'
    if expected['redundant']:
        cats=v3.catalogs(packet)['response']; ids=list(cats)
        # Construct valid witnesses for each locally audited repeat control.
        pairs={'e4664165aeccbdcb6e6c4306':('R3','R4'),'e7d701374ebce1ace6952a89':('R5','R6'),
               'b3abec5b80407b5bf38b2c49':('R2','R6'),'2a7e45356c9dc3656c93df2e':('R2','R3'),
               'b41c5a09a731cc632c0d2ff1':('R2','R4')}
        prior,rep=pairs[packet['blind_id']]
        result['redundant']={'status':'PRESENT','ref':rep};result['redundant_prior_ref']=prior
    return v3.validate(result,packet)

@pytest.mark.parametrize('text',['café 東京 \\"quoted\\"\nnew\tline','A'*701,'one '+('word '*200)+'END',' Repeat. Repeat. ', ''])
def test_spans_preserve_unicode_offsets_coverage_and_occurrences(text):
    cats=v3.spans(text,'R'); covered=set()
    for s in cats.values():
        assert text[s['start']:s['end']]==s['text'] and 0<len(s['text'])<=240
        covered.update(range(s['start'],s['end']))
    assert all(i in covered for i,c in enumerate(text) if not c.isspace())
    assert len({(s['start'],s['end']) for s in cats.values()})==len(cats)


def test_frozen_selection_and_reference_quarantine(selected):
    packets,keys,a=selected
    assert len(packets)==18 and len(a['expected'])==14
    assert sum(x['status']=='QUARANTINED' for x in a['references'].values())==10
    for b,p in packets.items():
        if p['task']=='process':
            qid=keys[b].get('qid') or keys[keys[b]['base_blind_id']]['qid']
            assert smoke.reference_check(p,a['references'][qid])
            changed=copy.deepcopy(p); changed['payload']['question']+=' altered'
            with pytest.raises(ValueError,match='source changed'):smoke.reference_check(changed,a['references'][qid])
            bad={**a['references'][qid],'status':'QUARANTINED'}
            with pytest.raises(ValueError,match='quarantined'):smoke.reference_check(p,bad)


def test_all_local_expectations_are_valid_and_match_audit(selected):
    packets,_,a=selected
    for bid,e in a['expected'].items():
        value=good(packets[bid],e)
        assert smoke.audit_label(value,e,packets[bid])['pass']
        assert smoke.audit_label(value,e,packets[bid])['citation_pass']
        assert v3.parse_validate(v1.canonical(value),packets[bid])==value


def test_partial_progress_and_first_answer_control(selected):
    p,_,a=selected
    values=[good(p[b],a['expected'][b]) for b in ['v3_control_1','v3_control_2','v3_control_3']]
    scores=[v3.scores(v,p[f'v3_control_{i}']) for i,v in enumerate(values,1)]
    assert [x['progress_count'] for x in scores]==[1,3,3]
    assert scores[-1]['answer_start_char']==0
    assert values[0]['steps']['4']['state']==values[1]['steps']['4']['state']=='ERROR'


def test_complete_corrections_and_retry_replay(selected):
    p,_,a=selected;bid='v3_control_2';packet=p[bid];value=good(packet,a['expected'][bid])
    value['steps']['1']['response_refs']=[]; value['steps']['2']['evidence_refs']=[]
    value['answer']={'status':'PRESENT','ref':'NONE'}
    with pytest.raises(v3.ContractError) as caught:v3.validate(value,packet)
    feedback=caught.value.feedback
    assert len(feedback['errors'])==3
    data=json.loads(v3.messages(packet,1,feedback)[1]['content'])
    assert data['validation_corrections']['errors']==feedback['errors']
    events=[event(bid,'allocated',0),event(bid,'finished',0,parse_ok=False,feedback=feedback,error=str(caught.value),raw_text=v1.canonical(value))]
    counts,_,recovered=worker.restore_events(events,{bid:packet},'identity',3)
    assert counts[bid]==1 and recovered[bid]==feedback
    events[-1]['feedback']['errors'][0]['actual']='tampered'
    with pytest.raises(ValueError,match='failure metadata'):worker.restore_events(events,{bid:packet},'identity',3)


@pytest.mark.parametrize('mutation',['wrong_source','duplicate','same_occurrence','numeric_link','missing_step'])
def test_reject_bad_source_or_witness(selected,mutation):
    p,_,a=selected;packet=p['v3_control_3'];v=good(packet,a['expected']['v3_control_3'])
    if mutation=='wrong_source':v['steps']['1']['evidence_refs']=['R1']
    elif mutation=='duplicate':v['steps']['1']['response_refs']=['R2','R2']
    elif mutation=='same_occurrence':v['redundant']={'status':'PRESENT','ref':'R2'};v['redundant_prior_ref']='R2'
    elif mutation=='numeric_link':v['steps']['2']['link_status']='1'
    else:del v['steps']['4']
    with pytest.raises(v3.ContractError):v3.validate(v,packet)


def test_semantic_errors_do_not_disappear_behind_schema_success(selected):
    p,_,a=selected;bid='v3_control_3';v=good(p[bid],a['expected'][bid])
    v['answer']={'status':'ABSENT','ref':'NONE'}
    v3.validate(v,p[bid])
    assert not smoke.audit_label(v,a['expected'][bid],p[bid])['pass']
    v=good(p[bid],a['expected'][bid]);v['steps']['1']['evidence_refs']=['E4']
    v3.validate(v,p[bid])
    assert not smoke.audit_label(v,a['expected'][bid],p[bid])['citation_pass']


def test_grammar_forbids_cross_source_selection(selected):
    p,_,a=selected;bid='v3_control_3';v=good(p[bid],a['expected'][bid])
    v['steps']['1']['evidence_refs']=['R1']
    parser=v3.schema_parser(p[bid])
    for ch in json.dumps(v,separators=(',',':')):
        if ch not in parser.get_allowed_characters():
            break
        parser=parser.add_character(ch)
    else:
        pytest.fail('Wrong-source ID reached a complete JSON grammar')


def test_full_calibration_cannot_bypass_reference_screen():
    with pytest.raises(ValueError,match='closed'):
        worker.run(v3.CONFIG,'calibration','primary',0)


def test_real_tokenizers_constrain_source_ids_and_finish(selected,real_tokenizer):
    import torch
    tokenizer,data=real_tokenizer;p,_,a=selected;packet=p['v3_control_3'];v=good(packet,a['expected']['v3_control_3'])
    prompt=tokenizer.apply_chat_template(v3.messages(packet),tokenize=True,add_generation_prompt=True)
    callback=v3.batch_constraint(data,[packet])
    ids=feed_tokens(callback,0,tokenizer,prompt,json.dumps(v,separators=(',',':')))
    assert tokenizer.eos_token_id in callback(0,torch.tensor(ids))
    assert v3.parse_validate(tokenizer.decode(ids[len(prompt):],skip_special_tokens=True,clean_up_tokenization_spaces=False),packet)==v


def test_full_authenticated_reader_and_completed_resume(selected,tmp_path,monkeypatch):
    import transformers
    p,k,a=selected
    plan=io.read(smoke.CONFIG); plan['root']=str(tmp_path/'smoke');cfg=tmp_path/'config.json';io.atomic(cfg,plan)
    smoke.prepare(cfg)
    c,root,repair,packets,keys,inventory,inputs,_=smoke.context(cfg)
    for role in ('primary','secondary'):
        path=root/f'judgments/calibration_{role}_0.jsonl';path.parent.mkdir(parents=True,exist_ok=True)
        identity=worker.worker_identity(c,repair,inputs[role,0],'calibration',role,0);h=v1.digest(identity)
        tok=v3.load_tokenizer(c,role); records=[];events=[]
        for bid,packet in packets.items():
            value=good(packet,a['expected'][bid]) if packet['task']=='process' else {'faithful':keys[bid]['faithful'],'reason':'Known diagnostic label.'}
            _,meta=v3.render_prompt(packet,0,None,tok);raw=v1.canonical(value)
            events.extend([{'event':'allocated','blind_id':bid,'attempt':0,'identity_sha256':h,**meta,'retry_feedback':None},
                           {'event':'finished','blind_id':bid,'attempt':0,'identity_sha256':h,'raw_text':raw,'parse_ok':True,'feedback':None,'error':'','prompt_tokens':meta['prompt_tokens'],'output_tokens':len(tok.encode(raw,add_special_tokens=False))+1,'stop_reason':'eos'}])
            records.append({'schema_version':v3.VERSION,'blind_id':bid,'packet_sha256':v1.digest(packet),'identity_sha256':h,'parse_ok':True,'judgment':value,'error':'','attempt':0})
        path.write_text(''.join(v1.canonical(x)+'\n' for x in records),encoding='utf-8')
        path.with_suffix('.attempts.jsonl').write_text(''.join(v1.canonical(x)+'\n' for x in events),encoding='utf-8')
        io.atomic(path.with_suffix('.identity.json'),identity)
        io.atomic(path.with_suffix('.manifest.json'),{'identity_sha256':h,'schema_version':v3.VERSION,'status':'COMPLETE','expected':18,'completed':18,'valid':18,'allocated_attempts':18,'elapsed_seconds':10.,'output_sha256':v1.sha(path),'attempts_sha256':v1.sha(path.with_suffix('.attempts.jsonl'))})
    def forbidden(*args,**kwargs):raise AssertionError('No weights/GPU on completed resume')
    monkeypatch.setattr(transformers.AutoModelForCausalLM,'from_pretrained',forbidden)
    monkeypatch.setattr(worker,'resource_preflight',forbidden)
    assert smoke.resume_check(cfg)['status']=='PASS'
    report=smoke.analyze(cfg)
    assert report['primary_metric']['local_audit_matches']==28
    assert report['formal_calibration_pass'] is None and report['main_enabled'] is False
    assert smoke.analyze(cfg)==report
    path=root/'judgments/calibration_primary_0.jsonl'
    path.write_text(path.read_text()+'{}\n')
    with pytest.raises(ValueError,match='hash'):smoke.load(cfg)

def test_worker_retries_with_all_feedback_and_resumes(selected, tmp_path, monkeypatch):
    """Exercise the complete durable production loop with stubbed generation."""
    import torch
    import transformers
    from scripts import judge_cycle10p_process_v3 as worker

    packets,_,audit=selected
    bid='22c91f33d3f80664baca5341';packet=packets[bid];value=good(packet,audit['expected'][bid])
    source, out = tmp_path / 'source', tmp_path / 'v2'
    (source / 'data').mkdir(parents=True)
    inp = source / 'data/calibration_primary_0.jsonl'
    inp.write_text(json.dumps(packet) + '\n')
    original_hash = v1.sha(inp)
    c, _ = v1.config()
    c['runtime'].update(model_placement='balanced',single_record_prefill_threshold=3000,cuda_allocator='expandable_segments:True')
    c['judge']['max_input_tokens']=20000
    c['judge']['max_new_tokens']=3000
    c.update(source_packet_root=str(source), revision={'allowed_phases': ['calibration']})
    monkeypatch.setattr(v3, 'configuration', lambda cfg: (c, out))
    monkeypatch.setattr(v3, 'repair_identity', lambda *args, **kwargs: {'schema_version': v3.VERSION})
    monkeypatch.setattr(v3, 'tokenizer_data', lambda tokenizer: None)
    monkeypatch.setattr(worker, 'resource_preflight', lambda *args: {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    seen = []

    class Encoded(dict):
        def __getattr__(self, key):
            return self[key]

        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 1

        def apply_chat_template(self, msg, **kwargs):
            seen.append(json.loads(msg[1]['content']))
            return json.dumps(msg)

        def __call__(self, text, **kwargs):
            ids = [ord(c) + 2 for c in text] if isinstance(text, str) else [[9] for _ in text]
            return Encoded(input_ids=ids if isinstance(text, str) else torch.tensor(ids))

        def decode(self, ids, **kwargs):
            return ''.join(chr(i - 2) for i in ids if i > 1)

    class Model:
        hf_device_map = {'': 'cuda:0'}
        device = 'cpu'

        def eval(self):
            pass

    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *args, **kwargs: Model())
    wrong_link, wrong_quote = copy.deepcopy(value), copy.deepcopy(value)
    wrong_link['steps']['1']['response_refs']=[]
    wrong_link['steps']['2']['evidence_refs']=[]
    wrong_quote['answer']={'status':'PRESENT','ref':'NONE'}
    responses = iter([wrong_link, wrong_quote, value])

    def generate(model, encoded, packets, data, tokenizer, max_new):
        raw = json.dumps(next(responses))
        return torch.tensor([encoded.input_ids[0].tolist() + [ord(c) + 2 for c in raw] + [1]])

    # Bypass the mask deliberately here to inject post-generation failures; the
    # separate real-tokenizer tests verify that production generate uses it.
    monkeypatch.setattr(worker, 'generate_batch', generate)
    worker.run_prepared(c,out,{'schema_version':v3.VERSION},inp,'calibration','primary',0)
    assert len(seen)==3 and 'validation_corrections' not in seen[0]
    assert len(seen[1]['validation_corrections']['errors'])==2
    assert seen[2]['validation_corrections']['errors'][0]['path']=='$.answer.ref'
    path = out / 'judgments/calibration_primary_0.jsonl'
    rows = list(v1.rows(path))
    assert len(rows) == 1 and rows[0]['judgment'] == value and rows[0]['attempt'] == 2
    events = list(v1.rows(path.with_suffix('.attempts.jsonl')))
    assert len(events) == 6 and events[-2]['retry_feedback']['errors'][0]['code']=='witness_required'
    worker.run_prepared(c,out,{'schema_version':v3.VERSION},inp,'calibration','primary',0)
    assert seen[3:] == seen[:3]  # Replay stored prompts; do not generate again.
    assert len(list(v1.rows(path))) == 1 and v1.sha(inp) == original_hash


def test_prompt_keeps_source_order_past_nine_spans(selected):
    packets,_,_=selected
    packet=copy.deepcopy(packets['v3_control_3'])
    packet['payload']['response']='\n'.join(f'Sentence {i}.' for i in range(1,15))
    packet['payload']['context']=packet['payload']['response']
    message=v3.messages(packet)[1]['content'];data=json.loads(message)['data']
    assert list(data['response_spans'])==[f'R{i}' for i in range(1,15)]
    assert list(data['context_spans'])==[f'E{i}' for i in range(1,15)]
    assert message.index('"E2"')<message.index('"E10"')
    assert message==v3.messages(packet)[1]['content']


@pytest.mark.parametrize('lengths,expected_size', [([100,3000],2),([100,3001],1),([4000,100],1)])
def test_long_prefill_microbatch_retains_records_and_budget(monkeypatch,lengths,expected_size):
    from collections import Counter
    packets=[{'blind_id':'a'},{'blind_id':'b'},{'blind_id':'c'}]
    config={'judge':{'batch_size':2},'runtime':{'single_record_prefill_threshold':3000}}
    mapping=dict(zip(['a','b'],lengths))
    monkeypatch.setattr(v3,'render_prompt',lambda p,*args:('',{'prompt_tokens':mapping[p['blind_id']]}))
    attempts=Counter();batch,rest=worker.bounded_batch(packets,config,attempts,{},None)
    assert len(batch)==expected_size and batch+rest==packets
    assert sum(attempts.values())==0
