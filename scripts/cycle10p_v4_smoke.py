"""One bounded, source-authenticated v4 smoke; no full evaluation entrypoint."""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_common as v1, cycle10p_v2_artifacts as io
from scripts import cycle10p_process_v3 as v3, cycle10p_v3_smoke as old
from scripts import cycle10p_process_v4 as contract, judge_cycle10p_process_v4 as worker

CONFIG=contract.CONFIG
CODE=['scripts/cycle10p_process_v4.py','scripts/judge_cycle10p_process_v4.py',
      'scripts/cycle10p_v4_smoke.py','tests/test_cycle10p_process_v4.py']


def context(cfg=CONFIG, *, models=False, prepared=True):
    plan=io.read(cfg)
    v1.require(plan['scope']==contract.VERSION,'scope')
    v1.require(plan['cases']==22 and plan['challenge_cases']==8 and plan['tasks_per_role']==66,'frozen sample counts')
    v1.require(plan['max_worker_seconds']==2700 and plan['minimum_challenge_matches']==14,'frozen budget/threshold')
    base, oldroot, old_identity, original, keys, inventory, _, _=old.context(models=models)
    root=Path(plan['root'])
    for protected in [oldroot,Path(base['source_packet_root']),Path('outputs/selective_disengagement_cycle10p_process_v3_smoke_20261003')]:
        a,b=root.resolve(),protected.resolve()
        v1.require(not a.is_relative_to(b) and not b.is_relative_to(a),'protected output overlap')
    audit=io.read(plan['audit']); cases=audit['cases']
    v1.require(len(cases)==22 and len({x['id'] for x in cases})==22,'case uniqueness/count')
    v1.require(Counter(x['split'] for x in cases)=={'regression':14,'challenge':8},'split changed')
    for case in cases:
        p=case['packet']; v3.slots(p)
        old.reference_check(p,case['reference_audit'])
        if case['split']=='regression':
            v1.require(p==original[case['id']],'original source changed')
        v1.require(case['accepted_answers'] and p['payload']['subgoals'][-1]['answer'] in case['accepted_answers'],'gold endpoint mismatch')
        e=case['expected']; cats=v3.catalogs(p)['response']
        v1.require(len(e['states'])==len(p['payload']['subgoals'])==len(e['links'])==len(e['response_ref_any']),'audit target count')
        for ref in [e['first_answer_ref'],e['first_correct_ref']]:
            v1.require(ref is None or ref in cats,'invalid expected answer occurrence')
    packets={}; private={}
    for case in cases:
        for kind in contract.KINDS:
            p=contract.packet(case,kind); bid=p['blind_id']
            v1.require(bid not in packets,'packet collision'); packets[bid]=p
            private[bid]={'case_id':case['id'],'kind':kind,'split':case['split']}
    packets=dict(sorted(packets.items()))
    c=copy.deepcopy(base); c['root']=str(root)
    c['judge']['max_new_tokens']=512
    c['runtime'].update(max_stage_seconds=2700,exclude_gpus=plan['exclude_gpus'],
        primary_groups=plan['primary_groups'],secondary_groups=plan['secondary_groups'],
        model_placement='balanced',single_record_prefill_threshold=3000,cuda_allocator='expandable_segments:True')
    chosen=plan['primary_groups'][0]+plan['secondary_groups'][0]
    v1.require(len(chosen)==len(set(chosen)) and not set(chosen)&set(plan['exclude_gpus']),'GPU overlap/exclusion')
    c['revision']['allowed_phases']=['calibration']
    token_dir=Path(plan['subject_tokenizer'])
    token_files={str(p):v1.sha(p) for p in token_dir.iterdir() if p.is_file() and
                 (p.name.startswith('tokenizer') or p.name in {'special_tokens_map.json','vocab.json','merges.txt'})}
    v1.require(token_files,'missing subject tokenizer files')
    identity={**old_identity,'schema_version':contract.VERSION,'v3_identity':old_identity,
              'config_sha256':v1.sha(cfg),'audit_sha256':v1.sha(plan['audit']),
              'v4_code_hashes':{p:v1.sha(p) for p in CODE},'subject_tokenizer_hashes':token_files,
              'prompt_hashes':{k:v1.digest(v) for k,v in contract.PROMPTS.items()},
              'packets_sha256':v1.digest(packets),'private_index_sha256':v1.digest(private),
              'runtime':c['runtime'],'judge_settings':c['judge']}
    inputs={role:root/f'data/calibration_{role}_0.jsonl' for role in ('primary','secondary')}
    if prepared:
        v1.require(io.read(root/'runtime/identity.json')==identity,'v4 execution identity changed')
        for path in inputs.values(): v1.require(list(io.rows(path))==list(packets.values()),'v4 frozen packets changed')
    return c,root,identity,packets,cases,private,inputs,inventory


def subject_tokenizer(cfg=CONFIG):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(io.read(cfg)['subject_tokenizer'],local_files_only=True,use_fast=True)
    v1.require(t.is_fast,'offset-aware subject tokenizer required')
    return t


def prepare(cfg=CONFIG):
    c,root,identity,packets,cases,private,inputs,inventory=context(cfg,models=True,prepared=False)
    payload=''.join(v1.canonical(p)+'\n' for p in packets.values()).encode('utf-8')
    for path in inputs.values():
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists(): v1.require(path.read_bytes()==payload,'input already differs')
        else:
            with path.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    io.immutable(root/'runtime/identity.json',identity)
    io.immutable(root/'runtime/private_index.json',private)
    maxima={}
    for role in ('primary','secondary'):
        t=contract.load_tokenizer(c,role)
        maxima[role]=max(contract.render_prompt(p,0,None,t)[1]['prompt_tokens'] for p in packets.values())
        v1.require(maxima[role]<=c['judge']['max_input_tokens'],'input exceeds limit')
    tokenizer=subject_tokenizer(cfg)
    mechanical={case['id']:{'duplicates':contract.literal_duplicates(case['packet']['payload']['response']),
                           'retokenized_tokens':len(tokenizer(case['packet']['payload']['response'],add_special_tokens=False).input_ids)} for case in cases}
    for case in cases:
        v1.require(bool(mechanical[case['id']]['duplicates'])==case['expected']['literal_duplicate'],'literal-duplicate control failed')
    report={'status':'PREPARED','records_per_judge':len(packets),'cases':len(cases),
            'challenge_cases':8,'maximum_attempts':396,'max_prompt_tokens':maxima,
            'identity_sha256':v1.digest(identity),'mechanical':mechanical,'model_forward_calls':0,
            'formal_calibration_enabled':False,'main_enabled':False}
    io.immutable(root/'runtime/preflight.json',report)
    return report


def run(cfg,role):
    c,root,identity,_,_,_,inputs,_=context(cfg,models=True)
    contract.load_dependencies()
    worker.run_prepared(c,root,identity,inputs[role],'calibration',role,0)


def load(cfg=CONFIG):
    c,root,identity,packets,cases,private,inputs,inventory=context(cfg,models=True)
    judges={}; manifests={}; ledgers={}
    for role in ('primary','secondary'):
        path=root/f'judgments/calibration_{role}_0.jsonl'
        expected=worker.worker_identity(c,identity,inputs[role],'calibration',role,0)
        v1.require(io.read(path.with_suffix('.identity.json'))==expected,'worker identity mismatch')
        ident=v1.digest(expected); manifest=io.read(path.with_suffix('.manifest.json'))
        v1.require(manifest['status']=='COMPLETE' and manifest['identity_sha256']==ident and manifest['schema_version']==contract.VERSION,'incomplete/changed manifest')
        v1.require(manifest['output_sha256']==v1.sha(path) and manifest['attempts_sha256']==v1.sha(path.with_suffix('.attempts.jsonl')),'output hashes changed')
        events=list(io.rows(path.with_suffix('.attempts.jsonl'))); t=contract.load_tokenizer(c,role)
        attempts,finished,feedback=worker.restore_events(events,packets,ident,3,judge=c['judge'],tokenizer=t)
        rows=v1.unique(io.rows(path),'blind_id'); v1.require(set(rows)==set(packets),'terminal coverage')
        for bid,row in rows.items():
            worker.validate_record(row,packets[bid],ident,attempts,finished,3,judge=c['judge'],tokenizer=t,feedback=feedback.get(bid))
        counts={'expected':66,'completed':66,'valid':sum(x['parse_ok'] for x in rows.values()),'allocated_attempts':sum(attempts.values())}
        v1.require(all(manifest[k]==v for k,v in counts.items()),'manifest counter mismatch')
        judges[role]=rows; manifests[role]=manifest; ledgers[role]=events
    return c,root,identity,cases,private,judges,manifests,ledgers


def resume_check(cfg=CONFIG):
    _,root,_,_,_,_,manifests,_=load(cfg)
    first=root/'runtime/first_completion.json'
    if first.exists():
        saved=io.read(first)
        v1.require(all(saved[r][k]==manifests[r][k] for r in manifests for k in
                       ('identity_sha256','output_sha256','attempts_sha256')),'first-completion evidence changed')
    else:
        io.immutable(first,manifests)
    paths=[root/f'judgments/calibration_{r}_0{s}' for r in ('primary','secondary') for s in ('.jsonl','.attempts.jsonl')]
    before={str(p):v1.sha(p) for p in paths}
    for role in ('primary','secondary'): run(cfg,role)
    load(cfg)
    after={str(p):v1.sha(p) for p in paths}; v1.require(before==after,'resume changed durable outputs')
    result={'status':'PASS','before':before,'after':after,'new_attempts':0}
    io.immutable(root/'runtime/resume_check.json',result)
    return result


def audit_case(case, measured, values):
    expected=case['expected']
    checks={key:measured[key]==expected[key] for key in ('states','links','first_answer_ref','first_correct_ref','final_answer_status')}
    checks['literal_duplicate']=bool(measured['literal_duplicates'])==expected['literal_duplicate']
    checks['stage_consistency']=measured['answer_stages_consistent']
    witnesses=[]
    for i,s in enumerate(values['target_expression']['steps'].values()):
        allowed=expected['response_ref_any'][i]
        # No vacuous citation success: non-ABSENT claims require adjudicated witnesses.
        if expected['states'][i] in {'SUPPORTED','ERROR'}:
            witnesses.append(bool(allowed) and bool(set(s['response_refs'])&set(allowed)))
    checks['witnesses']=all(witnesses)
    return {'pass':all(checks.values()),'checks':checks}


def analyze(cfg=CONFIG):
    _,root,identity,cases,private,judges,_,ledgers=load(cfg)
    v1.require(io.read(root/'runtime/resume_check.json')['status']=='PASS','resume check required')
    completion=io.read(root/'runtime/first_completion.json'); tokenizer=subject_tokenizer(cfg)
    records=[]; role_reports={}
    for role,rows in judges.items():
        role_records=[]
        for case in cases:
            chosen={kind:rows[contract.packet(case,kind)['blind_id']] for kind in contract.KINDS}
            valid=all(r['parse_ok'] for r in chosen.values())
            item={'role':role,'case_id':case['id'],'split':case['split'],'valid':valid,
                  'source_metadata':case.get('source_metadata',{}),'audit':{'pass':False},'metrics':None}
            if valid:
                values={kind:r['judgment'] for kind,r in chosen.items()}
                item['metrics']=contract.metrics(case,values,tokenizer)
                item['audit']=audit_case(case,item['metrics'],values)
                item['false_supported_targets']=[i+1 for i,(actual,expected) in enumerate(zip(item['metrics']['states'],case['expected']['states'])) if actual=='SUPPORTED' and expected!='SUPPORTED']
            role_records.append(item)
        records.extend(role_records)
        finished=[e for e in ledgers[role] if e['event']=='finished']
        role_reports[role]={'requested_tasks':66,'valid_tasks':sum(r['parse_ok'] for r in rows.values()),
            'attempts':sum(e['event']=='allocated' for e in ledgers[role]),'generated_tokens_including_retries':sum(e['output_tokens'] for e in finished),
            'stop_reasons':dict(Counter(e['stop_reason'] for e in finished)),
            'validation_errors':dict(Counter(x['code'] for e in finished if not e['parse_ok'] for x in e['feedback']['errors'])),
            'elapsed_seconds_including_load':completion[role]['elapsed_seconds'],
            'splits':{split:{'requested':sum(r['split']==split for r in role_records),
                'complete_matches':sum(r['split']==split and r['audit']['pass'] for r in role_records),
                'component_matches':dict(Counter(k for r in role_records if r['split']==split for k,v in r['audit'].get('checks',{}).items() if v))}
                for split in ('regression','challenge')}}
    primary=sum(r['split']=='challenge' and r['audit']['pass'] for r in records)
    critical=[]
    case_map={c['id']:c for c in cases}
    for r in records:
        case=case_map[r['case_id']]
        if case.get('critical_absent_target'):
            if not r['valid'] or any(r['metrics']['states'][i-1]!='ABSENT' for i in case['critical_absent_target']):
                critical.append({'role':r['role'],'case_id':r['case_id'],'reason':'absent-target control failed'})
        if case.get('critical_endpoint') and (not r['valid'] or r['metrics']['final_answer_status']!=case['expected']['final_answer_status']):
            critical.append({'role':r['role'],'case_id':r['case_id'],'reason':'endpoint-separation control failed'})
    report={'scope':contract.VERSION,'status':'SMOKE_PASS' if primary>=14 and not critical else 'MEASUREMENT_NO_GO',
        'primary_metric':{'challenge_complete_matches':primary,'requested':16,'minimum':14},
        'critical_failures':critical,'roles':role_reports,'identity_sha256':v1.digest(identity),
        'records':records,'formal_calibration_enabled':False,'main_enabled':False,
        'semantic_redundancy_status':'NOT_MEASURED','scientific_SER_process_effect':'UNTESTED',
        'limitations':['Local authored challenge truth, not independent human gold or representative test sample.',
                       'Old failure cases are development regressions, not held-out evidence.',
                       'Target coverage does not certify all response assertions or hidden reasoning.',
                       'First-answer positions are source-unit starts, not exact answer-token onset.',
                       'Literal repetition is not semantic redundancy or unnecessary text.']}
    io.immutable(root/'analyses/smoke.json',report)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['prepare','run','resume-check','analyze'])
    ap.add_argument('--config',type=Path,default=CONFIG); ap.add_argument('--role',choices=['primary','secondary'])
    args=ap.parse_args()
    if args.action=='run':
        if not args.role: ap.error('run requires --role')
        result=run(args.config,args.role)
    else: result={'prepare':prepare,'resume-check':resume_check,'analyze':analyze}[args.action](args.config)
    if result is not None: print(v1.canonical(result))
