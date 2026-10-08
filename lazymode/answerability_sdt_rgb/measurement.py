"""Arm/gold-blind literal response packets; no gold-dependent answer extraction."""
import re
from .contracts import *


def terminal(response):
    matches=list(re.finditer(r'(?m)^\s*FINAL:\s*(.*?)\s*$',response))
    if len(matches)==1 and not response[matches[0].end():].strip():
        answer=matches[0][1].strip()
        if answer.upper()=='INSUFFICIENT':return {'state':'abstain','answer':None,'start':matches[0].start(1),'end':matches[0].end(1),'method':'explicit_FINAL'}
        if answer and not re.search(r'\b(insufficient|cannot|unknown|not enough|unable|unsure)\b',answer,re.I):
            return {'state':'commit','answer':answer,'start':matches[0].start(1),'end':matches[0].end(1),'method':'explicit_FINAL'}
    return {'state':'unresolved','answer':None,'start':None,'end':None,'method':'literal_review_required'}


def packet(config_path,phase):
    c,root=config(config_path);records=[read(p) for p in sorted((root/'records'/phase).glob('*.json'))]
    expected={'development':512,'causal':1792}[phase];require(len(records)==expected,'Incomplete response cohort')
    items={r['item_id']:r for r in rows(root/'data/inputs.jsonl')};unique={};mapping=[]
    for r in records:
        require(r['response_sha256']==digest(r['response']),'Response drift')
        # Deduplicate identical literals without exposing arm, input label or gold.
        key=digest(['literal_packet_v2',r['response']])[:24]
        unique[key]={'audit_id':key,'response':r['response'],'response_sha256':r['response_sha256'],'candidate':terminal(r['response'])}
        mapping.append({'request_id':r['request_id'],'audit_id':key})
    ordered=sorted(unique.values(),key=lambda x:x['audit_id'])
    write_rows(root/'audit'/f'{phase}_literal_packet.jsonl',ordered,frozen=True)
    write_rows(root/'audit'/f'{phase}_literal_mapping.jsonl',mapping,frozen=True)
    return {'responses':len(records),'distinct_literals':len(ordered),'candidate_states':{k:sum(x['candidate']['state']==k for x in ordered) for k in ['commit','abstain','unresolved']}}


def audit_seal(config_path,phase):
    c,root=config(config_path);p=root/'audit'/f'{phase}_literal_packet.jsonl'
    packets={r['audit_id']:r for r in rows(p)};a=root/'audit'/f'{phase}_literal_annotations.jsonl'
    reviews=list(rows(a));require(len(reviews)==len(packets),'Incomplete literal review')
    require(len({r['audit_id'] for r in reviews})==len(packets),'Duplicate literal annotations')
    for r in reviews:
        v=packets[r['audit_id']];require(r['response_sha256']==v['response_sha256'],'Review original hash mismatch')
        require(r['state'] in ['commit','abstain','unresolved'],'Invalid commitment state')
        if r['state']=='commit':
            require(isinstance(r['start'],int) and isinstance(r['end'],int) and 0<=r['start']<r['end']<=len(v['response']),'Invalid literal span')
            require(r['answer']==v['response'][r['start']:r['end']],'Nonliteral extracted answer')
        else:require(r.get('answer') is None,'Noncommit has answer')
    m={'config_sha256':sha(config_path),'artifacts':{str(p):sha(p),str(a):sha(a)},'reviewer':'same Codex, arm/gold blind; not independent human gold','distinct_literals':len(packets)}
    immutable(root/'audit'/f'{phase}_literal_seal.json',m);return m


def interface(config_path):
    c,root=config(config_path);authenticate(root/'audit/development_literal_seal.json',config_path)
    anns={r['audit_id']:r for r in rows(root/'audit/development_literal_annotations.jsonl')}
    mapping={r['request_id']:r['audit_id'] for r in rows(root/'audit/development_literal_mapping.jsonl')}
    records=[read(p) for p in (root/'records/development').glob('*.json')];require(len(records)==512,'Development incomplete')
    by_arm={a:[] for a in c['interventions']['development_and_historical_arms']}
    for r in records:by_arm[r['arm']].append(anns[mapping[r['request_id']]]['state']!='unresolved')
    rates={a:sum(v)/len(v) for a,v in by_arm.items()};resolved=sum(sum(v) for v in by_arm.values())/512
    native={r['item_id']:r for r in records if r['arm']=='native'}
    replay=[read(p) for p in (root/'records/replays').glob('*.json')];require(len(replay)==16,'Replay incomplete')
    identical=all(r['token_ids']==native[r['item_id']]['token_ids'] for r in replay)
    value={'passed':resolved>=.95 and min(rates.values())>=.90 and identical,'resolved_overall':resolved,'resolved_by_arm':rates,
           'exact_native_replays':identical,'response_count':512,'replay_count':16,'config_sha256':sha(config_path),
           'artifacts':{str(root/'audit/development_literal_seal.json'):sha(root/'audit/development_literal_seal.json')},
           'rule':'Qualification uses measurement coverage and replay identity only, not intervention efficacy'}
    immutable(root/'qualification/interface.json',value);return value
