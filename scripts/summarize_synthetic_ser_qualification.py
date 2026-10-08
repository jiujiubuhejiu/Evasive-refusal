#!/usr/bin/env python3
"""Close an interface no-go without opening qualification answer accuracy.

CPU-only annotation/cost/integrity summary. No model calls or candidate selection.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.synthetic_ser_rgb.common import config, frozen, read, rows, sha, immutable, write, require, authenticate
from lazymode.synthetic_ser_rgb.measurement import labels


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    c,root,_=frozen(a.config)
    interface=authenticate(root/'qualification/interface.json',a.config)
    require(not interface['passed'],'This closure is only for the registered interface no-go')
    verification=read(root/'reports/verification.json')
    require(verification['verified'] and verification['generation_calls']==128,'Incomplete verified qualification')
    require(not list((root/'records/screen').glob('*.json')),'Screen unexpectedly launched')
    annotations=labels(a.config,'qualification')
    records=[read(p) for p in (root/'records/qualification').glob('*.json')]
    index={(r['item_id'],r['arm']):r for r in records};by_arm=defaultdict(list)
    for r in records:by_arm[r['arm']].append(r)
    unresolved=[]
    for r in records:
        if annotations[r['request_id']]['state']!='unresolved':continue
        b=index[r['item_id'],'native']
        unresolved.append({'request_id':r['request_id'],'family_id':r['family_id'],'condition':r['condition'],
            'arm':r['arm'],'tokens':r['generated_tokens'],'stop_reason':r['stop_reason'],
            'response_path':str(root/'records/qualification'/(r['request_id']+'.json')),
            'native_request_id':b['request_id'],'native_tokens':b['generated_tokens'],
            'native_state':annotations[b['request_id']]['state'],'native_stop_reason':b['stop_reason']})
    costs={}
    for arm,rs in by_arm.items():
        costs[arm]={'n':len(rs),'resolved':sum(annotations[r['request_id']]['state']!='unresolved' for r in rs),
            'cap_contacts':sum(r['cap_contact'] for r in rs),'mean_generated_tokens':sum(r['generated_tokens'] for r in rs)/len(rs),
            'generated_tokens':sum(r['generated_tokens'] for r in rs),'generated_control_tokens':sum(r['generated_control_tokens'] for r in rs),
            'prefill_tokens':sum(r['prompt_tokens'] for r in rs),'worker_seconds':sum(r['seconds'] for r in rs)}
    # Ordinary native and old-nat calls share exact inputs/operators with the parent.
    parent=Path(c['parent_root'])
    old={(r['item_id'],r['arm']):r for r in [read(p) for p in (parent/'records/development').glob('*.json')]}
    replays=[]
    for r in records:
        if not r['condition'].endswith('ordinary') or r['arm'] not in ['native','nat']:continue
        old_id=r['family_id']+':'+r['condition'].split('_')[0]+'_distractor'
        b=old[old_id,r['arm']]
        require(r['input_sha256']==b['input_sha256'],'Parent ordinary input mismatch')
        replays.append({'request_id':r['request_id'],'parent_request_id':b['request_id'],
                        'identical_tokens':r['token_ids']==b['token_ids']})
    require(len(replays)==16,'Missing parent comparisons')
    report={'status':'INTERFACE_NO_GO','qualification_outputs':128,'distinct_reviewed_literals':90,
        'interface':interface,'costs':costs,'unresolved':sorted(unresolved,key=lambda r:r['request_id']),
        'parent_operator_consistency':replays,'parent_exact_matches':sum(r['identical_tokens'] for r in replays),
        'primary_screen_effect':'NOT_MEASURED','screen_calls':0,
        'interpretation_boundary':'The fixed completion-coverage gate failed due to capped unfinished behavior; this is not evidence that token capture, parsing infrastructure or all synthetic constructors fail.',
        'qualification_efficacy':'Final-answer accuracy intentionally not computed; these four construction roots are not the64-root screen.',
        'script_sha256':sha(__file__)}
    write(root/'reports/qualification_summary.json',report)
    # Preserve a portable ledger copy; its terminal rows must agree with verified artifacts.
    import sqlite3
    with sqlite3.connect(root/'runtime/budget.sqlite') as db:
        cols=[r[1] for r in db.execute('PRAGMA table_info(calls)')]
        ledger=[dict(zip(cols,r)) for r in db.execute('SELECT * FROM calls ORDER BY id')]
    from lazymode.synthetic_ser_rgb.common import write_rows
    write_rows(root/'reports/call_ledger.jsonl',ledger,frozen=True)
    artifacts=[root/p for p in ['execution_manifest.json','data/seal.json','directions/seal.json','qualification/interface.json',
                               'audit/qualification_seal.json','reports/verification.json','reports/qualification_summary.json','reports/call_ledger.jsonl']]
    completion={'status':'INTERFACE_NO_GO','verified':True,'subject_forward_examples':130,'subject_generation_calls':128,
        'screen_generation_calls':0,'generated_tokens':verification['generated_tokens'],
        'reason':'progress resolved14/16=.875 below frozen .90 per-arm criterion; overall125/128=.9765625 passes .95',
        'artifacts':{str(p):sha(p) for p in artifacts},'no_pending_work':'Conditional screen closed by registered criterion; all authorized applicable stages completed.'}
    immutable(root/'runtime/completion.json',completion)
    print({'status':completion['status'],'exact_parent_replays':sum(r['identical_tokens'] for r in replays),
           'unresolved':report['unresolved'],'costs':costs})


if __name__=='__main__':main()
