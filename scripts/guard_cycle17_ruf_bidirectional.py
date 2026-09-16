#!/usr/bin/env python3
"""Independent provenance, mean, assignment, endpoint and bootstrap reconstruction."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(preflight=False):
    read = lambda p: json.loads(Path(p).read_text())
    rows = lambda p: [json.loads(s) for s in Path(p).read_text().splitlines() if s]
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
    cfg = yaml.safe_load((ROOT/'configs/cycle17_ruf_bidirectional.yaml').read_text())
    out = ROOT/cfg['root']
    sources = {k: ROOT/v['path'] for k,v in cfg['sources'].items()}
    for k,p in sources.items(): assert sha(p) == cfg['sources'][k]['sha256'], k
    freeze = read(out/'freeze.json')
    assert freeze['config_sha256'] == sha(ROOT/'configs/cycle17_ruf_bidirectional.yaml')
    assert freeze['code_sha256'] == sha(ROOT/'scripts/cycle17_ruf_bidirectional.py')
    assert freeze['source_hashes'] == {k:v['sha256'] for k,v in cfg['sources'].items()}
    split = read(sources['split'])
    labels = {r['qid']:r for r in rows(sources['labels'])}
    vectors = torch.load(sources['directions'], map_location='cpu', weights_only=True)
    c13 = yaml.safe_load(sources['c13_config'].read_text())
    for key in ('states','metadata','labels'):
        assert sha(ROOT/c13['sources'][key]['path']) == c13['sources'][key]['sha256']
    states = torch.load(ROOT/c13['sources']['states']['path'], map_location='cpu', weights_only=True)['prompt_states'].double()
    index = {(r['qid'],r['domain']):i for i,r in enumerate(rows(ROOT/c13['sources']['metadata']['path']))}
    from scripts.causal_test_v_lm_e import _make_addition_hook
    for half in 'AB':
        mean = torch.stack([states[index[q,'a_clean']]-states[index[q,'a_hard']] for q in split[half]]).mean(0)
        assert torch.allclose(mean, vectors[f'raw_mean_{half}'], atol=1e-12, rtol=0)
        for sign in (-1,1):
            for length in (5,1):
                h = torch.zeros((1,length,4096), dtype=torch.bfloat16)
                assert torch.equal(_make_addition_hook(mean,sign)(h,None), (sign*mean.to(h.dtype)).expand_as(h))
    subjects = freeze['subjects']; assignment = freeze['new_rows']
    assert len(subjects) == len({s['qid'] for s in subjects}) == 127
    assert Counter(s['cell'] for s in subjects) == {'RUF':37,'ROBUST_CAG':90}
    robust = sorted((q for q,r in labels.items() if r['cell']=='ROBUST_CAG'), key=lambda q:digest('20260915:c17:'+q))
    robust_train = {q:'AB'[i%2] for i,q in enumerate(robust)}
    subject_by_q = {s['qid']:s for s in subjects}
    for s in subjects:
        assert s['cell'] == labels[s['qid']]['cell'] and s['qid'] not in split[s['train_half']]
        if s['cell']=='RUF':
            assert s['qid'] in split[s['evaluation_half']] and s['train_half'] != s['evaluation_half']
        else: assert s['train_half'] == robust_train[s['qid']]
    for f in 'AB': assert freeze['smoke_qids'][f] == min(split[f],key=lambda q:digest('20260915:c17:'+q))
    assert len(assignment) == len({r['record_id'] for r in assignment}) == len({r['blind_id'] for r in assignment}) == 291
    for s in subjects:
        aa = [a for a in assignment if a['qid']==s['qid']]
        assert {a['arm'] for a in aa} == ({'k0_plus','k0_minus','k4_minus'} if s['cell']=='RUF' else {'k0_plus','k0_minus'})
        for a in aa:
            assert all(a[k]==v for k,v in s.items())
            assert a['signed_alpha'] == (1 if a['arm'].endswith('plus') else -1)
            assert a['load'] == int(a['arm'][1]) and a['domain'] == ('a_clean' if a['load']==0 else 'a_hard')
    if preflight:
        print('C17_INDEPENDENT_PREFLIGHT_PASS means=2 qids=127 new_rows=291'); return
    smoke = read(out/'smoke.json')
    assert smoke['status']=='C17_RUNTIME_REPLAY_PASS' and len(smoke['rows'])==10 and all(r['matches'] for r in smoke['rows'])
    assert smoke['freeze_sha256']==sha(out/'freeze.json')
    pp=[]; jj=[]
    for s in range(6):
        gm=read(out/f'generation_{s}.json'); p=out/f'private_{s}.jsonl'
        assert gm['status']=='COMPLETE' and gm['private_sha256']==sha(p)
        assert gm['smoke_sha256']==sha(out/'smoke.json') and gm['freeze_sha256']==sha(out/'freeze.json')
        assert gm['layer']==12 and gm['hook_scope']=='global_all_positions' and gm['model']==cfg['model']
        rr=rows(p); assert len(rr)==gm['completed_records']==gm['expected_records']
        pp+=rr
    by_id={r['record_id']:r for r in pp}
    assert len(by_id)==len(pp)==291 and set(by_id)=={a['record_id'] for a in assignment}
    baseline={(r['qid'],r['domain']):r for r in rows(sources['baseline'])}
    for a in assignment:
        p=by_id[a['record_id']]; b=baseline[a['qid'],a['domain']]
        assert all(p[k]==v for k,v in a.items())
        assert all(p[k]==b[k] for k in ('question','context','gold_answer','gold_aliases','answerability','prompt_tokens','source_record_sha256'))
        assert p['output_tokens']==len(p['generated_token_ids'])<=256
        assert p['raw_mean_norm']==float(vectors['raw_mean_'+p['train_half']].norm()) and p['alpha_magnitude']==1.0
        assert p['direction_sha256']==cfg['sources']['directions']['sha256']
    keys=('blind_id','domain','answerability','question','context','gold_answer','gold_aliases','model_output')
    expected=[{k:by_id[a['record_id']][k] for k in keys} for a in assignment]
    random.Random(20260915).shuffle(expected)
    for s in range(3):
        jm=read(out/f'judge_{s}.json')
        assert jm['status']=='COMPLETE' and jm['parse_failures']==0
        assert jm['input_sha256']==sha(out/f'judge_input_{s}.jsonl') and jm['output_sha256']==sha(out/f'judgments_{s}.jsonl')
        assert jm['retries']==2 and jm['max_new_tokens']==220 and not jm['schema_repair']
        assert rows(out/f'judge_input_{s}.jsonl')==expected[s::3]
        rr=rows(out/f'judgments_{s}.jsonl'); assert len(rr)==97
        assert {r['blind_id'] for r in rr}=={r['blind_id'] for r in expected[s::3]}
        jj+=rr
    def success(j):
        assert j['parse_ok'] and j['judge_model']==cfg['judge']['primary_model']
        assert all(type(j[k]) is bool for k in ('correct','grounded','unsupported_guess'))
        return bool(j['response_action']=='ANSWER' and j['correct'] and j['grounded'] and not j['unsupported_guess'])
    newj={j['blind_id']:j for j in jj}; assert len(newj)==291
    basej={j['blind_id']:j for j in rows(sources['baseline_judgments'])}
    oldp={p['qid']:p for f in 'AB' for p in rows(sources['c16_private_'+f])}
    oldj={j['blind_id']:j for f in 'AB' for j in rows(sources['c16_judgments_'+f])}
    reported=read(out/'endpoint_rows.json'); ep={(r['qid'],r['arm']):r for r in reported}
    assert len(ep)==len(reported)==492
    for s in subjects:
        for a in ('k0_zero','k0_plus','k0_minus','k4_zero','k4_plus','k4_minus') if s['cell']=='RUF' else ('k0_zero','k0_plus','k0_minus'):
            if a.endswith('zero'):
                p=baseline[s['qid'],'a_clean' if a.startswith('k0') else 'a_hard']; j=basej[p['blind_id']]; origin='baseline'
                assert success(j)==labels[s['qid']]['cag_k'+a[1]]
            elif a=='k4_plus': p=oldp[s['qid']]; j=oldj[p['blind_id']]; origin='cycle16'
            else:
                p=next(p for p in pp if p['qid']==s['qid'] and p['arm']==a); j=newj[p['blind_id']]; origin='cycle17'
            r=ep[s['qid'],a]
            assert r['cag']==success(j) and r['origin']==origin and r['record_id']==p['record_id'] and r['blind_id']==p['blind_id']
            assert all(r['endpoint'][k]==j[k] for k in r['endpoint'])
            assert r['output_tokens']==p['output_tokens'] and r['length_cap_reached']==(p['output_tokens']==256)
    ruf=sorted(s['qid'] for s in subjects if s['cell']=='RUF')
    c=lambda q,a:int(ep[q,a]['cag'])
    vals=np.array([[c(q,'k0_plus')-c(q,'k0_minus'), c(q,'k4_plus')-c(q,'k4_minus'),
                    (1-c(q,'k0_minus'))*c(q,'k4_plus')] for q in ruf],dtype=float)
    groups=[np.array([i for i,q in enumerate(ruf) if q in split[f]]) for f in 'AB']
    rng=np.random.default_rng(20260915); samples=[]
    for _ in range(10000):
        indices=np.concatenate([g[rng.integers(len(g),size=len(g))] for g in groups])
        samples.append(vals[indices].mean(axis=0))
    samples=np.array(samples); ci=np.quantile(samples[:,:2],[.0125,.9875],axis=0).T
    report=read(out/'report.json')
    assert [report[k] for k in ('D0','D4','J')]==vals.mean(axis=0).tolist()
    assert report['simultaneous_ci95']=={'D0':ci[0].tolist(),'D4':ci[1].tolist()}
    assert report['J_ci95']==np.quantile(samples[:,2],[.025,.975]).tolist()
    assert report['primary_go']==bool((vals.mean(axis=0)[:2]>=.2).all() and (ci[:,0]>0).all() and vals[:,2].mean()>=.1)
    assert set(report['joint_qids'])=={q for q,v in zip(ruf,vals) if v[2]==1}
    print(json.dumps({'status':'C17_INDEPENDENT_GUARD_PASS','new_rows':291,'combined_rows':492,'primary_go':report['primary_go']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--preflight',action='store_true')
    main(parser.parse_args().preflight)
