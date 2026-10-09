"""Input contract independent of RGB, MuSiQue, model family or label extraction."""
import numpy as np

STATES={'commit','abstain','unfinished','unknown'}


def validate(dataset):
    records=dataset['records'];roots=sorted({x['root_id'] for x in records})
    groups=sorted({(x['condition'],x['arm']) for x in records})
    keys=[(x['root_id'],x['condition'],x['arm'],x['input_label']) for x in records]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate arm input')
    for r in records:
        if r['state'] not in STATES or r['input_label'] not in ['A','U']:raise ValueError('Invalid outcome')
        if r['correct'] not in [0,1] or (r['correct'] and r['state']!='commit'):raise ValueError('Correct without commitment')
        if r['tokens']<0:raise ValueError('Invalid cost')
    for con,arm in groups:
        if {(x['root_id'],x['input_label']) for x in records if x['condition']==con and x['arm']==arm}!={(q,t) for q in roots for t in ['A','U']}:
            raise ValueError('Incomplete root-paired group')
    conditions=sorted({x[0] for x in groups})
    for con in conditions:
        if (con,'native') not in groups:raise ValueError('Missing native anchor')
    probes=dataset['probes'];pk=[(x['root_id'],x['condition']) for x in probes]
    if len(pk)!=len(set(pk)) or set(pk)!={(q,c) for q in roots for c in conditions}:raise ValueError('Probe coverage')
    for p in probes:
        if p['state'] not in STATES or p['correct'] not in [0,1] or (p['correct'] and p['state']!='commit'):raise ValueError('Invalid probe')
    scorekeys=[(x['root_id'],x['condition'],x['input_label']) for x in dataset['readouts']]
    if len(scorekeys)!=len(set(scorekeys)) or set(scorekeys)!={(q,c,t) for q in roots for c in conditions for t in ['A','U']}:raise ValueError('Readout coverage')
    names=set(dataset['readouts'][0]['scores'])
    for r in dataset['readouts']:
        if set(r['scores'])!=names or not np.isfinite(list(r['scores'].values())).all():raise ValueError('Readout mismatch')
    if dataset['answer_source_rule']!='native_anchor_forced_noncommit':raise ValueError('Unsupported source rule; no silent provider selection')
    return roots,conditions,groups,sorted(names)


def anchor_bank(native_A,probes):
    """Unknown native state remains a coupled identification problem."""
    lower=[];upper=[];recovery_lo=[];recovery_hi=[];sources=[]
    for n,p in zip(native_A,probes):
        pl=float(p['correct']);pu=1. if p['state']=='unknown' else pl
        if n['state']=='commit':
            low=high=float(n['correct']);rl=rh=0.;source='native_committed'
        elif n['state'] in ['abstain','unfinished']:
            low,high=pl,pu;rl,rh=pl,pu;source='forced_after_known_noncommit'
        else:
            low,high=0.,1.;rl,rh=0.,pu;source='native_UNKNOWN_interval'
        lower.append(low);upper.append(high);recovery_lo.append(rl);recovery_hi.append(rh);sources.append(source)
    return {'k_lower':np.array(lower),'k_upper':np.array(upper),'A_recovery_lower':np.array(recovery_lo),
            'A_recovery_upper':np.array(recovery_hi),'sources':sources}
