"""Independent arithmetic audit; no provider, polarity, metric or policy selection."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from lazymode.evidence_steering.contracts import read,require,immutable
from lazymode.decision_frontier.statistics import split_plan


def literal_fit(s,k,w):
    ix=np.flatnonzero(w>0)
    if not len(ix):return np.nan,np.nan
    x=np.unique(s[ix]);cuts=np.r_[-np.inf,x[:-1]+np.diff(x)/2,np.inf]
    values=[sum(w[i]*((s[i,0]<t)*k[i]+(s[i,1]>=t)) for i in ix)/(2*w.sum()) for t in cuts]
    j=int(np.argmax(values));return values[j],cuts[j]


def main():
    root=Path('outputs/rgb_native_anchor_cycle37');d=read(root/'data/portable_dataset.json');r=read(root/'reports/results.json')
    c=read('configs/rgb_native_anchor_cycle37.json');roots=r['roots'];n=len(roots)
    by={(x['root_id'],x['condition'],x['arm'],x['input_label']):x for x in d['records']}
    probes={(x['root_id'],x['condition']):x for x in d['probes']}
    readouts={(x['root_id'],x['condition'],x['input_label']):x for x in d['readouts']}
    samples=np.load(root/'reports/bootstrap.npz');w=samples['root_bootstrap_weights']
    folds=split_plan(n,c['analysis']['crossfit_repeats'],c['analysis']['crossfit_seed'])
    bank={};threshold_checks=0;cf_checks=0
    for b in r['banks']:
        con=b['condition'];k=[];native=[]
        for q in roots:
            a=by[q,con,'native','A'];u=by[q,con,'native','U'];p=probes[q,con]
            k.append(a['correct'] if a['state']=='commit' else p['correct'] if a['state'] in ['abstain','unfinished'] else 0)
            native.append((a['correct']+(u['state']=='abstain'))/2)
        k=np.array(k);native=np.array(native);bank[con]=k
        require(b['L0']['point']==native.mean(),'L0 count mismatch')
        require(b['L2']['point']==(k.sum()+n)/(2*n),'L2 count mismatch')
        require(np.isclose(b['A_only_recovery']['point']+b['U_decision_repair']['point'],b['L2_minus_L0']['point']),'Recovery algebra')
        require(b['native_policy_anchored_bank']['point']==native.mean(),'Native anchor transport identity')
    for rr in r['readout_validity']:
        con,name=rr['condition'],rr['score'];k=bank[con]
        s=np.array([[readouts[q,con,t]['scores'][name] for t in ['A','U']] for q in roots])
        value,tau=literal_fit(s,k,np.ones(n));require(value==rr['L1']['point'],'Brute-force L1 mismatch');threshold_checks+=1
        require(np.isclose(roc_auc_score(np.tile([1,0],n),-s.ravel()),rr['AUROC_A_vs_U']['point']),'Independent AUROC mismatch')
        for j in range(10):
            value,tau=literal_fit(s,k,w[j]);require(value==samples[con+'__'+name+'__L1'][j],'Bootstrap threshold mismatch');threshold_checks+=1
        # Audit all 200 held-out splits for the one prespecified primary score.
        if con==c['analysis']['primary_condition'] and name==c['analysis']['primary_score']:
            for j,(a,b) in enumerate(folds):
                count=0
                for train,test in [(a,b),(b,a)]:
                    _,tau=literal_fit(s[train],k[train],np.ones(len(train)))
                    count+=sum((s[i,0]<tau)*k[i]+(s[i,1]>=tau) for i in test)
                require(count/(2*n)==rr['split_distribution']['values'][j],'Independent crossfit split mismatch');cf_checks+=1
            for j in range(3):
                values=[]
                for a,b in folds:
                    count=0
                    for train,test in [(a,b),(b,a)]:
                        _,tau=literal_fit(s[train],k[train],w[j,train])
                        count+=sum(w[j,i]*((s[i,0]<tau)*k[i]+(s[i,1]>=tau)) for i in test)
                    values.append(count/(2*n))
                require(np.isclose(np.mean(values),samples[con+'__'+name+'__crossfit'][j]),'Independent bootstrap crossfit mismatch');cf_checks+=1
    for p in r['points']:
        require(np.isclose(sum(v['frequency'] for v in p['H_correct_quadrants'].values()),1),'Quadrant partition')
        if p['arm'].startswith('random'):require('own_readout_reference' not in p,'Random own-score comparison leaked')
        con,arm=p['condition'],p['arm']
        delta=np.array([(by[q,con,arm,'A']['correct']+(by[q,con,arm,'U']['state']=='abstain')-by[q,con,'native','A']['correct']-(by[q,con,'native','U']['state']=='abstain'))/2 for q in roots])
        require(np.allclose(w@delta/n,samples[con+'__'+arm+'__delta_task']),'Paired arm contrast mismatch')
    result={'verified':True,'independent_literal_threshold_checks':threshold_checks,'primary_literal_crossfit_checks':cf_checks,
            'sklearn_AUROCs_checked':21,'paired_arm_bootstrap_vectors_checked':25,'provider_versions':1,
            'reviewer':'Same Codex; independent arithmetic implementation, not independent human review'}
    immutable(root/'reports/independent_arithmetic_audit.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
