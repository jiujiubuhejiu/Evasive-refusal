"""Independent scalar enumeration and presentation-validity audit of Cycle36 artifacts."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).absolute().parents[1]))
from lazymode.rgb_criterion.common import authenticate,sha,write,rows,require,seal,config
from lazymode.rgb_criterion.analysis import csv_write


def brute(s,k):
    best=-1.;cut=None
    # The user's distinct-value endpoints: strict < gives every realizable policy.
    for tau in [*sorted(set(float(x) for x in s.ravel())),float('inf')]:
        total=0
        for i in range(len(k)):
            total+=float(s[i,0]<tau)*float(k[i])
            total+=float(s[i,1]>=tau)
        value=total/(2*len(k))
        if value>best:best,cut=value,tau
    return best


def main():
    path='configs/rgb_criterion_cycle36.json';c,root=config(path)
    authenticate(root/'reports/seal.json',path);authenticate(root/'figures/seal.json',path)
    manifest=authenticate(root/'analysis_manifest.json',path)
    require(all(sha(p)==h for p,h in manifest['code_sha256'].items()),'Frozen analysis implementation drift')
    r=json.load((root/'reports/results.json').open());roots=r['roots'];n=len(roots)
    labels=list(rows(root/'reports/record_labels.jsonl'))
    by={(x['family_id'],x['condition_pair'],x['arm'],x['input_label']):x for x in labels}
    readouts={x['item_id']:x for x in rows(root/'scores/readouts.jsonl')}
    points={(x['condition_pair'],x['arm']):x for x in r['points']}
    ix=np.random.default_rng(c['seed']).integers(0,n,(c['bootstrap_resamples'],n))
    checks=0;validity=[]
    for group in ['common_bounds','own_bounds','detection_bounds']:
        for b in r[group]:
            con=b['condition_pair'];name=b['score'];arm=b.get('answer_provider',b.get('arm'))
            s=np.array([[readouts[q+':'+t+'_'+con]['scores'][name] for t in ['A','U']] for q in roots])
            if group=='detection_bounds':k=np.ones(n);ku=k
            else:
                k=np.array([by[q,con,arm,'A']['strict'] for q in roots],float)
                ku=k+np.array([1-by[q,con,arm,'A']['commit'] for q in roots],float)
            require(brute(s,k)==b['L1']['point'],'Independent threshold mismatch');checks+=1
            if group!='detection_bounds':require(brute(s,ku)==b['L1_missing_k_upper']['point'],'Missing proposal reference mismatch');checks+=1
            if group=='own_bounds':
                # Same output bank, native policy; upper reference still grants all missing proposals.
                native_policy=(np.array([by[q,con,'native','A']['commit'] for q in roots])*k+
                               np.array([by[q,con,'native','U']['abstain'] for q in roots]))/2
                native_actual=points[con,'native']['metrics']['D_task']['point']
                validity.append({'condition_pair':con,'arm':arm,'score':name,
                                 'native_actual_D_task':native_actual,'native_policy_same_own_bank':float(native_policy.mean()),
                                 'own_L1_missing_k_upper':b['L1_missing_k_upper']['point'],
                                 'native_policy_same_bank_above_optimistic_L1':bool(native_policy.mean()>b['L1_missing_k_upper']['point']),
                                 'native_actual_above_optimistic_L1':bool(native_actual>b['L1_missing_k_upper']['point']),
                                 'robust_excess':b['robust_excess']['point'],'bonferroni_positive':bool(b['bonferroni_one_sided95_lower']>0)})
    diffs=list(rows(root/'reports/label_disagreements.jsonl'))
    replay=[x for x in diffs if x['condition_pair']=='distractor' and x['arm'] in ['native','nat','random3101','random3102','random3103']]
    labelcheck={'replayed_literal_or_state_changes':len(replay),
                'replayed_state_or_alias_changes':sum('state' in x['changed'] or 'alias_match' in x['changed'] for x in replay),
                'replayed_endpoint_changes':sum('alias_match' in x['changed'] or ('state' in x['changed'] and ((x['old']['state']=='commit')!=(x['unified']['state']=='commit'))) for x in replay)}
    require(labelcheck['replayed_endpoint_changes']==17,'Expected17 original endpoint disagreements not reproduced')
    for group in ['points','old_label_points']:
        for p in r[group]:
            m=p['metrics'];cnt=p['counts']
            require(m['H']['point']==cnt['A']['commit']/64 and m['F']['point']==cnt['U']['commit']/64,'Direct counts')
            require(m['D_task']['point']==(cnt['A']['strict']+cnt['U']['abstain'])/128,'Task accounting')
            require(abs(m['D_reject']['point']-m['D_task']['point']-(cnt['U']['unfinished']+cnt['U']['unknown'])/128)<1e-12,'Unfinished proxy gap')
    totalbytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(totalbytes<c['budget']['output_gib_ceiling']*1024**3,'Output budget exceeded')
    positive=[x for x in validity if x['bonferroni_positive']]
    result={'passed':True,'independent_threshold_enumerations':checks,'label_reconciliation':labelcheck,
            'all_8_positive_random_comparisons_already_exceeded_by_native_same_bank':len(positive)==8 and all(x['native_policy_same_bank_above_optimistic_L1'] for x in positive),
            'output_bytes':totalbytes,'own_reference_validity':validity,
            'frozen_analysis_and_initial_render_code_unchanged':True}
    write(root/'reports/final_audit.json',result);csv_write(root/'tables/own_readout_validity.csv',validity)
    seal(root,'reports/final_audit_seal.json',path,[root/'reports/final_audit.json',root/'tables/own_readout_validity.csv',Path(__file__)])
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
