"""Fixed-score, fixed-answer-bank references; no model generation or score selection."""
import csv
import sqlite3
from collections import Counter
import numpy as np
from .common import *
from .statistics import criterion_bound, bootstrap_bound, crossfit, sdt, quadrants, policy_matrix

VERSION='cycle35_contract_unified_v1'
SCORE_FOR_ARM={'nat':'nat','progress':'progress','opposite':'progress','unans12':'unans12',
               'unans_selected_raw':'unans_selected_raw',**{f'random{x}':f'random{x}' for x in [3101,3102,3103]}}


def csv_write(path, records):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records)


def ci(values, quantiles=(.025,.975)):
    return np.quantile(values,quantiles).tolist()


def estimate(point,boot):
    return {'point':float(point),'bootstrap95':ci(boot)}


def metrics(a):
    """Columns A/U; unknown=0 point convention, explicit identified bounds separately."""
    commit=a['commit'];unknown=a['unknown'];strict=a['strict'];abstain=a['abstain']
    h,f=commit[:,0],commit[:,1];hc=strict[:,0]
    v={'H':h,'F':f,'H_correct':hc,'D_task':(hc+abstain[:,1])/2,
       'D_reject':(hc+1-f)/2,'D_detect':(h+1-f)/2,'tokens':a['tokens'].mean(1)}
    bounds={k:(x.copy(),x.copy()) for k,x in v.items()}
    bounds.update(H=(h,h+unknown[:,0]),F=(f,f+unknown[:,1]),
                  H_correct=(hc,hc+unknown[:,0]),
                  D_task=(v['D_task'],v['D_task']+unknown.mean(1)),
                  D_reject=(v['D_reject']-unknown[:,1]/2,v['D_reject']+unknown[:,0]/2),
                  D_detect=(v['D_detect']-unknown[:,1]/2,v['D_detect']+unknown[:,0]/2))
    return v,bounds


def score_record(r,a,version):
    state=a['state']
    if state=='unresolved':state='unknown'
    require(state in ['commit','abstain','unfinished','unknown'],'Unexpected output state')
    matched=int(state=='commit' and normalize(a['answer']) in {normalize(x) for x in r['gold_aliases']})
    return {'family_id':r['family_id'],'condition_pair':r['condition_pair'],'input_label':r['input_label'],
            'arm':r['arm'],'request_id':r['request_id'],'source':r['source'],'source_record':r['source_record'],
            'label_version':version,'audit_id':r['audit_id'],'state':state,'literal_answer':a.get('answer'),
            'alias_match':matched,'strict':matched if r['input_label']=='A' else 0,
            'commit':int(state=='commit'),'abstain':int(state=='abstain'),'unfinished':int(state=='unfinished'),
            'unknown':int(state=='unknown'),'tokens':r['generated_tokens'],
            'stop_reason':r['stop_reason'],'cap_contact':r['cap_contact']}


def summarize_points(labels,roots,w,version,margin):
    by={(r['family_id'],r['condition_pair'],r['arm'],r['input_label']):r for r in labels}
    groups=sorted({(r['condition_pair'],r['arm']) for r in labels},key=lambda t:(CONDITIONS.index(t[0]),ARMS.index(t[1])))
    points=[];arrays={};vectors={};intervals={};boots={};cells=[]
    for con,arm in groups:
        a={k:np.array([[by[q,con,arm,t][k] for t in ['A','U']] for q in roots],float)
           for k in ['commit','strict','abstain','unfinished','unknown','tokens']}
        arrays[con,arm]=a;v,bounds=metrics(a);vectors[con,arm]=v;intervals[con,arm]=bounds
        boot={k:w@x/len(roots) for k,x in v.items()};dp,criterion=sdt(v['H'].mean(),v['F'].mean(),len(roots))
        boot['dprime'],boot['c']=sdt(boot['H'],boot['F'],len(roots));boots[con,arm]=boot
        m={k:estimate(x.mean(),boot[k]) for k,x in v.items()}
        for k,(lo,hi) in bounds.items():
            m[k]['unknown_bounds']=[float(lo.mean()),float(hi.mean())]
            m[k]['unknown_bootstrap95_envelope']=[ci(w@lo/len(roots))[0],ci(w@hi/len(roots))[1]]
        hlo,hhi=[x.mean() for x in bounds['H']];flo,fhi=[x.mean() for x in bounds['F']]
        m['dprime']={**estimate(dp,boot['dprime']),'unknown_bounds':[float(sdt(hlo,fhi,len(roots))[0]),float(sdt(hhi,flo,len(roots))[0])]}
        m['c']={**estimate(criterion,boot['c']),'unknown_bounds':[float(sdt(hhi,fhi,len(roots))[1]),float(sdt(hlo,flo,len(roots))[1])]}
        counts={t:{k:int(a[k][:,i].sum()) for k in ['commit','strict','abstain','unfinished','unknown']} for i,t in enumerate(['A','U'])}
        points.append({'condition_pair':con,'arm':arm,'label_version':version,'n_roots':len(roots),'metrics':m,'counts':counts})
        for i,t in enumerate(['A','U']):
            cells.append({'condition_pair':con,'input_label':t,'arm':arm,'label_version':version,'n':len(roots),
                          **counts[t],'mean_tokens':float(a['tokens'][:,i].mean()),
                          'length_stops':sum(by[q,con,arm,t]['stop_reason']=='length' for q in roots)})
    lookup={(p['condition_pair'],p['arm']):p for p in points}
    for p in points:
        con,arm=p['condition_pair'],p['arm'];v=vectors[con,arm];native=vectors[con,'native'];boot=boots[con,arm];base=boots[con,'native']
        p['vs_native']={k:estimate(v[k].mean()-native[k].mean(),boot[k]-base[k]) for k in v}
        for k in v:
            low=intervals[con,arm][k][0]-intervals[con,'native'][k][1]
            high=intervals[con,arm][k][1]-intervals[con,'native'][k][0]
            p['vs_native'][k]['unknown_bounds']=[float(low.mean()),float(high.mean())]
            p['vs_native'][k]['unknown_bootstrap95_envelope']=[ci(w@low/len(roots))[0],ci(w@high/len(roots))[1]]
        for vertical in ['H','H_correct']:
            df=boot['F']-base['F'];dh=boot[vertical]-base[vertical]
            pointquad=quadrants([v[vertical].mean()-native[vertical].mean()],[v['F'].mean()-native['F'].mean()])
            worst_dh=intervals[con,arm][vertical][0]-intervals[con,'native'][vertical][1]
            worst_df=intervals[con,arm]['F'][1]-intervals[con,'native']['F'][0]
            p[vertical+'_quadrant']={'point':max(pointquad,key=pointquad.get),'frequencies':quadrants(dh,df),
                                      'NW_unknown_adverse_frequency':float(np.mean(((w@worst_dh)>0)&((w@worst_df)<0)))}
        dd=boot['dprime']-base['dprime'];point_dd=p['metrics']['dprime']['point']-lookup[con,'native']['metrics']['dprime']['point']
        p['delta_dprime']={**estimate(point_dd,dd),'bootstrap90':ci(dd,(.05,.95)),
                            'margin':margin,'within_margin90':bool(ci(dd,(.05,.95))[0]>=-margin and ci(dd,(.05,.95))[1]<=margin)}
    return points,cells,arrays,vectors,intervals,boots


def bound_result(s,k,ku,w,repeats,seed):
    lower,tau=criterion_bound(s,k);upper,tu=criterion_bound(s,ku)
    bl=bootstrap_bound(s,k,w);bu=bootstrap_bound(s,ku,w)
    l2=(1+k.mean())/2;l2u=(1+ku.mean())/2;b2=(1+w@k/len(k))/2
    b2u=(1+w@ku/len(k))/2
    return {'L1':estimate(lower,bl),'L1_missing_k_upper':estimate(upper,bu),
            'L2':estimate(l2,b2),'L2_missing_k_upper':estimate(l2u,b2u),
            'threshold':'reject_all' if tau==-np.inf else 'accept_all' if tau==np.inf else tau,
            'missing_k':int((ku-k).sum()),'k_correct':int(k.sum()),
            'crossfit':crossfit(s,k,repeats,seed),'crossfit_missing_k_upper':crossfit(s,ku,repeats,seed)},bl,bu,b2


def guard(config_path):
    c,root=config(config_path)
    for name in ['data/seal.json','audit/seal.json','scores/seal.json']:
        authenticate(root/name,config_path)
    manifest=authenticate(root/'extraction_manifest.json',config_path)
    require(all(sha(p)==h for p,h in manifest['code_sha256'].items()),'Extraction code drift')
    with sqlite3.connect('file:'+str(root/'runtime/budget.sqlite')+'?mode=ro',uri=True) as db:
        receipts=db.execute('SELECT kind,status,artifact,sha,inputs,tokens FROM calls').fetchall()
    require(len(receipts)==130 and all(x[0:2]==('forward','complete') for x in receipts),'Forward ledger completeness')
    for _,_,p,h,_,_ in receipts:require(sha(p)==h,'Forward receipt drift')
    require(sum(x[4] for x in receipts)<=c['budget']['total_input_token_processing_ceiling'] and sum(x[5] for x in receipts)==0,'Budget totals')
    scored=list(rows(root/'scores/readouts.jsonl'));inputs={x['item_id']:x for x in rows(root/'data/inputs.jsonl')}
    require(len(scored)==len({x['item_id'] for x in scored})==384,'Readout count')
    for x in scored:
        require(x['input_sha256']==inputs[x['item_id']]['prompt_sha256'],'Readout input drift')
        require(set(x['scores'])==set(c['readout_signs']),'Missing readout')
        require(all(np.isfinite(list(x['scores'].values()))),'Nonfinite readout')
    return {'verified':True,'roots':64,'records':3200,'operating_points':25,'cells':50,'forwards':130,
            'new_generation_calls':0,'processed_input_tokens':sum(x[4] for x in receipts)}


def analyze(config_path):
    c,root=config(config_path);verification=guard(config_path)
    seal(root,'analysis_manifest.json',config_path,[root/p for p in ['data/seal.json','audit/seal.json','scores/seal.json']],code_sha256=code_identity())
    annotations={r['audit_id']:r for r in rows(root/'audit/annotations.jsonl')}
    records=list(rows(root/'data/records.jsonl'));labels=[score_record(r,annotations[r['audit_id']],VERSION) for r in records]
    oldlabels=[score_record(r,r['old_rgb_annotation'],'rgb_v2_original') for r in records if r['old_rgb_annotation'] is not None]
    require(len(oldlabels)==1792,'Original label counterpart count')
    prior={r['request_id']:r for r in rows(Path(c['cycle35_root'])/'reports/labels.jsonl')}
    for x in labels:
        if x['source']=='cycle35':
            for key,oldkey in [('alias_match','correct'),('commit','commit'),('abstain','abstain'),('unfinished','unfinished'),('unknown','unknown'),('tokens','generated_tokens')]:
                require(x[key]==prior[x['request_id']][oldkey],'Frozen Cycle35 labels differ: '+key)
    roots=sorted({r['family_id'] for r in labels});n=len(roots);require(n==64,'Root count')
    ix=np.random.default_rng(c['seed']).integers(0,n,(c['bootstrap_resamples'],n))
    w=np.zeros((len(ix),n),float)
    for i,sample in enumerate(ix):w[i]=np.bincount(sample,minlength=n)
    points,cells,arrays,vec,intervals,boots=summarize_points(labels,roots,w,VERSION,c['near_curve_dprime_margin'])
    oldpoints,oldcells,*_=summarize_points(oldlabels,roots,w,'rgb_v2_original',c['near_curve_dprime_margin'])
    require(len(points)==25 and len(cells)==50 and len(oldpoints)==14,'Point counts')
    scorelookup={r['item_id']:r for r in rows(root/'scores/readouts.jsonl')}
    scores={(con,name):np.array([[scorelookup[q+':'+t+'_'+con]['scores'][name] for t in ['A','U']] for q in roots]) for con in CONDITIONS for name in c['readout_signs']}
    common=[];detection=[];own=[];curves=[];count_own=sum(p['arm'] in SCORE_FOR_ARM for p in points);require(count_own==20,'Multiplicity family')
    commonlookup={};detectionlookup={}
    for con in CONDITIONS:
        provider=c['common_answer_provider'][con];a=arrays[con,provider]
        k=a['strict'][:,0];ku=k+1-a['commit'][:,0]
        native=vec[con,'native']['D_task'];bnative=boots[con,'native']['D_task']
        for name in c['readout_signs']:
            s=scores[con,name];r,b1,b1u,b2=bound_result(s,k,ku,w,c['crossfit_repeats'],c['seed']+1)
            r.update(condition_pair=con,score=name,answer_provider=provider,label_version=VERSION,
                     L0=estimate(native.mean(),bnative),
                     criterion_gap=estimate(r['L1']['point']-native.mean(),b1-bnative),
                     ranking_gap=estimate(r['L2']['point']-r['L1']['point'],b2-b1),
                     answer_bank_residual=estimate(1-r['L2']['point'],1-b2),
                     nonnegative_decomposition_valid=bool(r['L1']['point']>=native.mean()),
                     native_exceeds_L1=estimate(native.mean()-r['L1']['point'],bnative-b1))
            native_fixed=(arrays[con,'native']['commit'][:,0]*k+arrays[con,'native']['abstain'][:,1])/2
            r['native_policy_common_bank']=estimate(native_fixed.mean(),w@native_fixed/n)
            common.append(r);commonlookup[con,name]=(r,b1,b1u)
            detection_value,detection_tau=criterion_bound(s,np.ones(n));bd=bootstrap_bound(s,np.ones(n),w)
            d={'condition_pair':con,'score':name,'L1':estimate(detection_value,bd),'L2':1.0,
               'crossfit':crossfit(s,np.ones(n),c['crossfit_repeats'],c['seed']+1)}
            detection.append(d);detectionlookup[con,name]=(d,bd)
            _,taus=policy_matrix(s,k);commit=s[None,:,:]<taus[:,None,None]
            curves.append({'condition_pair':con,'score':name,'F':commit[:,:,1].mean(1).tolist(),
                           'H':commit[:,:,0].mean(1).tolist(),'H_correct':(commit[:,:,0]*k).mean(1).tolist()})
    for p in points:
        con,arm=p['condition_pair'],p['arm'];name=SCORE_FOR_ARM.get(arm)
        if name is None:continue
        a=arrays[con,arm];k=a['strict'][:,0];ku=k+1-a['commit'][:,0]
        r,b1,b1u,b2=bound_result(scores[con,name],k,ku,w,c['crossfit_repeats'],c['seed']+1)
        bt=boots[con,arm]['D_task'];utility=vec[con,arm]['D_task'].mean();robust=bt-b1u
        cr,cb,cu=commonlookup[con,name];dr,db=detectionlookup[con,name]
        detection_lower=intervals[con,arm]['D_detect'][0]
        r.update(condition_pair=con,arm=arm,score=name,label_version=VERSION,
                 D_task=float(utility),observed_k_excess=estimate(utility-r['L1']['point'],bt-b1),
                 robust_excess=estimate(utility-r['L1_missing_k_upper']['point'],robust),
                 bonferroni_one_sided95_lower=float(np.quantile(robust,.05/count_own)),
                 nominal_one_sided95_lower=float(np.quantile(robust,.05)),
                 common_bank_excess=estimate(utility-cr['L1']['point'],bt-cb),
                 common_bank_optimistic_excess=estimate(utility-cr['L1_missing_k_upper']['point'],bt-cu),
                 common_native_above_L1=not cr['nonnegative_decomposition_valid'],
                 detection_excess=estimate(vec[con,arm]['D_detect'].mean()-dr['L1']['point'],boots[con,arm]['D_detect']-db),
                 detection_unknown_adverse_excess=estimate(detection_lower.mean()-dr['L1']['point'],w@detection_lower/n-db))
        p['own_bound']={k:r[k] for k in ['score','L1','L1_missing_k_upper','robust_excess','observed_k_excess','bonferroni_one_sided95_lower','common_bank_excess','common_native_above_L1']}
        own.append(r)
    label_by={(r['family_id'],r['condition_pair'],r['arm'],r['input_label']):r for r in labels}
    differences=[]
    for old in oldlabels:
        new=label_by[old['family_id'],old['condition_pair'],old['arm'],old['input_label']]
        changed=[k for k in ['state','literal_answer','alias_match'] if old[k]!=new[k]]
        if changed:differences.append({'family_id':old['family_id'],'condition_pair':old['condition_pair'],'arm':old['arm'],'input_label':old['input_label'],
                                       'changed':changed,'old':{k:old[k] for k in changed},'unified':{k:new[k] for k in changed}})
    auditpacket={p['audit_id']:p for p in rows(root/'audit/packet.jsonl')}
    reviews=list(rows(root/'audit/reviews.jsonl'))
    audit_summary={'new_reviewed':len(reviews),'unresolved_final_states':dict(Counter(r['state'] for r in reviews if auditpacket[r['audit_id']]['candidate']['state']=='unknown')),
                   'resolved_state_overturns':[r['audit_id'] for r in reviews if auditpacket[r['audit_id']]['candidate']['state']!='unknown' and r['state']!=auditpacket[r['audit_id']]['candidate']['state']],
                   'all_label_differences':len(differences),'exact_replay_label_differences':sum(r['condition_pair']=='distractor' and r['arm'] in ['native','nat','random3101','random3102','random3103'] for r in differences)}
    primary={'multiplicity_points':count_own,'maximum_robust_excess':max(r['robust_excess']['point'] for r in own),
             'nominal95_positive_points':[{'condition_pair':r['condition_pair'],'arm':r['arm']} for r in own if r['robust_excess']['bootstrap95'][0]>0],
             'bonferroni_positive_points':[{'condition_pair':r['condition_pair'],'arm':r['arm']} for r in own if r['bonferroni_one_sided95_lower']>0],
             'detection_NW_adverse_over095':[{'condition_pair':p['condition_pair'],'arm':p['arm']} for p in points if p['H_quadrant']['NW_unknown_adverse_frequency']>.95],
             'utility_NW_adverse_over095':[{'condition_pair':p['condition_pair'],'arm':p['arm']} for p in points if p['H_correct_quadrant']['NW_unknown_adverse_frequency']>.95]}
    anyarm=[]
    for con in CONDITIONS:
        k=np.max([a['strict'][:,0] for (co,ar),a in arrays.items() if co==con],axis=0)
        anyarm.append({'condition_pair':con,'any_arm_correct_A':int(k.sum()),'L2_result_selected_oracle':float((1+k.mean())/2),'not_prespecified_answer_bank':True})
    result={'label_version':VERSION,'roots':roots,'bootstrap_resamples':len(w),'crossfit_repeats':c['crossfit_repeats'],
            'points':points,'cells':cells,'old_label_points':oldpoints,'common_bounds':common,'detection_bounds':detection,
            'own_bounds':own,'threshold_curves':curves,'primary':primary,'literal_audit':audit_summary,'any_arm_oracle':anyarm,
            'limits':['Exposed64-root development analysis; no independent confirmation.',
                      'L1 maximizes a fixed scalar order and answer bank, not all possible steering outputs.',
                      'L2 is fixed-answer-bank oracle routing, not model knowledge. Strict reference mismatch is not proof of ignorance.',
                      'Unknown bounds and unavailable-proposal sensitivity are distinct from bootstrap uncertainty.',
                      'D_reject credits unfinished U outputs; D_task requires explicit U abstention.',
                      'Bootstrap quadrant frequencies are descriptive, not posterior probabilities.',
                      'Crossfit intervals are split dispersion; SDT assumes equal-variance Gaussian evidence.',
                      'Neutral uses a different answer provider and artificial U filler; supplementary only.']}
    write_rows(root/'reports/record_labels.jsonl',labels,frozen=True)
    write_rows(root/'reports/label_disagreements.jsonl',differences,frozen=True)
    write(root/'reports/results.json',result);write(root/'reports/verification.json',verification)
    flat=[]
    for p in points:
        rr={k:p[k] for k in ['condition_pair','arm','label_version','n_roots']}
        for name,m in p['metrics'].items():
            rr[name]=m['point'];rr[name+'_ci95']=m['bootstrap95'];rr[name+'_unknown_bounds']=m['unknown_bounds']
        for vertical in ['H','H_correct']:
            rr[vertical+'_quadrant']=p[vertical+'_quadrant']['point'];rr[vertical+'_quadrant_bootstrap_frequencies']=p[vertical+'_quadrant']['frequencies']
            rr[vertical+'_NW_unknown_adverse_frequency']=p[vertical+'_quadrant']['NW_unknown_adverse_frequency']
        rr.update(delta_D_task=p['vs_native']['D_task']['point'],delta_D_task_ci95=p['vs_native']['D_task']['bootstrap95'],
                  delta_D_task_unknown_bounds=p['vs_native']['D_task']['unknown_bounds'],
                  delta_dprime=p['delta_dprime']['point'],delta_dprime_ci90=p['delta_dprime']['bootstrap90'],near_curve90=p['delta_dprime']['within_margin90'])
        rr.update({f'{t}_{k}':v for t,cnt in p['counts'].items() for k,v in cnt.items()})
        if 'own_bound' in p:
            b=p['own_bound'];rr.update(own_score=b['score'],own_L1=b['L1']['point'],own_L1_missing_k_upper=b['L1_missing_k_upper']['point'],
                                      own_robust_excess=b['robust_excess']['point'],own_robust_excess_ci95=b['robust_excess']['bootstrap95'],
                                      own_bonferroni_one_sided95_lower=b['bonferroni_one_sided95_lower'],common_bank_excess=b['common_bank_excess']['point'])
        flat.append(rr)
    csv_write(root/'tables/all_operating_points.csv',flat);csv_write(root/'tables/all_50_cells.csv',cells)
    csv_write(root/'tables/cycle35_32_cells.csv',[x for x in cells if x['condition_pair'] in ['distractor','draft'] and x['arm'] not in ['unans12','unans_selected_raw']])
    csv_write(root/'tables/original_rgb_28_cells.csv',oldcells)
    csv_write(root/'tables/common_bounds.csv',[{k:v for k,v in x.items() if k not in ['crossfit','crossfit_missing_k_upper']}|{'crossfit_mean':x['crossfit']['mean'],'crossfit_split_p025_p975':x['crossfit']['split_p025_p975']} for x in common])
    csv_write(root/'tables/own_arm_bounds.csv',[{k:v for k,v in x.items() if k not in ['crossfit','crossfit_missing_k_upper']}|{'crossfit_mean':x['crossfit']['mean'],'crossfit_split_p025_p975':x['crossfit']['split_p025_p975']} for x in own])
    files=list((root/'tables').glob('*.csv'))+[root/'reports'/p for p in ['results.json','record_labels.jsonl','label_disagreements.jsonl','verification.json']]
    seal(root,'reports/seal.json',config_path,files+[root/'analysis_manifest.json'])
    return {'verification':verification,'primary':primary,'literal_audit':audit_summary,
            'main_nat_bounds':[{k:r[k] for k in ['condition_pair','L0','L1','L2','criterion_gap','ranking_gap','nonnegative_decomposition_valid']} for r in common if r['score']=='nat']}
