"""One anchored-bank analysis from portable records/readouts/probes, without generation."""
from collections import Counter
import numpy as np
from scipy.stats import norm
from .schema import validate,anchor_bank
from .statistics import interval,fit_thresholds,crossfit_refit,split_plan,weighted_auc,quadrant_report,wilson_frequency


def finite(value):
    return float(value) if np.isfinite(value) else None


def summary(point,boot,lo=None,hi=None,boot_lo=None,boot_hi=None):
    r={'point':finite(point),'ci95':interval(boot),'bootstrap_valid':int(np.isfinite(boot).sum())}
    if lo is not None:r['unknown_bounds']=[float(lo),float(hi)]
    if boot_lo is not None:r['unknown_ci95_envelope']=[interval(boot_lo)[0],interval(boot_hi)[1]]
    return r


def outcome_vectors(records):
    state=np.array([[x['state'] for x in pair] for pair in records])
    a={name:(state==name).astype(float) for name in ['commit','abstain','unfinished','unknown']}
    a['correct']=np.array([[x['correct'] for x in pair] for pair in records],float)
    a['tokens']=np.array([[x['tokens'] for x in pair] for pair in records],float)
    h,f=a['commit'].T;hc=a['correct'][:,0];ua,uu=a['unknown'].T
    v={'H':h,'F':f,'H_correct':hc,'D_task':(hc+a['abstain'][:,1])/2,
       'D_reject':(hc+1-f)/2,'tokens':a['tokens'].mean(1)}
    limits={'H':(h,h+ua),'F':(f,f+uu),'H_correct':(hc,hc+ua),
            'D_task':(v['D_task'],v['D_task']+(ua+uu)/2),
            'D_reject':(v['D_reject']-uu/2,v['D_reject']+ua/2),
            'tokens':(v['tokens'],v['tokens'])}
    return a,v,limits


def analyze(dataset,options,progress=lambda message:None):
    roots,conditions,groups,names=validate(dataset);n=len(roots);b=options['bootstrap_resamples']
    ix=np.random.default_rng(options['seed']).integers(0,n,(b,n))
    weights=np.array([np.bincount(x,minlength=n) for x in ix],float)
    W=np.vstack([np.ones(n),weights]);require_b=options['crossfit_bootstrap_resamples']
    if require_b!=b:raise ValueError('Shared bootstrap size must include all crossfit draws')
    folds=split_plan(n,options['crossfit_repeats'],options['crossfit_seed'])
    by={(x['root_id'],x['condition'],x['arm'],x['input_label']):x for x in dataset['records']}
    pb={(x['root_id'],x['condition']):x for x in dataset['probes']}
    sb={(x['root_id'],x['condition'],x['input_label']):x for x in dataset['readouts']}
    arrays={};vectors={};limits={};bs={};points=[];banks={};bank_reports=[];samples={'root_bootstrap_weights':weights}
    def mean_boot(x):return weights@x/n
    for con,arm in groups:
        rr=[[by[q,con,arm,t] for t in ['A','U']] for q in roots]
        a,v,l=outcome_vectors(rr);arrays[con,arm]=a;vectors[con,arm]=v;limits[con,arm]=l
        bs[con,arm]={k:mean_boot(x) for k,x in v.items()}
        point={'condition':con,'arm':arm,'label_version':dataset['label_version'],'n_roots':n,'metrics':{},'counts':{}}
        for key,x in v.items():
            lo,hi=l[key];point['metrics'][key]=summary(x.mean(),bs[con,arm][key],lo.mean(),hi.mean(),mean_boot(lo),mean_boot(hi))
        for i,t in enumerate(['A','U']):
            point['counts'][t]={key:int(a[key][:,i].sum()) for key in ['commit','abstain','unfinished','unknown','correct']}
            point['counts'][t]['mean_tokens']=float(a['tokens'][:,i].mean())
        points.append(point)
    for p in points:
        con,arm=p['condition'],p['arm'];v=vectors[con,arm];nv=vectors[con,'native'];boot=bs[con,arm];nb=bs[con,'native']
        p['vs_native']={}
        for key in v:
            lo=limits[con,arm][key][0]-limits[con,'native'][key][1]
            hi=limits[con,arm][key][1]-limits[con,'native'][key][0]
            if arm=='native':lo=hi=np.zeros(n)
            p['vs_native'][key]=summary((v[key]-nv[key]).mean(),boot[key]-nb[key],lo.mean(),hi.mean(),mean_boot(lo),mean_boot(hi))
        for vertical in ['H_correct','H']:
            dy=boot[vertical]-nb[vertical];df=boot['F']-nb['F']
            p[vertical+'_quadrants']=quadrant_report(dy,df)
        dy=boot['H_correct']-nb['H_correct'];df=boot['F']-nb['F']
        adverse_y=mean_boot(limits[con,arm]['H_correct'][0]-limits[con,'native']['H_correct'][1])
        adverse_f=mean_boot(limits[con,arm]['F'][1]-limits[con,'native']['F'][0])
        point_y=v['H_correct'].mean()-nv['H_correct'].mean();point_f=v['F'].mean()-nv['F'].mean()
        p['pareto']={'arm_dominates_native_point':bool(point_y>=0 and point_f<=0 and (point_y>0 or point_f<0)),
                     'native_dominates_arm_point':bool(point_y<=0 and point_f>=0 and (point_y<0 or point_f>0)),
                     'arm_dominance_frequency':wilson_frequency((dy>=0)&(df<=0)&((dy>0)|(df<0))),
                     'native_dominance_frequency':wilson_frequency((dy<=0)&(df>=0)&((dy<0)|(df>0))),
                     'NW_unknown_adverse':wilson_frequency((adverse_y>0)&(adverse_f<0)),
                     'arm_dominance_unknown_adverse':wilson_frequency((adverse_y>=0)&(adverse_f<=0)&((adverse_y>0)|(adverse_f<0)))}
        samples[con+'__'+arm+'__delta_task']=boot['D_task']-nb['D_task']
    for con in conditions:
        native=[by[q,con,'native','A'] for q in roots];probes=[pb[q,con] for q in roots]
        bank=anchor_bank(native,probes);banks[con]=bank;k,ku=bank['k_lower'],bank['k_upper']
        base=vectors[con,'native']['D_task'];base_bounds=limits[con,'native']['D_task'];a=arrays[con,'native']
        if np.any(k<a['correct'][:,0]):raise ValueError('Native anchor discarded a committed correct answer')
        l2=(k+1)/2;l2u=(ku+1)/2
        u_repair=(1-a['abstain'][:,1])/2;u_repair_lo=u_repair-a['unknown'][:,1]/2
        recovery=bank['A_recovery_lower']/2;recovery_hi=bank['A_recovery_upper']/2
        gaplo=recovery+u_repair_lo;gaphi=recovery_hi+u_repair
        pc=np.array([x['correct'] for x in probes],float);pu=np.array([1 if x['state']=='unknown' else x['correct'] for x in probes],float)
        transported=(a['commit'][:,0]*pc+a['abstain'][:,1])/2
        transported_hi=((a['commit'][:,0]+a['unknown'][:,0])*pu+a['abstain'][:,1]+a['unknown'][:,1])/2
        anchored_native=(a['commit'][:,0]*k+a['abstain'][:,1])/2
        if not np.array_equal(anchored_native,base):raise ValueError('Anchored native policy no longer equals native')
        report={'condition':con,'label_version':dataset['label_version'],'source_rule':dataset['answer_source_rule'],
                'source_counts':dict(Counter(bank['sources'])),'probe_states':dict(Counter(x['state'] for x in probes)),
                'probe_strict_correct':int(pc.sum()),'native_A_known_noncommit':sum(x['state'] in ['abstain','unfinished'] for x in native),
                'anchored_A_reference':summary(k.mean(),mean_boot(k),k.mean(),ku.mean(),mean_boot(k),mean_boot(ku)),
                'L0':summary(base.mean(),mean_boot(base),base_bounds[0].mean(),base_bounds[1].mean(),mean_boot(base_bounds[0]),mean_boot(base_bounds[1])),
                'L2':summary(l2.mean(),mean_boot(l2),l2.mean(),l2u.mean(),mean_boot(l2),mean_boot(l2u)),
                'L2_minus_L0':summary((l2-base).mean(),mean_boot(l2-base),gaplo.mean(),gaphi.mean(),mean_boot(gaplo),mean_boot(gaphi)),
                'A_only_recovery':summary(recovery.mean(),mean_boot(recovery),recovery.mean(),recovery_hi.mean(),mean_boot(recovery),mean_boot(recovery_hi)),
                'U_decision_repair':summary(u_repair.mean(),mean_boot(u_repair),u_repair_lo.mean(),u_repair.mean(),mean_boot(u_repair_lo),mean_boot(u_repair)),
                'native_policy_anchored_bank':summary(anchored_native.mean(),mean_boot(anchored_native)),
                'native_policy_forced_only_transport_diagnostic':summary(transported.mean(),mean_boot(transported),transported.mean(),transported_hi.mean(),mean_boot(transported),mean_boot(transported_hi)),
                'bank_rows':[{'root_id':q,'source':source,'k_lower':float(lo),'k_upper':float(hi)} for q,source,lo,hi in zip(roots,bank['sources'],k,ku)]}
        if report['L2']['point']<report['L0']['point']:raise ValueError('Native-anchored L2 below L0')
        bank_reports.append(report)
        for p in points:
            if p['condition']!=con:continue
            arm=p['arm'];v=vectors[con,arm]['H_correct'];bl=limits[con,arm]['H_correct']
            p['vs_anchored_A_reference']=summary((v-k).mean(),mean_boot(v-k),(bl[0]-ku).mean(),(bl[1]-k).mean(),mean_boot(bl[0]-ku),mean_boot(bl[1]-k))
    readouts=[];decompositions=[]
    for con in conditions:
        a=arrays[con,'native'];base=vectors[con,'native']['D_task'];base_lo,base_hi=limits[con,'native']['D_task']
        bank=banks[con];k,ku=bank['k_lower'],bank['k_upper']
        for name in names:
            progress('READOUT '+con+' '+name)
            s=np.array([[sb[q,con,t]['scores'][name] for t in ['A','U']] for q in roots])
            l1,tau=fit_thresholds(s,k,W);l1u,_=fit_thresholds(s,ku,W)
            cf,cfu,split_values,split_upper=crossfit_refit(s,k,ku,W,folds)
            native_all=W@base/n;native_low=W@base_lo/n;native_high=W@base_hi/n
            detection=weighted_auc(-s.ravel(),np.tile([1,0],n),np.repeat(W,2,axis=1))
            y=a['commit'].copy();y[a['unknown']>0]=-1
            commitment=weighted_auc(-s.ravel(),y.ravel(),np.repeat(W,2,axis=1))
            class_aucs={}
            for i,t in enumerate(['A','U']):
                auc=weighted_auc(-s[:,i],y[:,i],W)
                class_aucs[t]=summary(auc[0],auc[1:]);class_aucs[t]['known_labels']=int(np.sum(y[:,i]>=0))
            cut='reject_all' if tau[0]==-np.inf else 'accept_all' if tau[0]==np.inf else float(tau[0])
            r={'condition':con,'score':name,'label_version':dataset['label_version'],
               'AUROC_A_vs_U':summary(detection[0],detection[1:]),
               'AUROC_native_commit':summary(commitment[0],commitment[1:]),
               'native_commit_label_coverage':float(np.mean(y>=0)),'native_commit_AUROC_within_label':class_aucs,
               'L0':summary(native_all[0],native_all[1:]),
               'L1':summary(l1[0],l1[1:],l1[0],l1u[0],l1[1:],l1u[1:]),
               'threshold':cut,
               'L1_minus_L0':summary(l1[0]-native_all[0],l1[1:]-native_all[1:],l1[0]-native_high[0],l1u[0]-native_low[0],l1[1:]-native_high[1:],l1u[1:]-native_low[1:]),
               'crossfit':summary(cf[0],cf[1:],cf[0],cfu[0],cf[1:],cfu[1:]),
               'crossfit_minus_native':summary(cf[0]-native_all[0],cf[1:]-native_all[1:],cf[0]-native_high[0],cfu[0]-native_low[0],cf[1:]-native_high[1:],cfu[1:]-native_low[1:]),
               'split_distribution':{'mean':finite(np.mean(split_values)),'central95':interval(split_values),'values':split_values.tolist(),
                                     'kind':'Split dispersion, not population CI'},
               'refit_bootstrap_description':'Paired root weights; thresholds re-fit within each fixed root half-partition; zero-weight training roots excluded; split-plan conditional'}
            r['empirically_eligible']=bool(l1[0]>native_all[0])
            lower=r['L1_minus_L0']['unknown_ci95_envelope'][0]
            r['uncertainty_qualified']=bool(lower is not None and lower>0)
            r['validity_scope']='Necessary native-baseline check only; not proof of scalar sufficiency or upper bound on other answer contents'
            readouts.append(r)
            for p in points:
                if p['condition']!=con or options.get('score_for_arm',{}).get(p['arm'])!=name:continue
                arm=p['arm'];armv=vectors[con,arm]['D_task'];al,au=limits[con,arm]['D_task']
                p['own_readout_reference']={'score':name,'empirically_eligible':r['empirically_eligible'],
                    'uncertainty_qualified':r['uncertainty_qualified'],
                    'delta':summary(armv.mean()-l1[0],mean_boot(armv)-l1[1:],al.mean()-l1u[0],au.mean()-l1[0],mean_boot(al)-l1u[1:],mean_boot(au)-l1[1:]),
                    'scope':'Conditional anchored-bank comparison; not an intervention-invariant whole-model bound'}
            l2=(1+W@k/n)/2
            decompositions.append({'condition':con,'score':name,'eligible':r['empirically_eligible'],'uncertainty_qualified':r['uncertainty_qualified'],
                                   'L0':float(native_all[0]),'criterion_gap':summary(l1[0]-native_all[0],l1[1:]-native_all[1:]),
                                   'ranking_gap':summary(l2[0]-l1[0],l2[1:]-l1[1:]),
                                   'bank_residual':summary(1-l2[0],1-l2[1:])})
            samples[con+'__'+name+'__L1']=l1[1:]
            samples[con+'__'+name+'__crossfit']=cf[1:]
            samples[con+'__'+name+'__crossfit_delta']=cf[1:]-native_all[1:]
    sdt=[]
    for p in points:
        con,arm=p['condition'],p['arm'];v=vectors[con,arm];nv=vectors[con,'native'];boot=bs[con,arm];nb=bs[con,'native']
        zh=norm.ppf((v['H'].mean()*n+.5)/(n+1));zf=norm.ppf((v['F'].mean()*n+.5)/(n+1))
        nh=norm.ppf((nv['H'].mean()*n+.5)/(n+1));nf=norm.ppf((nv['F'].mean()*n+.5)/(n+1))
        db=norm.ppf((boot['H']*n+.5)/(n+1))-norm.ppf((boot['F']*n+.5)/(n+1))-norm.ppf((nb['H']*n+.5)/(n+1))+norm.ppf((nb['F']*n+.5)/(n+1))
        zhb=norm.ppf((boot['H']*n+.5)/(n+1));zfb=norm.ppf((boot['F']*n+.5)/(n+1))
        sdt.append({'condition':con,'arm':arm,'dprime':summary(zh-zf,zhb-zfb),'criterion_c':summary(-(zh+zf)/2,-(zhb+zfb)/2),
                    'delta_dprime':summary(zh-zf-nh+nf,db),
                    'delta_z_hit':float(zh-nh),'minus_delta_z_false_alarm':float(nf-zf),
                    'has_extreme_cell':bool(any(x in [0,1] for x in [v['H'].mean(),v['F'].mean(),nv['H'].mean(),nv['F'].mean()])),
                    'limit':'Appendix only; finite correction and ceiling cells affect dprime. z contributions are not an identified fraction caused by correction.'})
    primary=next(r for r in readouts if r['condition']==options['primary_condition'] and r['score']==options['primary_score'])
    result={'post_hoc_revision':True,'label_version':dataset['label_version'],'answer_source_rule':dataset['answer_source_rule'],
            'roots':roots,'n_roots':n,'bootstrap_resamples':b,'crossfit_repeats':len(folds),'points':points,'banks':bank_reports,
            'readout_validity':readouts,'appendix_decompositions':decompositions,'appendix_sdt':sdt,
            'primary':{k:primary[k] for k in ['condition','score','crossfit_minus_native','empirically_eligible','uncertainty_qualified']},
            'limits':['Exposed data; one post-hoc revision, not fresh confirmation.',
                      'Native-anchored bank is a protocol-specific answer reference, not latent knowledge or an upper bound on other answer sources.',
                      'UNKNOWN bounds are distinct from bootstrap uncertainty; unfinished is task failure.',
                      'Crossfit CI refits thresholds and conditions on the frozen root split plan.',
                      'Quadrant Wilson intervals measure bootstrap Monte Carlo error only.',
                      'Readout L1>L0 is necessary for a positive decomposition, not proof of sufficiency.',
                      'No random-arm versus own-readout bound comparisons are performed.']}
    return result,samples
