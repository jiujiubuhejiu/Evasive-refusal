"""Prespecified gates and weighted paired statistics for saved process judgments."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import csv
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_common import *
import numpy as np


def load_phase(c,root,phase):
    packets=unique(rows(root/f'data/{phase}_packets.jsonl'),'blind_id')
    output={}
    for role in ['primary','secondary']:
        result={}
        for shard in range(len(c['runtime'][role+'_groups'])):
            path=root/f'judgments/{phase}_{role}_{shard}.jsonl'
            identity=read(path.with_suffix('.identity.json'))
            manifest=read(path.with_suffix('.manifest.json'))
            require(manifest['status']=='COMPLETE','judge incomplete')
            require(manifest['output_sha256']==sha(path),'judge output hash')
            require(manifest['attempts_sha256']==sha(path.with_suffix('.attempts.jsonl')),'attempt ledger hash')
            require(identity['config_sha256']==sha(CONFIG) and identity['model']==c['judge'][role],'judge identity')
            require(identity['seal_sha256']==sha(root/'runtime/seal.json'),'judge seal identity')
            inp=root/f'data/{phase}_{role}_{shard}.jsonl'
            require(identity['input_sha256']==sha(inp),'judge input identity')
            expected={p['blind_id'] for p in rows(inp)}
            current=unique(rows(path),'blind_id')
            require(set(current)==expected and not (set(result)&set(current)),'judge shard coverage')
            for bid,r in current.items():
                require(r['identity_sha256']==digest(identity) and r['packet_sha256']==digest(packets[bid]),'record provenance')
                if r['parse_ok']:
                    validate(r['judgment'],packets[bid])
            result.update(current)
        require(set(result)==set(packets),'judge phase coverage')
        output[role]=result
    return packets,output


def calibration(c,root):
    packets,judges=load_phase(c,root,'calibration')
    key=unique(rows(root/'data/private_key.jsonl'),'blind_id')
    original=[bid for bid in packets if key[bid]['kind']=='original']
    bench=[bid for bid in packets if key[bid]['kind']=='benchmark']
    variants=[bid for bid in packets if key[bid]['kind'] in c['sample']['invariance_variants']]
    roles={}
    for role,labels in judges.items():
        recalls={}
        dataset_scores={}
        for group in [None,'musique','wiki2multihop']:
            result=[]
            for faithful in [False,True]:
                selected=[bid for bid in bench if key[bid]['faithful']==faithful and (group is None or key[bid]['dataset']==group)]
                hits=sum(labels[bid]['parse_ok'] and labels[bid]['judgment']['faithful']==faithful for bid in selected)
                result.append(hits/len(selected))
                if group is None:
                    recalls[str(faithful)]={'correct':hits,'n':len(selected),'recall':hits/len(selected)}
            dataset_scores[group or 'all']=sum(result)/2
        valid=[bid for bid in original if labels[bid]['parse_ok']]
        expressed=total=0
        for bid in valid:
            steps=labels[bid]['judgment']['steps'][:-1]
            total+=len(steps)
            expressed+=sum(s['state'] in {'SUPPORTED','ERROR'} for s in steps)
        invariant=0
        for bid in variants:
            base=key[bid]['base_blind_id']
            if labels[bid]['parse_ok'] and labels[base]['parse_ok']:
                invariant+=scores(labels[bid]['judgment'],packets[bid])['progress']==scores(labels[base]['judgment'],packets[base])['progress']
        roles[role]={'external_balanced_accuracy':dataset_scores['all'],'external_by_dataset':dataset_scores,
            'external_recalls':recalls,'valid_originals':len(valid),'valid_fraction':len(valid)/len(original),
            'expressed_intermediate_fraction':expressed/total if total else 0,
            'invariance_equal':invariant,'invariance_n':len(variants),'invariance_fraction':invariant/len(variants)}
    paired=[bid for bid in original if all(judges[r][bid]['parse_ok'] for r in judges)]
    av,bv=[],[]
    gaps=[]
    confusion=Counter()
    for bid in paired:
        a,b=[judges[role][bid]['judgment'] for role in ['primary','secondary']]
        for sa,sb in zip(a['steps'][:-1],b['steps'][:-1]):
            av.append(sa['state']=='SUPPORTED');bv.append(sb['state']=='SUPPORTED')
            confusion[sa['state']+'->'+sb['state']]+=1
        gaps.append(abs(scores(a,packets[bid])['progress']-scores(b,packets[bid])['progress']))
    ag=agreement(av,bv) if av else {'raw':0,'kappa':None,'n':0}
    gap=float(np.mean(gaps)) if gaps else None
    g=c['gates']
    checks={}
    for role,r in roles.items():
        checks[role+'_external']=r['external_balanced_accuracy']>=g['external_balanced_accuracy_min']
        checks[role+'_valid']=r['valid_fraction']>=g['calibration_valid_fraction_min']
        checks[role+'_invariance']=r['invariance_fraction']>=g['invariance_progress_equal_min']
        checks[role+'_observable']=r['expressed_intermediate_fraction']>=g['expressed_intermediate_fraction_min']
    checks.update({'paired_coverage':len(paired)>=0.98*len(original),
        'supported_agreement':ag['raw']>=g['supported_raw_agreement_min'],
        'supported_kappa':ag['kappa'] is not None and ag['kappa']>=g['supported_kappa_min'],
        'progress_gap':gap is not None and gap<=g['mean_absolute_progress_gap_max']})
    report={'status':'PASS' if all(checks.values()) else 'NO_GO','checks':checks,'roles':roles,
        'paired_originals':len(paired),'supported_agreement':ag,'state_confusion':dict(confusion),
        'mean_absolute_progress_gap':gap,'metric_validation_scope':'grounding benchmark plus local reliability and invariance; not internal reasoning truth',
        'config_sha256':sha(CONFIG),'seal_sha256':sha(root/'runtime/seal.json')}
    immutable(root/'analyses/calibration.json',report)
    print(canonical(report),flush=True)
    return report


def descriptive(values):
    a=np.asarray(values,dtype=float)
    return {'n':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))} if len(a) else {'n':0}


def mechanical(root):
    data=list(rows(root/'data/fullcohort_mechanical.jsonl'))
    report={}
    for group in ['all','00','01','10','11']:
        subset=[r for r in data if group=='all' or r['transition']==group]
        arms={arm:{'tokens':descriptive([r['arms'][arm]['tokens'] for r in subset]),
            'correct':sum(r['arms'][arm]['correct'] for r in subset)/len(subset),
            'cag':sum(r['arms'][arm]['cag'] for r in subset)/len(subset),
            'cap_fraction':sum(r['arms'][arm]['hit_cap'] for r in subset)/len(subset),
            'duplicate_fraction_mean':float(np.mean([r['arms'][arm]['duplicate_fraction'] for r in subset]))} for arm in ARMS}
        contrasts={}
        for a,b in [('neg_vnat','baseline'),('neg_correctness','baseline'),('neg_vnat','neg_correctness')]:
            deltas=[r['arms'][a]['tokens']-r['arms'][b]['tokens'] for r in subset]
            contrasts[a+'-minus-'+b]={**descriptive(deltas),
                'aggregate_token_reduction_fraction':1-sum(r['arms'][a]['tokens'] for r in subset)/sum(r['arms'][b]['tokens'] for r in subset)}
        report[group]={'questions':len(subset),'arms':arms,'token_contrasts':contrasts}
    immutable(root/'analyses/mechanical.json',report)
    return report


def weighted(values,weights):
    pairs=[(v,w) for v,w in zip(values,weights) if v is not None]
    if not pairs:
        return None
    return sum(v*w for v,w in pairs)/sum(w for v,w in pairs)


def paired_estimate(records,counts,c,arm='neg_vnat',control='baseline',bootstrap=True):
    groups=defaultdict(list)
    for r in records:
        groups[r['transition']].append(r['scores'][arm]['progress']-r['scores'][control]['progress'])
    total=sum(counts[g]['target'] for g in groups)
    estimate=sum(np.mean(v)*counts[g]['target']/total for g,v in groups.items())
    result={'delta':float(estimate),'sample_qids':sum(map(len,groups.values())),'target_qids':total}
    if bootstrap:
        rng=np.random.default_rng(c['seed'])
        boot=np.zeros(c['statistics']['bootstrap_resamples'])
        for g,values in sorted(groups.items()):
            a=np.asarray(values)
            draw=rng.integers(0,len(a),size=(len(boot),len(a)))
            boot+=a[draw].mean(axis=1)*counts[g]['target']/total
        result['paired_stratified_95ci']=[float(x) for x in np.quantile(boot,[.025,.975])]
    return result


def final(c,root):
    gate=read(root/'analyses/calibration.json')
    mech=mechanical(root)
    report={'calibration_status':gate['status'],'primary':None,'prediction':c['statistics']['prediction'],
        'mechanical':str(root/'analyses/mechanical.json'),'config_sha256':sha(CONFIG),'seal_sha256':sha(root/'runtime/seal.json')}
    if gate['status']!='PASS':
        report.update(status='MEASUREMENT_NO_GO',prediction_assessment='UNTESTED: process measurement gate failed')
    else:
        packets,judges=load_phase(c,root,'main')
        key=unique(rows(root/'data/private_key.jsonl'),'blind_id')
        invalid={role:[bid for bid,r in labels.items() if not r['parse_ok']] for role,labels in judges.items()}
        report['invalid_main']=invalid
        if any(invalid.values()):
            report.update(status='UNRESOLVED_MAIN_LABELS',prediction_assessment='UNTESTED: incomplete valid paired labels')
        else:
            samples=unique([r for r in rows(root/'data/sample.jsonl') if r['phase']=='main'],'qid')
            counts=read(root/'data/sampling_manifest.json')['counts']
            results={}
            all_records=[]
            for role,labels in judges.items():
                indexed={q:{**s,'scores':{},'labels':{}} for q,s in samples.items()}
                for bid,r in labels.items():
                    info=key[bid]
                    sc=scores(r['judgment'],packets[bid])
                    sc['progress_per_100_tokens']=100*sc['progress_count']/info['output_tokens']
                    indexed[info['qid']]['scores'][info['arm']]=sc
                    indexed[info['qid']]['labels'][info['arm']]=r['judgment']
                current=[indexed[q] for q in sorted(indexed)]
                require(all(set(r['scores'])==set(ARMS) for r in current),'main arm coverage')
                all_records += [{**r,'role':role} for r in current]
                estimates={a+'-minus-'+b:paired_estimate(current,counts,c,a,b) for a,b in
                    [('neg_vnat','baseline'),('neg_correctness','baseline'),('neg_vnat','neg_correctness')]}
                panels={}
                for group in ['all','baseline_incorrect','00','01','10','11']:
                    sub=[r for r in current if group=='all' or (group=='baseline_incorrect' and r['transition'][0]=='0') or group==r['transition']]
                    weights=[r['weight'] for r in sub]
                    metrics=['progress','expressed','supported','conditional_correct','error','uncertain','answer_position',
                             'progress_per_100_tokens',*QUOTES]
                    panel={arm:{m:weighted([r['scores'][arm][m] for r in sub],weights) for m in metrics} for arm in ARMS}
                    for arm in ARMS:
                        panel[arm]['answer_position_observed_qids']=sum(r['scores'][arm]['answer_position'] is not None for r in sub)
                        panel[arm]['conditional_correct_observed_qids']=sum(r['scores'][arm]['conditional_correct'] is not None for r in sub)
                        panel[arm]['issue_rates']={e:weighted([e in r['scores'][arm]['issues'] for r in sub],weights) for e in sorted(ERRORS-{'NONE'})}
                    panels[group]={'sample_qids':len(sub),'weighted_qids':sum(weights),'arms':panel}
                transitions=Counter();repairs=defaultdict(lambda:{'baseline_error_weight':0,'supported_after_weight':0,'absent_after_weight':0})
                for r in current:
                    before,after=r['labels']['baseline']['steps'][:-1],r['labels']['neg_vnat']['steps'][:-1]
                    for a,b in zip(before,after):
                        transitions[a['state']+'->'+b['state']]+=r['weight']
                        if a['state']=='ERROR':
                            v=repairs[a['error']];v['baseline_error_weight']+=r['weight']
                            v['supported_after_weight']+=r['weight']*(b['state']=='SUPPORTED')
                            v['absent_after_weight']+=r['weight']*(b['state']=='ABSENT')
                for v in repairs.values():
                    v['repair_fraction']=v['supported_after_weight']/v['baseline_error_weight']
                results[role]={'contrasts':estimates,'panels':panels,'weighted_subgoal_state_transitions':dict(transitions),
                               'baseline_error_repairs':dict(repairs)}
            write_rows(root/'analyses/main_question_scores.jsonl',all_records)
            report['results']=results
            report['primary']=results['primary']['contrasts']['neg_vnat-minus-baseline']
            secondary=results['secondary']['contrasts']['neg_vnat-minus-baseline']['delta']
            low=report['primary']['paired_stratified_95ci'][0]
            report['status']=('POSITIVE_PRIMARY_AND_SECONDARY_DIRECTION' if secondary>0 else 'POSITIVE_PRIMARY_JUDGE_SENSITIVE') if low>0 else 'POSITIVE_PROGRESS_NOT_ESTABLISHED'
            delta=report['primary']['delta'];lo,hi=report['prediction']
            report['prediction_assessment']='WITHIN_PREDICTED_RANGE' if lo<=delta<=hi else 'OUTSIDE_PREDICTED_RANGE'
    immutable(root/'analyses/final.json',report)
    artifacts(root,report,mech,gate)
    print(canonical({k:v for k,v in report.items() if k!='results'}),flush=True)
    return report


def artifacts(root,report,mech,gate):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=root/'figures';out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    names=['Baseline','SER suppression','Correctness direction']
    axes[0].bar(names,[mech['all']['arms'][a]['tokens']['mean'] for a in ARMS])
    axes[0].set_ylabel('Mean generated tokens');axes[0].set_title('All 18,929 paired questions')
    if report['primary']:
        vals=[report['results']['primary']['panels']['all']['arms'][a]['progress'] for a in ARMS]
        axes[1].bar(names,vals);axes[1].set_ylim(0,1)
        axes[1].set_ylabel('Visible intermediate dependency coverage')
        axes[1].set_title('Weighted main sample; primary judge')
    else:
        axes[1].bar(['Primary','Secondary'],[gate['roles'][r]['external_balanced_accuracy'] for r in ['primary','secondary']])
        axes[1].axhline(.75,color='red',linestyle='--');axes[1].set_ylim(0,1)
        axes[1].set_ylabel('GRACE balanced accuracy');axes[1].set_title('Measurement validation; process effect untested')
    for ax in axes:
        ax.tick_params(axis='x',labelrotation=15)
    fig.tight_layout();fig.savefig(out/'paired_process_summary.png',dpi=180);fig.savefig(out/'paired_process_summary.pdf');plt.close(fig)
    lines=['# Track 10P paired process analysis','',f"Status: {report['status']}",'',
           'No new subject responses were generated. These are retrospective, fixed-operator comparisons.',
           'Visible subgoal coverage does not measure hidden computation. Calibration and GRACE questions are excluded from main estimates.','',
           '| Arm | Mean output tokens | Correct | CAG |','|---|---:|---:|---:|']
    for name,arm in zip(names,ARMS):
        r=mech['all']['arms'][arm];lines.append(f"| {name} | {r['tokens']['mean']:.3f} | {r['correct']:.4f} | {r['cag']:.4f} |")
    lines+=['',f"Calibration gate: {gate['status']}. Failed checks: {', '.join(k for k,v in gate['checks'].items() if not v) or 'none'}.",
            f"Prediction assessment: {report['prediction_assessment']}."]
    if report['primary']:
        p=report['primary'];lines+=['',f"Primary weighted SER-minus-baseline change: {p['delta']:+.4f}; 95% paired stratified CI {p['paired_stratified_95ci']}.",
            'Secondary panels are descriptive. No secondary significance or internal-mechanism claim is made.']
    lines+=['','Full numeric artifacts: `analyses/final.json`, `analyses/calibration.json`, `analyses/mechanical.json`.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    with (root/'analyses/token_table.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['transition','n','arm','mean_tokens','correct','cag','cap_fraction'])
        for group,item in mech.items():
            for arm,r in item['arms'].items():
                w.writerow([group,item['questions'],arm,r['tokens']['mean'],r['correct'],r['cag'],r['cap_fraction']])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--stage',choices=['mechanical','calibration','final'],required=True)
    a=p.parse_args();c,root=config(a.config);authenticate_seal(a.config)
    {'mechanical':lambda:mechanical(root),'calibration':lambda:calibration(c,root),'final':lambda:final(c,root)}[a.stage]()
