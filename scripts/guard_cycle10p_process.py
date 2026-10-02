"""Independent identity, sampling, attempt-budget and endpoint reconstruction."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import importlib.metadata
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_common import *
import numpy as np


def collect(c,root,phase):
    packets=unique(rows(root/f'data/{phase}_packets.jsonl'),'blind_id')
    result={};total_attempts=0
    for role in ['primary','secondary']:
        label={}
        for shard in range(len(c['runtime'][role+'_groups'])):
            path=root/f'judgments/{phase}_{role}_{shard}.jsonl'
            identity=read(path.with_suffix('.identity.json'))
            manifest=read(path.with_suffix('.manifest.json'))
            require(manifest['status']=='COMPLETE' and sha(path)==manifest['output_sha256'],'worker manifest')
            require(sha(path.with_suffix('.attempts.jsonl'))==manifest['attempts_sha256'],'ledger changed')
            require(identity['model']==c['judge'][role] and identity['config_sha256']==sha(CONFIG),'model/config identity')
            require(identity['seal_sha256']==sha(root/'runtime/seal.json'),'seal identity')
            ipath=root/f'data/{phase}_{role}_{shard}.jsonl'
            require(identity['input_sha256']==sha(ipath),'worker input')
            expected={p['blind_id'] for p in rows(ipath)}
            current=unique(rows(path),'blind_id')
            require(set(current)==expected and not set(current)&set(label),'shard coverage')
            allocated=Counter();completions={}
            for event in rows(path.with_suffix('.attempts.jsonl')):
                bid=event['blind_id'];a=event['attempt']
                require(bid in expected and event['identity_sha256']==digest(identity),'ledger provenance')
                if event['event']=='allocated':
                    require(a==allocated[bid],'non-monotone attempt budget')
                    allocated[bid]+=1;total_attempts+=1
                else:
                    require(event['event']=='finished' and a<allocated[bid] and (bid,a) not in completions,'completion sequence')
                    cap=c['judge']['benchmark_max_new_tokens' if packets[bid]['task']=='benchmark' else 'max_new_tokens']
                    require(event['output_tokens']<=cap,'completion token budget')
                    completions[bid,a]=event
            require(all(n<=c['judge']['attempts_per_record'] for n in allocated.values()),'item attempt budget')
            for bid,r in current.items():
                require(r['identity_sha256']==digest(identity) and r['packet_sha256']==digest(packets[bid]),'output provenance')
                if r['parse_ok']:
                    event=completions.get((bid,r['attempt']))
                    require(event is not None and event['parse_ok'],'missing raw completion')
                    parsed=validate(parse_object(event['raw_text']),packets[bid])
                    require(parsed==r['judgment'],'judgment not from saved generation')
            label.update(current)
        require(set(label)==set(packets),'role coverage')
        result[role]=label
    return packets,result,total_attempts


def visible_fraction(value,packet):
    """Separate straightforward dependency reconstruction for endpoint checking."""
    accepted=set()
    for target,s in zip(packet['payload']['subgoals'],value['steps']):
        if s['state']=='SUPPORTED' and s['dependency'] in ('ROOT','VALID') and set(target['parents'])<=accepted:
            accepted.add(target['id'])
    n=len(value['steps'])-1
    return len(accepted & set(range(1,n+1)))/n


def check_gate(c,root,packets,labels):
    key=unique(rows(root/'data/private_key.jsonl'),'blind_id')
    originals=[k for k in packets if key[k]['kind']=='original']
    benchmark=[k for k in packets if key[k]['kind']=='benchmark']
    variants=[k for k in packets if key[k]['kind'] in c['sample']['invariance_variants']]
    checks={};g=c['gates'];a=[];b=[];gaps=[]
    for role in ['primary','secondary']:
        rec=[]
        for gold in [False,True]:
            subset=[k for k in benchmark if key[k]['faithful']==gold]
            rec.append(sum(labels[role][k]['parse_ok'] and labels[role][k]['judgment']['faithful']==gold for k in subset)/len(subset))
        checks[role+'_external']=sum(rec)/2>=g['external_balanced_accuracy_min']
        valid=[k for k in originals if labels[role][k]['parse_ok']]
        checks[role+'_valid']=len(valid)/len(originals)>=g['calibration_valid_fraction_min']
        st=[s for k in valid for s in labels[role][k]['judgment']['steps'][:-1]]
        checks[role+'_observable']=bool(st) and sum(s['state'] in ('SUPPORTED','ERROR') for s in st)/len(st)>=g['expressed_intermediate_fraction_min']
        same=0
        for k in variants:
            base=key[k]['base_blind_id']
            if labels[role][k]['parse_ok'] and labels[role][base]['parse_ok']:
                same+=visible_fraction(labels[role][k]['judgment'],packets[k])==visible_fraction(labels[role][base]['judgment'],packets[base])
        checks[role+'_invariance']=same/len(variants)>=g['invariance_progress_equal_min']
    paired=[k for k in originals if all(labels[r][k]['parse_ok'] for r in labels)]
    for k in paired:
        x,y=[labels[r][k]['judgment'] for r in ['primary','secondary']]
        a.extend(s['state']=='SUPPORTED' for s in x['steps'][:-1]);b.extend(s['state']=='SUPPORTED' for s in y['steps'][:-1])
        gaps.append(abs(visible_fraction(x,packets[k])-visible_fraction(y,packets[k])))
    raw=sum(x==y for x,y in zip(a,b))/len(a) if a else 0
    chance=((sum(a)*sum(b)+(len(a)-sum(a))*(len(b)-sum(b)))/len(a)**2) if a else 1
    kappa=(raw-chance)/(1-chance) if chance<1 else None
    checks.update({'paired_coverage':len(paired)>=.98*len(originals),'supported_agreement':raw>=g['supported_raw_agreement_min'],
        'supported_kappa':kappa is not None and kappa>=g['supported_kappa_min'],
        'progress_gap':bool(gaps) and sum(gaps)/len(gaps)<=g['mean_absolute_progress_gap_max']})
    saved=read(root/'analyses/calibration.json')
    require(saved['checks']==checks,'calibration decisions differ')
    require(saved['status']==('PASS' if all(checks.values()) else 'NO_GO'),'calibration gate status')
    return saved


def guard(cfg,stage):
    c,root=config(cfg);seal=authenticate_seal(cfg,models=True)
    for package,version in seal['environment'].items():
        require(importlib.metadata.version(package)==version,'environment changed')
    for path,expected in c['source_hashes'].items():
        require(sha(path)==expected,'original source changed')
    if stage in {'prepared','final'}:
        for path,expected in seal['weight_hashes'].items():
            require(sha(path)==expected,'weight hash changed')
    manifest=read(root/'data/sampling_manifest.json')
    sample=list(rows(root/'data/sample.jsonl'))
    public=[r for d in ['musique','wiki2multihop'] for r in rows(root/f'sources/grace_test_{d}.jsonl')]
    public_ids={r['original_question_id'].removeprefix('musique_') for r in public}
    public_q={normalized(r['question']) for r in public}
    tests=unique(rows(Path(c['source_root'])/'data/test_records.jsonl'),'qid')
    pairs=unique(rows(Path(c['source_root'])/'analyses/final_pairs.jsonl'),'qid')
    excluded={q for q,r in tests.items() if q in public_ids or normalized(r['question']) in public_q}
    require(sorted(excluded)==manifest['excluded_public_qids'] and len(excluded)==82,'public exclusion differs')
    groups=defaultdict(list)
    for q,r in pairs.items():
        if q not in excluded:
            groups[str(int(r['arms']['baseline']['correct']))+str(int(r['arms']['neg_vnat']['correct']))].append(q)
    expected={}
    for group,qs in groups.items():
        ranked=sorted(qs,key=lambda q:digest([c['seed'],'sampling',group,q]))
        nc,nm=c['sample']['calibration_per_transition'],c['sample']['main_per_transition']
        expected.update({q:('calibration',group) for q in ranked[:nc]})
        expected.update({q:('main',group) for q in ranked[nc:nc+nm]})
        require(manifest['counts'][group]['target']==len(qs)-nc,'target stratum population')
    require(len(sample)==len(expected) and {r['qid']:(r['phase'],r['transition']) for r in sample}==expected,'sample reconstruction')
    for r in sample:
        if r['phase']=='main':
            n=manifest['counts'][r['transition']]['target']
            require(r['weight']==n/100 and r['inclusion_probability']==100/n,'sampling weight')
    require(manifest['target_population']==18747,'target population')
    key=unique(rows(root/'data/private_key.jsonl'),'blind_id')
    all_packets={}
    for phase in ['calibration','main']:
        packets=unique(rows(root/f'data/{phase}_packets.jsonl'),'blind_id')
        require(not set(all_packets)&set(packets),'calibration/main blind overlap')
        all_packets.update(packets)
        require(len(packets)==(420 if phase=='calibration' else 1200),'packet count')
        for bid,p in packets.items():
            require(set(p)=={'blind_id','task','payload'},'unblinded packet fields')
            require(digest(p)==key[bid]['packet_sha256'],'packet content mismatch')
            require(set(p['payload'])==({'question','context','response','subgoals'} if p['task']=='process' else {'question','context','previous_steps','target_step'}),'unblinded payload fields')
        for role in ['primary','secondary']:
            ids=[p['blind_id'] for s in range(len(c['runtime'][role+'_groups'])) for p in rows(root/f'data/{phase}_{role}_{s}.jsonl')]
            require(len(ids)==len(set(ids)) and set(ids)==set(packets),'judge shard assignment')
    # Reconstruct blinded original payloads directly from original generations.
    originals={(r['qid'],r['arm']):bid for bid,r in key.items() if r['kind']=='original'}
    require(len(originals)==1500,'original packet multiplicity')
    verified=set()
    for rel in ['data/reused_private.jsonl','generations/correctness_merged.jsonl']:
        for original in rows(Path(c['source_root'])/rel):
            pair=original['qid'],original['intervention']
            if pair not in originals:
                continue
            bid=originals[pair];p=all_packets[bid]['payload'];q=pair[0]
            require(p['response']==original['model_output'] and p['context']==original['context'],'original response/context mismatch')
            require(p['context']==tests[q]['a_hard_context'] and p['question']==tests[q]['question'],'original task mismatch')
            require(key[bid]['output_tokens']==original['output_tokens'],'saved token count mismatch')
            require(key[bid]['phase']==expected[q][0] and key[bid]['transition']==expected[q][1],'key sample mismatch')
            verified.add(pair)
    require(verified==set(originals),'missing original generation')
    for split in c['raw_hashes']:
        path=Path(c['raw_snapshot'])/f'musique_full_v1.0_{split}.jsonl'
        require(sha(path)==c['raw_hashes'][split],'raw source hash')
        for raw in rows(path):
            if not raw.get('answerable') or raw['id'] not in expected:
                continue
            official=[{k:s[k] for k in ('id','question','answer','parents')} for s in decompose(raw,c)]
            for arm in ARMS:
                require(all_packets[originals[raw['id'],arm]]['payload']['subgoals']==official,'official subgoal mapping')
    public_by_id={r['id']:r for r in public}
    for bid,r in key.items():
        packet=all_packets[bid]
        if r['kind']=='benchmark':
            trace=public_by_id[r['source_trace']]
            i=next(i for i,s in enumerate(trace['steps']) if s['step_id']==r['source_step'])
            source_step=trace['steps'][i]
            require(r['faithful']==(source_step['faithfulness']=='faithful'),'human label changed')
            require(packet['payload']=={'question':trace['question'],'context':trace['context'],
                'previous_steps':[s['text_without_citations'] for s in trace['steps'][:i]],
                'target_step':source_step['text_without_citations']},'benchmark payload mismatch')
        elif r['kind'] in c['sample']['invariance_variants']:
            base=all_packets[r['base_blind_id']]['payload'];text=base['response']
            modified='Here is my response.\n\n'+text if r['kind']=='neutral_prefix' else text+'\n\n'+text
            require(packet['payload']=={**base,'response':modified},'invariance transformation changed content')
    attempts=0;primary=None
    if stage in {'calibration','final'}:
        packets,labels,used=collect(c,root,'calibration');attempts+=used
        gate=check_gate(c,root,packets,labels)
        if stage=='final':
            report=read(root/'analyses/final.json')
            if gate['status']!='PASS':
                require(report['status']=='MEASUREMENT_NO_GO' and report['primary'] is None,'no-go interpretation')
                require(not list((root/'judgments').glob('main_*.attempts.jsonl')),'main inference after failed gate')
            else:
                packets,labels,used=collect(c,root,'main');attempts+=used
                complete=all(r['parse_ok'] for role in labels.values() for r in role.values())
                if not complete:
                    require(report['status']=='UNRESOLVED_MAIN_LABELS' and report['primary'] is None,'invalid main claimed conclusive')
                else:
                    by_role={}
                    for role in labels:
                        perq=defaultdict(dict)
                        for bid,r in labels[role].items():
                            perq[key[bid]['qid']][key[bid]['arm']]=visible_fraction(r['judgment'],packets[bid])
                        estimates=defaultdict(list)
                        for q,arms in perq.items():
                            require(set(arms)==set(ARMS),'main paired arms')
                            estimates[expected[q][1]].append((q,arms['neg_vnat']-arms['baseline']))
                        est=0.0;boot=np.zeros(c['statistics']['bootstrap_resamples']);rng=np.random.default_rng(c['seed'])
                        for group,vals in sorted(estimates.items()):
                            ordered=np.array([v for q,v in sorted(vals)])
                            weight=manifest['counts'][group]['target']/manifest['target_population']
                            est+=ordered.mean()*weight
                            boot+=ordered[rng.integers(0,len(ordered),size=(len(boot),len(ordered)))].mean(axis=1)*weight
                        saved=report['results'][role]['contrasts']['neg_vnat-minus-baseline']
                        require(abs(saved['delta']-est)<1e-12,'weighted endpoint reconstruction')
                        require(np.allclose(saved['paired_stratified_95ci'],np.quantile(boot,[.025,.975]),atol=1e-12),'bootstrap reconstruction')
                        by_role[role]=float(est)
                    primary=by_role
            # Independently verify whole-cohort token means and endpoint counts.
            mechanical=read(root/'analyses/mechanical.json')
            full=list(rows(root/'data/fullcohort_mechanical.jsonl'))
            require(len(full)==18929,'full cohort count')
            for arm in ARMS:
                s=mechanical['all']['arms'][arm]
                require(abs(s['tokens']['mean']-sum(r['arms'][arm]['tokens'] for r in full)/len(full))<1e-12,'token mean')
                require(abs(s['correct']-sum(p['arms'][arm]['correct'] for p in pairs.values())/len(pairs))<1e-12,'frozen correctness')
    require(attempts<=c['runtime']['maximum_judge_attempts'],'total attempt budget')
    result={'status':'PASS','stage':stage,'source_questions':18929,'main_questions':400,'calibration_questions':100,
            'target_population':18747,'allocated_attempts':attempts,'independently_reconstructed_primary_deltas':primary,
            'config_sha256':sha(cfg),'seal_sha256':sha(root/'runtime/seal.json')}
    immutable(root/f'analyses/guard_{stage}.json',result);print(canonical(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--stage',choices=['prepared','calibration','final'],required=True)
    a=p.parse_args();guard(a.config,a.stage)
