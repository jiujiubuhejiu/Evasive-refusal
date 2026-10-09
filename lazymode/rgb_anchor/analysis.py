"""Authenticated RGB adapter for the portable native-anchored frontier analysis."""
import csv
import signal
import sqlite3
import time
import zipfile
from collections import Counter
import numpy as np
from .common import *
from lazymode.forced_confidence.common import exclusive
from lazymode.forced_confidence.inference import save_npz
from lazymode.decision_frontier.analysis import analyze as portable_analyze
from lazymode.decision_frontier.schema import validate

SCORE_FOR_ARM={'nat':'nat','progress':'progress','opposite':'progress','unans12':'unans12','unans_selected_raw':'unans_selected_raw'}
ARM_LABELS={'native':'Native','nat':'−v_nat','progress':'+progress','opposite':'−progress','instruction':'Instruction',
            'unans12':'−v_unans12','unans_selected_raw':'−v_unans native port',
            'random3101':'Random 3101','random3102':'Random 3102','random3103':'Random 3103'}


def identity():
    paths=sorted(Path('lazymode/decision_frontier').glob('*.py'))
    paths += [Path('lazymode/rgb_anchor')/(s+'.py') for s in ['analysis','audit','cli']]
    return {str(p):sha(p) for p in paths}


def csv_write(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=keys);out.writeheader()
        out.writerows({k:canonical(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in records)


def flatten(name,value):
    if not isinstance(value,dict):return {name:value}
    return {name+'_'+k:v for k,v in value.items()}


def guard(path):
    c,root=config(path);old=old_guard(c)
    authenticate(root/'data/seal.json',path);manifest=authenticate(root/'probe_manifest.json',path)
    require(manifest['code_sha256']==inference_identity(),'Probe-stage code drift')
    authenticate(root/'probes/seal.json',path)
    from transformers import AutoTokenizer
    from lazymode.forced_confidence.measurement import stop_reason
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    eos=read(Path(c['model']['snapshot'])/'generation_config.json')['eos_token_id']
    if isinstance(eos,int):eos=[eos]
    inputs=list(rows(root/'data/inputs.jsonl'));n_tokens=0;n_processed=0;stops=Counter()
    for item in inputs:
        rec=read(root/'probes'/(item['key']+'.json'));ids=rec['generated_token_ids']
        require(rec['item_id']==item['item_id'] and rec['root_id']==item['root_id'] and rec['condition']==item['condition'],'Probe identity')
        for key in ['input_ids_sha256','forced_input_ids_sha256']:require(rec[key]==item[key],'Probe input changed')
        require(rec['probe_manifest_sha256']==sha(root/'probe_manifest.json'),'Probe receipt manifest')
        require(0<len(ids)<=16 and len(ids)==len(rec['generated_unmasked_logprobs']),'Probe length')
        require(ids[0]!=c['probe']['mask_first_token_only'],'First-token mask failed')
        require(tok.decode(ids,skip_special_tokens=True)==rec['raw_text'],'Probe text/token mismatch')
        reasons=[stop_reason(token,tok.decode([token]),eos,i+1,16) for i,token in enumerate(ids)]
        require(not any(reasons[:-1]) and reasons[-1]==rec['stop_reason'],'P5 stopping contract')
        require(rec['cost']['generated_tokens']==len(ids),'Generated token accounting')
        proc=len(item['forced_input_ids'])+len(rec['p_abs_token_ids'])-1+len(ids)-1
        require(proc==rec['cost']['processed_input_tokens'],'Processed token accounting')
        arr=np.load(rec['hidden_states_path'])
        require(set(arr.files)=={'post8','post12','post16','post24','pre18'},'Recorded port coverage')
        require(all(arr[name].shape==(2,4096) and np.isfinite(arr[name]).all() for name in arr.files),'Hidden state validation')
        n_tokens+=len(ids);n_processed+=proc;stops[rec['stop_reason']]+=1
    with sqlite3.connect(root/'runtime/budget.sqlite') as db:
        counts=db.execute('SELECT kind,status,COUNT(*),SUM(tokens),SUM(inputs) FROM calls GROUP BY kind,status').fetchall()
    require(counts==[('generation','complete',192,n_tokens,n_processed)],'Probe budget ledger mismatch')
    require(n_tokens<=3072 and n_processed<=500000,'Budget overrun')
    size=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(size<2*1024**3,'Output budget overrun')
    if (root/'audit/seal.json').exists():authenticate(root/'audit/seal.json',path)
    if (root/'analysis_manifest.json').exists():
        m=authenticate(root/'analysis_manifest.json',path);require(m['code_sha256']==identity(),'Analysis-stage code drift')
    if (root/'reports/seal.json').exists():authenticate(root/'reports/seal.json',path)
    report={'verified':True,'probe_calls':192,'probe_generated_tokens':n_tokens,'probe_processed_tokens':n_processed,
            'stop_counts':dict(stops),'original_cycle36_preserved':True,'original_artifacts_checked':len(old['artifacts_sha256']),
            'output_bytes':size,'P5_inference_unchanged':True,'additional_readout_directions':0}
    return report


def dataset(path):
    c,root=config(path);guard(path);authenticate(root/'audit/seal.json',path)
    source=Path(c['source_root']);records=[];readouts=[];probes=[]
    for r in rows(source/'reports/record_labels.jsonl'):
        records.append({'root_id':r['family_id'],'condition':r['condition_pair'],'arm':r['arm'],'input_label':r['input_label'],
                        'state':r['state'],'correct':r['strict'],'tokens':r['tokens'],'request_id':r['request_id'],
                        'literal_answer':r['literal_answer'],'label_version':r['label_version'],'stop_reason':r['stop_reason']})
    for r in rows(source/'scores/readouts.jsonl'):
        t,con=r['condition'].split('_',1)
        require(all(np.isclose(r['scores'][name],r['raw_projection'][name]*sign,rtol=0,atol=1e-12) for name,sign in c['analysis']['score_signs'].items()),'Saved readout orientation drift')
        readouts.append({'root_id':r['family_id'],'condition':con,'input_label':t,'scores':r['scores']})
    targets={x['item_id']:x for x in rows(root/'data/targets.jsonl')}
    reviews={x['audit_id']:x for x in rows(root/'audit/reviews.jsonl')}
    mapping={x['item_id']:x['audit_id'] for x in rows(root/'audit/mapping.jsonl')}
    for item in rows(root/'data/inputs.jsonl'):
        a=reviews[mapping[item['item_id']]];rec=read(root/'probes'/(item['key']+'.json'));target=targets[item['item_id']]
        correct=int(a['state']=='commit' and normalize(a['answer']) in {normalize(x) for x in target['gold_aliases']})
        probes.append({'root_id':item['root_id'],'condition':item['condition'],'item_id':item['item_id'],'state':a['state'],
                       'correct':correct,'literal_answer':a.get('answer'),'audit_id':a['audit_id'],
                       'tokens':rec['cost']['generated_tokens'],'stop_reason':rec['stop_reason'],'gold_aliases':target['gold_aliases']})
    data={'label_version':c['label_version'],'answer_source_rule':'native_anchor_forced_noncommit',
          'records':records,'probes':probes,'readouts':readouts}
    roots,cons,groups,names=validate(data)
    require((len(roots),len(cons),len(groups),len(names),len(records))==(64,3,25,7,3200),'RGB panel coverage')
    immutable(root/'data/portable_dataset.json',data)
    return data


def analyze(path):
    c,root=config(path)
    with exclusive(root/'runtime/analysis.lock'):
        require(not (root/'reports/results.json').exists(),'One prespecified analysis only; results already exist')
        data=dataset(path)
        seal(root,'analysis_manifest.json',path,[root/'data/portable_dataset.json',root/'audit/seal.json',root/'probes/seal.json'],
             code_sha256=identity(),score_for_arm=SCORE_FOR_ARM,statistical_contract='RSD Cycle37 PLAN, post-hoc, one source rule')
        start=time.monotonic()
        def timed_out(signum,frame):raise TimeoutError('Prespecified CPU analysis wall-time cap')
        signal.signal(signal.SIGALRM,timed_out);signal.alarm(c['analysis']['cpu_hours_ceiling']*3600)
        try:result,samples=portable_analyze(data,{**c['analysis'],'seed':c['seed'],'score_for_arm':SCORE_FOR_ARM},progress=lambda s:print(s,flush=True))
        finally:signal.alarm(0)
        old=read(Path(c['source_root'])/'reports/results.json')
        old_points={(p['condition_pair'],p['arm']):p for p in old['points']}
        for p in result['points']:
            oldp=old_points[p['condition'],p['arm']]
            for k,m in p['metrics'].items():require(np.isclose(m['point'],oldp['metrics'][k]['point'],atol=1e-12),'Existing point changed')
        nat_draft=next(p for p in result['points'] if p['condition']=='draft' and p['arm']=='nat')['counts']['U']
        require([nat_draft[k] for k in ['commit','abstain','unfinished','unknown']]==[37,9,16,2],'U draft nat accounting')
        result['checks']={'all_25_existing_points_unchanged':True,'U_draft_nat_counts':nat_draft,'original_cycle36_preserved':True,
                          'analysis_elapsed_seconds':time.monotonic()-start,'old_forced_bank_native_policy_diagnostic':{'neutral':.828125,'distractor':.8203125,'draft':.7578125},
                          'random_own_score_comparisons_removed':True}
        immutable(root/'reports/results.json',result);save_npz(root/'reports/bootstrap.npz',**samples)
        table=[]
        for p in result['points']:
            row={k:p[k] for k in ['condition','arm','label_version','n_roots']}
            for k,m in p['metrics'].items():row.update(flatten(k,m))
            for k,m in p['vs_native'].items():row.update(flatten('delta_'+k,m))
            row.update(utility_quadrants=p['H_correct_quadrants'],detection_quadrants=p['H_quadrants'],pareto=p['pareto'],own_readout_reference=p.get('own_readout_reference'))
            table.append(row)
        csv_write(root/'tables/all_25_operating_points.csv',table)
        csv_write(root/'tables/all_50_cells.csv',[{'condition':p['condition'],'arm':p['arm'],'input_label':t,'label_version':p['label_version'],**p['counts'][t]} for p in result['points'] for t in ['A','U']])
        table=[]
        for r in result['readout_validity']:
            row={k:r[k] for k in ['condition','score','label_version','empirically_eligible','uncertainty_qualified','native_commit_label_coverage']}
            for k in ['AUROC_A_vs_U','AUROC_native_commit','L0','L1','L1_minus_L0','crossfit','crossfit_minus_native']:row.update(flatten(k,r[k]))
            row['split_central95']=r['split_distribution']['central95'];row['within_label_native_AUC']=r['native_commit_AUROC_within_label'];table.append(row)
        csv_write(root/'tables/readout_validity.csv',table)
        csv_write(root/'tables/answer_banks.csv',[{k:v for k,v in b.items() if k!='bank_rows'} for b in result['banks']])
        csv_write(root/'tables/root_answer_bank.csv',[{'condition':b['condition'],**r} for b in result['banks'] for r in b['bank_rows']])
        csv_write(root/'tables/probe_labels.csv',data['probes'])
        csv_write(root/'tables/UNKNOWN_and_unfinished.csv',[r for r in data['records'] if r['state'] in ['unknown','unfinished']])
        csv_write(root/'tables/appendix_sdt.csv',result['appendix_sdt'])
        csv_write(root/'tables/appendix_decompositions.csv',result['appendix_decompositions'])
        check=guard(path);immutable(root/'reports/verification.json',check)
        files=list((root/'tables').glob('*.csv'))+[root/'reports'/x for x in ['results.json','bootstrap.npz','verification.json']]
        seal(root,'reports/seal.json',path,files+[root/'analysis_manifest.json'],summary=check)
        return {'primary':result['primary'],'verification':check}


def plot(path):
    c,root=config(path);guard(path);authenticate(root/'reports/seal.json',path)
    from lazymode.decision_frontier.plot import render
    result=read(root/'reports/results.json')
    artifacts=render(result,root/'figures',['neutral','distractor','draft'],ARM_LABELS)
    archive=root/'exports/rgb_cycle37_revised_analysis.zip';archive.parent.mkdir(exist_ok=True)
    paths=[Path(p) for p in artifacts]+list((root/'tables').glob('*.csv'))+[root/'reports/results.json',root/'reports/verification.json']
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,p.relative_to(root))
        for p in identity():z.write(p,'code/'+p)
        z.write(path,'code/'+path)
        old=Path(c['source_root'])
        for p in sorted((old/'figures').glob('*')):
            if p.suffix in ['.png','.pdf','.svg']:z.write(p,'appendix_initial_Cycle36/'+str(p.relative_to(old)))
        for p in sorted((old/'tables').glob('*.csv')):z.write(p,'appendix_initial_Cycle36/'+str(p.relative_to(old)))
    seal(root,'figures/seal.json',path,[Path(p) for p in artifacts]+[archive])
    old_guard(c)
    return {'figures':artifacts,'archive':str(archive)}
