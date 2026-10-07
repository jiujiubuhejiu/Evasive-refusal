"""Cycle33 isolated quantity measurement and independently replicated sparse control.

Runtime orchestration derives from frozen Cycle31; the parent is never modified.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import numpy as np

from lazymode.evidence_steering.contracts import (require, read, rows, sha, digest, write, immutable, write_rows, GuardError)
from lazymode.quantity_answer_contract_v2 import extract, grade, field, canonical
from lazymode.construction_quality_v2 import reference_metadata
from lazymode.sparse_correctness import (Decoder, budget_reservation, finish_charge, seal, check_seal,
    construct, random_control, paired_estimate, token_ratio, versions, SOURCE_FILES as PARENT_SOURCES)

CONFIG='configs/correctness_replication_cycle33_r2.json'
PARENT=Path('outputs/sparse_correctness_cycle31')
C,W='CORRECT_COMMITTED','WRONG_COMMITTED'
ARMS=['native','positive','reverse','random_3101','random_3102','random_3103']
SOURCE_FILES=PARENT_SOURCES+['lazymode/quantity_answer_contract.py','lazymode/construction_quality.py',
    'lazymode/correctness_replication.py','scripts/run_correctness_replication_v2.py',
    'tests/test_quantity_answer_contract.py','tests/test_correctness_replication.py',
    'lazymode/quantity_answer_contract_v2.py','lazymode/construction_quality_v2.py','lazymode/correctness_replication_v2.py',
    'tests/test_quantity_answer_contract_v2.py','tests/test_correctness_replication_v2.py']


def role_for(stage):
    return 'construction' if stage in ('primary','topup') else ('validation' if stage in ('native','replay','validation') else stage)


def configuration(path=CONFIG):
    c=read(path)
    require(c['cycle']==33 and c['retries']==0,'Wrong scope')
    require(c['window']==[64,127] and c['alpha']==.3 and c['top_k_neurons']==50,'Frozen geometry differs')
    require(c['gpus']==[1,2,3,4,5,6],'Protected GPU requested')
    require(c['dataset']['role_counts']=={'qualification':24,'construction':512,'validation':120},'Allocation changed')
    require(c['max_topup_questions']==124 and c['samples']['construction']==4,'Construction budget changed')
    prior=read(c['previous_aborted_charge'])
    require(c['max_requests']+prior['requests']<=4056,'Aggregate request budget')
    require(c['max_generated_tokens']+prior['token_upper_charge']<=12000000,'Aggregate token budget')
    require(c['max_seconds']+prior['seconds_ceiling']<=86400,'Aggregate time budget')
    return c,Path(c['root'])


def identity():return {p:sha(p) for p in SOURCE_FILES}


def authenticate(path=CONFIG):
    c,root=configuration(path);m=read(root/'data/manifest.json')
    require(m['config_sha256']==sha(path) and m['sources']==identity(),'Frozen code/config changed')
    require(m['versions']==versions(),'Runtime changed')
    for p,h in m['artifacts'].items():require(sha(p)==h,'Frozen input changed: '+p)
    for p,size,mtime in m['model_files']:
        s=Path(p).stat();require(s.st_size==size and s.st_mtime_ns==mtime,'Model changed')
    return c,root,m


def load_role(root,role):
    data=list(rows(root/f'data/{role}.inputs.jsonl'))
    gold={r['root_id']:r['reference'] for r in rows(root/f'data/{role}.references.jsonl')}
    return data,gold


def seed_for(c,role,qid,sample):return int(digest([c['namespace'],role,qid,sample])[:15],16)


def stage_requests(c,root,stage):
    require(stage in ('qualification','primary','topup','native','replay','validation'),'Unknown stage')
    role=role_for(stage);data,_=load_role(root,role);out=[]
    selected=set(read(root/'reports/topup_selection.json')['root_ids']) if stage=='topup' else None
    if selected is not None:
        require(len(selected)<=c['max_topup_questions'] and selected<={r['root_id'] for r in data},'Invalid top-up roots')
    for index,item in enumerate(data):
        if stage=='replay' and index>=4:continue
        if selected is not None and item['root_id'] not in selected:continue
        samples=range(4,8) if stage=='topup' else range(c['samples'][role])
        for sample in samples:
            group=[]
            for arm in ARMS[1:] if stage=='validation' else ['native']:
                req={'stage':stage,'role':role,'root_id':item['root_id'],'sample':sample,'arm':arm,
                    'seed':seed_for(c,role,item['root_id'],sample),'shard':index%len(c['gpus']),
                    'prompt_sha256':item['prompt_sha256']}
                group.append({**req,'request_id':digest(req)[:24]})
            random.Random(seed_for(c,'order',item['root_id'],sample)).shuffle(group);out.extend(group)
    return out


def stage_prerequisites(root,stage):
    check_seal(root,'input_review')
    if stage=='topup':
        check_seal(root,'primary');check_seal(root,'topup_selection')
    if stage!='qualification':
        for s in ('qualification','literal_audit'):check_seal(root,s)
        require(read(root/'reports/qualification.json')['passed'] and
                read(root/'reports/literal_audit.json')['passed'],'Qualification closed')
    if stage in ('native','replay','validation'):
        for s in ('candidate','validation_inputs','validation_input_review'):check_seal(root,s)
    if stage in ('replay','validation'):check_seal(root,'native')
    if stage=='validation':check_seal(root,'replay')


def summary(records):
    if not records:return {'n':0,'labels':{},'accuracy':None,'coverage':1.,'cap_rate':0.,'mean_tokens':0.,'mean_seconds':0.}
    n=len(records); labels=Counter(r['label'] for r in records)
    return {'n':n,'labels':dict(labels),'accuracy':labels[C]/n,
            'coverage':1-labels['UNRESOLVED']/n,
            'cap_rate':sum(r['stop_reason']!='eos' for r in records)/n,
            'mean_tokens':float(np.mean([r['total_tokens'] for r in records])),
            'mean_seconds':float(np.mean([r['seconds'] for r in records]))}

def worker(path,stage,shard):
    c,root,m=authenticate(path)
    stage_prerequisites(root,stage)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==str(c['gpus'][shard]),'GPU isolation differs')
    require((root/f'runtime/{stage}.started.json').exists(), 'Controller has not opened this stage')
    reqs=stage_requests(c,root,stage)
    role=role_for(stage)
    data,gold=load_role(root,role);items={r['root_id']:r for r in data}
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(c['threads']);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(c['model']['snapshot'],local_files_only=True,
        torch_dtype=torch.float32,attn_implementation='sdpa',device_map={'':0}).eval()
    require(model.config.num_hidden_layers==28 and model.config.intermediate_size==6144,'Model geometry differs')
    state=read(root/'runtime/budget.json')
    deadline=state['stage_start']+c['max_seconds']-state['subject_seconds']
    def check():require(time.time()<deadline,'Subject time limit')
    dec=Decoder(model,tok,c,check)
    vectors={}
    if stage=='validation':
        check_seal(root,'candidate')
        with np.load(root/'candidate/vectors.npz',allow_pickle=False) as z:
            vectors={k:torch.tensor(z[k]*c['alpha'],device='cuda') for k in z.files}
    for req in reqs:
        if req['shard']!=shard:continue
        item=items[req['root_id']]
        allowance=min(c['model']['max_new_tokens'],c['model']['context_limit']-len(item['input_ids']))
        budget_reservation(root,c,req,allowance)
        r,a=dec.generate(item['input_ids'],req['seed'],stage in ('primary','topup'),vectors.get(req['arm']))
        parsed=extract(r['response'],r['stop_reason'])
        record={**r,'request':req,'manifest_sha256':digest(m),'parsed':parsed,
                'label':grade(parsed,gold[req['root_id']])}
        if a is not None:
            ap=root/f"activations/{req['request_id']}.npy";ap.parent.mkdir(parents=True,exist_ok=True)
            require(not ap.exists(),'Activation overwrite');np.save(ap,a,allow_pickle=False)
            record['activation_path']=str(ap);record['activation_sha256']=sha(ap)
        immutable(root/f"records/{stage}/{req['request_id']}.json",record)
        finish_charge(root,allowance,r['total_tokens'])
        write(root/f'runtime/worker-{shard}.json',{'stage':stage,'request':req['request_id'],
              'tokens':r['total_tokens'],'time':time.time(),'pid':os.getpid()})
        print(json.dumps({'stage':stage,'shard':shard,'request':req['request_id'],'tokens':r['total_tokens'],
                          'label':record['label']}),flush=True)
    dec.hooks.close()

def stage_records(root,stage):
    return [read(p) for p in sorted((root/f'records/{stage}').glob('*.json'))]

def verify_stage(c,root,m,stage):
    stage_prerequisites(root,stage)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    reqs={r['request_id']:r for r in stage_requests(c,root,stage)}
    rs=stage_records(root,stage)
    require(len(rs)==len(reqs),'Incomplete stage')
    require(len(list((root/f'attempts/{stage}').glob('*.json')))==len(reqs),'Attempt denominator differs')
    role=role_for(stage)
    data,gold=load_role(root,role);items={r['root_id']:r for r in data}
    base={(r['request']['root_id'],r['request']['sample']):r for r in stage_records(root,'native')}
    seen=set()
    for r in rs:
        q=r['request'];rid=q['request_id'];require(rid not in seen,'Duplicate request');seen.add(rid)
        require(q==reqs[rid] and r['manifest_sha256']==digest(m),'Request/manifest differs')
        attempt=read(root/f'attempts/{stage}/{rid}.json');require(attempt['request']==q,'Attempt changed')
        ids=r['response_ids'];item=items[q['root_id']]
        require(tok.decode(ids,skip_special_tokens=True)==r['response'] and digest(r['response'])==r['response_sha256'],
                'Decode mismatch')
        require(r['total_tokens']==len(ids)<=attempt['allowance'],'Token cost differs')
        require(r['prompt_tokens']==len(item['input_ids']),'Prompt charge differs')
        require(r['thinking_tokens']+r['answer_tokens']==len(ids),'Phase accounting differs')
        eos=ids[-1] in c['thinking']['eos_ids']
        require((r['stop_reason']=='eos')==eos,'Stop reason differs')
        parsed=extract(r['response'],r['stop_reason'])
        require(parsed==r['parsed'] and grade(parsed,gold[q['root_id']])==r['label'],'Grade replay differs')
        if parsed['span']:
            a,b=parsed['span'];require(r['response'][a:b]==parsed['raw'],'Literal span differs')
            require(field(parsed['raw'])[0]==parsed['value'],'Literal normalization differs')
        eligible=[j for j in range(c['window'][0],c['window'][1]+1) if j<len(ids)
                  and ids[0]==c['thinking']['open_id'] and c['thinking']['close_id'] not in ids[:j]]
        require(r['updates']==(eligible if stage=='validation' else []),'Intervention timing differs')
        require(r['collected_states']==(len(eligible) if stage in ('primary','topup') else 0),'Summary timing differs')
        if stage in ('primary','topup'):
            require(sha(r['activation_path'])==r['activation_sha256'],'Activation changed')
            a=np.load(r['activation_path'],allow_pickle=False)
            require(a.shape==(28,6144) and np.isfinite(a).all(),'Activation shape/values differ')
        if stage in ('validation','replay'):
            b=base[q['root_id'],q['sample']]
            require(ids[:64]==b['response_ids'][:64],'Unsteered prefix changed')
            if stage=='replay':require(ids==b['response_ids'],'Native replay not exact')
    return rs

def execute_stage(path,stage):
    c,root,m=authenticate(path)
    stage_prerequisites(root,stage)
    require(not (root/f'runtime/{stage}.started.json').exists(),'Stage retries forbidden')
    immutable(root/f'runtime/{stage}.started.json',{'time':time.time(),'pid':os.getpid()})
    state=read(root/'runtime/budget.json') if (root/'runtime/budget.json').exists() else {
        'requests':0,'tokens':0,'reserved':0,'subject_seconds':0}
    state['stage_start']=time.time();write(root/'runtime/budget.json',state)
    processes=[]
    try:
        with ExitStack() as stack:
            for gpu in c['gpus']:
                lock=stack.enter_context(open(f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{gpu}.lock','a'))
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used',
                    '--format=csv,noheader,nounits'],text=True).strip())
                require(used<1000,'GPU busy: '+str(gpu))
            write(root/'status.json',{'state':'RUNNING','stage':stage,'pid':os.getpid(),'time':time.time()})
            shards=sorted({q['shard'] for q in stage_requests(c,root,stage)})
            for shard in shards:
                log=root/f'runtime/{stage}.worker{shard}.log';stream=stack.enter_context(log.open('x'))
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(c['gpus'][shard]),'OMP_NUM_THREADS':'2',
                     'TOKENIZERS_PARALLELISM':'false'}
                processes.append(subprocess.Popen([sys.executable,'scripts/run_correctness_replication_v2.py','worker',
                    '--config',path,'--stage',stage,'--shard',str(shard)],env=env,stdout=stream,stderr=subprocess.STDOUT))
            last_size=0
            while any(p.poll() is None for p in processes):
                require(all(p.poll() in (None,0) for p in processes),'Worker failed; no retry')
                b=read(root/'runtime/budget.json')
                require(b['subject_seconds']+time.time()-b['stage_start']<c['max_seconds'],'Runtime bound')
                if time.monotonic()-last_size>60:
                    require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file())<=c['max_artifact_bytes'],
                            'Artifact limit')
                    last_size=time.monotonic()
                time.sleep(2)
            require(all(p.returncode==0 for p in processes),'Worker failed')
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        b=read(root/'runtime/budget.json')
        b['subject_seconds']+=time.time()-b['stage_start'];b['stage_start']=time.time()
        write(root/'runtime/budget.json',b)
    rs=verify_stage(c,root,m,stage)
    report=summary(rs)
    report.update(stage=stage,verified=True,passed=report['coverage']>=c['min_coverage'] and report['cap_rate']<=c['max_cap_rate'])
    immutable(root/f'reports/{stage}.json',report)
    paths=[*list((root/f'records/{stage}').glob('*.json')),*list((root/f'attempts/{stage}').glob('*.json')),
           root/f'reports/{stage}.json']
    if stage in ('primary','topup'):paths.extend(Path(r['activation_path']) for r in rs)
    seal(root,stage,paths)
    write(root/'status.json',{'state':'STAGE_COMPLETE' if report['passed'] else 'MEASUREMENT_NO_GO',
          'stage':stage,'report':report,'time':time.time()})
    return report

def analyze(path=CONFIG):
    c,root,m=authenticate(path)
    check_seal(root,'validation_literal_audit')
    require(read(root/'reports/validation_literal_audit.json')['passed'],'Final literal review failed')
    for s in ('native','replay','validation'):check_seal(root,s)
    rs=verify_stage(c,root,m,'native')+verify_stage(c,root,m,'validation')
    data,_=load_role(root,'validation');qs=[r['root_id'] for r in data]
    by={(r['request']['root_id'],r['request']['sample'],r['request']['arm']):r for r in rs}
    accuracy={a:np.array([[by[q,s,a]['label']==C for s in range(2)] for q in qs],dtype=float) for a in ARMS}
    costs={a:np.array([[by[q,s,a]['total_tokens'] for s in range(2)] for q in qs]) for a in ARMS}
    reports={a:summary([r for r in rs if r['request']['arm']==a]) for a in ARMS}
    effect=paired_estimate(accuracy['native'],accuracy['positive'],c)
    specificity=paired_estimate(np.mean([accuracy[a] for a in ARMS[3:]],axis=0),accuracy['positive'],c)
    upper={a:np.array([[by[q,s,a]['label']!=W for s in range(2)] for q in qs],dtype=float) for a in ARMS}
    adverse_effect=paired_estimate(upper['native'],accuracy['positive'],c)
    adverse_specificity=paired_estimate(np.mean([upper[a] for a in ARMS[3:]],axis=0),accuracy['positive'],c)
    ratio=token_ratio(costs['native'],costs['positive'],c)
    transitions=defaultdict(lambda:{'n':0,'saved_tokens':0})
    for q in qs:
        for s in range(2):
            b,t=by[q,s,'native'],by[q,s,'positive']
            cell=transitions[b['label']+' -> '+t['label']];cell['n']+=1;cell['saved_tokens']+=b['total_tokens']-t['total_tokens']
    guards={'measurement':all(r['coverage']>=c['min_coverage'] and r['cap_rate']<=c['max_cap_rate'] for r in reports.values()),
            'positive_accuracy':effect['ci95'][0]>0,'specificity':specificity['ci95'][0]>0,
            'known_error_repair':transitions[W+' -> '+C]['n']>0}
    unknown_bounds={a:{'lower':r['accuracy'],'upper':r['accuracy']+1-r['coverage']} for a,r in reports.items()}
    report={'arms':reports,'accuracy_delta':effect,'specificity':specificity,'token_ratio':ratio,
            'conservative_unknown_sensitivity':{'accuracy_delta':adverse_effect,'specificity':adverse_specificity,
                'robust_positive_lower_bounds':adverse_effect['ci95'][0]>0 and adverse_specificity['ci95'][0]>0,
                'assignment':'Unknown comparators correct; unknown positive outputs incorrect. Descriptive sensitivity; fixed primary conjunction unchanged.'},
            'transitions':dict(transitions),'unknown_accuracy_bounds':unknown_bounds,'guards':guards,
            'correctness_passed':all(guards.values()),'joint_passed':all(guards.values()) and ratio['ci95'][1]<1,
            'per_arm_effects':{a:paired_estimate(accuracy['native'],accuracy[a],c) for a in ARMS[1:]}}
    immutable(root/'reports/validation_effects.json',report)
    seal(root,'result',[root/'reports/validation_effects.json'])
    return report

def verify(path=CONFIG):
    c,root,m=authenticate(path);counts={};tokens=0
    for stage in ('qualification','primary','topup','native','replay','validation'):
        if (root/f'reports/{stage}.completed.json').exists():
            check_seal(root,stage);rs=verify_stage(c,root,m,stage);counts[stage]=len(rs)
            tokens+=sum(r['total_tokens'] for r in rs)
    if (root/'runtime/budget.json').exists():
        b=read(root/'runtime/budget.json')
        attempts=sum(1 for _ in (root/'attempts').glob('*/*.json'))
        records=sum(1 for _ in (root/'records').glob('*/*.json'))
        require(attempts==records==b['requests']==sum(counts.values()), 'Unsealed/incomplete accounting')
        require(tokens==b['tokens'] and b['reserved']==0, 'Budget ledger mismatch')
        require(tokens<=c['max_generated_tokens'] and records<=c['max_requests'], 'Budget exceeded')
    return {'verified':True,'complete_stages':counts,'generated_tokens_in_sealed_stages':tokens}

def finish_run(path,state,joint=False):
    _,root,_=authenticate(path)
    verification=verify(path)
    write(root/'status.json',{'state':state,'verified':True,'joint_passed':joint,'time':time.time()})
    immutable(root/'runtime/completion.json',{'status':read(root/'status.json'),'verification':verification})


def means(records,allowed=None):
    by=defaultdict(list)
    for r in records:by[r['request']['root_id']].append(r)
    pos,neg,included=[],[],[]
    for q,rs in sorted(by.items()):
        if allowed is not None and q not in allowed:continue
        good=[r for r in rs if r['label']==C and r['collected_states']==64]
        bad=[r for r in rs if r['label']==W and r['collected_states']==64]
        if good and bad:
            for source,dest in ((good,pos),(bad,neg)):
                arrays=[]
                for r in source:
                    require(sha(r['activation_path'])==r['activation_sha256'],'Contributor activation changed')
                    a=np.load(r['activation_path'],allow_pickle=False)
                    require(a.shape==(28,6144) and np.isfinite(a).all(),'Contributor shape/values')
                    arrays.append(a)
                dest.append(np.mean(arrays,axis=0))
            included.append({'root_id':q,'positive':[r['request']['request_id'] for r in good],
                             'negative':[r['request']['request_id'] for r in bad]})
    return np.asarray(pos),np.asarray(neg),included


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    from lazymode.gsm8k_confirmation import historical_exclusions
    from lazymode.prefix_value_v2 import question_key,question_id
    c,root=configuration(path);require(not root.exists(),'Preparation overwrite')
    dc=c['dataset'];require(sha(dc['path'])==dc['sha256'],'Public source changed');raw=read(dc['path'])
    excluded,audit=historical_exclusions(raw,root)
    excluded|={question_key(r['question']) for r in raw if r['source_split']=='test'}
    eligible={};rejected=[]
    for i,r in enumerate(raw):
        key=question_key(r['question'])
        if r['source_split']!='train' or key in excluded:continue
        meta=reference_metadata(r)
        if str(i) in c['input_exclusions']:
            meta={**meta,'quality':'quarantine','reasons':meta['reasons']+[c['input_exclusions'][str(i)]]}
        if meta['quality']=='eligible':eligible.setdefault(key,(i,meta))
        else:rejected.append({'root_id':question_id(r['question']),'source_index':i,'reference':meta})
    order=sorted(eligible,key=lambda k:digest([c['namespace'],k]))
    require(len(order)>=536,'Too few screened independent roots')
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    files=[Path(dc['path']),Path('outputs/construction_audit_cycle32/semantic_review.json'),Path(c['previous_aborted_charge'])]
    prior=read(c['previous_aborted_charge'])
    for p,h in prior['files'].items():require(sha(p)==h,'Aborted run changed')
    files.extend(Path(p) for p in prior['files'])
    cursor=0
    for role,count in (('qualification',24),('construction',512)):
        public,gold=[],[]
        for key in order[cursor:cursor+count]:
            i,meta=eligible[key];r=raw[i];q=question_id(r['question'])
            messages=[{'role':'user','content':r['question']+c['prompt_suffix']}]
            ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=True)
            require(len(ids)<=c['model']['max_prompt_tokens'],'Prompt truncation forbidden')
            public.append({'root_id':q,'role':role,'source_index':i,'question':r['question'],
                'messages':messages,'input_ids':ids,'prompt_sha256':digest(ids)})
            gold.append({'root_id':q,'role':role,'reference':meta,'source_sha256':digest(r)})
        cursor+=count
        for suffix,rs in (('inputs',public),('references',gold)):
            p=root/f'data/{role}.{suffix}.jsonl';write_rows(p,rs,frozen=True);files.append(p)
    write_rows(root/'data/quarantine.jsonl',rejected,frozen=True);files.append(root/'data/quarantine.jsonl')
    immutable(root/'data/exclusions.json',audit);files.append(root/'data/exclusions.json')
    # Parent seals bind every original trajectory/activation before reuse.
    check_seal(PARENT,'construction')
    review=read('outputs/construction_audit_cycle32/semantic_review.json')
    anchor_ids={r['root_id'] for r in review if r['category']=='mixed' and r['reference_quality']=='valid'}
    olditems={r['root_id']:r for r in rows(PARENT/'data/construction.inputs.jsonl')}
    anchor_records=[];changes=[];anchor_metadata=[]
    oldrecords=defaultdict(list)
    for r in stage_records(PARENT,'construction'):oldrecords[r['request']['root_id']].append(r)
    for q in sorted(anchor_ids):
        meta=reference_metadata(raw[olditems[q]['source_index']],complexity=False)
        meta['semantic_review']='Cycle32 targeted question/reference review'
        anchor_metadata.append({'root_id':q,'reference':meta})
        for r in oldrecords[q]:
            parsed=extract(r['response'],r['stop_reason']);label=grade(parsed,meta)
            anchor_records.append({**r,'parsed':parsed,'label':label})
            if label!=r['label']:changes.append({'request_id':r['request']['request_id'],'root_id':q,
                'old':r['label'],'new':label,'parsed':parsed})
    pos,neg,inc=means(anchor_records)
    require(len(inc)>=2,'Anchor lacks support after measurement revision')
    v,details=construct(pos,neg,50)
    ap=root/'anchor/means.npz';ap.parent.mkdir(parents=True,exist_ok=True)
    np.savez(ap,positive=pos,negative=neg,vector=v)
    immutable(root/'anchor/report.json',{'included':inc,'details':details,'label_changes':changes,
        'metadata':anchor_metadata,'reviewed_roots':len(anchor_ids),'mixed_roots':len(inc)})
    files += [ap,root/'anchor/report.json',PARENT/'reports/construction.completed.json',PARENT/'data/manifest.json']
    # Reserve original unused validation exactly; no fresh selection on its contents.
    files += [PARENT/f'data/validation.{suffix}.jsonl' for suffix in ('inputs','references')]
    pm=read(PARENT/'data/manifest.json')
    immutable(root/'data/summary.json',{'selected':{'qualification':24,'construction':512},
        'eligible_screened_pool':len(eligible),'quarantined':len(rejected),'historical_excluded':len(excluded),
        'role_overlap':0,'anchor_mixed':len(inc),'model_calls':0})
    files.append(root/'data/summary.json')
    immutable(root/'data/manifest.json',{'config_sha256':sha(path),'sources':identity(),'versions':versions(),
        'model_files':pm['model_files'],'artifacts':{str(p):sha(p) for p in files}})
    return read(root/'data/summary.json')


def input_review(path,review_path):
    c,root,m=authenticate(path);data,gold=load_role(root,'qualification');review=read(review_path)
    require(not (root/'runtime/qualification.started.json').exists(),'Input review must precede subject calls')
    require(set(review)=={r['root_id'] for r in data},'All qualification inputs require review')
    require(all(r['quality']=='eligible' and r.get('note') for r in review.values()),'Input/reference qualification failed')
    require(all(r.get('answer')==gold[q]['answer'] and r.get('unit')==gold[q]['unit'] for q,r in review.items()),
            'Reviewed value/unit differs from frozen reference')
    immutable(root/'reports/input_review.json',{'passed':True,'review':review,'review_sha256':sha(review_path)})
    seal(root,'input_review',[Path(review_path),root/'reports/input_review.json'])
    return {'passed':True,'n':len(review)}


def literal_audit(path,review_path,validation=False):
    c,root,m=authenticate(path)
    stages=('native','validation') if validation else ('qualification',)
    rs=[]
    for stage in stages:check_seal(root,stage);rs.extend(verify_stage(c,root,m,stage))
    expected={r['request']['request_id']:r for r in rs};review=read(review_path)
    require(set(review)==set(expected),'Complete reference-hidden literal inventory required')
    errors=[]
    for rid,r in expected.items():
        x=review[rid];p=r['parsed']
        require(x['response_sha256']==r['response_sha256'],'Review text differs')
        if any(x.get(k)!=p.get(k) for k in ('status','value','unit')):errors.append(rid)
    name='validation_literal_audit' if validation else 'literal_audit'
    passed=not errors and all(read(root/f'reports/{s}.json')['passed'] for s in stages)
    report={'n':len(rs),'errors':errors,'passed':passed,'review_sha256':sha(review_path),
        'reviewer':'Codex reference-hidden literal/value-unit inspection; not independent human gold'}
    immutable(root/f'reports/{name}.json',report);seal(root,name,[Path(review_path),root/f'reports/{name}.json'])
    return report


def mixed_ids(rs):
    by=defaultdict(set)
    for r in rs:
        if r['collected_states']==64:by[r['request']['root_id']].add(r['label'])
    return {q for q,labels in by.items() if C in labels and W in labels}


def topup_selection(c,records):
    return sorted(mixed_ids(records),key=lambda q:digest([c['namespace'],'topup',q]))[:c['max_topup_questions']]


def run(path=CONFIG):
    c,root,m=authenticate(path)
    require(not (root/'runtime/run.started.json').exists(),'No construction restart')
    check_seal(root,'literal_audit');require(read(root/'reports/literal_audit.json')['passed'],'Literal audit failed')
    immutable(root/'runtime/run.started.json',{'pid':os.getpid(),'time':time.time()})
    if not execute_stage(path,'primary')['passed']:return finish_run(path,'MEASUREMENT_NO_GO')
    selected=topup_selection(c,stage_records(root,'primary'))
    immutable(root/'reports/topup_selection.json',{'root_ids':selected,'calls':4*len(selected)})
    seal(root,'topup_selection',[root/'reports/topup_selection.json'])
    if not execute_stage(path,'topup')['passed']:return finish_run(path,'MEASUREMENT_NO_GO')
    verification=verify(path)
    write(root/'status.json',{'state':'AWAITING_CONSTRUCTION_REVIEW','time':time.time(),'verification':verification,
        'mixed_questions':len(mixed_ids(stage_records(root,'primary')+stage_records(root,'topup')))})


def construction_review(path,review_path):
    c,root,m=authenticate(path)
    for s in ('primary','topup'):check_seal(root,s)
    rs=stage_records(root,'primary')+stage_records(root,'topup');expected=mixed_ids(rs);review=read(review_path)
    require(set(review)==expected,'Every fresh mixed input/reference requires semantic review')
    require(all(r.get('quality') in ('eligible','quarantine') and r.get('note') for r in review.values()),'Invalid review')
    _,gold=load_role(root,'construction')
    require(all(r.get('answer')==gold[q]['answer'] and r.get('unit')==gold[q]['unit'] for q,r in review.items()),
            'Frozen reference differs; quarantine input instead of silently relabeling')
    immutable(root/'reports/construction_review.json',{'review':review,'included':[q for q,r in review.items() if r['quality']=='eligible'],
        'review_sha256':sha(review_path),'reviewer':'Codex input/reference review; not process gold'})
    seal(root,'construction_review',[Path(review_path),root/'reports/construction_review.json'])
    return {'reviewed':len(review),'eligible':sum(r['quality']=='eligible' for r in review.values())}


def cosine(a,b):
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a.ravel(),b.ravel())/den) if den>0 else -1.


def panel_direction(p,n,k=50):
    raw=p.mean(axis=0)-n.mean(axis=0)
    try:v,details=construct(p,n,k)
    except GuardError:return raw,None
    return raw,v


def replication_statistics(ap,an,bp,bn,c):
    a,av=panel_direction(ap,an);b,bv=panel_direction(bp,bn)
    raw=[];sparse=[];failures=0;rng=np.random.default_rng(c['replication_seed'])
    for _ in range(c['replication_bootstraps']):
        ia=rng.integers(0,len(ap),len(ap));ib=rng.integers(0,len(bp),len(bp))
        x,xv=panel_direction(ap[ia],an[ia]);y,yv=panel_direction(bp[ib],bn[ib])
        raw.append(cosine(x,y))
        if xv is None or yv is None:sparse.append(-1.);failures+=1
        else:sparse.append(cosine(xv,yv))
    report={'anchor_questions':len(ap),'fresh_questions':len(bp),'raw_cosine':cosine(a,b),
        'sparse_cosine':cosine(av,bv) if av is not None and bv is not None else -1.,
        'raw_ci95':np.quantile(raw,[.025,.975]).tolist(),'sparse_ci95':np.quantile(sparse,[.025,.975]).tolist(),
        'polarity_bootstrap_failures':failures,'resamples':len(raw),
        'coordinate_overlap':int(np.count_nonzero((av!=0)&(bv!=0))) if av is not None and bv is not None else 0}
    report['passed']=bool(av is not None and bv is not None and len(bp)>=c['min_mixed_questions']
        and report['raw_ci95'][0]>0 and report['sparse_ci95'][0]>0)
    return report


def replicate(path=CONFIG):
    c,root,m=authenticate(path);check_seal(root,'construction_review')
    for s in ('primary','topup'):check_seal(root,s)
    review=read(root/'reports/construction_review.json')
    bp,bn,inc=means(stage_records(root,'primary')+stage_records(root,'topup'),set(review['included']))
    with np.load(root/'anchor/means.npz',allow_pickle=False) as z:ap,an=z['positive'],z['negative']
    if len(inc)<c['min_mixed_questions']:
        report={'passed':False,'reason':'insufficient_fresh_mixed_roots','fresh_questions':len(inc),'included':inc}
    else:report={**replication_statistics(ap,an,bp,bn,c),'included':inc}
    immutable(root/'reports/replication.json',report);seal(root,'replication',[root/'reports/replication.json'])
    if report['passed']:
        v,details=construct(np.concatenate([ap,bp]),np.concatenate([an,bn]),50)
        vectors={'positive':v,'reverse':-v,**{f'random_{s}':random_control(v,s) for s in c['random_seeds']}}
        p=root/'candidate/vectors.npz';p.parent.mkdir(parents=True,exist_ok=True)
        require(not p.exists(),'Refitting forbidden');np.savez(p,**vectors)
        immutable(root/'candidate/report.json',details)
        seal(root,'candidate',[p,root/'candidate/report.json',root/'reports/replication.json'])
    return report


def prepare_validation(path):
    c,root,m=authenticate(path);check_seal(root,'candidate')
    raw=read(c['dataset']['path']);data=list(rows(PARENT/'data/validation.inputs.jsonl'));gold=[]
    for r in data:
        meta=reference_metadata(raw[r['source_index']],complexity=False)
        gold.append({'root_id':r['root_id'],'role':'validation','reference':meta})
    write_rows(root/'data/validation.inputs.jsonl',data,frozen=True)
    write_rows(root/'data/validation.reference_draft.jsonl',gold,frozen=True)
    seal(root,'validation_draft',[root/'data/validation.inputs.jsonl',root/'data/validation.reference_draft.jsonl'])


def validation_input_review(path,review_path):
    c,root,m=authenticate(path);check_seal(root,'validation_draft')
    require(not (root/'runtime/native.started.json').exists(),'Review must precede validation generations')
    draft=list(rows(root/'data/validation.reference_draft.jsonl'));review=read(review_path)
    require(set(review)=={r['root_id'] for r in draft},'All 120 validation inputs require review')
    final=[]
    for r in draft:
        x=review[r['root_id']];meta=r['reference']
        require(x.get('quality') in ('eligible','quarantine') and x.get('note'),'Invalid reference review')
        require(x.get('unit')==meta['unit'] and x.get('answer')==meta['answer'],'Reference mismatch; quarantine without relabeling')
        require(meta['quality']=='eligible' or x['quality']=='quarantine','Prescreen quarantine cannot be removed')
        final.append({**r,'reference':{**meta,'quality':x['quality'],'semantic_review':x['note']}})
    write_rows(root/'data/validation.references.jsonl',final,frozen=True)
    seal(root,'validation_inputs',[root/'data/validation.inputs.jsonl',root/'data/validation.references.jsonl'])
    immutable(root/'reports/validation_input_review.json',{'review':review,'passed':True})
    seal(root,'validation_input_review',[Path(review_path),root/'reports/validation_input_review.json'])
    return {'reviewed':len(final),'quarantined':sum(r['reference']['quality']!='eligible' for r in final)}


def continue_run(path=CONFIG):
    c,root,m=authenticate(path)
    require(not (root/'runtime/continue.started.json').exists(),'No validation restart')
    check_seal(root,'construction_review')
    immutable(root/'runtime/continue.started.json',{'pid':os.getpid(),'time':time.time()})
    if not replicate(path)['passed']:return finish_run(path,'REPLICATION_NO_GO')
    prepare_validation(path)
    write(root/'status.json',{'state':'AWAITING_VALIDATION_INPUT_REVIEW','time':time.time()})


def causal_run(path=CONFIG):
    c,root,m=authenticate(path)
    require(not (root/'runtime/causal.started.json').exists(),'No causal restart')
    stage_prerequisites(root,'native')
    immutable(root/'runtime/causal.started.json',{'pid':os.getpid(),'time':time.time()})
    if not execute_stage(path,'native')['passed']:return finish_run(path,'VALIDATION_MEASUREMENT_NO_GO')
    execute_stage(path,'replay');execute_stage(path,'validation')
    write(root/'status.json',{'state':'AWAITING_VALIDATION_LITERAL_REVIEW','time':time.time(),'verification':verify(path)})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','input-review','qualify','audit','run','construction-review','continue','validation-input-review','causal','validation-audit','analyze','verify','worker'])
    p.add_argument('--config',default=CONFIG);p.add_argument('--review');p.add_argument('--stage');p.add_argument('--shard',type=int)
    args=p.parse_args()
    def terminate(signum,frame):raise GuardError('Signal '+str(signum))
    signal.signal(signal.SIGTERM,terminate)
    try:
        command=args.command
        if command=='prepare':result=prepare(args.config)
        elif command=='input-review':result=input_review(args.config,args.review)
        elif command=='qualify':result=execute_stage(args.config,'qualification')
        elif command=='audit':result=literal_audit(args.config,args.review)
        elif command=='run':result=run(args.config)
        elif command=='construction-review':result=construction_review(args.config,args.review)
        elif command=='continue':result=continue_run(args.config)
        elif command=='validation-input-review':result=validation_input_review(args.config,args.review)
        elif command=='causal':result=causal_run(args.config)
        elif command=='validation-audit':result=literal_audit(args.config,args.review,True)
        elif command=='analyze':
            c,root,_=authenticate(args.config);check_seal(root,'validation_literal_audit')
            require(read(root/'reports/validation_literal_audit.json')['passed'],'Validation literal review failed')
            result=analyze(args.config);finish_run(args.config,'CANDIDATE_PASS' if result['correctness_passed'] else 'CANDIDATE_NO_GO',result['joint_passed'])
        elif command=='worker':result=worker(args.config,args.stage,args.shard)
        else:result=verify(args.config)
    except Exception as exc:
        if args.command in ('qualify','run','continue','causal'):
            c,root=configuration(args.config);write(root/'status.json',{'state':'BLOCKED','reason':str(exc),'time':time.time()})
        raise
    if result is not None:print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
