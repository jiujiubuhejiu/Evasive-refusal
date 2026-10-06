"""Cycle31: one sparse MLP candidate; immutable stages and fresh-question gates."""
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

from lazymode.evidence_steering.contracts import (
    require, read, rows, sha, digest, write, immutable, write_rows, GuardError,
)
from lazymode.boxed_field_contract import extract
from lazymode.reasoning_answer_contract import grade_answer, numeric_commitment

CONFIG = 'configs/sparse_correctness_cycle31.json'
SOURCE_FILES = ['lazymode/sparse_correctness.py', 'lazymode/boxed_field_contract.py',
    'scripts/run_sparse_correctness.py', 'tests/test_sparse_correctness.py',
    'tests/test_boxed_field_contract.py', 'lazymode/evidence_steering/contracts.py',
    'lazymode/reasoning_answer_contract.py', 'lazymode/prefix_value_v2.py',
    'lazymode/gsm8k_confirmation.py', 'lazymode/gsm8k_tasks.py',
    'lazymode/gsm8k_steering.py', 'lazymode/qwen_prefix_p1.py']
C = 'CORRECT_COMMITTED'
W = 'WRONG_COMMITTED'
ARMS = ['native', 'positive', 'reverse', 'random_3101', 'random_3102', 'random_3103']


def configuration(path=CONFIG):
    c = read(path)
    require(c['cycle'] == 31 and c['retries'] == 0, 'Wrong scope')
    require(c['window'] == [64, 127] and c['top_k_neurons'] == 50 and c['alpha'] == .3,
            'Frozen candidate differs')
    require(c['gpus'] == [1, 2, 3, 4, 5, 6], 'Protected GPU requested')
    return c, Path(c['root'])


def identity():
    return {p: sha(p) for p in SOURCE_FILES}


def versions():
    return {p: importlib.metadata.version(p) for p in ('torch', 'transformers', 'numpy', 'tokenizers')}


def authenticate(path=CONFIG):
    c, root = configuration(path)
    m = read(root/'data/manifest.json')
    require(m['config_sha256'] == sha(path) and m['sources'] == identity(), 'Source/config changed')
    require(m['versions'] == versions(), 'Runtime environment changed')
    for p, h in m['artifacts'].items():
        require(sha(p) == h, 'Frozen input changed: '+p)
    for p, size, mtime in m['model_files']:
        s = Path(p).stat()
        require(s.st_size == size and s.st_mtime_ns == mtime, 'Model file changed')
    return c, root, m


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    from lazymode.gsm8k_confirmation import historical_exclusions
    from lazymode.prefix_value_v2 import select_roots
    from lazymode.gsm8k_tasks import reference_check
    c, root = configuration(path)
    require(not root.exists(), 'No preparation overwrite')
    dc = c['dataset']
    require(sha(dc['path']) == dc['sha256'], 'Public source changed')
    raw = read(dc['path'])
    excluded, audit = historical_exclusions(raw, root)
    selected, available = select_roots(raw, excluded, dc['role_counts'], c['namespace'])
    tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
    data, gold = [], []
    for s in selected:
        source = raw[s['source_index']]
        messages = [{'role':'user', 'content':source['question']+c['prompt_suffix']}]
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        require(len(ids) <= c['model']['max_prompt_tokens'], 'Prompt cannot be truncated')
        data.append({**s, 'question':source['question'], 'messages':messages, 'input_ids':ids,
                     'prompt_sha256':digest(ids)})
        gold.append({'root_id':s['root_id'], 'role':s['role'], 'reference':reference_check(source)})
    require(len({r['root_id'] for r in data}) == sum(dc['role_counts'].values()), 'Role overlap')
    files = [Path(dc['path'])]
    for role in dc['role_counts']:
        for suffix, source in [('inputs',data), ('references',gold)]:
            p = root/f'data/{role}.{suffix}.jsonl'
            write_rows(p, [r for r in source if r['role']==role], frozen=True)
            files.append(p)
    immutable(root/'data/exclusions.json', audit)
    files.append(root/'data/exclusions.json')
    inventory = []
    model_hashes = {}
    for p in sorted(Path(c['model']['snapshot']).iterdir()):
        if p.is_file():
            s = p.stat(); inventory.append([str(p),s.st_size,s.st_mtime_ns]); model_hashes[str(p)] = sha(p)
    immutable(root/'data/model_sha256.json', model_hashes); files.append(root/'data/model_sha256.json')
    immutable(root/'data/manifest.json', {'config_sha256':sha(path), 'sources':identity(), 'versions':versions(),
              'model_files':inventory, 'artifacts':{str(p):sha(p) for p in files}})
    summary = {'roles':dc['role_counts'], 'eligible_pool':available,'excluded':len(excluded),
               'audited_input_files':len(audit), 'model_calls':0, 'role_overlap':0}
    immutable(root/'data/summary.json', summary)
    return summary


def load_role(root, role):
    data = list(rows(root/f'data/{role}.inputs.jsonl'))
    gold = {r['root_id']:r['reference']['answer'] for r in rows(root/f'data/{role}.references.jsonl')}
    return data, gold


def seed_for(c, role, qid, sample):
    return int(digest([c['namespace'],role,qid,sample])[:15],16)


def stage_requests(c, root, stage):
    role = 'validation' if stage in ('native', 'replay', 'validation') else stage
    data, _ = load_role(root, role)
    out = []
    for index, item in enumerate(data):
        if stage == 'replay' and index >= 4:
            continue
        arms = ARMS[1:] if stage == 'validation' else ['native']
        for sample in range(c['samples'][role]):
            group = []
            for arm in arms:
                req = {'stage':stage,'role':role,'root_id':item['root_id'],'sample':sample,'arm':arm,
                       'seed':seed_for(c,role,item['root_id'],sample),'shard':index%len(c['gpus']),
                       'prompt_sha256':item['prompt_sha256']}
                group.append({**req,'request_id':digest(req)[:24]})
            random.Random(seed_for(c,'order',item['root_id'],sample)).shuffle(group)
            out.extend(group)
    return out


def seal(root, name, paths):
    immutable(root/f'reports/{name}.completed.json', {'artifacts':{str(p):sha(p) for p in sorted(set(paths))}})


def check_seal(root, name):
    s = read(root/f'reports/{name}.completed.json')
    for p,h in s['artifacts'].items():
        require(sha(p)==h, 'Stage artifact changed: '+p)
    return s


def summary(records):
    require(bool(records), 'Empty cohort')
    n=len(records); labels=Counter(r['label'] for r in records)
    return {'n':n,'labels':dict(labels),'accuracy':labels[C]/n,
            'coverage':1-labels['UNRESOLVED']/n,
            'cap_rate':sum(r['stop_reason']!='eos' for r in records)/n,
            'mean_tokens':float(np.mean([r['total_tokens'] for r in records])),
            'mean_seconds':float(np.mean([r['seconds'] for r in records]))}


def paired_estimate(a,b,c):
    """Input arrays: question x seed. Resample questions, preserving paired seeds."""
    require(a.shape==b.shape and a.ndim==2,'Paired dimensions differ')
    rng=np.random.default_rng(c['bootstrap_seed'])
    ids=rng.integers(0,len(a),(c['bootstrap_resamples'],len(a)))
    delta=(b-a).mean(axis=1)
    bs=delta[ids].mean(axis=1)
    return {'estimate':float(delta.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist()}


def token_ratio(a,b,c):
    require(a.shape==b.shape and a.ndim==2 and a.sum()>0,'Token denominators differ')
    ids=np.random.default_rng(c['bootstrap_seed']).integers(0,len(a),(c['bootstrap_resamples'],len(a)))
    x,y=a.mean(axis=1),b.mean(axis=1)
    ratios=y[ids].mean(axis=1)/x[ids].mean(axis=1)
    return {'estimate':float(y.mean()/x.mean()),'ci95':np.quantile(ratios,[.025,.975]).tolist()}


def construct(positive,negative,k):
    """Equal question weights; caller first averages each outcome within question."""
    require(positive.shape==negative.shape and positive.ndim==3, 'Construction shapes differ')
    plus,minus=positive.mean(axis=0),negative.mean(axis=0)
    d=plus-minus
    candidates=np.flatnonzero((plus*minus<0).ravel())
    require(len(candidates)>=k,'Too few polarity coordinates')
    order=np.lexsort((candidates,-np.abs(d.ravel()[candidates])))
    selected=candidates[order[:k]]
    v=np.zeros_like(d);v.ravel()[selected]=d.ravel()[selected]
    require(np.isfinite(v).all() and np.count_nonzero(v)==k,'Invalid direction')
    return v, {'polarity_coordinates':len(candidates),'selected_flat_indices':selected.tolist(),
               'raw_norm':float(np.linalg.norm(v))}


def random_control(v,seed):
    rng=np.random.default_rng(seed); out=np.zeros_like(v)
    for layer in range(len(v)):
        values=v[layer,v[layer]!=0]
        if len(values):
            coords=rng.choice(v.shape[1],len(values),replace=False)
            out[layer,coords]=rng.permutation(np.abs(values))*rng.choice([-1,1],len(values))
    return out


class SparseHooks:
    """Only cached consumed-token states; collection precedes any added offset."""
    def __init__(self,model,window):
        import torch
        self.window=window;self.position=0;self.thinking=False;self.collect=False;self.vector=None
        self.count=0;self.updates=[];self.handles=[]
        layers=model.model.layers
        self.sums=torch.zeros((len(layers),layers[0].mlp.down_proj.in_features),
                              device=next(model.parameters()).device,dtype=torch.float32)
        for i,layer in enumerate(layers):
            self.handles.append(layer.mlp.down_proj.register_forward_pre_hook(self.hook(i)))

    def hook(self,i):
        def apply(module,args):
            x=args[0]
            if not self.thinking or not self.window[0]<=self.position<=self.window[1]:
                return None
            require(x.shape[0]==x.shape[1]==1,'Only cached batch-one positions are legal')
            if self.collect:
                self.sums[i].add_(x.detach()[0,-1].float())
                if i==0:self.count+=1
            if self.vector is not None:
                if i==0:self.updates.append(self.position)
                # Never mutate a caller-owned activation tensor.
                return (x+self.vector[i].to(x.dtype).view(1,1,-1),*args[1:])
            return None
        return apply

    def reset(self,collect,vector):
        self.position=0;self.thinking=False;self.collect=collect;self.vector=vector
        self.sums.zero_();self.count=0;self.updates=[]

    def close(self):
        for h in self.handles:h.remove()


class Decoder:
    def __init__(self,model,tok,c,check):
        import torch
        from transformers import TopKLogitsWarper,TopPLogitsWarper
        self.torch=torch;self.model=model;self.tok=tok;self.c=c;self.check=check
        self.device=next(model.parameters()).device
        self.warpers=[TopKLogitsWarper(c['generation']['top_k']),TopPLogitsWarper(c['generation']['top_p'])]
        self.hooks=SparseHooks(model,c['window'])

    def forward(self,ids,cache=None):
        out=self.model(input_ids=self.torch.tensor([ids],device=self.device),past_key_values=cache,
                       use_cache=True,return_dict=True,logits_to_keep=1)
        scores=out.logits[0,-1].float()
        require(bool(self.torch.isfinite(scores).all()),'Nonfinite logits')
        return scores,out.past_key_values

    def generate(self,ids,seed,collect=False,vector=None):
        c=self.c;torch=self.torch;started=time.monotonic()
        self.hooks.reset(collect,vector)
        gen=torch.Generator(device=self.device).manual_seed(seed)
        response=[];close=None
        limit=min(c['model']['max_new_tokens'],c['model']['context_limit']-len(ids))
        with torch.inference_mode():
            logits,cache=self.forward(ids)
            while len(response)<limit:
                self.check()
                scores=(logits/c['generation']['temperature']).unsqueeze(0)
                for w in self.warpers:scores=w(None,scores)
                token=int(torch.multinomial(scores.softmax(-1),1,generator=gen).item())
                response.append(token)
                if token in c['thinking']['eos_ids']:break
                if token==c['thinking']['close_id'] and close is None:
                    close=len(response)-1;limit=min(limit,len(response)+c['model']['answer_tokens'])
                self.hooks.position=len(response)
                self.hooks.thinking=(close is None and response[0]==c['thinking']['open_id'])
                logits,cache=self.forward([token],cache)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        text=self.tok.decode(response,skip_special_tokens=True)
        r={'response_ids':response,'response':text,'response_sha256':digest(text),
           'stop_reason':'eos' if response[-1] in c['thinking']['eos_ids'] else 'length_cap',
           'total_tokens':len(response),'prompt_tokens':len(ids),'seconds':time.monotonic()-started,
           'thinking_tokens':close+1 if close is not None else len(response),
           'answer_tokens':len(response)-close-1 if close is not None else 0,
           'collected_states':self.hooks.count,'updates':list(self.hooks.updates)}
        a=self.hooks.sums.cpu().numpy().copy()/max(1,self.hooks.count) if collect else None
        require(a is None or np.isfinite(a).all(),'Nonfinite activations')
        return r,a


def budget_reservation(root,c,req,allowance):
    path=root/'runtime/budget.lock';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        b=read(root/'runtime/budget.json')
        require(b['requests']+1<=c['max_requests'],'Request budget exhausted')
        require(b['tokens']+b['reserved']+allowance<=c['max_generated_tokens'],'Token budget exhausted')
        require(b['subject_seconds']+time.time()-b['stage_start']<c['max_seconds'],'Time budget exhausted')
        require(not (root/f"attempts/{req['stage']}/{req['request_id']}.json").exists(),'Retries forbidden')
        immutable(root/f"attempts/{req['stage']}/{req['request_id']}.json",
                  {'request':req,'allowance':allowance,'time':time.time()})
        b['requests']+=1;b['reserved']+=allowance;write(root/'runtime/budget.json',b)


def finish_charge(root,allowance,tokens):
    with (root/'runtime/budget.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        b=read(root/'runtime/budget.json');b['reserved']-=allowance;b['tokens']+=tokens
        require(b['reserved']>=0 and tokens<=allowance,'Charge differs')
        write(root/'runtime/budget.json',b)


def worker(path,stage,shard):
    c,root,m=authenticate(path)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==str(c['gpus'][shard]),'GPU isolation differs')
    require((root/f'runtime/{stage}.started.json').exists(), 'Controller has not opened this stage')
    reqs=stage_requests(c,root,stage)
    role='validation' if stage in ('native','replay','validation') else stage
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
        r,a=dec.generate(item['input_ids'],req['seed'],stage=='construction',vectors.get(req['arm']))
        parsed=extract(r['response'],r['stop_reason'])
        record={**r,'request':req,'manifest_sha256':digest(m),'parsed':parsed,
                'label':grade_answer(parsed,gold[req['root_id']])}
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
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
    reqs={r['request_id']:r for r in stage_requests(c,root,stage)}
    rs=stage_records(root,stage)
    require(len(rs)==len(reqs),'Incomplete stage')
    require(len(list((root/f'attempts/{stage}').glob('*.json')))==len(reqs),'Attempt denominator differs')
    role='validation' if stage in ('native','replay','validation') else stage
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
        require(parsed==r['parsed'] and grade_answer(parsed,gold[q['root_id']])==r['label'],'Grade replay differs')
        if parsed['span']:
            a,b=parsed['span'];require(r['response'][a:b]==parsed['raw'],'Literal span differs')
            require(numeric_commitment(parsed['raw'])[0]==parsed['value'],'Literal normalization differs')
        eligible=[j for j in range(c['window'][0],c['window'][1]+1) if j<len(ids)
                  and ids[0]==c['thinking']['open_id'] and c['thinking']['close_id'] not in ids[:j]]
        require(r['updates']==(eligible if stage=='validation' else []),'Intervention timing differs')
        require(r['collected_states']==(len(eligible) if stage=='construction' else 0),'Summary timing differs')
        if stage=='construction':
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
    require(not (root/f'runtime/{stage}.started.json').exists(),'Stage retries forbidden')
    if stage!='qualification':
        check_seal(root,'qualification');check_seal(root,'literal_audit')
        require(read(root/'reports/qualification.json')['passed'] and
                read(root/'reports/literal_audit.json')['passed'],'Qualification closed')
    if stage in ('native','replay','validation'):
        check_seal(root,'candidate')
    if stage=='validation':
        check_seal(root,'replay')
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
                processes.append(subprocess.Popen([sys.executable,'scripts/run_sparse_correctness.py','worker',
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
    if stage=='construction':paths.extend(Path(r['activation_path']) for r in rs)
    seal(root,stage,paths)
    write(root/'status.json',{'state':'STAGE_COMPLETE' if report['passed'] else 'MEASUREMENT_NO_GO',
          'stage':stage,'report':report,'time':time.time()})
    return report


def literal_audit(path,review_path):
    c,root,m=authenticate(path);check_seal(root,'qualification')
    rs=verify_stage(c,root,m,'qualification')
    review=read(review_path)
    # Reviewer receives text, stop and request identity, never reference values.
    expected={r['request']['request_id']:r for r in rs}
    require(set(review)==set(expected),'Every qualification response requires a blind literal review')
    errors=[]
    for rid,r in expected.items():
        item=review[rid];p=r['parsed']
        require(item['response_sha256']==r['response_sha256'],'Reviewed text differs')
        if item['status']!=p['status'] or item['value']!=p['value']:errors.append(rid)
    report={'n':len(rs),'errors':errors,'passed':not errors and read(root/'reports/qualification.json')['passed'],
            'reviewer':'Codex; reference-hidden literal inspection, not independent human review',
            'review_path':review_path,'review_sha256':sha(review_path)}
    immutable(root/'reports/literal_audit.json',report)
    seal(root,'literal_audit',[Path(review_path),root/'reports/literal_audit.json'])
    return report


def fit(path=CONFIG):
    c,root,m=authenticate(path);check_seal(root,'construction')
    rs=verify_stage(c,root,m,'construction')
    require(read(root/'reports/construction.json')['passed'],'Construction measurement failed')
    by=defaultdict(list)
    for r in rs:by[r['request']['root_id']].append(r)
    positives=[];negatives=[];included=[]
    for qid,records in sorted(by.items()):
        good=[r for r in records if r['label']==C and r['collected_states']==64]
        bad=[r for r in records if r['label']==W and r['collected_states']==64]
        if good and bad:
            positives.append(np.mean([np.load(r['activation_path'],allow_pickle=False) for r in good],axis=0))
            negatives.append(np.mean([np.load(r['activation_path'],allow_pickle=False) for r in bad],axis=0))
            included.append({'root_id':qid,'positive':[r['request']['request_id'] for r in good],
                             'negative':[r['request']['request_id'] for r in bad]})
    report={'mixed_questions':len(included),'minimum':c['min_mixed_questions'],'included':included}
    if len(included)<c['min_mixed_questions']:
        report.update(passed=False,reason='insufficient_mixed_questions')
    else:
        try:
            v,details=construct(np.stack(positives),np.stack(negatives),c['top_k_neurons'])
        except GuardError as exc:report.update(passed=False,reason=str(exc))
        else:
            report.update(passed=True,**details)
            vs={'positive':v,'reverse':-v,**{f'random_{s}':random_control(v,s) for s in c['random_seeds']}}
            target=root/'candidate/vectors.npz';target.parent.mkdir(parents=True,exist_ok=True)
            require(not target.exists(),'Refitting forbidden');np.savez(target,**vs)
    immutable(root/'reports/fit.json',report)
    if report['passed']:seal(root,'candidate',[root/'reports/fit.json',root/'candidate/vectors.npz'])
    else:write(root/'status.json',{'state':'CONSTRUCTION_NO_GO','report':report,'time':time.time()})
    return report


def analyze(path=CONFIG):
    c,root,m=authenticate(path)
    for s in ('native','replay','validation'):check_seal(root,s)
    rs=verify_stage(c,root,m,'native')+verify_stage(c,root,m,'validation')
    data,_=load_role(root,'validation');qs=[r['root_id'] for r in data]
    by={(r['request']['root_id'],r['request']['sample'],r['request']['arm']):r for r in rs}
    accuracy={a:np.array([[by[q,s,a]['label']==C for s in range(2)] for q in qs],dtype=float) for a in ARMS}
    costs={a:np.array([[by[q,s,a]['total_tokens'] for s in range(2)] for q in qs]) for a in ARMS}
    reports={a:summary([r for r in rs if r['request']['arm']==a]) for a in ARMS}
    effect=paired_estimate(accuracy['native'],accuracy['positive'],c)
    specificity=paired_estimate(np.mean([accuracy[a] for a in ARMS[3:]],axis=0),accuracy['positive'],c)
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
            'transitions':dict(transitions),'unknown_accuracy_bounds':unknown_bounds,'guards':guards,
            'correctness_passed':all(guards.values()),'joint_passed':all(guards.values()) and ratio['ci95'][1]<1,
            'per_arm_effects':{a:paired_estimate(accuracy['native'],accuracy[a],c) for a in ARMS[1:]}}
    immutable(root/'reports/validation_effects.json',report)
    seal(root,'result',[root/'reports/validation_effects.json'])
    return report


def verify(path=CONFIG):
    c,root,m=authenticate(path);counts={};tokens=0
    for stage in ('qualification','construction','native','replay','validation'):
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


def run(path=CONFIG):
    c,root,_=authenticate(path)
    require(not (root/'runtime/run.started.json').exists(),'No successor retries')
    check_seal(root,'literal_audit');require(read(root/'reports/literal_audit.json')['passed'],'Audit failed')
    immutable(root/'runtime/run.started.json',{'time':time.time(),'pid':os.getpid()})
    if not execute_stage(path,'construction')['passed']:
        return finish_run(path,'MEASUREMENT_NO_GO')
    if not fit(path)['passed']:
        return finish_run(path,'CONSTRUCTION_NO_GO')
    if not execute_stage(path,'native')['passed']:
        return finish_run(path,'VALIDATION_MEASUREMENT_NO_GO')
    execute_stage(path,'replay')
    execute_stage(path,'validation')
    result=analyze(path)
    finish_run(path,'CANDIDATE_PASS' if result['correctness_passed'] else 'CANDIDATE_NO_GO',result['joint_passed'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','qualify','audit','run','verify','worker'])
    p.add_argument('--config',default=CONFIG);p.add_argument('--stage');p.add_argument('--shard',type=int)
    p.add_argument('--review');args=p.parse_args()
    def terminate(signum,frame):raise GuardError('Signal '+str(signum))
    signal.signal(signal.SIGTERM,terminate)
    try:
        if args.command=='prepare':r=prepare(args.config)
        elif args.command=='qualify':r=execute_stage(args.config,'qualification')
        elif args.command=='audit':r=literal_audit(args.config,args.review)
        elif args.command=='run':r=run(args.config)
        elif args.command=='worker':r=worker(args.config,args.stage,args.shard)
        else:r=verify(args.config)
    except Exception as exc:
        if args.command in ('run','qualify'):
            _,root=configuration(args.config)
            write(root/'status.json',{'state':'BLOCKED','reason':str(exc),'time':time.time(),'pid':os.getpid()})
        raise
    if r is not None:print(json.dumps(r,indent=2),flush=True)


if __name__=='__main__':main()
