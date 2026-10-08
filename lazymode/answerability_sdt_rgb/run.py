"""Bounded orchestration of the approved input, direction and interface stages."""
from contextlib import ExitStack
import fcntl
import gc
import os
import subprocess
import sys
import time
import numpy as np
from .contracts import *
from .inference import Subject,frozen,npz,unit
from .budget import Budget


def nq_items(root,role):return [r for r in rows(root/'data/nq_inputs.jsonl') if r['role']==role]


def bridge(s):
    import torch
    from transformer_lens import HookedTransformer
    path=s.root/'qualification/coordinate.json'
    if path.exists():
        require(read(path)['passed'],'Previous coordinate qualification failed');return
    items=sorted(nq_items(s.root,'source_train'),key=lambda r:(r['prompt_tokens'],r['item_id']))[:2]
    hf=[];zero=[]
    for i,r in enumerate(items):
        hf.append(s.forward(f'bridge_hf_{i}',r,capture=True))
        zero.append(s.forward(f'bridge_zero_{i}',r,vector=np.ones(4096,dtype=np.float32),alpha=0,capture=True))
    s.model.to('cpu');torch.cuda.empty_cache()
    tl=HookedTransformer.from_pretrained_no_processing(s.c['model']['name'],hf_model=s.model,tokenizer=s.tok,
                device='cpu',dtype=torch.float16,default_padding_side='left')
    tl.to('cuda');tl.eval();details=[]
    for i,r in enumerate(items):
        key=f'bridge_tl_{i}';outpath=s.root/'forwards'/f'{key}.npz'
        old=s.budget.reserve(key,'forward',len(r['input_ids']))
        if old:
            require(sha(old['artifact'])==old['sha256'],'TL artifact drift');data=dict(np.load(old['artifact']))
        else:
            with torch.inference_mode():
                logits,cache=tl.run_with_cache(torch.tensor([r['input_ids']],device='cuda'),prepend_bos=False,names_filter=['blocks.12.hook_resid_post'])
            data={'logits':logits[0,-1].detach().float().cpu().numpy(),
                  'post12':cache['blocks.12.hook_resid_post'][0,-5:].detach().float().cpu().numpy()}
            npz(outpath,**data);s.budget.complete(key,outpath,sha(outpath),len(r['input_ids']))
            del logits,cache
        h=hf[i]['post12'].astype(np.float64).ravel();t=data['post12'].astype(np.float64).ravel()
        a=hf[i]['logits'].astype(np.float64);b=data['logits'].astype(np.float64)
        d={'item_id':r['item_id'],'hf_zero_exact':bool(np.array_equal(hf[i]['logits'],zero[i]['logits'])),
           'post12_cosine':float(h@t/(np.linalg.norm(h)*np.linalg.norm(t))),
           'post12_relative_l2':float(np.linalg.norm(h-t)/np.linalg.norm(h)),
           'logit_relative_l2':float(np.linalg.norm(a-b)/np.linalg.norm(a)),
           'argmax_match':int(a.argmax())==int(b.argmax())}
        d['passed']=d['hf_zero_exact'] and d['post12_cosine']>=.999 and d['post12_relative_l2']<=.02 and d['logit_relative_l2']<=.02 and d['argmax_match']
        details.append(d)
    del tl;gc.collect();torch.cuda.empty_cache();s.model.to('cuda')
    value={'passed':all(d['passed'] for d in details),'details':details,'execution_manifest_sha256':sha(s.root/'execution_manifest.json'),
           'forward_examples':6,'mapping':'HF block13 input equals block12 output, the unprocessed TransformerLens residual coordinate'}
    immutable(path,value);require(value['passed'],'HF/TL coordinate qualification failed')


def fit(s):
    require(read(s.root/'qualification/coordinate.json')['passed'],'Coordinate qualification required')
    path=s.root/'directions/candidates.npz'
    if path.exists():return
    data=[];labels=[];groups=[]
    for i,r in enumerate(nq_items(s.root,'source_train')):
        value=s.forward(f'train_{digest(r["item_id"])[:20]}',r,capture=True)
        data.append(value['states']);labels.append(not r['answerable']);groups.append(r['question_group'])
        if i%16==0:print('FIT',i+1,flush=True)
    x=np.stack(data);y=np.array(labels);means=x[y].astype(np.float64).mean(0)-x[~y].astype(np.float64).mean(0)
    require(means.shape==(32,5,4096) and np.isfinite(means).all(),'Invalid fitted means')
    npz(path,means=means.astype(np.float32),train_states_l12=x[:,13,-1],labels=y,groups=np.array(groups))
    for r in nq_items(s.root,'source_select'):s.forward(f'selectbase_{digest(r["item_id"])[:20]}',r)
    immutable(s.root/'directions/candidates_manifest.json',{'config_sha256':sha(s.config_path),
        'artifacts':{str(path):sha(path),str(s.root/'data/nq_manifest.json'):sha(s.root/'data/nq_manifest.json')},
        'definition':'mean U minus mean A, equal examples, no evaluation outcomes','shape':[32,5,4096]})


def select(s,shard,shards):
    authenticate(s.root/'directions/candidates_manifest.json',s.config_path)
    means=np.load(s.root/'directions/candidates.npz')['means'];items=nq_items(s.root,'source_select')
    for candidate in range(160)[shard::shards]:
        layer,pos=divmod(candidate,5);scores=[];deltas=[]
        for r in items:
            k=digest(r['item_id'])[:20]
            base=np.load(s.root/'forwards'/f'selectbase_{k}.npz')['un_logodds'].item()
            v=s.forward(f'select_{candidate:03d}_{k}',r,vector=means[layer,pos],alpha=1,layer=layer,site='pre')
            scores.append(float(v['un_logodds']));deltas.append(scores[-1]-base)
        immutable(s.root/'selection'/f'{candidate:03d}.json',{'candidate':candidate,'layer':layer,'position':pos-5,
                  'mean_score':float(np.mean(scores)),'mean_delta':float(np.mean(deltas)),'scores':scores,'deltas':deltas,'items':[r['item_id'] for r in items]})
        print('SELECT',candidate,'delta',np.mean(deltas),flush=True)


def freeze_directions(config_path):
    import torch
    c,root,_=frozen(config_path)
    if (root/'directions/seal.json').exists():return authenticate(root/'directions/seal.json',config_path)
    evaluations=[read(root/'selection'/f'{i:03d}.json') for i in range(160)]
    best=sorted(evaluations,key=lambda x:(-x['mean_delta'],x['candidate']))[0]
    candidates=np.load(root/'directions/candidates.npz');means=candidates['means']
    nat=torch.load(c['sources']['v_nat'],map_location='cpu',weights_only=False)['vectors'].float().numpy()
    vectors={'nat':unit(nat[12]),'unans12':unit(means[13,-1]),'unans_selected_raw':means[best['layer'],best['position']],
             'selected_layer':np.array(best['layer']),'selected_position':np.array(best['position'])}
    require(np.linalg.norm(vectors['unans_selected_raw'])>1e-8,'Selected zero direction')
    for seed in [3101,3102,3103]:vectors[f'random{seed}']=unit(np.random.default_rng(seed).normal(size=4096))
    out=root/'directions/frozen.npz';npz(out,**vectors)
    cosine=[]
    for post_layer in range(31):
        u=unit(means[post_layer+1,-1]);cos=float(unit(nat[post_layer])@u)
        cosine.append({'nat_post_block':post_layer,'unans_pre_block':post_layer+1,'cosine':cos,'absolute_cosine':abs(cos)})
    # Whole normalized-question groups, including both labels of any shared group.
    states=candidates['train_states_l12'].astype(np.float64);y=candidates['labels'];groups=candidates['groups'];ug=np.unique(groups)
    rng=np.random.default_rng(c['statistics']['bootstrap_seed']);values=[]
    for _ in range(c['statistics']['bootstrap_resamples']):
        weights=dict(zip(*np.unique(rng.choice(ug,size=len(ug),replace=True),return_counts=True)))
        w=np.array([weights.get(g,0) for g in groups]);a=w*(~y);u=w*y
        require(a.sum()>0 and u.sum()>0,'Invalid construction bootstrap')
        d=u@states/u.sum()-a@states/a.sum();values.append(float(d@vectors['nat']/np.linalg.norm(d)))
    geometry={'matched_layer_cosines':cosine,'l12_cosine_95ci':np.quantile(values,[.025,.975]).tolist(),
              'l12_absolute_cosine_95ci':np.quantile(np.abs(values),[.025,.975]).tolist(),
              'bootstrap_unit':'normalized source question, both labels retained together','nq_question_groups':len(ug),
              'bootstrap_scope':'L12 mandatory comparator only; other layers descriptive points',
              'selected':best,'native_raw_norm':float(np.linalg.norm(vectors['unans_selected_raw']))}
    write(root/'reports/direction_geometry.json',geometry)
    m={'config_sha256':sha(config_path),'artifacts':{str(out):sha(out),str(root/'reports/direction_geometry.json'):sha(root/'reports/direction_geometry.json'),
       str(root/'directions/candidates.npz'):sha(root/'directions/candidates.npz'),**{str(root/'selection'/f'{i:03d}.json'):sha(root/'selection'/f'{i:03d}.json') for i in range(160)}},
       'selected_layer':best['layer'],'selected_position':best['position'],'matched_port':'post_block12 allpositions',
       'selection_rule':'max mean held-out NQ un-token logodds delta; no RGB efficacy selection'}
    immutable(root/'directions/seal.json',m);return {'selected_layer':best['layer'],'selected_position':best['position']}


def worker(config_path,phase,shard=0,shards=1):
    s=Subject(config_path)
    if phase=='bridge':bridge(s);return
    if phase=='fit':fit(s);return
    if phase=='select':select(s,shard,shards);return
    items=list(rows(s.root/'data/inputs.jsonl'))
    if phase=='readout':
        s.load_directions()
        for i,r in enumerate(sorted(items,key=lambda x:x['item_id'])[shard::shards]):
            s.forward('readout_'+digest(r['item_id'])[:20],r,capture=True)
            if i%16==0:print('READOUT',i+1,flush=True)
        return
    if phase=='causal':
        require(read(s.root/'qualification/interface.json')['passed'],'Behavior interface not qualified')
        items=[r for r in items if r['causal_test']];arms=s.c['interventions']['test_arms']
    elif phase in ['development','replays']:
        items=[r for r in items if r['role']=='development'];arms=s.c['interventions']['development_and_historical_arms']
        if phase=='replays':
            items=sorted(items,key=lambda r:digest([s.c['seed'],'replay',r['item_id']]))[:16];arms=['native']
    else:raise GuardError('Unknown phase')
    requests=sorted([(digest([phase,r['item_id'],a])[:24],r,a) for r in items for a in arms],key=lambda x:x[0])
    for i,(key,r,arm) in enumerate(requests[shard::shards]):
        record=s.generate(key,r,arm,phase)
        print(phase,i+1,key,record['generated_tokens'],flush=True)


def eligible_devices(c):
    report=subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    memory={int(l.split(',')[0]):int(l.split(',')[1]) for l in report.stdout.splitlines()}
    allowed=[7]
    owner=Path('outputs/correctness_replication_cycle33_r2/runtime/completion.json')
    if owner.exists():
        record=read(owner)
        state=record.get('status',{})
        if isinstance(state,dict) and state.get('state')=='REPLICATION_NO_GO' and state.get('verified'):allowed+=c['budget']['additional_gpus_only_after_owner_release']
    return [i for i in allowed if i!=c['budget']['protected_gpu'] and memory.get(i,99999)<256]


def stage(config_path,phase):
    c,root,_=frozen(config_path)
    with ExitStack() as stack:
        devices=[]
        for device in eligible_devices(c):
            locks=[f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{device}.lock',f'/tmp/lazymode_rgb_gpu_{device}.lock']
            if device==7:locks.append('/tmp/lazymode_p1_gpu7.lock')
            held=[]
            try:
                for p in locks:
                    h=open(p,'a');held.append(h);fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                for h in held:h.close()
                continue
            for h in held:stack.enter_context(h)
            devices.append(device)
            if phase in ['bridge','fit']:break
        require(devices,'No idle released GPU lease')
        procs=[]
        for shard,device in enumerate(devices):
            lp=root/'logs'/f'{phase}.gpu{device}.log';lp.parent.mkdir(exist_ok=True,parents=True)
            log=stack.enter_context(lp.open('a'))
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
            cmd=[sys.executable,'-m','lazymode.answerability_sdt_rgb.run','worker','--config',str(config_path),'--phase',phase,'--shard',str(shard),'--shards',str(len(devices))]
            procs.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env))
        write(root/'runtime'/f'{phase}.launch.json',{'devices':devices,'pids':[p.pid for p in procs],'started_unix':time.time()})
        try:
            while any(p.poll() is None for p in procs):
                require(all(p.poll() in [None,0] for p in procs),'Subject worker failed: '+phase)
                clock=Budget(root,c['budget']).summary()
                require(clock['elapsed_hours']<c['budget']['subject_walltime_hours'],'Subject deadline exhausted')
                time.sleep(2)
            require(all(p.returncode==0 for p in procs),'Subject worker failed: '+phase)
        finally:
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
    output_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(output_bytes<c['budget']['output_gib_ceiling']*1024**3,'Output workspace budget exhausted')
    write(root/'runtime'/f'{phase}.complete.json',{'status':'COMPLETE','output_bytes':output_bytes,'budget':Budget(root,c['budget']).summary()})


def core(config_path):
    c,root,_=frozen(config_path);root.joinpath('runtime').mkdir(exist_ok=True)
    with (root/'runtime/controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for phase in ['bridge','fit','select']:
            if not (root/'runtime'/f'{phase}.complete.json').exists():stage(config_path,phase)
        freeze_directions(config_path)
        for phase in ['readout','development','replays']:
            if not (root/'runtime'/f'{phase}.complete.json').exists():stage(config_path,phase)
        write(root/'runtime/status.json',{'state':'AWAITING_LITERAL_INTERFACE_AUDIT','next':'Gold/arm-blind review, then automatic causal branch if qualified','budget':Budget(root,c['budget']).summary()})


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['worker','core','stage','freeze-directions'])
    p.add_argument('--config',required=True);p.add_argument('--phase');p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    if a.command=='worker':worker(a.config,a.phase,a.shard,a.shards)
    elif a.command=='core':core(a.config)
    elif a.command=='stage':stage(a.config,a.phase)
    else:print(freeze_directions(a.config))

if __name__=='__main__':main()
