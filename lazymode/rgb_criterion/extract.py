"""At most130 prompt-only calls; reuse all neutral/distractor prompt states."""
import fcntl,os,time,subprocess
from contextlib import ExitStack
import numpy as np
from .common import *
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.answerability_sdt_rgb.inference import npz
from lazymode.answerability_sdt_rgb.guard import environment
from lazymode.answerability_sdt_rgb.control import Capture


def extract(config_path):
    c,root=config(config_path);rgb=Path(c['rgb_root'])
    authenticate(root/'data/seal.json',config_path)
    require(environment()==read(rgb/'execution_manifest.json')['environment'],'Parent environment mismatch')
    manifest=seal(root,'extraction_manifest.json',config_path,[root/'data/seal.json',rgb/'directions/frozen.npz',Path(c['cycle35_root'])/'directions/frozen.npz'],
                  environment=environment(),model=c['model'],code_sha256={str(p):sha(p) for p in [Path(__file__),Path('lazymode/rgb_criterion/common.py'),Path('lazymode/answerability_sdt_rgb/control.py'),Path('lazymode/answerability_sdt_rgb/budget.py')]})
    dirs=dict(np.load(rgb/'directions/frozen.npz',allow_pickle=False));dirs['progress']=np.load(Path(c['cycle35_root'])/'directions/frozen.npz')['progress']
    layer=int(dirs['selected_layer']);position=int(dirs['selected_position'])
    items=list(rows(root/'data/inputs.jsonl'));draft=[r for r in items if r['condition'].endswith('draft')]
    require(len(draft)==128,'Draft input count')
    anchors=[next(r for r in items if r['condition']==con) for con in ['A_distractor','U_distractor']]
    if not (root/'scores/seal.json').exists():
        import torch
        from transformers import AutoModelForCausalLM
        with ExitStack() as stack:
            (root/'runtime').mkdir(exist_ok=True,parents=True)
            lock=stack.enter_context((root/'runtime/controller.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            device=None
            for d in c['budget']['permitted_gpus']:
                mem=subprocess.check_output(['nvidia-smi',f'--id={d}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
                if int(mem.strip())>=256:continue
                paths=[f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{d}.lock',f'/tmp/lazymode_rgb_gpu_{d}.lock']
                if d==7:paths.append('/tmp/lazymode_p1_gpu7.lock')
                held=[]
                try:
                    for p in paths:
                        h=open(p,'a');held.append(h);fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    mem=subprocess.check_output(['nvidia-smi',f'--id={d}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
                    require(int(mem.strip())<256,'GPU became occupied')
                except (BlockingIOError,GuardError):
                    for h in held:h.close()
                    continue
                for h in held:stack.enter_context(h)
                device=d;break
            require(device is not None,'No idle GPU lease')
            os.environ['CUDA_VISIBLE_DEVICES']=str(device);torch.set_num_threads(4)
            snapshot=cache_snapshot('models',c['model']['name'],c['model']['revision'])
            model=AutoModelForCausalLM.from_pretrained(snapshot,local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').to('cuda').eval()
            budget=Budget(root,c['budget']);checks=[]
            write(root/'runtime/extract_launch.json',{'pid':os.getpid(),'gpu':device,'forward_ceiling':130,'generation_ceiling':0})
            for i,item in enumerate(anchors+draft):
                key=('replay_' if i<2 else 'draft_')+digest(item['item_id'])[:20];p=root/'forwards'/(key+'.npz')
                old=budget.reserve(key,'forward',len(item['input_ids']))
                if old:
                    require(sha(old['artifact'])==old['sha256'],'Forward changed')
                else:
                    ids=torch.tensor([item['input_ids']],device='cuda');capture=Capture();handles=capture.install(model)
                    try:
                        with torch.inference_mode():
                            logits=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].detach().float().cpu().numpy()
                    finally:
                        for h in handles:h.remove()
                    require(torch.equal(capture.states[13],capture.post12),'Coordinate mismatch')
                    state=capture.post12[-1].numpy();selected=capture.states[layer][position].numpy()
                    if i<2:
                        oldcache=np.load(rgb/'forwards'/('readout_'+digest(item['item_id'])[:20]+'.npz'),allow_pickle=False)
                        require(np.array_equal(oldcache['post12'][-1],state),'Cached common-port replay differs')
                        require(np.array_equal(oldcache['states'][layer,position],selected),'Cached selected-port replay differs')
                        require(np.array_equal(oldcache['logits'],logits),'Cached logits replay differs')
                    npz(p,common_state=state,selected_state=selected,input_sha256=np.array(item['prompt_sha256']))
                    budget.complete(key,p,sha(p),len(item['input_ids']))
                if i<2:checks.append({'item_id':item['item_id'],'common_and_selected_state_and_logits_exact':True})
                if (i+1)%16==0:print('FORWARDS',i+1,'/130',flush=True)
            del model;torch.cuda.empty_cache()
            write(root/'reports/forward_verification.json',{'cached_replays':checks,'budget':budget.summary(),'generation_calls':0})
    records=[];old_scores=read(rgb/'reports/readout_scores.json');files=[];max_error=0
    for item in items:
        isdraft=item['condition'].endswith('draft')
        p=root/'forwards'/('draft_'+digest(item['item_id'])[:20]+'.npz') if isdraft else rgb/'forwards'/('readout_'+digest(item['item_id'])[:20]+'.npz')
        z=np.load(p,allow_pickle=False);require(str(z['input_sha256'])==item['prompt_sha256'],'Wrong prompt state')
        common=z['common_state'] if isdraft else z['post12'][-1]
        selected=z['selected_state'] if isdraft else z['states'][layer,position]
        raw={name:float((selected if name=='unans_selected_raw' else common).astype(np.float64)@dirs[name]) for name in c['readout_signs']}
        if not isdraft:
            for name in ['nat','unans12','unans_selected_raw']:
                err=abs(raw[name]-old_scores[item['item_id']][name]);max_error=max(max_error,err);require(err<1e-10,'Saved projection mismatch')
        records.append({'item_id':item['item_id'],'family_id':item['family_id'],'condition':item['condition'],
                        'raw_projection':raw,'scores':{k:raw[k]*v for k,v in c['readout_signs'].items()},'input_sha256':item['prompt_sha256']})
        files.append(p)
    write_rows(root/'scores/readouts.jsonl',records,frozen=True)
    result={'inputs':384,'cached_inputs':256,'new_draft_forwards':128,'replay_forwards':2,'generation_calls':0,
            'maximum_saved_projection_error':max_error,'selected_layer':layer,'selected_position':position}
    seal(root,'scores/seal.json',config_path,files+[root/'scores/readouts.jsonl',root/'reports/forward_verification.json',root/'extraction_manifest.json'],summary=result)
    return result
