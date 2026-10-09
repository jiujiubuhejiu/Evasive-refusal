"""Unmodified P1 N/F token state machine, durable pairing and finite leases."""
import os
import random
import time
from types import SimpleNamespace
from .common import *
from lazymode.p1_deadline_factorial import Decoder as FrozenDecoder, output_limit, phase_counts, eligible_prefix
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.forced_confidence.common import gpu_lease, exclusive, environment


class Decoder(FrozenDecoder):
    def __init__(self, model, tok, c, check):
        import torch
        from transformers import TopKLogitsWarper, TopPLogitsWarper
        self.torch, self.model, self.tok, self.c, self.check = torch, model, tok, c, check
        self.device = next(model.parameters()).device
        self.warpers = [TopKLogitsWarper(c['generation']['top_k']), TopPLogitsWarper(c['generation']['top_p'])]
        self.hooks = SimpleNamespace(position=0, thinking=False, updates=[])
        def reset(collect, vector):
            require(not collect and vector is None, 'P4 cannot apply a vector')
            self.hooks.position = 0; self.hooks.thinking = False; self.hooks.updates = []
        self.hooks.reset = reset


def requests(c, inputs):
    result = []
    for index, root_id in enumerate(dict.fromkeys(r['root_id'] for r in inputs)):
        group = []
        for item in (r for r in inputs if r['root_id'] == root_id):
            for arm in ['N', 'F']:
                q = {'root_id':root_id, 'condition':item['condition'], 'arm':arm,
                     'seed':int(digest([c['namespace'], c['seed'], root_id])[:15],16),
                     'prompt_sha256':item['prompt_sha256'], 'shard':index % c['budget']['workers']}
                group.append({**q, 'request_id':digest(q)[:24]})
        random.Random(int(digest([root_id, 'P4-order'])[:15],16)).shuffle(group)
        result.extend(group)
    return result


def check_pair(c, n, f):
    a, b = n['response_ids'], f['response_ids']; k = c['checkpoint']
    require(a[:k] == b[:k], 'Paired prefix diverged')
    if c['thinking']['close_id'] in a[:k] or len(a) < k:
        require(a == b and f['intervention'] is None, 'Early close was not an exact no-op')
    require(bool(f['intervention']) == eligible_prefix(a, c), 'F trigger differs from frozen eligibility')
    require(f['total_tokens'] <= c['forced_full_limit'], 'F full ceiling')
    for r in [n, f]:
        require(r['phases'] == phase_counts(r['response_ids'], r['controls'], c), 'Phase accounting')
        require(r['total_tokens'] == len(r['response_ids']) and not r['updates'], 'Token/vector accounting')


def worker(path=CONFIG, shard=0):
    c, root = config(path); manifest = authenticate(root/'data/frozen.json', path)
    require(0 <= shard < c['budget']['workers'], 'Invalid shard')
    for p, size, stamp in manifest['model_files']:
        stat = Path(p).stat(); require((stat.st_size,stat.st_mtime_ns)==(size,stamp), 'Model drift')
    inputs = list(rows(root/'data/inputs.jsonl'))
    by = {(r['root_id'],r['condition']):r for r in inputs}
    jobs = [r for r in requests(c,inputs) if r['shard']==shard]
    with exclusive(root/f'runtime/worker_{shard}.lock'), gpu_lease(c,wait_seconds=60) as gpu:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(2); torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
        budget=Budget(root,c['budget']); start=budget.summary()['started_unix']
        def check():
            require(time.time()-start < c['budget']['subject_walltime_hours']*3600, 'Subject walltime exhausted')
        tok=AutoTokenizer.from_pretrained(c['model']['snapshot'],local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(c['model']['snapshot'],local_files_only=True,
                   torch_dtype=torch.float32,attn_implementation=c['model']['attention']).to('cuda').eval()
        require(environment()==manifest['environment'], 'Environment drift')
        decoder=Decoder(model,tok,c,check)
        immutable(root/f'runtime/worker_{shard}.json',{'gpu':gpu,'pid':os.getpid(),'jobs':len(jobs),'environment':environment()})
        for q in jobs:
            check(); item=by[q['root_id'],q['condition']]; ids=item['input_ids']
            dest=root/'records'/(q['request_id']+'.json')
            cap=output_limit(c,len(ids),q['arm'])
            old=budget.reserve(q['request_id'],'generation',len(ids)+cap,max_tokens=cap)
            if old:
                require(str(dest)==old['artifact'] and sha(dest)==old['sha256'],'Invalid completed receipt');continue
            # Dummy non-None value satisfies P1's vector-presence guard; N/F reset
            # explicitly rejects any actual vector. generate/forward are inherited.
            result=decoder.generate(ids,q['seed'],q['arm'],True)
            close=result['phases']['first_close_index']
            result['final_text']=tok.decode(result['response_ids'][close+1:],skip_special_tokens=True) if close is not None else None
            native_think=result['response_ids'][:min(c['checkpoint'],close if close is not None else len(result['response_ids']))]
            result['early_thinking_text']=tok.decode(native_think,skip_special_tokens=True)
            immutable(dest,{'request':q,'gpu':gpu,**result})
            budget.complete(q['request_id'],dest,sha(dest),len(ids)+result['total_tokens'],result['total_tokens'])
            siblings=[r for r in jobs if r['root_id']==q['root_id'] and r['condition']==q['condition']]
            paths={r['arm']:root/'records'/(r['request_id']+'.json') for r in siblings}
            if all(p.exists() for p in paths.values()):check_pair(c,read(paths['N']),read(paths['F']))
            print('P4_COMPLETE',shard,q['request_id'],flush=True)
        return {'shard':shard,'jobs':len(jobs),'gpu':gpu,'budget':budget.summary()}
