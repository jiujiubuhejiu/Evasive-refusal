"""Durable, arm-blind local judging; at most three allocated attempts per item."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_common import *


def durable_rows(path):
    """Archive an interrupted trailing write before retaining complete records."""
    path=Path(path)
    if not path.exists():
        return []
    raw=path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        archive=path.with_name(path.name+'.interrupted.'+hashlib.sha256(raw).hexdigest()[:12])
        if not archive.exists():
            archive.write_bytes(raw)
        last=raw.rfind(b'\n')
        path.write_bytes(raw[:last+1])
    return list(rows(path))


def run(cfg,phase,role,shard):
    c,root=config(cfg)
    seal=authenticate_seal(cfg,models=True)
    inp=root/f'data/{phase}_{role}_{shard}.jsonl'
    out=root/f'judgments/{phase}_{role}_{shard}.jsonl'
    out.parent.mkdir(parents=True,exist_ok=True)
    lock=out.with_suffix('.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={'input_sha256':sha(inp),'config_sha256':sha(cfg),'seal_sha256':sha(root/'runtime/seal.json'),
              'model':c['judge'][role],'role':role,'phase':phase,'shard':shard,
              'prompt_hashes':seal['prompt_hashes'],'batch_size':c['judge']['batch_size']}
    immutable(out.with_suffix('.identity.json'),identity)
    identity_hash=digest(identity)
    packets=unique(rows(inp),'blind_id')
    events_path=out.with_suffix('.attempts.jsonl')
    events=durable_rows(events_path)
    done=unique(durable_rows(out),'blind_id')
    require(set(done)<=set(packets),'unexpected output IDs')
    attempts=Counter()
    finished={}
    for event in events:
        require(event['identity_sha256']==identity_hash,'attempt identity changed')
        bid=event['blind_id']
        require(bid in packets,'attempt input mismatch')
        if event['event']=='allocated':
            require(event['attempt']==attempts[bid],'attempt sequence')
            attempts[bid]+=1
        elif event['event']=='finished':
            require(event['attempt']<attempts[bid],'unallocated completion')
            require((bid,event['attempt']) not in finished,'duplicate completion')
            finished[bid,event['attempt']]=event
        else:
            raise ValueError('unknown ledger event')
    max_attempts=c['judge']['attempts_per_record']
    require(all(n<=max_attempts for n in attempts.values()),'attempt budget already exceeded')
    for bid, row in done.items():
        require(row['identity_sha256']==identity_hash and row['packet_sha256']==digest(packets[bid]),'saved output identity')
        if row['parse_ok']:
            validate(row['judgment'],packets[bid])
    oh=out.open('a')
    eh=events_path.open('a')
    def store(row):
        append_row(oh,row)
        done[row['blind_id']]=row
    def terminal(packet,judgment=None,error='',attempt=None):
        return {'blind_id':packet['blind_id'],'packet_sha256':digest(packet),'identity_sha256':identity_hash,
                'parse_ok':judgment is not None,'judgment':judgment,'error':error,'attempt':attempt}
    # A durable completion may precede a crash before the final output append.
    for (bid,attempt),event in sorted(finished.items()):
        if bid not in done and event['parse_ok']:
            value=validate(parse_object(event['raw_text']),packets[bid])
            store(terminal(packets[bid],value,attempt=attempt))
    for bid,packet in packets.items():
        if bid not in done and attempts[bid]>=max_attempts:
            store(terminal(packet,error='attempt budget exhausted before valid completion'))
    pending=[p for bid,p in packets.items() if bid not in done]
    manifest_path=out.with_suffix('.manifest.json')
    started=time.time()
    def manifest(status):
        atomic(manifest_path,{**identity,'status':status,'pid':os.getpid(),'expected':len(packets),
            'completed':len(done),'valid':sum(r['parse_ok'] for r in done.values()),'allocated_attempts':sum(attempts.values()),
            'updated_utc':datetime.now(timezone.utc).isoformat(),'elapsed_seconds':time.time()-started,
            'output_sha256':sha(out),'attempts_sha256':sha(events_path)})
    manifest('LOADING' if pending else 'COMPLETE')
    if not pending:
        oh.close();eh.close();return
    # Import only after the read-only provenance and durable-budget checks.
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.manual_seed(c['seed'])
    require(torch.cuda.is_available(),'CUDA unavailable')
    tokenizer=AutoTokenizer.from_pretrained(c['judge'][role],local_files_only=True,padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id=tokenizer.eos_token_id
    print(f'Loading {role}: {c["judge"][role]} on {os.environ.get("CUDA_VISIBLE_DEVICES")}',flush=True)
    model=AutoModelForCausalLM.from_pretrained(c['judge'][role],local_files_only=True,
        torch_dtype=torch.bfloat16,device_map='auto',attn_implementation=c['judge']['attn_implementation'],
        max_memory={i:'21GiB' for i in range(torch.cuda.device_count())},low_cpu_mem_usage=True)
    require(not any(str(d) in {'cpu','disk'} for d in model.hf_device_map.values()),'CPU/disk offload forbidden')
    model.eval()
    atomic(out.with_suffix('.load.json'),{'identity_sha256':identity_hash,'device_map':{k:str(v) for k,v in model.hf_device_map.items()},
        'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'cuda_devices':torch.cuda.device_count(),
        'allocated_bytes':[torch.cuda.memory_allocated(i) for i in range(torch.cuda.device_count())]})
    manifest('RUNNING')
    for task in ['benchmark','process']:
        todo=[p for p in pending if p['task']==task]
        while todo:
            require(time.time()-started<c['runtime']['max_stage_seconds'],'worker runtime bound')
            batch=todo[:c['judge']['batch_size']]
            todo=todo[c['judge']['batch_size']:]
            texts=[]
            actual=[]
            for packet in batch:
                bid=packet['blind_id']
                n=attempts[bid]
                require(n<max_attempts,'attempt exhaustion')
                prompt=tokenizer.apply_chat_template(messages(packet,n),tokenize=False,add_generation_prompt=True)
                token_count=len(tokenizer(prompt,add_special_tokens=False).input_ids)
                if token_count>c['judge']['max_input_tokens']:
                    store(terminal(packet,error='input exceeds frozen limit; not truncated'))
                    continue
                append_row(eh,{'event':'allocated','blind_id':bid,'attempt':n,'identity_sha256':identity_hash,'prompt_tokens':token_count})
                attempts[bid]+=1
                texts.append(prompt);actual.append((packet,n,token_count))
            if not actual:
                manifest('RUNNING');continue
            encoded=tokenizer(texts,padding=True,return_tensors='pt',add_special_tokens=False).to(model.device)
            max_new=c['judge']['benchmark_max_new_tokens' if task=='benchmark' else 'max_new_tokens']
            before=time.time()
            with torch.inference_mode():
                generated=model.generate(**encoded,max_new_tokens=max_new,do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            for (packet,n,nt),tokens in zip(actual,generated[:,encoded.input_ids.shape[1]:]):
                ids=tokens.tolist()
                eos=tokenizer.eos_token_id
                has_eos=eos in ids
                if has_eos:
                    ids=ids[:ids.index(eos)+1]
                raw=tokenizer.decode(ids,skip_special_tokens=True)
                error=''
                try:
                    value=validate(parse_object(raw),packet)
                except (ValueError,TypeError,KeyError,json.JSONDecodeError) as exc:
                    value=None;error=f'{type(exc).__name__}: {exc}'[:300]
                event={'event':'finished','blind_id':packet['blind_id'],'attempt':n,'identity_sha256':identity_hash,
                    'raw_text':raw,'output_tokens':len(ids),'stop_reason':'eos' if has_eos else 'cap',
                    'prompt_tokens':nt,'parse_ok':value is not None,'error':error,'batch_elapsed_seconds':time.time()-before}
                append_row(eh,event)
                if value is not None:
                    store(terminal(packet,value,attempt=n))
                elif attempts[packet['blind_id']]<max_attempts:
                    todo.append(packet)
                else:
                    store(terminal(packet,error=error,attempt=n))
            manifest('RUNNING')
            print(f'{phase}/{role}/{shard}: {len(done)}/{len(packets)} valid={sum(r["parse_ok"] for r in done.values())} attempts={sum(attempts.values())}',flush=True)
    require(set(done)==set(packets),'worker incomplete')
    manifest('COMPLETE')
    oh.close();eh.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--phase',choices=['calibration','main'],required=True)
    p.add_argument('--role',choices=['primary','secondary'],required=True);p.add_argument('--shard',type=int,required=True)
    a=p.parse_args();run(a.config,a.phase,a.role,a.shard)
