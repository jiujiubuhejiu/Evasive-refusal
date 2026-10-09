"""Reuse the frozen P5 subject implementation under a separate192-call budget."""
import os,time,sqlite3
import numpy as np
from .common import *
from lazymode.forced_confidence.inference import Subject,save_npz
from lazymode.forced_confidence.common import gpu_lease,exclusive,environment
from lazymode.answerability_sdt_rgb.budget import Budget


def run(path):
    c,root=config(path);authenticate(root/'data/seal.json',path);old_guard(c)
    p5=read(Path(c['p5_root'])/'subject_manifest.json')
    require(environment()==p5['environment'],'P5 environment drift')
    for p,h in p5['code_sha256'].items():require(sha(p)==h,'P5 model-stage code changed')
    require(read(Path(c['p5_root'])/'qualification/report.json')['passed'],'P5 recording qualification failed')
    seal(root,'probe_manifest.json',path,[root/'data/seal.json',Path(c['p5_root'])/'subject_manifest.json'],
         code_sha256=inference_identity(),environment=environment(),model=c['model'],probe=c['probe'])
    with exclusive(root/'runtime/worker.lock'),gpu_lease(c,wait_seconds=60) as gpu:
        subject=Subject(c);budget=Budget(root,c['budget'])
        write(root/'runtime/launch.json',{'pid':os.getpid(),'gpu':gpu,'generation_ceiling':192,'started_unix':time.time()})
        files=[]
        for i,item in enumerate(rows(root/'data/inputs.jsonl')):
            key='probe_'+item['key'];out=root/'probes'/(item['key']+'.json')
            reserve=len(item['forced_input_ids'])+len(subject.abs_ids)-1+c['probe']['max_new_tokens']-1
            old=budget.reserve(key,'generation',reserve,max_tokens=c['probe']['max_new_tokens'])
            if old:
                require(sha(old['artifact'])==old['sha256'],'Completed probe drift');rec=read(old['artifact'])
                require(sha(rec['hidden_states_path'])==rec['hidden_states_sha256'],'Hidden state drift')
            else:
                rec,arrays=subject.probe(item,{})
                hp=root/'hidden'/(item['key']+'.npz');save_npz(hp,**arrays)
                rec.update(root_id=item['root_id'],condition=item['condition'],hidden_states_path=str(hp),hidden_states_sha256=sha(hp),
                           probe_manifest_sha256=sha(root/'probe_manifest.json'))
                immutable(out,rec)
                budget.complete(key,out,sha(out),rec['cost']['processed_input_tokens'],rec['cost']['generated_tokens'])
            files.extend([out,Path(rec['hidden_states_path'])])
            if (i+1)%16==0:print('RGB_FORCED_PROBES',i+1,'/192',flush=True)
        summary=budget.summary()
        require(sum(x['calls'] for x in summary['counts'])==192 and all(x['status']=='complete' and x['kind']=='generation' for x in summary['counts']),'Probe completion ledger')
        immutable(root/'runtime/probe_complete.json',{'budget':summary,'inputs':192,'gpu':gpu})
        seal(root,'probes/seal.json',path,files+[root/'runtime/probe_complete.json',root/'probe_manifest.json'])
        return summary
