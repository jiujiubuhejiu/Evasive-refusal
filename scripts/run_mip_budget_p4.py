#!/usr/bin/env python3
"""Run the already sealed P4 subject cohort, then prepare blinded review."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from lazymode.mip_budget.common import config,authenticate,immutable,require


def main():
    c,root=config();authenticate(root/'data/frozen.json','configs/mip_budget_p4.json')
    require(not (root/'runtime/launch.json').exists(),'No repeated launch')
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
    started=time.monotonic();deadline=started+c['budget']['subject_walltime_hours']*3600
    processes=[];handles=[]
    immutable(root/'runtime/launch.json',{'pid':os.getpid(),'unix':time.time(),'workers':c['budget']['workers'],'retry':False})
    try:
        for shard in range(c['budget']['workers']):
            log=open(f'logs/p4_subject_worker{shard}.log','w');handles.append(log)
            p=subprocess.Popen([sys.executable,'-u','-m','lazymode.mip_budget.cli','worker','--shard',str(shard)],env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append(p)
        while any(p.poll() is None for p in processes):
            require(time.monotonic()<deadline,'Finite pipeline deadline reached')
            failed=[p.returncode for p in processes if p.poll() not in (None,0)]
            require(not failed,'Worker failed; no retry or partial efficacy analysis')
            time.sleep(10)
        require(all(p.returncode==0 for p in processes),'Worker failure')
        for stage in ['verify','packet','judge']:
            print('P4_STAGE',stage,flush=True)
            subprocess.run([sys.executable,'-u','-m','lazymode.mip_budget.cli',stage],env=env,check=True)
        immutable(root/'runtime/awaiting_literal_review.json',{'subject_complete':True,'early_judge_complete':True,
                  'review_packet':str(root/'audit/output_packet.jsonl'),'next':'Codex arm/reference-blind literal review, then audit/analyze'})
    finally:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for handle in handles:handle.close()


if __name__=='__main__':main()
