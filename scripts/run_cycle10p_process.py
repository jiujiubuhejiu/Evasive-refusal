"""One finite, resumable plan: prepare -> validate -> conditional score -> report."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cycle10p_common import *
from scripts.cycle10m_common import append_rsd_commit


def run(cfg):
    c,root=config(cfg)
    runtime=root/'runtime';runtime.mkdir(parents=True,exist_ok=True)
    lock=(runtime/'controller.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Preserve the venv path: resolving its executable symlink loses sys.prefix.
    python=str(Path('.venv/bin/python').absolute())
    state_path=runtime/'pipeline_status.json'
    state=read(state_path) if state_path.exists() else {'first_started_epoch':time.time(),'stage_started_epochs':{}}
    journal=read(runtime/'completed_stages.json') if (runtime/'completed_stages.json').exists() else {}
    active=[]
    state.update(pid=os.getpid(),status='RUNNING',config_sha256=sha(cfg))
    def status(**kw):
        state.update(kw);state['updated_utc']=datetime.now(timezone.utc).isoformat()
        atomic(state_path,state)
    def within_bound():
        require(time.time()-state['first_started_epoch']<c['runtime']['max_total_seconds'],'total 14-day limit')
    def cpu(script,*args):
        within_bound()
        name=script.replace('.py','')+'_'+str(args[-1] if args else 'prepare')
        path=runtime/(name+'.log')
        with path.open('a') as f:
            proc=subprocess.Popen([python,'-u','scripts/'+script,'--config',str(cfg),*args],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        active.append(proc)
        status(children=[{'pid':proc.pid,'name':name}])
        start=time.time()
        while proc.poll() is None:
            within_bound();require(time.time()-start<21600,'CPU-stage six-hour bound')
            time.sleep(5);status()
        require(proc.returncode==0,f'{name} failed with {proc.returncode}; see {path}')
        active.remove(proc);status(children=[])
    def record(stage,description,artifact):
        artifact=Path(artifact)
        entry=f'### EXECUTE — Track 10P {stage} ({datetime.now(timezone.utc).date()})\n\n{description}\n\nEvidence: {artifact}; bytes={artifact.stat().st_size}; SHA256 {sha(artifact)}. Configuration SHA256 {sha(cfg)}. Pipeline evidence: {state_path}. This fixed side track leaves Cycle 19 unchanged.'
        message=('research: cycle 10 track P execute complete — final guard passed' if stage=='P3_verified'
                 else f'research: cycle 10 track P exp {stage} — record completed stage')
        commit=append_rsd_commit(entry,message)
        journal[stage]={'commit':commit,'artifact':str(artifact),'sha256':sha(artifact)}
        atomic(runtime/'completed_stages.json',journal);status(completed_stages=list(journal))
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
    gpu_ids={int(line.split(',')[0]):line.split(',')[1].strip() for line in raw.splitlines()}
    groups=c['runtime']['primary_groups']+c['runtime']['secondary_groups']
    used=[g for group in groups for g in group]
    require(len(used)==len(set(used)) and not set(used)&set(c['runtime']['exclude_gpus']),'overlapping/excluded GPUs')
    immutable(runtime/'gpu_identity.json',{str(g):gpu_ids[g] for g in used})
    def wait_gpu(group):
        start=time.time()
        while True:
            within_bound()
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True)
            memory={line.split(',')[0].strip():int(line.split(',')[1]) for line in raw.splitlines()}
            if all(memory[gpu_ids[g]]<=c['runtime']['max_initial_gpu_used_mib'] for g in group):
                return
            require(time.time()-start<c['runtime']['max_resource_wait_seconds'],'GPU resource wait expired')
            status(waiting_for_gpus=group);time.sleep(15)
    def judge(phase):
        authenticate_seal(cfg,models=True)
        state['stage_started_epochs'].setdefault(phase,time.time())
        status(stage=phase)
        children=[]
        for role in ['primary','secondary']:
            for shard,group in enumerate(c['runtime'][role+'_groups']):
                manifest=root/f'judgments/{phase}_{role}_{shard}.manifest.json'
                if manifest.exists() and read(manifest)['status']=='COMPLETE':
                    continue
                wait_gpu(group)
                name=f'{phase}_{role}_{shard}'
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(gpu_ids[g] for g in group),
                    HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
                with (runtime/f'{name}.log').open('a') as f:
                    proc=subprocess.Popen([python,'-u','scripts/judge_cycle10p_process.py','--config',str(cfg),
                        '--phase',phase,'--role',role,'--shard',str(shard)],env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                active.append(proc);children.append({'pid':proc.pid,'name':name,'gpus':group})
                status(children=children,waiting_for_gpus=[])
        while any(p.poll() is None for p in active):
            within_bound()
            require(time.time()-state['stage_started_epochs'][phase]<c['runtime']['max_stage_seconds'],'seven-day stage limit')
            for p in active:
                require(p.poll() in (None,0),f'judge worker {p.pid} failed with {p.returncode}')
            counters={}
            for role in ['primary','secondary']:
                manifests=[read(p) for p in (root/'judgments').glob(f'{phase}_{role}_*.manifest.json')]
                counters[role]={'completed':sum(m['completed'] for m in manifests),'valid':sum(m['valid'] for m in manifests),
                                'attempts':sum(m['allocated_attempts'] for m in manifests)}
            status(progress=counters);time.sleep(10)
        require(all(p.returncode==0 for p in active),'failed worker')
        active.clear();status(children=[])
    try:
        def interrupted(signum, frame):
            raise RuntimeError(f'controller received signal {signum}')
        signal.signal(signal.SIGTERM,interrupted)
        signal.signal(signal.SIGINT,interrupted)
        for item in journal.values():
            require(sha(item['artifact'])==item['sha256'],'completed stage artifact changed')
        status(completed_stages=list(journal))
        if 'P0_prepared' not in journal:
            status(stage='P0_prepared')
            if not (runtime/'seal.json').exists():
                cpu('prepare_cycle10p_process.py')
            cpu('guard_cycle10p_process.py','--stage','prepared')
            cpu('analyze_cycle10p_process.py','--stage','mechanical')
            record('P0_prepared','Frozen 100 calibration and 400 disjoint main questions, with 420 calibration and 1,200 main packets per judge. All 18,929 original questions retain mechanical summaries. Source/model/code hashes, blinded inputs, literal-name handling and inclusion weights passed the independent preparation guard. No judge inference was required for this stage.',root/'analyses/guard_prepared.json')
        if 'P1_calibration' not in journal:
            judge('calibration')
            cpu('analyze_cycle10p_process.py','--stage','calibration')
            cpu('guard_cycle10p_process.py','--stage','calibration')
            gate=read(root/'analyses/calibration.json')
            failed=[k for k,v in gate['checks'].items() if not v]
            record('P1_calibration',f'Completed bounded external grounding validation, local reliability and invariance checks. Gate={gate["status"]}; failed checks={failed}. This evaluates measurement feasibility, not the steering process hypothesis. No threshold or prompt was changed.',root/'analyses/calibration.json')
        gate=read(root/'analyses/calibration.json')
        if gate['status']=='PASS' and 'P2_main' not in journal:
            judge('main')
            cpu('analyze_cycle10p_process.py','--stage','final')
            result=read(root/'analyses/final.json')
            record('P2_main',f'Completed the fixed, blinded three-arm main sample. Analysis status={result["status"]}; primary={result["primary"]}. Independent final reconstruction follows before interpretation.',root/'analyses/final.json')
        if 'P3_verified' not in journal:
            status(stage='P3_verified')
            if not (root/'analyses/final.json').exists():
                cpu('analyze_cycle10p_process.py','--stage','final')
            cpu('guard_cycle10p_process.py','--stage','final')
            result=read(root/'analyses/final.json')
            record('P3_verified',f'Final independent guard passed. Status={result["status"]}; primary={result["primary"]}. Code review consists of the recorded local static review, meaningful synthetic contract tests and independent artifact/statistic reconstruction; no unavailable external review tool is claimed. Tables and plots: {root}/report.md, analyses/token_table.csv and figures/paired_process_summary.[png,pdf].',root/'analyses/guard_final.json')
        if 'INTERPRET' not in journal:
            result=read(root/'analyses/final.json')
            entry=f'### INTERPRET — Track 10P paired process analysis ({datetime.now(timezone.utc).date()})\n\n**Result:** {result["status"]}. **Prediction:** +0.03 to +0.10 visible intermediate coverage; **actual:** {result["primary"]}; **assessment:** {result["prediction_assessment"]}. Calibration status={result["calibration_status"]}. A measurement no-go leaves the scientific process hypothesis untested. Any positive result concerns expressed, reference-aligned evidence use on the prespecified weighted frame, not hidden computation or mediation. Secondary panels are descriptive.\n\nEvidence: {root}/analyses/final.json, SHA256 {sha(root/"analyses/final.json")}; independent guard: {root}/analyses/guard_final.json; verified execution commit {journal["P3_verified"]["commit"]}. The frozen pipeline is complete and Track 10P enters WAITING_HUMAN_INTERPRETATION. No prompt tuning, additional sample or inference is scheduled. Cycle 19 remains unchanged.'
            commit=append_rsd_commit(entry,'research: cycle 10 track P interpret — record bounded process analysis')
            journal['INTERPRET']={'commit':commit,'artifact':str(root/'analyses/final.json'),'sha256':sha(root/'analyses/final.json')}
            atomic(runtime/'completed_stages.json',journal)
        status(status='COMPLETE',stage='WAITING_HUMAN_INTERPRETATION',children=[],completed_stages=list(journal))
    except BaseException as exc:
        for p in active:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
        status(status='STOPPED',error=f'{type(exc).__name__}: {exc}',children=[])
        try:
            append_rsd_commit(f'### EXECUTE — Track 10P runtime stop ({datetime.now(timezone.utc).date()})\n\nStopped at {state.get("stage")}: {type(exc).__name__}: {exc}. Evidence: {state_path}; completed artifacts and allocated attempts are retained. No scientific outcome is manufactured and no frozen metric is changed. Cycle 19 is unchanged.',
                              'research: cycle 10 track P execute stop — retain failure evidence')
        except Exception as secondary:
            print('RSD logging error:',secondary,flush=True)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=CONFIG)
    run(p.parse_args().config)
