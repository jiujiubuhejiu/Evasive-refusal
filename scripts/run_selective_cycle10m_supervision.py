#!/usr/bin/env python3
"""Detached, resumable execution of one approved finite Track 10M comparison.

No search, self-tuning or new experiment is scheduled. Failure stops this run.
Only this runner's child process groups may be terminated on a stage failure.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *


def run(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    runtime = root/'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime/'orchestrator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    python = str(Path('.venv/bin/python').absolute())
    journal_path = runtime/'completed_stages.json'
    done = read_json(journal_path) if journal_path.exists() else {}
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(),
             'config_sha256': sha(cfg), 'completed_stages': list(done)}
    active = []

    def status(**updates):
        state.update(updates)
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(runtime/'pipeline_status.json', state)

    def command(script, *args):
        return [python, '-u', 'scripts/'+script, '--config', str(cfg), *map(str, args)]

    def wait_devices(gpus):
        start = time.time()
        while True:
            raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], text=True)
            used = {int(x.split(',')[0]): int(x.split(',')[1]) for x in raw.splitlines()}
            if all(used[g] <= c['runtime']['max_initial_gpu_used_mib'] for g in gpus):
                return
            status(waiting_for_gpus=gpus)
            if time.time()-start > c['runtime']['max_resource_wait_seconds']:
                raise RuntimeError(f'GPU availability timeout: {gpus}')
            time.sleep(15)

    def batch(jobs):
        nonlocal active
        require_seal(c, root, cfg)
        active = []
        for name, cmd, gpus, allowed in jobs:
            if gpus:
                wait_devices(gpus)
            env = dict(os.environ, PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, gpus)) if gpus else ''
            log = (runtime/f'{name}.log').open('a')
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            log.close()
            active.append((child, name, allowed))
        status(children=[{'pid': p.pid, 'name': n} for p, n, _ in active], waiting_for_gpus=[])
        start = time.time()
        while any(p.poll() is None for p, _, _ in active):
            for p, name, allowed in active:
                if p.poll() is not None and p.returncode not in allowed:
                    raise RuntimeError(f'{name} failed with exit {p.returncode}; see runtime/{name}.log')
            if time.time()-start > 14*24*3600:
                raise RuntimeError('bounded stage runtime exceeded 14 days')
            time.sleep(10)
            status(children=[{'pid': p.pid, 'name': n, 'exit_code': p.poll()} for p, n, _ in active])
        for p, name, allowed in active:
            if p.returncode not in allowed:
                raise RuntimeError(f'{name} failed with exit {p.returncode}')
        active = []

    def cpu(name, script, *args):
        batch([(name, command(script, *args), [], {0})])

    def record(stage, text, artifact):
        entry = f'### EXECUTE — Track 10M {stage} ({datetime.now(timezone.utc).date()})\n\n{text}\n\nArtifact: {artifact}; SHA256 {sha(artifact)}. Config SHA256 {sha(cfg)}. This is the approved fixed comparison; no parameters or cohorts were selected from its outcomes.'
        commit = append_rsd_commit(entry, f'research: cycle 10 track M exp {stage} — record completed stage')
        done[stage] = {'commit': commit, 'artifact': str(artifact), 'sha256': sha(artifact)}
        atomic_json(journal_path, done)
        status(completed_stages=list(done))

    def judge_jobs(tag, input_stem, role, gpu_groups):
        jobs = []
        for w, gpus in enumerate(gpu_groups):
            inp = root/f'{input_stem}_{w}.jsonl'
            out = root/f'judgments/{tag}_{w}.jsonl'
            manifest = root/f'judgments/{tag}_{w}_manifest.json'
            count = sum(1 for _ in rows(inp))
            model = c['judge']['primary_model' if role == 'primary' else 'secondary_model']
            if not count:
                from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT
                write_rows(out, [])
                atomic_json(manifest, {'status': 'COMPLETE', 'model': model, 'input_sha256': sha(inp),
                    'output_sha256': sha(out), 'expected_records': 0, 'completed_records': 0,
                    'missing_records': 0, 'parse_failures': 0, 'config_sha256': sha(cfg),
                    'prompt_sha256': hash_text(OUTPUT_SYSTEM_PROMPT), 'max_new_tokens': 220})
                continue
            cmd = command('judge_selective_outputs.py', '--task', 'outputs', '--judge', role,
                    '--input-jsonl', inp, '--output-jsonl', out, '--manifest', manifest, '--resume', '--retries', 2)
            jobs.append((f'{tag}_{w}', cmd, gpus, {0, 2} if role == 'secondary' else {0}))
        return jobs

    try:
        for d in done.values():
            authenticate(d['artifact'], d['sha256'])
        status()
        if 'M1_labels' not in done:
            status(stage='M1_labels')
            batch([('construction_correctness', command('judge_selective_cycle10m_correctness.py'), c['runtime']['qwen_gpu_groups'][0], {0})])
            record('M1_labels', 'Completed all 200 construction-set final-answer correctness labels with the frozen blind prompt.', root/'judgments/construction_manifest.json')
        if 'M2_direction' not in done:
            status(stage='M2_direction')
            cpu('fit_direction', 'prepare_selective_cycle10m_supervision.py', '--stage', 'fit')
            cpu('guard_direction', 'guard_selective_cycle10m_supervision.py', '--phase', 'direction')
            dm = read_json(root/'directions/manifest.json')
            record('M2_direction', f'Correct/incorrect counts are {dm["n_correct"]}/{dm["n_incorrect"]}; same-cache direction is frozen, cosine to v_nat={dm["cosine_to_vnat"]:.6f}. Independent sign/partition/unit-norm guard passed. No new-arm test result has been inspected.', root/'directions/manifest.json')
        if 'M3_generation' not in done:
            status(stage='M3_generation')
            if not (root/'runtime/replay_manifest.json').exists() or read_json(root/'runtime/replay_manifest.json')['status'] != 'COMPLETE':
                batch([('runtime_replay', command('generate_selective_cycle10m_supervision.py', '--stage', 'replay'), [c['runtime']['generation_gpus'][0]], {0})])
            batch([(f'generation_s{s}', command('generate_selective_cycle10m_supervision.py', '--stage', 'generate', '--shard-index', s, '--shard-count', 4), [gpu], {0}) for s, gpu in enumerate(c['runtime']['generation_gpus'])])
            cpu('merge_generation', 'generate_selective_cycle10m_supervision.py', '--stage', 'merge')
            cpu('guard_generated', 'guard_selective_cycle10m_supervision.py', '--phase', 'generated')
            record('M3_generation', 'Completed 18,929 new correctness-direction responses. Exact baseline/SER replay and all-qid fixed-operator guards passed; both old arms remain unchanged.', root/'generations/merge_manifest.json')
        if 'M4_initial' not in done:
            status(stage='M4_initial')
            batch(judge_jobs('initial', 'judgments/initial_input', 'primary', c['runtime']['qwen_gpu_groups']))
            cpu('initial_analysis', 'analyze_selective_cycle10m_supervision.py', '--initial')
            s = read_json(root/'analyses/initial.json')
            record('M4_initial', f'Initial blind-judge SER-minus-correctness CAG gain is {s["primary"]["gain_pp"]:+.4f} pp, CI {s["primary"]["paired_bootstrap_95ci_pp"]}. This is explicitly preliminary; complete symmetric adjudication follows irrespective of sign.', root/'analyses/initial.json')
        if 'M5_review' not in done:
            status(stage='M5_review')
            cpu('prepare_review', 'adjudicate_selective_cycle10m_supervision.py', '--stage', 'prepare')
            jobs = judge_jobs('review_a', 'audits/review_input', 'primary', c['runtime']['qwen_gpu_groups'])
            jobs += judge_jobs('review_b', 'audits/review_input', 'secondary', c['runtime']['mistral_gpu_groups'])
            batch(jobs)
            cpu('prepare_tiebreak', 'adjudicate_selective_cycle10m_supervision.py', '--stage', 'tiebreak')
            batch(judge_jobs('review_tiebreak', 'audits/tiebreak_input', 'primary', c['runtime']['qwen_gpu_groups']))
            cpu('resolve_review', 'adjudicate_selective_cycle10m_supervision.py', '--stage', 'resolve')
            record('M5_review', 'Completed the symmetric union of endpoint-change reviews across all three arms, with the inherited two-model and third-blind-pass rule. No human labels were required or fabricated.', root/'audits/resolve_manifest.json')
        if 'M6_final' not in done:
            status(stage='M6_final')
            cpu('final_analysis', 'analyze_selective_cycle10m_supervision.py', '--require-final-adjudication')
            cpu('guard_final', 'guard_selective_cycle10m_supervision.py', '--phase', 'final')
            s = read_json(root/'analyses/final.json')
            record('M6_final', f'Final uniformly adjudicated SER-minus-correctness CAG gain is {s["primary"]["gain_pp"]:+.4f} pp, CI {s["primary"]["paired_bootstrap_95ci_pp"]}, exact McNemar p={s["primary"]["mcnemar_exact_two_sided_p"]:.6g}. Decision: {s["verdict"]}. Independent paired-count/denominator guard passed. The prospective prediction was +1 to +3 pp; this result remains scoped to the fixed layer/dose on the previously observed evaluation cohort. Track 10M execution is complete and awaits interpretation review; Cycle 19 is unchanged.', root/'analyses/final.json')
        status(status='COMPLETE', stage='AWAITING_INTERPRETATION_REVIEW', children=[])
    except BaseException as e:
        for p, _, _ in active:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        status(status='STOPPED', error=f'{type(e).__name__}: {e}', children=[])
        try:
            append_rsd_commit(f'### EXECUTE — Track 10M runtime stop ({datetime.now(timezone.utc).date()})\n\nThe approved fixed pipeline stopped at {state.get("stage")}: {type(e).__name__}: {e}. Operational evidence: {runtime}/pipeline_status.json. Completed artifacts are preserved; no parameter, label or cohort is changed by this stop.', 'research: cycle 10 track M execute stop — preserve runtime failure')
        except Exception as log_error:
            print(f'[RSD logging error] {log_error}', flush=True)
        raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    run(p.parse_args().config)
