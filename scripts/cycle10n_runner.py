"""Bounded subprocess controller; never manages another track's processes."""
from __future__ import annotations

import fcntl
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.cycle10n_common import *
from scripts.cycle10m_common import append_rsd_commit


def run(c, root, cfg):
    runtime = root/'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime/'controller.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    journal = runtime/'completed_stages.json'
    done = read_json(journal) if journal.exists() else {}
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'started_unix': time.time(),
             'config_sha256': sha(cfg), 'completed_stages': list(done)}
    active = None

    def status(**updates):
        state.update(updates, updated_unix=time.time())
        atomic_json(runtime/'pipeline_status.json', state)

    def stop_own_child():
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()

    def interrupted(signum, frame):
        raise InterruptedError(f'controller interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def record(stage, artifact, explanation):
        if done.get(stage):
            authenticate(artifact, done[stage]['sha256'])
            return
        digest = sha(artifact)
        entry = (f'### EXECUTE — Track 10N {stage} ({datetime.now(timezone.utc).date()})\n\n'
                 f'{explanation}\n\nArtifact: {artifact}; SHA256 {digest}. '
                 f'Config SHA256 {sha(cfg)}. Completion time (Unix): {time.time():.3f}. '
                 'No local unsteered MATH-500 or AdaRAS reproduction was run.')
        # If another writer changed RSD/HEAD, append_rsd_commit stops rather than overwrites it.
        commit = append_rsd_commit(entry, f'research: cycle 10N {stage}')
        done[stage] = {'sha256': digest, 'artifact': str(artifact), 'commit': commit}
        atomic_json(journal, done)
        status(completed_stages=list(done))

    def job(stage, kind=None):
        nonlocal active
        if stage in done:
            authenticate(done[stage]['artifact'], done[stage]['sha256'])
            return 0
        began = time.monotonic()
        waiting = 0.0
        deadline = began+c['runtime']['per_stage_timeout_hours']*3600
        while True:
            status(stage=stage, child=None)
            if kind:
                status(waiting_for_gpus=c['runtime'][kind+'_gpu_candidates'])
                start_wait = time.monotonic()
                wait_resources(c, kind, root, c['runtime']['resource_wait_hours']*3600-waiting)
                waiting += time.monotonic()-start_wait
            env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, c['runtime'][kind+'_gpu_candidates'])) if kind else ''
            cmd = [sys.executable, 'scripts/cycle10n_qwen_math_ser.py', stage, '--config', str(cfg)]
            with (runtime/(stage+'.log')).open('a') as log:
                active = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                status(child={'pid': active.pid, 'stage': stage}, waiting_for_gpus=[])
                while active.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'{stage}: bounded stage timeout')
                    time.sleep(10)
                    status()
                result = active.returncode
            active = None
            status(child=None)
            if result == 75 and stage == 'judge':
                continue
            if result not in (0, 20):
                raise RuntimeError(f'{stage} exited {result}; see {runtime/(stage+".log")}')
            return result

    try:
        status()
        # Preparation and its CPU guard must already have passed before this runner starts.
        require_seal(root, cfg)
        require_prepared(root)
        record('prepare', root/'data/preparation_manifest.json',
               'Pinned model/data and parser artifacts; 200 construction and 500 test questions are disjoint. Independent prepared guard passed.')
        job('construction', 'subject')
        record('construction', root/'construction/generations.manifest.json',
               'Completed the 200 natural construction responses and block-12 final-prompt residuals.')
        job('judge', 'judge')
        record('judge', root/'construction/judge_manifest.json',
               'Completed bounded full-response SER judging, excluding truncations, context overflow and parse failures as specified.')
        result = job('fit')
        if result == 20:
            gate = read_json(root/'direction/construction_gate.json')
            record('construction_no_go', root/'direction/construction_gate.json',
                   f'Construction support gate failed: SER={gate["ser"]}, DILIGENT={gate["diligent"]}, excluded={gate["excluded"]}. '
                   'No vector was fitted and no MATH-500 generation was opened. This is a feasibility result, not a steering failure.')
            append_rsd_commit('''### INTERPRET — Track 10N construction gate

The frozen support gate did not permit direction construction. The conditional test-accuracy prediction is untested. The approved run stops here, preserving the sample pool and label rubric. Track status: WAITING_HUMAN_INTERPRETATION; the actual gate counts and artifact hash are recorded immediately above. No main-paper efficacy claim follows from this feasibility outcome.
''', 'research: cycle 10N interpret construction no-go')
            status(status='STOPPED_CONSTRUCTION_GATE', stage='fit', result=gate)
            return
        record('fit', root/'direction/manifest.json',
               'Construction support and independent sign/partition/unit-norm guards passed; the fixed negative SER direction is frozen.')
        job('test', 'subject')
        record('test', root/'test/generations.manifest.json',
               'Completed 500 fixed-operator SER-steered MATH-500 responses before opening aggregate test scores.')
        job('analyze')
        summary = read_json(root/'analysis/summary.json')
        record('analyze', root/'analysis/summary.json',
               f'All guards passed. SER-steered accuracy={summary["accuracy"]:.6f} ({summary["correct"]}/500), '
               f'Wilson 95% interval={summary["wilson_95"]}. Reported literature scores are references, not measured controls.')
        append_rsd_commit(f'''### INTERPRET — Track 10N initial SER-only screen

Observed accuracy is {summary['accuracy']:.6f}, compared with the preregistered uncertain 82–88% prediction. The observation {'falls inside' if .82 <= summary['accuracy'] <= .88 else 'falls outside'} that range. A local unsteered control remains deferred, so no causal accuracy gain is estimated. Evidence: {root/'analysis/summary.json'}; SHA256 {sha(root/'analysis/summary.json')}. Track status: WAITING_HUMAN_INTERPRETATION. Code review comprises the recorded local review and contract/independent-guard checks; no external reviewer tool is available. No further model run is authorized by this interpretation.
''', 'research: cycle 10N interpret')
        status(status='COMPLETE', stage='complete', result=summary)
    except BaseException as exc:
        stop_own_child()
        status(status='FAILED', error=f'{type(exc).__name__}: {exc}', child=None)
        try:
            append_rsd_commit(f'''### EXECUTE — Track 10N stopped on error

The bounded controller stopped on {type(exc).__name__}: {exc}. Evidence: {runtime/'pipeline_status.json'} and per-stage logs. Only this controller's child was terminated; other research jobs remain untouched. No incomplete metric is a completed result. Resume requires inspecting this implementation/runtime failure; no parameters or data are automatically changed.
''', 'research: cycle 10N runtime stop')
        except Exception as report_error:
            print(f'Could not append error to RSD: {report_error}', flush=True)
        raise
