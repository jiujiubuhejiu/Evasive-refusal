#!/usr/bin/env python3
"""Resume the approved M5/M6 stages using authenticated, separate B recovery views."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import adjudicate_selective_cycle10m_supervision as adjudicator
from scripts.audit_cycle10m_recovery_endpoints import audit as audit_recovery
from scripts.recover_cycle10m_review import RECOVERY
from scripts.cycle10m_common import (
    CONFIG, append_rsd_commit, atomic_json, authenticate, config, immutable_json,
    read_json, require_complete, require_seal, rows, sha, unique,
)


def recovered_b(c, root):
    require_seal(c, root)
    report = read_json(RECOVERY / 'endpoint_verification.json')
    if (report['endpoint_invalid_recovery_records'] != 0
            or report['endpoint_valid_recovery_records'] != 20
            or report['all_b_endpoint_valid_records'] != 21288):
        raise ValueError('Recovery does not cover every B endpoint')
    authenticate('scripts/audit_cycle10m_recovery_endpoints.py', report['audit_script_sha256'])
    for p, h in {**report['original_sha256'], **report['derived_review_sha256']}.items():
        authenticate(p, h)
    result = {}
    for w in range(2):
        records = unique(rows(RECOVERY / f'review_b_{w}_recovered.jsonl'), 'blind_id')
        expected = unique(rows(root / f'audits/review_input_{w}.jsonl'), 'blind_id')
        if set(records) != set(expected) or set(records) & set(result):
            raise ValueError('Recovered B identity coverage differs')
        for r in records.values():
            if r['judge_model'] != c['judge']['secondary_model'] or r['judge'] != 'secondary':
                raise ValueError('Recovered B judge differs')
            adjudicator.review_signature(r)
        result.update(records)
    return result


@contextmanager
def use_recovered_b(c, root):
    """Change only the B artifact provider; retain frozen preparation/resolution logic."""
    original = adjudicator.load_review
    b = recovered_b(c, root)
    def load(current_config, current_root, role):
        if current_config != c or current_root != root:
            raise ValueError('Unexpected adjudication context')
        return b if role == 'b' else original(current_config, current_root, role)
    adjudicator.load_review = load
    try:
        yield
    finally:
        adjudicator.load_review = original


def verify_packet(c, root):
    a = adjudicator.load_review(c, root, 'a')
    b = recovered_b(c, root)
    mapping = unique(rows(root / 'audits/review_key.jsonl'), 'review_blind_id')
    if set(a) != set(b) or set(a) != set(mapping):
        raise ValueError('A/B/key coverage mismatch')
    expected = sorted(k for k in a if adjudicator.review_signature(a[k]) != adjudicator.review_signature(b[k]))
    packet = unique([*rows(root / 'audits/review_input_0.jsonl'),
                     *rows(root / 'audits/review_input_1.jsonl')], 'blind_id')
    for w in range(2):
        actual = list(rows(root / f'audits/tiebreak_input_{w}.jsonl'))
        if actual != [packet[k] for k in expected[w::2]]:
            raise ValueError('Third-pass packet is not the exact blinded disagreement set')
    if read_json(root / 'audits/tiebreak_manifest.json')['records'] != len(expected):
        raise ValueError('Third-pass count mismatch')
    return len(expected)


def prepare():
    c, root = config()
    require_seal(c, root)
    audit_recovery()
    original = read_json(root / 'audits/prepare_manifest.json')
    authenticate(root / 'audits/review_key.jsonl', original['key_sha256'])
    with use_recovered_b(c, root):
        adjudicator.tiebreak(CONFIG)
    count = verify_packet(c, root)
    artifacts = [root / f'audits/tiebreak_input_{w}.jsonl' for w in range(2)]
    artifacts += [root / 'audits/tiebreak_manifest.json', root / 'audits/review_key.jsonl',
                  RECOVERY / 'endpoint_verification.json', RECOVERY / 'prepare_manifest.json',
                  RECOVERY / 'extension_prepare_manifest.json', RECOVERY / 'effective_judgments.jsonl']
    code = [Path(__file__), Path('scripts/recover_cycle10m_review.py'),
            Path('scripts/audit_cycle10m_recovery_endpoints.py')]
    immutable_json(root / 'runtime/tiebreak_resume_seal.json', {
        'status': 'PREPARED', 'records': count, 'config_sha256': sha(CONFIG),
        'artifact_sha256': {str(p): sha(p) for p in artifacts},
        'code_sha256': {str(p): sha(p) for p in code},
        'shard_records': [(count + 1) // 2, count // 2],
        'max_new_tokens': 220, 'retries': 2, 'schema_repair': False,
        'maximum_judge_attempts': count * 3, 'maximum_judge_output_tokens': count * 660,
        'b_endpoint_only_records': 55,
    })
    print(f'[prepared] exact third-pass records={count}', flush=True)


def check_seal(c, root):
    require_seal(c, root)
    m = read_json(root / 'runtime/tiebreak_resume_seal.json')
    authenticate(CONFIG, m['config_sha256'])
    for p, h in {**m['artifact_sha256'], **m['code_sha256']}.items():
        authenticate(p, h)
    return m


def run():
    c, root = config()
    runtime = root / 'runtime'
    lock = (runtime / 'orchestrator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seal = check_seal(c, root)
    journal = runtime / 'completed_stages.json'
    done = read_json(journal)
    if not all(k in done for k in ('M1_labels', 'M2_direction', 'M3_generation', 'M4_initial')):
        raise ValueError('Earlier approved stages are incomplete')
    for record in done.values():
        authenticate(record['artifact'], record['sha256'])
    previous = runtime / 'pipeline_status_before_tiebreak_resume.json'
    if not previous.exists():
        immutable_json(previous, read_json(runtime / 'pipeline_status.json'))
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'runner': str(Path(__file__)),
             'started_utc': datetime.now(timezone.utc).isoformat(),
             'config_sha256': sha(CONFIG), 'completed_stages': list(done),
             'stage': 'M5_third_blind_pass', 'expected_records': seal['records'],
             'children': [], 'waiting_for_gpus': []}
    active = []
    python = str(Path('.venv/bin/python').absolute())

    def status(**updates):
        state.update(updates)
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_json(runtime / 'pipeline_status.json', state)

    def record(stage, description, artifact):
        entry = (f'### EXECUTE — Track 10M {stage} after recovered B reviews '
                 f'({datetime.now(timezone.utc).date()})\n\n{description}\n\n'
                 f'Artifact: {artifact}; SHA256 {sha(artifact)}. Recovery provenance: '
                 f'{RECOVERY}/endpoint_verification.json. Original review files remain unchanged.')
        commit = append_rsd_commit(entry, f'research: cycle 10 track M exp {stage} — complete resumed stage')
        done[stage] = {'commit': commit, 'artifact': str(artifact), 'sha256': sha(artifact)}
        atomic_json(journal, done)
        status(completed_stages=list(done))

    def gpu_info():
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used',
                                       '--format=csv,noheader,nounits'], text=True)
        return {int(a): (b.strip(), int(d)) for a, b, d in (line.split(',') for line in raw.splitlines())}

    def cpu(script, *args):
        check_seal(c, root)
        with (runtime / f'resumed_{Path(script).stem}.log').open('a') as log:
            subprocess.run([python, '-u', f'scripts/{script}', '--config', str(CONFIG), *args],
                           stdout=log, stderr=subprocess.STDOUT, check=True,
                           timeout=3600, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})

    try:
        status()
        if 'M5_review' not in done:
            audit_recovery()
            if verify_packet(c, root) != seal['records']:
                raise ValueError('Sealed disagreement count changed')
            wait_start = time.monotonic()
            for w, gpus in enumerate(c['runtime']['qwen_gpu_groups']):
                if 0 in gpus:
                    raise ValueError('GPU 0 is excluded')
                while True:
                    for child, name in active:
                        if child.poll() not in (None, 0):
                            raise RuntimeError(f'{name} failed with exit {child.returncode}')
                    devices = gpu_info()
                    if all(devices[g][1] <= c['runtime']['max_initial_gpu_used_mib'] for g in gpus):
                        break
                    status(waiting_for_gpus=gpus)
                    if time.monotonic() - wait_start > c['runtime']['max_resource_wait_seconds']:
                        raise TimeoutError('Bounded GPU resource wait exhausted')
                    time.sleep(15)
                check_seal(c, root)
                name = f'review_tiebreak_{w}'
                cmd = [python, '-u', 'scripts/judge_selective_outputs.py', '--config', str(CONFIG),
                       '--task', 'outputs', '--judge', 'primary',
                       '--input-jsonl', str(root / f'audits/tiebreak_input_{w}.jsonl'),
                       '--output-jsonl', str(root / f'judgments/{name}.jsonl'),
                       '--manifest', str(root / f'judgments/{name}_manifest.json'),
                       '--resume', '--retries', '2']
                env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'HF_HUB_OFFLINE': '1',
                       'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                       'OMP_NUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ','.join(devices[g][0] for g in gpus)}
                with (runtime / f'{name}.log').open('a') as log:
                    child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                             env=env, start_new_session=True)
                active.append((child, name))
                status(children=[{'pid': p.pid, 'name': n} for p, n in active], waiting_for_gpus=[])
            started = time.monotonic()
            while True:
                for child, name in active:
                    if child.poll() not in (None, 0):
                        raise RuntimeError(f'{name} failed with exit {child.returncode}; see runtime/{name}.log')
                if all(p.poll() == 0 for p, _ in active):
                    break
                if time.monotonic() - started > 14 * 24 * 3600:
                    raise TimeoutError('Inherited 14-day third-pass stage limit exceeded')
                status(children=[{'pid': p.pid, 'name': n, 'exit_code': p.poll()} for p, n in active])
                time.sleep(10)
            active = []
            check_seal(c, root)
            for w in range(2):
                require_complete(root / f'judgments/review_tiebreak_{w}_manifest.json',
                                 root / f'judgments/review_tiebreak_{w}.jsonl',
                                 root / f'audits/tiebreak_input_{w}.jsonl')
            status(stage='M5_resolve', children=[])
            with use_recovered_b(c, root):
                adjudicator.resolve(CONFIG)
            record('M5_review', f'Completed all {seal["records"]} third blind Qwen judgments '
                   'and the full symmetric 21,288-record resolution. All final labels are complete '
                   'A judgments on endpoint agreement or complete third-pass judgments on disagreement; '
                   'B endpoint-only rows never supply a final label. No human row judgments were used.',
                   root / 'audits/resolve_manifest.json')
        if 'M6_final' not in done:
            status(stage='M6_final', children=[])
            cpu('analyze_selective_cycle10m_supervision.py', '--require-final-adjudication')
            cpu('guard_selective_cycle10m_supervision.py', '--phase', 'final')
            s = read_json(root / 'analyses/final.json')
            record('M6_final', f'Final uniformly adjudicated SER-minus-correctness CAG gain: '
                   f'{s["primary"]["gain_pp"]:+.4f} pp; paired 95% CI '
                   f'{s["primary"]["paired_bootstrap_95ci_pp"]}; exact McNemar '
                   f'p={s["primary"]["mcnemar_exact_two_sided_p"]:.6g}. '
                   f'Decision: {s["verdict"]}. Independent final guard passed. '
                   'The original prospective prediction was +1 to +3 pp; claims remain limited '
                   'to the fixed operator on this previously observed cohort. Execution is complete '
                   'and awaits interpretation review; Cycle 19 is unchanged.', root / 'analyses/final.json')
        status(status='COMPLETE', stage='AWAITING_INTERPRETATION_REVIEW', children=[])
    except BaseException as exc:
        for child, _ in active:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for child, _ in active:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status(status='STOPPED', error=f'{type(exc).__name__}: {exc}', children=[])
        append_rsd_commit(
            f'### EXECUTE — Track 10M resumed adjudication stop\n\n'
            f'{type(exc).__name__}: {exc}. Evidence: {runtime}/pipeline_status.json. '
            'Original and recovered artifacts are preserved; only this runner\'s children were stopped.',
            'research: cycle 10 track M execute stop — preserve resumed adjudication failure')
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'run': run}[args.stage]()
