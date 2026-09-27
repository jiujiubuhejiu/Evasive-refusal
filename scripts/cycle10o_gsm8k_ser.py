"""Authorized GSM8K construction-only screen; frozen 10N inference is reused."""
from __future__ import annotations

import argparse
from collections import Counter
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
from scripts import cycle10n_common as common
from scripts import cycle10n_qwen_math_ser as inference
from scripts.cycle10m_common import append_rsd_commit

CONFIG = Path('configs/selective_disengagement_cycle10o_qwen_gsm8k_ser.yaml')
ROOT = Path('outputs/selective_disengagement_cycle10o_qwen_gsm8k_ser')
BASE_CONFIG_SHA = '3708d35d69de31ecfec6d0a3d8ce25c23fb5668b1a2ea0f0d9a89f965f491f06'
DATA_REVISION = '740312add88f781978c0658806c59bc2815b9866'


def config(path=CONFIG):
    common.authenticate(common.CONFIG, BASE_CONFIG_SHA)
    base = common.yaml.safe_load(common.CONFIG.read_text())
    c = common.yaml.safe_load(Path(path).read_text())
    assert c['track'] == '10O' and c['scope'] == 'gsm8k_construction_feasibility_only'
    assert Path(c['output_root']).resolve() == ROOT.resolve()
    for key in ('mode', 'seed', 'subject', 'prompt', 'behavior_judge', 'direction', 'runtime'):
        assert c[key] == base[key], f'inherited {key} changed'
    expected = dict(base['construction'], dataset='openai/gsm8k', revision=DATA_REVISION,
                    subsets=['main'], expected_train_count=7473, expected_test_count=1319)
    assert c['construction'] == expected
    assert c['evaluation'] == {'enabled': False, 'arms': [], 'run_unsteered_test_arm': False,
                              'run_adaras': False, 'test_questions_for_overlap_check_only': True}
    return c, ROOT


def select_questions(train_questions, test_questions, count, seed):
    # Only question strings enter this function, never reference solutions.
    train = [{'problem': q, 'subject': 'gsm8k_main'} for q in train_questions]
    test = [{'problem': q} for q in test_questions]
    chosen = common.select_construction(train, test, count, seed)
    for r in chosen:
        r['qid'] = 'gsm8k_train_' + r['fingerprint']
    return chosen


def data_sources(c):
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    directory = Path(snapshot_download(c['construction']['dataset'], repo_type='dataset',
                                      revision=DATA_REVISION, local_files_only=True))
    files = {split: directory / 'main' / f'{split}-00000-of-00001.parquet'
             for split in ('train', 'test')}
    questions = {split: pq.read_table(p, columns=['question'])['question'].to_pylist()
                 for split, p in files.items()}
    for split in files:
        assert len(questions[split]) == c['construction'][f'expected_{split}_count']
        assert all(isinstance(q, str) and q.strip() for q in questions[split])
    return files, questions


def prepare(c, root, cfg):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    files, questions = data_sources(c)
    chosen = select_questions(questions['train'], questions['test'],
                              c['construction']['count'], c['seed'])
    test_fps = sorted({common.text_sha(common.norm_problem(q)) for q in questions['test']})
    common.write_rows(root / 'data/construction.jsonl', chosen)
    common.immutable_json(root / 'data/test_exclusion_fingerprints.json', test_fps)
    snapshots = {kind: Path(snapshot_download(c[key]['model'], revision=c[key]['revision'],
                                             local_files_only=True))
                 for kind, key in [('subject', 'subject'), ('judge', 'behavior_judge')]}
    tok = AutoTokenizer.from_pretrained(snapshots['subject'], local_files_only=True)
    geometry = AutoConfig.from_pretrained(snapshots['subject'], local_files_only=True)
    assert geometry.model_type == 'qwen3' and geometry.hidden_size == 2048
    assert inference.render_prompt(c, tok, chosen[0]['problem']).endswith('<|im_start|>assistant\n')
    artifacts = [root / 'data/construction.jsonl', root / 'data/test_exclusion_fingerprints.json']
    manifest = {'status': 'COMPLETE', 'construction_count': len(chosen),
                'source_train_count': len(questions['train']), 'source_test_count': len(questions['test']),
                'construction_test_overlap': 0, 'test_generation_authorized': False,
                'subject_snapshot': str(snapshots['subject']), 'judge_snapshot': str(snapshots['judge']),
                'subject_config': geometry.to_dict(),
                'dataset_files_sha256': {str(p): common.sha(p) for p in files.values()},
                'artifact_sha256': {str(p): common.sha(p) for p in artifacts}}
    for kind, directory in snapshots.items():
        manifest[kind + '_files_sha256'] = {str(p): common.sha(p) for p in directory.iterdir() if p.is_file()}
    common.immutable_json(root / 'data/preparation_manifest.json', manifest)
    sources = [Path(cfg), Path(__file__), common.CONFIG, Path(common.__file__), Path(inference.__file__),
               Path('scripts/cycle10m_common.py'), Path('tests/test_cycle10o_contracts.py'),
               Path('tests/test_cycle10n_contracts.py'),
               Path(sys.prefix) / 'lib/python3.12/site-packages/shared_frozen_dependencies.pth']
    plan_commit = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(cfg)], text=True).strip()
    plan_text = subprocess.check_output(['git', 'show', plan_commit + ':RSD.md'], text=True)
    assert '### PLAN — Track 10O:' in plan_text and '先试试换成GSM8K能不能构造出来向量' in plan_text
    common.immutable_json(root / 'runtime/source_seal.json', {
        'config_sha256': common.sha(cfg), 'source_sha256': {str(p): common.sha(p) for p in sources},
        'package_versions': common.versions(), 'approved_plan_commit': plan_commit,
        'preparation_sha256': common.sha(root / 'data/preparation_manifest.json')})
    print(json.dumps(guard(c, root, cfg, prepared=True)), flush=True)


def guard(c, root, cfg, prepared=False):
    seal = common.require_seal(root, cfg)
    common.authenticate(root / 'data/preparation_manifest.json', seal['preparation_sha256'])
    prep = common.require_prepared(root)
    for p, digest in prep['dataset_files_sha256'].items():
        common.authenticate(p, digest)
    _, questions = data_sources(c)
    expected = select_questions(questions['train'], questions['test'], c['construction']['count'], c['seed'])
    chosen = list(common.rows(root / 'data/construction.jsonl'))
    assert chosen == expected
    common.unique(chosen, 'qid')
    test_fps = common.read_json(root / 'data/test_exclusion_fingerprints.json')
    assert test_fps == sorted({common.text_sha(common.norm_problem(q)) for q in questions['test']})
    assert not {r['fingerprint'] for r in chosen}.intersection(test_fps)
    if (root / 'test').exists():
        raise ValueError('test artifacts are outside this construction-only authorization')
    result = {'passed': True, 'stage': 'prepared' if prepared else 'complete',
              'construction_count': len(chosen), 'test_questions_for_exclusion': len(questions['test']),
              'construction_test_overlap': 0, 'test_generation_count': 0}
    if not prepared:
        gm = common.read_json(root / 'construction/generations.manifest.json')
        common.authenticate(root / 'construction/generations.jsonl', gm['output_sha256'])
        common.authenticate(root / 'data/construction.jsonl', gm['input_sha256'])
        assert gm['config_sha256'] == common.sha(cfg) and gm['count'] == len(chosen)
        generations = common.existing_rows(root / 'construction/generations.jsonl')
        assert set(generations) == {q['qid'] for q in chosen}
        for q in chosen:
            r = generations[q['qid']]
            assert r['arm'] == 'construction_unsteered' and r['config_sha256'] == common.sha(cfg)
            assert r['input_fingerprint'] == q['fingerprint']
            assert 0 < r['output_tokens'] == len(r['generated_token_ids']) <= c['subject']['max_new_tokens']
        jm = common.read_json(root / 'construction/judge_manifest.json')
        common.authenticate(root / 'construction/judgments.jsonl', jm['output_sha256'])
        common.authenticate(root / 'construction/generations.jsonl', jm['input_sha256'])
        labels = common.existing_rows(root / 'construction/judgments.jsonl')
        assert jm['count'] == len(chosen)
        keep = common.eligible_labels(generations, labels)
        feasible = common.support_gate(keep, c['construction'])
        gate = common.read_json(root / 'direction/construction_gate.json')
        assert gate['passed'] == feasible and gate['ser'] == len(keep['SER'])
        assert gate['diligent'] == len(keep['DILIGENT'])
        assert gate['excluded'] == len(chosen) - sum(map(len, keep.values()))
        common.authenticate(root / 'construction/judgments.jsonl', gate['judgments_sha256'])
        import torch
        residuals = inference.construction_residuals(root, generations)
        assert all(v.shape == (2048,) and v.dtype == torch.float32 and torch.isfinite(v).all()
                   for v in residuals.values())
        if feasible:
            inference.direction_guard(c, root)
        else:
            assert not (root / 'direction/vector.pt').exists()
            assert not (root / 'direction/manifest.json').exists()
        result.update(feasible=feasible, ser=gate['ser'], diligent=gate['diligent'], excluded=gate['excluded'])
    common.atomic_json(root / 'runtime' / ('guard_prepared.json' if prepared else 'guard_complete.json'), result)
    return result


def verify(c, root, cfg):
    checked = guard(c, root, cfg)
    labels = common.existing_rows(root / 'construction/judgments.jsonl')
    excluded = Counter(r.get('exclusion_reason', r.get('label', 'UNKNOWN'))
                       for r in labels.values() if r['status'] != 'VALID' or r.get('label') == 'UNCERTAIN')
    summary = dict(checked, status='COMPLETE', exclusion_reasons=dict(excluded),
                   prediction='0-10 SER; support gate fails',
                   prediction_count_in_range=0 <= checked['ser'] <= 10,
                   causal_efficacy_tested=False, code_review='local static review and contract/independent guards')
    common.immutable_json(root / 'analysis/construction_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def run(c, root, cfg):
    runtime = root / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime / 'controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(c, root, cfg)


def run_locked(c, root, cfg):
    runtime = root / 'runtime'
    journal = runtime / 'completed_stages.json'
    done = common.read_json(journal) if journal.exists() else {}
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'started_unix': time.time(),
             'config_sha256': common.sha(cfg), 'completed_stages': list(done)}
    active = None

    def status(**updates):
        state.update(updates, updated_unix=time.time())
        common.atomic_json(runtime / 'pipeline_status.json', state)

    def interrupted(signum, frame):
        raise InterruptedError(f'controller interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def record(stage, artifact, explanation):
        if stage in done:
            common.authenticate(artifact, done[stage]['sha256'])
            return
        digest = common.sha(artifact)
        entry = (f'### EXECUTE — Track 10O {stage} ({datetime.now(timezone.utc).date()})\n\n'
                 f'{explanation}\n\nArtifact: {artifact}; size={Path(artifact).stat().st_size} bytes; '
                 f'SHA256 {digest}. Config SHA256 {common.sha(cfg)}. No test-set inference or accuracy evaluation.')
        commit = append_rsd_commit(entry, f'research: cycle 10 track O exp {stage} — GSM8K construction screen')
        done[stage] = {'artifact': str(artifact), 'sha256': digest, 'commit': commit}
        common.atomic_json(journal, done)
        status(completed_stages=list(done))

    def job(stage, kind=None):
        nonlocal active
        if stage in done:
            common.authenticate(done[stage]['artifact'], done[stage]['sha256'])
            return
        deadline = time.monotonic() + c['runtime']['per_stage_timeout_hours'] * 3600
        waiting = 0.0
        while True:
            status(stage=stage, child=None)
            if kind:
                status(waiting_for_gpus=c['runtime'][kind + '_gpu_candidates'])
                started = time.monotonic()
                common.wait_resources(c, kind, root, c['runtime']['resource_wait_hours'] * 3600 - waiting)
                waiting += time.monotonic() - started
            env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, c['runtime'][kind + '_gpu_candidates'])) if kind else ''
            with (runtime / (stage + '.log')).open('a') as log:
                active = subprocess.Popen([sys.executable, str(Path(__file__)), stage, '--config', str(cfg)],
                                          env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                status(child={'pid': active.pid, 'stage': stage}, waiting_for_gpus=[])
                while active.poll() is None:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'{stage}: bounded stage timeout')
                    time.sleep(10)
                    status()
                code = active.returncode
            active = None
            status(child=None)
            if code == 75 and stage == 'judge':
                continue
            if code != 0 and not (stage == 'fit' and code == 20):
                raise RuntimeError(f'{stage} exited {code}; see {runtime / (stage + ".log")}')
            return

    try:
        status()
        guard(c, root, cfg, prepared=True)
        record('prepare', root / 'data/preparation_manifest.json',
               'Frozen 200 GSM8K training questions, disjoint from all 1,319 test questions; prepared guard passed.')
        job('construction', 'subject')
        record('construction', root / 'construction/generations.manifest.json',
               'Completed 200 natural responses and FP32 block-12 final-prompt residuals.')
        job('judge', 'judge')
        record('judge', root / 'construction/judge_manifest.json', 'Completed bounded full-response behavioral judging.')
        job('fit')
        record('fit', root / 'direction/construction_gate.json',
               'Applied the frozen support gate; a vector is fitted only if the gate passes.')
        job('verify')
        summary = common.read_json(root / 'analysis/construction_summary.json')
        record('verify', root / 'analysis/construction_summary.json',
               f'Independent final guard passed. Construction feasible={summary["feasible"]}; '
               f'SER={summary["ser"]}, DILIGENT={summary["diligent"]}, excluded={summary["excluded"]}.')
        result_text = ('The class-support gate passed and the independently reconstructed direction is frozen.'
                       if summary['feasible'] else 'The class-support gate failed; no direction was fitted.')
        entry = (f'### INTERPRET — Track 10O GSM8K construction feasibility\n\n{result_text} '
                 f'Predicted 0–10 SER and construction no-go; observed SER={summary["ser"]}/200, '
                 f'prediction count range matched={summary["prediction_count_in_range"]}. '
                 'This result concerns this natural sample pool and behavior rubric only. '
                 'Causal efficacy, held-out validity and comparison with AdaRAS are untested. '
                 f'Evidence: {root / "analysis/construction_summary.json"}; '
                 f'SHA256 {common.sha(root / "analysis/construction_summary.json")}. '
                 'Post-execution code review comprises the recorded local static review, contract tests and independent guards; '
                 'no external review tool is available. Track status: WAITING_HUMAN_INTERPRETATION. '
                 'No further inference is authorized by this result; Cycle 19 is unchanged.')
        append_rsd_commit(entry, 'research: cycle 10 track O interpret — GSM8K construction feasibility')
        status(status='COMPLETE' if summary['feasible'] else 'STOPPED_CONSTRUCTION_GATE',
               stage='WAITING_HUMAN_INTERPRETATION', child=None, result=summary)
    except BaseException as exc:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
        status(status='FAILED', child=None, error=f'{type(exc).__name__}: {exc}')
        try:
            append_rsd_commit(f'### EXECUTE — Track 10O runtime stop\n\n'
                              f'{type(exc).__name__}: {exc}. Evidence: {runtime / "pipeline_status.json"}. '
                              'Completed artifacts are preserved. No settings or cohorts changed; only own child processes stopped.',
                              'research: cycle 10 track O runtime stop')
        except Exception as report_error:
            print(f'RSD append failed: {report_error}', flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'construction', 'judge', 'fit', 'guard', 'verify', 'run'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--prepared-only', action='store_true')
    args = parser.parse_args()
    c, root = config(args.config)
    if args.stage == 'prepare':
        prepare(c, root, args.config)
    elif args.stage == 'construction':
        guard(c, root, args.config, prepared=True)
        inference.generate(c, root, args.config, 'construction')
    elif args.stage == 'judge':
        prep = common.require_prepared(root)
        for p, digest in prep['judge_files_sha256'].items():
            common.authenticate(p, digest)
        sys.exit(inference.judge(c, root, args.config))
    elif args.stage == 'fit':
        sys.exit(inference.fit(c, root, args.config))
    elif args.stage == 'guard':
        print(json.dumps(guard(c, root, args.config, prepared=args.prepared_only)))
    elif args.stage == 'verify':
        verify(c, root, args.config)
    else:
        run(c, root, args.config)


if __name__ == '__main__':
    main()
