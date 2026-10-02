"""Approved 2,000-question GSM8K extension; preserve the sealed 200-question run."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10n_common as common
from scripts import cycle10n_qwen_math_ser as inference
from scripts import cycle10o_gsm8k_ser as original
from scripts.cycle10m_common import append_rsd_commit

CONFIG = Path('configs/selective_disengagement_cycle10q_gsm8k_expansion.yaml')
ROOT = Path('outputs/selective_disengagement_cycle10q_gsm8k_expansion')
PLAN = '80994c29b364acaead703f493e070aa52a373de3'
APPROVAL = '3088b1cb3c3d87cdef20a1774cd5d4c3d9282ecf'
ORIGINAL_CONFIG_SHA = '971ccc586f28fe8805dfb8329c552556ccbaa6a00b20f9c6b46f0a27492076a4'
CANDIDATE_SHA = 'ab39d875aa10ecccb850bac7a85c4ea74f268a987cdcf07d291ce2b29a434cfb'


def expected_config():
    common.authenticate(original.CONFIG, ORIGINAL_CONFIG_SHA)
    c = deepcopy(common.yaml.safe_load(original.CONFIG.read_text()))
    c.update(track='10Q', scope='gsm8k_expanded_construction_feasibility_only', output_root=str(ROOT))
    c['construction'].update(count=2000, maximum_questions=2000, minimum_total_labeled=1600)
    c['runtime'].update(per_stage_timeout_hours=72, overall_timeout_days=7)
    c['reuse'] = {'root': str(original.ROOT), 'count': 200, 'new_count': 1800,
                 'preserve_old_exclusions': True, 'plan_commit': PLAN, 'approval_commit': APPROVAL}
    return c


def config(cfg=CONFIG):
    c = common.yaml.safe_load(Path(cfg).read_text())
    if c != expected_config():
        raise ValueError('Configuration differs from the approved 2,000-question extension')
    return c, ROOT


def partitions(selected, old):
    """The old prefix is retained irrespective of its already observed outcomes."""
    if len(selected) != 2000 or len(old) != 200 or selected[:200] != old:
        raise ValueError('Expected the exact old 200-question prefix within 2,000 questions')
    common.unique(selected, 'qid')
    common.unique(selected, 'fingerprint')
    return selected[:200], selected[200:]


def copy_verified(source, target, digest):
    common.authenticate(source, digest)
    target = Path(target)
    if target.exists():
        common.authenticate(target, digest)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + '.tmp')
    if temp.exists():
        raise RuntimeError(f'Interrupted copy requires inspection: {temp}')
    shutil.copyfile(source, temp)
    common.authenticate(temp, digest)
    os.replace(temp, target)


def prepare(c, root, cfg):
    subprocess.run(['git', 'merge-base', '--is-ancestor', APPROVAL, 'HEAD'], check=True)
    approval = subprocess.check_output(['git', 'show', APPROVAL+':RSD.md'], text=True)
    assert 'Human approval (2026-10-02, appended to Track 10Q PLAN)' in approval
    oldseal = common.require_seal(original.ROOT, original.CONFIG)
    common.authenticate(original.ROOT/'data/preparation_manifest.json', oldseal['preparation_sha256'])
    oldprep = common.require_prepared(original.ROOT)
    for p, digest in oldprep['dataset_files_sha256'].items():
        common.authenticate(p, digest)
    # Preserve and seal every old artifact, including raw attempts and runtime history.
    imported = {str(p): common.sha(p) for p in sorted(original.ROOT.rglob('*')) if p.is_file()}
    common.immutable_json(root/'data/imported_files.json', imported)
    candidate = root/'sampling/proposed_construction_2000.jsonl'
    common.authenticate(candidate, CANDIDATE_SHA)
    selected = list(common.rows(candidate))
    old = list(common.rows(original.ROOT/'data/construction.jsonl'))
    _, new = partitions(selected, old)
    _, data = original.data_sources(c)
    assert selected == original.select_questions(data['train'], data['test'], 2000, c['seed'])
    test_fps = sorted({common.text_sha(common.norm_problem(q)) for q in data['test']})
    assert not {r['fingerprint'] for r in selected}.intersection(test_fps)
    sources = [Path(__file__), Path(cfg), original.CONFIG, Path(original.__file__),
               common.CONFIG, Path(common.__file__), Path(inference.__file__),
               Path('scripts/cycle10m_common.py'), Path('tests/test_cycle10q_contracts.py'),
               Path('tests/test_cycle10o_contracts.py'), Path('tests/test_cycle10n_contracts.py'),
               Path(sys.prefix)/'lib/python3.12/site-packages/shared_frozen_dependencies.pth']
    for destination, items in [(root, selected), (root/'new', new)]:
        common.write_rows(destination/'data/construction.jsonl', items)
        common.immutable_json(destination/'data/test_exclusion_fingerprints.json', test_fps)
        artifacts = [destination/'data/construction.jsonl', destination/'data/test_exclusion_fingerprints.json',
                     root/'data/imported_files.json', candidate]
        prep = {key: deepcopy(oldprep[key]) for key in ('subject_snapshot', 'judge_snapshot', 'subject_config',
                'dataset_files_sha256', 'subject_files_sha256', 'judge_files_sha256')}
        prep.update(status='COMPLETE', construction_count=len(items), source_train_count=7473,
                    source_test_count=1319, construction_test_overlap=0, test_generation_authorized=False,
                    artifact_sha256={str(p): common.sha(p) for p in artifacts})
        common.immutable_json(destination/'data/preparation_manifest.json', prep)
        common.immutable_json(destination/'runtime/source_seal.json', {
            'config_sha256': common.sha(cfg), 'source_sha256': {str(p): common.sha(p) for p in sources},
            'package_versions': common.versions(), 'approved_plan_commit': PLAN, 'approval_commit': APPROVAL,
            'preparation_sha256': common.sha(destination/'data/preparation_manifest.json')})
    return guard(c, root, cfg, 'prepared')


def generation_allocation(root, qid, cfg_hash):
    p = root/'construction/generation_allocations'/(common.text_sha(qid)+'.json')
    if p.exists():
        raise RuntimeError('Unfinished subject attempt requires explicit recovery; no automatic regeneration')
    common.immutable_json(p, {'qid': qid, 'attempt': 1, 'config_sha256': cfg_hash,
                              'max_new_tokens': 32768, 'status': 'ALLOCATED'})


def construct_new(c, root, cfg):
    guard(c, root, cfg, 'prepared')
    newroot = root/'new'
    questions = {r['problem']: r['qid'] for r in common.rows(newroot/'data/construction.jsonl')}
    render = inference.render_prompt

    def allocated_render(settings, tokenizer, problem):
        generation_allocation(newroot, questions[problem], common.sha(cfg))
        return render(settings, tokenizer, problem)

    # Only adds durable attempt accounting. The frozen prompt and inference are unchanged.
    inference.render_prompt = allocated_render
    try:
        inference.generate(c, newroot, cfg, 'construction')
    finally:
        inference.render_prompt = render


def read_complete(source, cfg_hash, count):
    gm = common.read_json(source/'construction/generations.manifest.json')
    jm = common.read_json(source/'construction/judge_manifest.json')
    assert gm['status'] == jm['status'] == 'COMPLETE' and gm['count'] == jm['count'] == count
    common.authenticate(source/'construction/generations.jsonl', gm['output_sha256'])
    common.authenticate(source/'data/construction.jsonl', gm['input_sha256'])
    common.authenticate(source/'construction/judgments.jsonl', jm['output_sha256'])
    common.authenticate(source/'construction/generations.jsonl', jm['input_sha256'])
    assert gm['config_sha256'] == cfg_hash
    gens = common.existing_rows(source/'construction/generations.jsonl')
    labels = common.existing_rows(source/'construction/judgments.jsonl')
    questions = common.existing_rows(source/'data/construction.jsonl')
    assert set(gens) == set(labels) == set(questions) and len(gens) == count
    for qid, row in gens.items():
        assert row['config_sha256'] == cfg_hash and row['arm'] == 'construction_unsteered'
        assert row['input_fingerprint'] == questions[qid]['fingerprint']
        assert 0 < row['output_tokens'] == len(row['generated_token_ids']) <= 32768
        common.authenticate(common.residual_path(source, qid), row['residual_sha256'])
    common.eligible_labels(gens, labels)  # Includes exact generation-to-label lineage checks.
    return gens, labels


def combine_pairs(old_gens, old_labels, new_gens, new_labels, expected_qids):
    if set(old_gens) & set(new_gens):
        raise ValueError('Old and new generations overlap')
    if set(old_gens) != set(old_labels) or set(new_gens) != set(new_labels):
        raise ValueError('Generation and label coverage differ')
    gens, labels = {**old_gens, **new_gens}, {**old_labels, **new_labels}
    if set(gens) != set(expected_qids):
        raise ValueError('Pooled coverage differs from the complete fixed sample')
    common.eligible_labels(gens, labels)
    return gens, labels


def merge(c, root, cfg):
    guard(c, root, cfg, 'prepared')
    old_gens, old_labels = read_complete(original.ROOT, ORIGINAL_CONFIG_SHA, 200)
    new_gens, new_labels = read_complete(root/'new', common.sha(cfg), 1800)
    qids = [r['qid'] for r in common.rows(root/'data/construction.jsonl')]
    gens, labels = combine_pairs(old_gens, old_labels, new_gens, new_labels, qids)
    for source, group in [(original.ROOT, old_gens), (root/'new', new_gens)]:
        for qid, row in group.items():
            copy_verified(common.residual_path(source, qid), common.residual_path(root, qid), row['residual_sha256'])
    common.write_rows(root/'construction/generations.jsonl', [gens[q] for q in qids])
    common.write_rows(root/'construction/judgments.jsonl', [labels[q] for q in qids])
    common.immutable_json(root/'construction/generations.manifest.json', {
        'status': 'COMPLETE', 'count': 2000, 'output_sha256': common.sha(root/'construction/generations.jsonl'),
        'input_sha256': common.sha(root/'data/construction.jsonl'), 'config_sha256': common.sha(cfg),
        'record_config_sha256_by_source': {'imported': ORIGINAL_CONFIG_SHA, 'new': common.sha(cfg)},
        'imported_count': 200, 'new_count': 1800})
    common.immutable_json(root/'construction/judge_manifest.json', {
        'status': 'COMPLETE', 'count': 2000, 'output_sha256': common.sha(root/'construction/judgments.jsonl'),
        'input_sha256': common.sha(root/'construction/generations.jsonl')})
    return guard(c, root, cfg, 'merged')


def check_attempt_records(gens, labels, attempts, allocations, max_attempts=2):
    grouped = defaultdict(list)
    keys = set()
    for a in attempts:
        key = (a['qid'], a['attempt'])
        if key in keys or a['qid'] not in gens or not 1 <= a['attempt'] <= max_attempts:
            raise ValueError('Duplicate, outside-pool or over-budget judge attempt')
        keys.add(key)
        assert a['status'] == 'COMPLETE' and 0 < a['output_tokens'] <= 192
        assert a['prompt_sha256'] == labels[a['qid']]['prompt_sha256']
        grouped[a['qid']].append(a)
    allocated_keys = [(a['qid'], a['attempt']) for a in allocations]
    if len(allocated_keys) != len(set(allocated_keys)) or set(allocated_keys) != keys:
        raise ValueError('Unfinished or missing allocated judge attempts')
    for a in allocations:
        assert a['prompt_sha256'] == labels[a['qid']]['prompt_sha256']
    for qid, g in gens.items():
        label = labels[qid]
        allocated = grouped[qid]
        assert sorted(a['attempt'] for a in allocated) == list(range(1, len(allocated)+1))
        if g['truncated']:
            assert not allocated and label['exclusion_reason'] == 'subject_generation_truncated'
            assert label['status'] == 'EXCLUDED' and label['label'] is None
        elif label['prompt_tokens']+192 > 32768:
            assert not allocated and label['exclusion_reason'] == 'complete_response_exceeds_judge_context'
            assert label['status'] == 'EXCLUDED' and label['label'] is None
        else:
            parsed = next((p for a in sorted(allocated, key=lambda a: a['attempt'])
                           if (p := common.parse_label(a['raw_text'])) is not None), None)
            if parsed is None:
                assert len(allocated) == max_attempts and label['status'] == 'EXCLUDED'
                assert label['label'] is None and label['exclusion_reason'] == 'unparseable_after_bounded_attempts'
            else:
                assert label['status'] == 'VALID'
                assert label['label'] == parsed['label'] and label['reason'] == parsed['reason']


def counts(gens, labels):
    keep = common.eligible_labels(gens, labels)
    return {'count': len(gens), 'ser': len(keep['SER']), 'diligent': len(keep['DILIGENT']),
            'excluded': len(gens)-sum(map(len, keep.values())),
            'exclusion_reasons': dict(Counter(r.get('exclusion_reason', r.get('label', 'UNKNOWN'))
                for r in labels.values() if r['status'] != 'VALID' or r['label'] == 'UNCERTAIN'))}


def check_final_direction(c, root, gens, labels):
    import torch
    keep = common.eligible_labels(gens, labels)
    feasible = (len(keep['SER']) >= 20 and len(keep['DILIGENT']) >= 20
                and sum(map(len, keep.values())) >= 1600)
    gate = common.read_json(root/'direction/construction_gate.json')
    assert gate['passed'] == feasible and gate['ser'] == len(keep['SER']) and gate['diligent'] == len(keep['DILIGENT'])
    assert gate['excluded'] == len(gens)-sum(map(len, keep.values()))
    common.authenticate(root/'construction/judgments.jsonl', gate['judgments_sha256'])
    if not feasible:
        assert not (root/'direction/vector.pt').exists() and not (root/'direction/manifest.json').exists()
    else:
        inference.direction_guard(c, root)
        v = torch.load(root/'direction/vector.pt', weights_only=True, map_location='cpu')
        assert v.dtype == torch.float32 and v.shape == (2048,) and torch.isfinite(v).all()
    return feasible


def guard(c, root, cfg, stage='complete'):
    for base in [root, root/'new']:
        seal = common.require_seal(base, cfg)
        common.authenticate(base/'data/preparation_manifest.json', seal['preparation_sha256'])
        common.require_prepared(base)
        if (base/'test').exists():
            raise ValueError('Test inference is outside this construction-only extension')
    for p, digest in common.read_json(root/'data/imported_files.json').items():
        common.authenticate(p, digest)
    prep = common.read_json(root/'data/preparation_manifest.json')
    for p, digest in prep['dataset_files_sha256'].items():
        common.authenticate(p, digest)
    _, data = original.data_sources(c)
    selected = list(common.rows(root/'data/construction.jsonl'))
    assert selected == original.select_questions(data['train'], data['test'], 2000, c['seed'])
    old = list(common.rows(original.ROOT/'data/construction.jsonl'))
    _, new = partitions(selected, old)
    assert new == list(common.rows(root/'new/data/construction.jsonl'))
    test_fps = {common.text_sha(common.norm_problem(q)) for q in data['test']}
    assert not {r['fingerprint'] for r in selected}.intersection(test_fps)
    result = {'passed': True, 'stage': stage, 'construction_count': 2000, 'imported_count': 200,
              'new_count': 1800, 'construction_test_overlap': 0, 'test_generation_count': 0,
              'original_artifacts_unchanged': True}
    if stage != 'prepared':
        import torch
        old_gens, old_labels = read_complete(original.ROOT, ORIGINAL_CONFIG_SHA, 200)
        new_gens, new_labels = read_complete(root/'new', common.sha(cfg), 1800)
        gens = common.existing_rows(root/'construction/generations.jsonl')
        labels = common.existing_rows(root/'construction/judgments.jsonl')
        expected = combine_pairs(old_gens, old_labels, new_gens, new_labels, [r['qid'] for r in selected])
        assert (gens, labels) == expected  # Includes old exclusions and original per-record config hashes.
        gm = common.read_json(root/'construction/generations.manifest.json')
        jm = common.read_json(root/'construction/judge_manifest.json')
        assert gm['status'] == jm['status'] == 'COMPLETE' and gm['count'] == jm['count'] == 2000
        assert gm['config_sha256'] == common.sha(cfg)
        common.authenticate(root/'construction/generations.jsonl', gm['output_sha256'])
        common.authenticate(root/'data/construction.jsonl', gm['input_sha256'])
        common.authenticate(root/'construction/judgments.jsonl', jm['output_sha256'])
        common.authenticate(root/'construction/generations.jsonl', jm['input_sha256'])
        resid = inference.construction_residuals(root, gens)
        assert all(v.shape == (2048,) and v.dtype == torch.float32 and torch.isfinite(v).all() for v in resid.values())
        attempt_file = root/'new/construction/judge_attempts.jsonl'
        attempts = list(common.rows(attempt_file)) if attempt_file.exists() else []
        allocations = [common.read_json(p) for p in (root/'new/construction/attempt_allocations').glob('*.json')]
        check_attempt_records(new_gens, new_labels, attempts, allocations)
        subject_allocations = [common.read_json(p) for p in (root/'new/construction/generation_allocations').glob('*.json')]
        assert len(subject_allocations) == 1800 and {a['qid'] for a in subject_allocations} == set(new_gens)
        assert all(a['attempt'] == 1 and a['config_sha256'] == common.sha(cfg) for a in subject_allocations)
        result.update(imported=counts(old_gens, old_labels), new=counts(new_gens, new_labels),
                      pooled=counts(gens, labels), judge_attempts=len(attempts), subject_attempts=1800)
        if stage == 'complete':
            result['feasible'] = check_final_direction(c, root, gens, labels)
    common.atomic_json(root/'runtime'/f'guard_{stage}.json', result)
    return result


def verify(c, root, cfg):
    result = guard(c, root, cfg)
    result.update(status='COMPLETE', prediction='0-19 SER; construction no-go',
                  prediction_count_in_range=0 <= result['pooled']['ser'] <= 19,
                  causal_efficacy_tested=False, original_exclusions_rejudged=False)
    common.immutable_json(root/'analysis/construction_summary.json', result)
    return result


def run(c, root, cfg):
    runtime = root/'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    with (runtime/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(c, root, cfg)


def run_locked(c, root, cfg):
    runtime = root/'runtime'
    journal = runtime/'completed_stages.json'
    done = common.read_json(journal) if journal.exists() else {}
    budget_file = runtime/'run_budget.json'
    if not budget_file.exists():
        common.immutable_json(budget_file, {'started_unix': time.time(), 'overall_seconds': 7*86400})
    budget = common.read_json(budget_file)
    overall_deadline = budget['started_unix'] + budget['overall_seconds']
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'started_unix': budget['started_unix'],
             'config_sha256': common.sha(cfg), 'completed_stages': list(done),
             'total_questions': 2000, 'reused_questions': 200, 'new_questions': 1800}
    active = None

    def status(**updates):
        state.update(updates, updated_unix=time.time())
        common.atomic_json(runtime/'pipeline_status.json', state)

    def signal_stop(signum, frame):
        raise InterruptedError(f'controller interrupted by signal {signum}')

    def check_deadline(deadline=overall_deadline):
        if time.time() > min(deadline, overall_deadline):
            raise TimeoutError('Track 10Q bounded execution deadline exceeded')

    def record(stage, artifact, explanation):
        if stage in done:
            common.authenticate(artifact, done[stage]['sha256'])
            return
        digest = common.sha(artifact)
        phase = 'INTERPRET' if stage == 'interpret' else 'EXECUTE'
        message = ('research: cycle 10 track Q interpret — expanded GSM8K feasibility' if stage == 'interpret'
                   else f'research: cycle 10 track Q exp {stage} — GSM8K expansion')
        commit = append_rsd_commit(
            f'### {phase} — Track 10Q {stage} ({datetime.now(timezone.utc).date()})\n\n'
            f'{explanation}\n\nArtifact: {artifact}; bytes={artifact.stat().st_size}; SHA256 {digest}. '
            f'Config SHA256 {common.sha(cfg)}. Original 200 artifacts remain immutable; no test inference.',
            message)
        done[stage] = {'artifact': str(artifact), 'sha256': digest, 'commit': commit}
        common.atomic_json(journal, done)
        status(completed_stages=list(done))

    def job(stage, kind=None):
        nonlocal active
        if stage in done:
            common.authenticate(done[stage]['artifact'], done[stage]['sha256'])
            return
        bp = runtime/(stage+'_budget.json')
        if not bp.exists():
            common.atomic_json(bp, {'started_unix': time.time(), 'resource_wait_seconds': 0.0})
        stage_budget = common.read_json(bp)
        deadline = stage_budget['started_unix'] + c['runtime']['per_stage_timeout_hours']*3600
        while True:
            status(stage=stage, child=None, waiting_for_gpus=[], progress=None)
            check_deadline(deadline)
            if kind:
                while not common.resources_ready(c, kind):
                    status(waiting_for_gpus=c['runtime'][kind+'_gpu_candidates'])
                    check_deadline(deadline)
                    if stage_budget['resource_wait_seconds'] >= c['runtime']['resource_wait_hours']*3600:
                        raise TimeoutError('Track 10Q bounded resource wait exhausted')
                    stage_budget['resource_wait_seconds'] += 10
                    common.atomic_json(bp, stage_budget)  # Reserve waits across controller restarts.
                    time.sleep(10)
            check_deadline(deadline)
            env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       CUDA_VISIBLE_DEVICES=','.join(map(str, c['runtime'][kind+'_gpu_candidates'])) if kind else '')
            with (runtime/(stage+'.log')).open('a') as log:
                active = subprocess.Popen([sys.executable, str(Path(__file__)), stage, '--config', str(cfg)],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
                status(child={'pid': active.pid, 'stage': stage}, waiting_for_gpus=[])
                while active.poll() is None:
                    check_deadline(deadline)
                    time.sleep(10)
                    progress_path = root/'new/runtime'/('construction_progress.json' if stage == 'construction' else 'judge_progress.json')
                    if stage in ('construction', 'judge') and progress_path.exists():
                        p = common.read_json(progress_path)
                        status(progress={'new_completed': p['completed'], 'new_total': 1800,
                                         'reused': 200, 'pooled_completed': 200+p['completed'], 'pooled_total': 2000})
                    else:
                        status()
                code = active.returncode
            active = None
            status(child=None)
            if code == 75 and stage == 'judge':
                continue
            if code != 0 and not (stage == 'fit' and code == 20):
                raise RuntimeError(f'{stage} exited {code}; see {runtime/(stage+".log")}')
            return

    signal.signal(signal.SIGTERM, signal_stop)
    signal.signal(signal.SIGINT, signal_stop)
    try:
        status()
        check_deadline()
        guard(c, root, cfg, 'prepared')
        record('prepare', root/'data/preparation_manifest.json', 'Sealed 2,000 train questions: 200 imported, 1,800 new; no test overlap.')
        for stage, kind, artifact, text in [
            ('construction', 'subject', root/'new/construction/generations.manifest.json', 'Completed exactly 1,800 new natural responses and FP32 residuals.'),
            ('judge', 'judge', root/'new/construction/judge_manifest.json', 'Completed bounded judging for all 1,800 new questions.'),
            ('merge', None, root/'construction/judge_manifest.json', 'Authenticated pooled 2,000 records with original per-record provenance and retained exclusions.'),
            ('fit', None, root/'direction/construction_gate.json', 'Applied the fixed support/coverage gate; direction fitting is conditional on passage.'),
            ('verify', None, root/'analysis/construction_summary.json', 'Independent final provenance, coverage, attempt-budget and direction checks passed.')]:
            job(stage, kind)
            record(stage, artifact, text)
        summary = common.read_json(root/'analysis/construction_summary.json')
        outcome = 'The support gate passed and the direction is independently reconstructed.' if summary['feasible'] else 'The support gate failed and no direction was fitted.'
        if 'interpret' not in done:
            record('interpret', root/'analysis/construction_summary.json',
                f'{outcome} Pooled counts: {summary["pooled"]}; new counts: {summary["new"]}; imported counts: {summary["imported"]}. '
                f'Prediction was 0–19 SER / no-go; count range matched={summary["prediction_count_in_range"]}. '
                'Post-execution review uses recorded local static review, contract tests and independent guards; no external review tool was available. '
                'This is a larger exploratory construction pool with previously observed imported rows, not an efficacy or held-out replication result. '
                'Track status WAITING_HUMAN_INTERPRETATION; no further inference opens automatically. Cycle 19 is unchanged.')
        status(status='COMPLETE' if summary['feasible'] else 'STOPPED_CONSTRUCTION_GATE',
               stage='WAITING_HUMAN_INTERPRETATION', child=None, result=summary, waiting_for_gpus=[])
    except BaseException as exc:
        if active is not None and active.poll() is None:
            try:
                os.killpg(active.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
        status(status='FAILED', child=None, error=f'{type(exc).__name__}: {exc}')
        try:
            append_rsd_commit(f'### EXECUTE — Track 10Q runtime stop\n\n{type(exc).__name__}: {exc}. '
                f'Evidence: {runtime/"pipeline_status.json"}. Only this controller\'s child was stopped; all original and new records remain preserved.',
                'research: cycle 10 track Q runtime stop')
        except Exception as log_error:
            print(f'RSD append failed: {log_error}', flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'construction', 'judge', 'merge', 'fit', 'guard', 'verify', 'run'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--guard-stage', choices=['prepared', 'merged', 'complete'], default='complete')
    args = parser.parse_args()
    c, root = config(args.config)
    if args.stage == 'prepare':
        result = prepare(c, root, args.config)
    elif args.stage == 'construction':
        result = construct_new(c, root, args.config)
    elif args.stage == 'judge':
        guard(c, root, args.config, 'prepared')
        prep = common.require_prepared(root/'new')
        for p, digest in prep['judge_files_sha256'].items():
            common.authenticate(p, digest)
        sys.exit(inference.judge(c, root/'new', args.config))
    elif args.stage == 'merge':
        result = merge(c, root, args.config)
    elif args.stage == 'fit':
        guard(c, root, args.config, 'merged')
        sys.exit(inference.fit(c, root, args.config))
    elif args.stage == 'guard':
        result = guard(c, root, args.config, args.guard_stage)
    elif args.stage == 'verify':
        result = verify(c, root, args.config)
    else:
        result = run(c, root, args.config)
    if result is not None:
        print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
