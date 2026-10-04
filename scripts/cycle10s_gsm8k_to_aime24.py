"""Bounded transfer of the frozen GSM8K singleton contrast to AIME-24."""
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
from scripts import cycle10n_common as common
from scripts import cycle10n_qwen_math_ser as inference
from scripts import cycle10r_aime24_vnat as pilot
from scripts.cycle10m_common import append_rsd_commit

CONFIG = Path('configs/selective_disengagement_cycle10s_gsm8k_to_aime24.yaml')
ROOT = Path('outputs/selective_disengagement_cycle10s_gsm8k_to_aime24')
PLAN = 'bf1eb86ff1f6a145a942296973108e60361f30f4'
ARMS = ('baseline', 'neg_vnat')


def config(cfg=CONFIG):
    cfg = Path(cfg)
    frozen = subprocess.check_output(['git', 'show', f'{PLAN}:{CONFIG}'], text=True)
    c = common.yaml.safe_load(cfg.read_text())
    if c != common.yaml.safe_load(frozen) or Path(c['output_root']) != ROOT:
        raise ValueError('configuration differs from approved transfer plan')
    subprocess.run(['git', 'merge-base', '--is-ancestor', PLAN, 'HEAD'], check=True)
    return c, ROOT


def compatible(source, target):
    for field in ('subject', 'prompt', 'direction'):
        if source[field] != target[field]:
            raise ValueError(f'source/target {field} mismatch')
    if source['construction']['activation_position'] != target['construction']['activation_position']:
        raise ValueError('activation position mismatch')


def disjoint(construction, evaluation):
    for group in (construction, evaluation):
        common.unique(group, 'qid')
        common.unique(group, 'fingerprint')
        if any(r['fingerprint'] != common.text_sha(common.norm_problem(r['problem'])) for r in group):
            raise ValueError('question fingerprint mismatch')
    if ({r['qid'] for r in construction} & {r['qid'] for r in evaluation}
            or {r['fingerprint'] for r in construction} & {r['fingerprint'] for r in evaluation}):
        raise ValueError('construction/evaluation overlap')


def authenticate_sources(c):
    for p, digest in c['source_sha256'].items():
        common.authenticate(p, digest)
    source = Path(c['construction']['source_root'])
    source_cfg = Path(c['construction']['source_config'])
    aime = Path(c['evaluation']['source_root'])
    for root, cfg in [(source, source_cfg), (aime, pilot.CONFIG)]:
        seal = common.require_seal(root, cfg)
        common.authenticate(root/'data/preparation_manifest.json', seal['preparation_sha256'])
    compatible(common.yaml.safe_load(source_cfg.read_text()), c)
    for key in ('subject', 'prompt', 'direction'):
        if common.yaml.safe_load(pilot.CONFIG.read_text())[key] != c[key]:
            raise ValueError(f'original AIME {key} changed')
    source_prep = common.read_json(source/'data/preparation_manifest.json')
    aime_prep = common.read_json(aime/'data/preparation_manifest.json')
    for key in ('subject_snapshot', 'subject_config', 'subject_files_sha256'):
        if source_prep[key] != aime_prep[key]:
            raise ValueError(f'construction/evaluation model mismatch: {key}')
    if Path(source_prep['subject_snapshot']).name != c['subject']['revision']:
        raise ValueError('subject revision mismatch')
    gm = common.read_json(source/'construction/generations.manifest.json')
    jm = common.read_json(source/'construction/judge_manifest.json')
    if gm['count'] != 2000 or jm['count'] != 2000 or gm['status'] != jm['status'] or gm['status'] != 'COMPLETE':
        raise ValueError('incomplete source manifests')
    common.authenticate(source/'data/construction.jsonl', gm['input_sha256'])
    common.authenticate(source/'construction/generations.jsonl', gm['output_sha256'])
    common.authenticate(source/'construction/generations.jsonl', jm['input_sha256'])
    common.authenticate(source/'construction/judgments.jsonl', jm['output_sha256'])
    return source, aime, source_prep


def selection(c):
    source = Path(c['construction']['source_root'])
    questions = common.existing_rows(source/'data/construction.jsonl')
    generations = common.existing_rows(source/'construction/generations.jsonl')
    labels = common.existing_rows(source/'construction/judgments.jsonl')
    if set(questions) != set(generations) or len(questions) != 2000:
        raise ValueError('source question coverage mismatch')
    for qid, r in generations.items():
        if r['input_fingerprint'] != questions[qid]['fingerprint'] or r['arm'] != 'construction_unsteered':
            raise ValueError('source generation identity mismatch')
    keep = common.eligible_labels(generations, labels)
    if (len(keep['SER']), len(keep['DILIGENT'])) != (1, 1962):
        raise ValueError('frozen 1/1962 class counts changed')
    return questions, generations, labels, keep


def copy_verified(source, dest):
    source, dest = Path(source), Path(dest)
    content = source.read_bytes()
    if dest.exists():
        if dest.read_bytes() != content:
            raise ValueError(f'refusing to replace {dest}')
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write(content)
    common.authenticate(dest, common.sha(source))


def prepare(c, root, cfg):
    source, aime, original = authenticate_sources(c)
    questions, generations, labels, keep = selection(c)
    spec = c['provenance']
    expected = pilot.split_records(*[list(common.rows(aime/'vendor'/spec[k+'_path']))
                                    for k in ('construction', 'test')])
    evaluation = list(common.rows(aime/'data/test_inputs.jsonl'))
    if evaluation != expected[1] or list(common.rows(aime/'data/test_answers.jsonl')) != expected[2]:
        raise ValueError('original 23-question author split differs')
    disjoint(list(questions.values()), evaluation)
    artifacts = dict(c['source_sha256'])
    for rel in ('data/test_inputs.jsonl', 'data/test_answers.jsonl',
                'vendor/adaras/util.py', 'vendor/adaras/math_equivalence.py', 'vendor/adaras/generation.py'):
        dest = root/rel
        copy_verified(aime/rel, dest)
        artifacts[str(dest)] = common.sha(dest)
    selected = []
    for label, qids in keep.items():
        for qid in qids:
            path = common.residual_path(source, qid)
            digest = generations[qid]['residual_sha256']
            common.authenticate(path, digest)
            artifacts[str(path)] = digest
            selected.append({'qid': qid, 'label': label, 'path': str(path), 'sha256': digest})
    common.write_rows(root/'data/selected_residuals.jsonl', selected)
    artifacts[str(root/'data/selected_residuals.jsonl')] = common.sha(root/'data/selected_residuals.jsonl')
    qid = keep['SER'][0]
    common.immutable_json(root/'audits/singleton_ser.json', {
        'question': questions[qid], 'generation': generations[qid], 'judgment': labels[qid],
        'semantic_validity_disputed': True,
        'note': 'Substantive solution in thinking reaches 375; final response changes 5 days to 3 and returns 225. '
                'The frozen SER reason relies on this ordinary error. Original label retained by user choice; '
                'the intervention does not validate a natural SER mechanism.'})
    artifacts[str(root/'audits/singleton_ser.json')] = common.sha(root/'audits/singleton_ser.json')
    for p, digest in original['subject_files_sha256'].items():
        common.authenticate(p, digest)
    prep = {key: original[key] for key in ('subject_snapshot', 'subject_config', 'subject_files_sha256')}
    prep.update(status='COMPLETE', construction_source='GSM8K', construction_count=1963,
                source_count=2000, ser=1, diligent=1962, excluded=37, test_count=23,
                construction_test_overlap=0, exact_author_test_split=True,
                artifact_sha256=artifacts)
    common.immutable_json(root/'data/preparation_manifest.json', prep)
    sources = [cfg, Path(__file__), Path(common.__file__), Path(inference.__file__),
               Path(pilot.__file__), Path('scripts/cycle10m_common.py'), Path('tests/test_cycle10s_transfer.py'),
               Path(sys.prefix)/'lib/python3.12/site-packages/shared_frozen_dependencies.pth']
    common.immutable_json(root/'runtime/source_seal.json', {
        'config_sha256': common.sha(cfg), 'source_sha256': {str(p): common.sha(p) for p in sources},
        'package_versions': common.versions(), 'approved_plan_commit': PLAN,
        'human_approval': 'explicit GSM8K 1 SER / 1962 DILIGENT transfer to AIME-24; support-count waiver',
        'preparation_sha256': common.sha(root/'data/preparation_manifest.json')})
    return guard(c, root, cfg, 'prepared')


def checked_direction(residuals, keep):
    import torch
    if not keep['SER'] or not keep['DILIGENT']:
        raise ValueError('both classes must be nonempty')
    if set(keep['SER']) & set(keep['DILIGENT']):
        raise ValueError('classes overlap')
    for ids in keep.values():
        if len(ids) != len(set(ids)):
            raise ValueError('duplicated class members')
        for qid in ids:
            x = residuals[qid]
            if x.shape != (2048,) or x.dtype != torch.float32 or not torch.isfinite(x).all():
                raise ValueError('invalid residual shape/dtype/value')
    return common.fit_direction(residuals, keep)


def residuals(root):
    import torch
    records = list(common.rows(root/'data/selected_residuals.jsonl'))
    common.unique(records, 'qid')
    keep = {label: sorted(r['qid'] for r in records if r['label'] == label) for label in ('SER', 'DILIGENT')}
    if (len(keep['SER']), len(keep['DILIGENT']), len(records)) != (1, 1962, 1963):
        raise ValueError('selected residual classes changed')
    values = {}
    for r in records:
        common.authenticate(r['path'], r['sha256'])
        values[r['qid']] = torch.load(r['path'], weights_only=True, map_location='cpu')
    return values, keep


def fit(c, root, cfg):
    import torch
    guard(c, root, cfg, 'prepared')
    values, keep = residuals(root)
    vector = checked_direction(values, keep)
    path = root/'direction/vector.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not torch.equal(torch.load(path, weights_only=True, map_location='cpu'), vector):
            raise ValueError('frozen vector differs')
    else:
        with path.open('xb') as f:
            torch.save(vector, f)
    common.immutable_json(root/'direction/manifest.json', {
        'status': 'COMPLETE', 'ser': 1, 'diligent': 1962, 'source_count': 2000, 'excluded': 37,
        'included_qids': keep, 'layer': c['direction']['layer_index_zero_based'],
        'strength': c['direction']['strength'], 'vector_sha256': common.sha(path),
        'selected_residuals_sha256': common.sha(root/'data/selected_residuals.jsonl'),
        'preparation_sha256': common.sha(root/'data/preparation_manifest.json'),
        'support_threshold_waived': True, 'singleton_ser_semantics_disputed': True,
        'construction_dataset': 'GSM8K', 'evaluation_dataset': 'AIME-24'})
    return guard(c, root, cfg, 'fit')


def direction_guard(c, root):
    import torch
    m = common.read_json(root/'direction/manifest.json')
    common.authenticate(root/'direction/vector.pt', m['vector_sha256'])
    common.authenticate(root/'data/selected_residuals.jsonl', m['selected_residuals_sha256'])
    common.authenticate(root/'data/preparation_manifest.json', m['preparation_sha256'])
    values, keep = residuals(root)
    if keep != m['included_qids'] or m['layer'] != 12 or m['strength'] != -2.:
        raise ValueError('direction identity/sign settings differ')
    checked_direction(values, keep)
    # Independent double-precision sum/count reconstruction, separate from the fitter.
    delta = (sum(values[q].double() for q in keep['SER'])/len(keep['SER'])
             - sum(values[q].double() for q in keep['DILIGENT'])/len(keep['DILIGENT']))
    expected = (delta/delta.norm()).float()
    v = torch.load(root/'direction/vector.pt', weights_only=True, map_location='cpu')
    if (v.shape != (2048,) or v.dtype != torch.float32 or not torch.isfinite(v).all()
            or abs(float(v.norm())-1.) > 1e-5 or not torch.allclose(v, expected, atol=2e-6, rtol=2e-5)):
        raise ValueError('direction independent reconstruction failed')


def guard(c, root, cfg, stage):
    seal = common.require_seal(root, cfg)
    common.authenticate(root/'data/preparation_manifest.json', seal['preparation_sha256'])
    common.require_prepared(root)
    result = {'passed': True, 'stage': stage, 'construction_count': 1963, 'source_count': 2000,
              'ser': 1, 'diligent': 1962, 'excluded': 37, 'test_count': 23,
              'construction_dataset': 'GSM8K', 'evaluation_dataset': 'AIME-24',
              'construction_test_overlap': 0, 'support_threshold_waived': True,
              'singleton_ser_semantics_disputed': True, 'validated_ser_mechanism': False}
    if stage in ('fit', 'complete'):
        direction_guard(c, root)
        result['finite_normalized_vector'] = True
    if stage == 'complete':
        inputs = list(common.rows(root/'data/test_inputs.jsonl'))
        arms = {a: pilot.guard_generations(c, root, cfg, a, inputs) for a in ARMS}
        for qid in arms['baseline']:
            if arms['baseline'][qid]['prompt_sha256'] != arms['neg_vnat'][qid]['prompt_sha256']:
                raise ValueError('paired prompts differ')
        if len(arms['baseline']) != 23:
            raise ValueError('wrong fixed evaluation denominator')
        result['test_generation_count'] = 46
    common.atomic_json(root/'runtime'/f'guard_{stage}.json', result)
    return result


def generate_test(c, root, cfg, arm):
    import torch
    if arm not in ARMS:
        raise ValueError('unknown arm')
    guard(c, root, cfg, 'fit')
    source = root/'data/test_inputs.jsonl'
    inputs = list(common.rows(source))
    dest = root/'test'/arm/'generations.jsonl'
    saved = pilot.guard_generations(c, root, cfg, arm, inputs, False)
    if len(saved) < len(inputs):
        model, tok = inference.load_subject(c, root)
        hook = None
        if arm == 'neg_vnat':
            v = torch.load(root/'direction/vector.pt', map_location='cpu', weights_only=True).to(model.device)
            hook = model.model.layers[c['direction']['layer_index_zero_based']].register_forward_hook(
                lambda module, args, out: common.edit_output(out, v, c['direction']['strength']))
        try:
            for item in inputs:
                if item['qid'] in saved:
                    continue
                common.require_seal(root, cfg)
                prompt = inference.render_prompt(c, tok, item['problem'])
                ids = tok(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
                cap = c['subject']['max_new_tokens']
                if ids.input_ids.shape[1]+cap > model.config.max_position_embeddings:
                    raise ValueError('prompt plus output exceeds context')
                pilot.allocate(root, arm, item['qid'], common.sha(cfg))
                started = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(**ids, do_sample=False, max_new_tokens=cap,
                                            pad_token_id=tok.pad_token_id, use_cache=True)
                tokens = output[0, ids.input_ids.shape[1]:].tolist()
                eos = model.generation_config.eos_token_id
                eos = [eos] if isinstance(eos, int) else eos
                ended = bool(tokens and tokens[-1] in eos)
                row = {'qid': item['qid'], 'input_fingerprint': item['fingerprint'],
                       'config_sha256': common.sha(cfg), 'arm': arm,
                       'prompt_sha256': common.text_sha(prompt), 'prompt_tokens': ids.input_ids.shape[1],
                       'generated_token_ids': tokens, 'output_tokens': len(tokens),
                       'ended_with_eos': ended, 'truncated': len(tokens) >= cap and not ended,
                       'elapsed_seconds': time.monotonic()-started,
                       'direction_sha256': common.sha(root/'direction/vector.pt') if arm == 'neg_vnat' else None,
                       **common.split_generated(tokens, tok)}
                common.append_row(dest, row)
                saved[item['qid']] = row
                common.progress(root, arm, len(saved), len(inputs), last_output_tokens=len(tokens))
                print(f'{arm}: {len(saved)}/{len(inputs)}, tokens={len(tokens)}', flush=True)
                del output, ids
        finally:
            if hook is not None:
                hook.remove()
    common.immutable_json(dest.with_suffix('.manifest.json'), {
        'status': 'COMPLETE', 'count': len(saved), 'output_sha256': common.sha(dest),
        'input_sha256': common.sha(source), 'config_sha256': common.sha(cfg)})


def analyze(c, root, cfg):
    checked = guard(c, root, cfg, 'complete')
    util = inference.vendor_module(root, 'util')
    equiv = inference.vendor_module(root, 'math_equivalence')
    gold = common.existing_rows(root/'data/test_answers.jsonl')
    arms = {a: common.existing_rows(root/'test'/a/'generations.jsonl') for a in ARMS}
    rows = []
    for qid in gold:
        row = {'qid': qid}
        for arm in ARMS:
            r = arms[arm][qid]
            extracted, correct, error = None, False, None
            try:
                extracted = util.remove_boxed(util.last_boxed_only_string(r['content']))
                correct = bool(equiv.is_equiv(extracted, gold[qid]['answer']))
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
            row[arm] = {'correct': correct, 'extracted': extracted, 'parser_error': error,
                        'truncated': r['truncated'], 'has_think_end': r['has_think_end'],
                        'output_tokens': r['output_tokens']}
        rows.append(row)
    common.write_rows(root/'analysis/per_question.jsonl', rows)
    result = {'status': 'COMPLETE', **checked, **pilot.paired_summary(rows),
              'causal_efficacy_tested': True, 'natural_ser_mechanism_tested': False,
              'per_question_sha256': common.sha(root/'analysis/per_question.jsonl'),
              'reported_references': c['evaluation']['reported_references'],
              'reported_references_are_local_controls': False}
    result['prediction_in_range'] = abs(result['neg_vnat_correct']-result['baseline_correct']) <= 3
    for arm in ARMS:
        result[arm+'_diagnostics'] = {
            'truncated': sum(r[arm]['truncated'] for r in rows),
            'missing_boxed_answer': sum(r[arm]['extracted'] is None for r in rows),
            'mean_output_tokens': sum(r[arm]['output_tokens'] for r in rows)/23}
    common.immutable_json(root/'analysis/summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def run(c, root, cfg):
    runtime = root/'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    common.require_seal(root, cfg)
    budget_file = runtime/'run_budget.json'
    if not budget_file.exists():
        common.immutable_json(budget_file, {'started_unix': time.time(),
            'deadline_unix': time.time()+3600*c['runtime']['overall_timeout_hours']})
    deadline = common.read_json(budget_file)['deadline_unix']
    journal = runtime/'completed_stages.json'
    done = common.read_json(journal) if journal.exists() else {}
    state = {'status': 'RUNNING', 'pid': os.getpid(), 'config_sha256': common.sha(cfg),
             'completed_stages': list(done), 'child': None}
    active = None

    def status(**updates):
        state.update(updates, updated_unix=time.time())
        common.atomic_json(runtime/'pipeline_status.json', state)

    def interrupted(signum, frame):
        raise InterruptedError(f'controller interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def record(stage, artifact, detail):
        if stage in done:
            common.authenticate(artifact, done[stage]['sha256'])
            return
        digest = common.sha(artifact)
        entry = (f'### EXECUTE — Track 10S {stage} ({datetime.now(timezone.utc).date()})\n\n'
                 f'{detail}\n\nEvidence: {artifact}; bytes={Path(artifact).stat().st_size}; '
                 f'SHA256 {digest}; plan {PLAN}; config SHA256 {common.sha(cfg)}. '
                 'Frozen GSM8K 1/1962 contrast transferred to AIME-24; the singleton SER semantic label is disputed.')
        commit = append_rsd_commit(entry, f'research: cycle 10S {stage}')
        done[stage] = {'artifact': str(artifact), 'sha256': digest, 'commit': commit}
        common.atomic_json(journal, done)
        status(completed_stages=list(done))

    def job(stage, gpu=False):
        nonlocal active
        if stage in done:
            common.authenticate(done[stage]['artifact'], done[stage]['sha256'])
            return
        stage_budget = runtime/(stage+'_budget.json')
        if not stage_budget.exists():
            common.immutable_json(stage_budget, {'deadline_unix': min(deadline,
                time.time()+3600*c['runtime']['per_stage_timeout_hours'])})
        limit = common.read_json(stage_budget)['deadline_unix']
        status(stage=stage, child=None, waiting_for_gpus=[7] if gpu else [])
        if gpu:
            common.wait_resources(c, 'subject', root, min(limit-time.time(),
                                  c['runtime']['resource_wait_hours']*3600))
        if time.time() >= limit:
            raise TimeoutError(f'{stage} expired before launch')
        env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', CUDA_VISIBLE_DEVICES='7' if gpu else '')
        with (runtime/(stage+'.log')).open('a') as log:
            active = subprocess.Popen([sys.executable, str(Path(__file__)), stage, '--config', str(cfg)],
                                      env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status(child={'pid': active.pid, 'stage': stage}, waiting_for_gpus=[])
            while active.poll() is None:
                if time.time() >= limit:
                    raise TimeoutError(f'{stage} exceeded bounded deadline')
                time.sleep(5)
                status()
            code = active.returncode
        active = None
        status(child=None)
        if code != 0:
            raise RuntimeError(f'{stage} exited {code}; inspect {runtime/(stage+".log")}')

    try:
        status()
        guard(c, root, cfg, 'fit')
        record('prepare', root/'data/preparation_manifest.json', 'Source/model/split hashes authenticated; zero construction/test overlap.')
        record('fit', root/'direction/manifest.json', 'Saved finite unit direction from frozen 1 SER / 1962 DILIGENT; independent double-precision reconstruction passed.')
        for arm in ARMS:
            job(arm, True)
            record(arm, root/'test'/arm/'generations.manifest.json', f'Completed all 23 {arm} responses before aggregate scoring.')
        job('analyze')
        result = common.read_json(root/'analysis/summary.json')
        record('analyze', root/'analysis/summary.json', f'Paired fixed-denominator result: {json.dumps(result)}.')
        record('interpret', root/'analysis/summary.json',
               f'Accuracy delta={result["accuracy_delta"]:.6f}; repairs={result["repairs"]}, harms={result["harms"]}; '
               f'prediction in [-3/23,+3/23]: {result["prediction_in_range"]}. '
               'This tests the frozen singleton contrast, not a validated natural SER mechanism; '
               'no direction specificity, robust class mean or broad generalization claim. No automatic retuning.')
        status(status='COMPLETE', stage='WAITING_HUMAN_INTERPRETATION', result=result, child=None)
    except BaseException as exc:
        if active is not None and active.poll() is None:
            os.killpg(active.pid, signal.SIGTERM)
            try:
                active.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(active.pid, signal.SIGKILL)
                active.wait()
        status(status='FAILED', error=f'{type(exc).__name__}: {exc}', child=None)
        try:
            append_rsd_commit(f'### EXECUTE — Track 10S stopped on error\n\n{type(exc).__name__}: {exc}. '
                              f'Evidence: {runtime/"pipeline_status.json"}; only this controller child was stopped.',
                              'research: cycle 10S runtime stop')
        except Exception as report_error:
            print(f'Could not append stop report: {report_error}', flush=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'fit', *ARMS, 'analyze', 'guard', 'run'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--stage', choices=['prepared', 'fit', 'complete'], default='complete')
    args = parser.parse_args()
    c, root = config(args.config)
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'prepare':
        print(json.dumps(prepare(c, root, args.config)))
    elif args.command == 'fit':
        print(json.dumps(fit(c, root, args.config)))
    elif args.command in ARMS:
        generate_test(c, root, args.config, args.command)
    elif args.command == 'guard':
        print(json.dumps(guard(c, root, args.config, args.stage)))
    elif args.command == 'analyze':
        analyze(c, root, args.config)
    elif args.command == 'run':
        run(c, root, args.config)


if __name__ == '__main__':
    main()
