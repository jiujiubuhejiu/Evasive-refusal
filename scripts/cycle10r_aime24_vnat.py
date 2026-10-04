"""Bounded, isolated AIME-24 pilot on the author's exact construction/test split."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10n_common as common
from scripts import cycle10n_qwen_math_ser as inference
from scripts.cycle10m_common import append_rsd_commit

CONFIG = Path('configs/selective_disengagement_cycle10r_aime24_vnat.yaml')
ROOT = Path('outputs/selective_disengagement_cycle10r_aime24_vnat')
PLAN = '5733b65479fa777cf4c302f4a60a9b5d5d8d4ec1'
ARMS = ('baseline', 'neg_vnat')


def config(cfg=CONFIG):
    cfg = Path(cfg)
    frozen = subprocess.check_output(['git', 'show', f'{PLAN}:{CONFIG}'], text=True)
    c = common.yaml.safe_load(cfg.read_text())
    if c != common.yaml.safe_load(frozen) or Path(c['output_root']) != ROOT:
        raise ValueError('configuration differs from the prospectively committed pilot')
    subprocess.run(['git', 'merge-base', '--is-ancestor', PLAN, 'HEAD'], check=True)
    return c, ROOT


def split_records(train, test):
    """Whitelist question-only inputs; never inherit author correctness/behavior fields."""
    if len(train) != 15 or Counter(int(r['year']) for r in train) != {2024: 7, 2025: 8}:
        raise ValueError('expected exactly 7 AIME-24 and 8 AIME-25 construction questions')
    if len(test) != 23 or any(int(r['year']) != 2024 for r in test):
        raise ValueError('expected exactly 23 AIME-24 test questions')

    def convert(records):
        result = []
        for r in records:
            if not isinstance(r['question'], str) or not r['question'].strip():
                raise ValueError('invalid question')
            result.append({'qid': f"aime_{int(r['year'])}_{r['id']}",
                           'author_id': r['id'], 'year': int(r['year']),
                           'problem': r['question'],
                           'fingerprint': common.text_sha(common.norm_problem(r['question']))})
        common.unique(result, 'qid')
        common.unique(result, 'fingerprint')
        return result

    construction, evaluation = convert(train), convert(test)
    if {r['qid'] for r in construction} & {r['qid'] for r in evaluation}:
        raise ValueError('construction/test ID overlap')
    if {r['fingerprint'] for r in construction} & {r['fingerprint'] for r in evaluation}:
        raise ValueError('construction/test normalized-question overlap')
    gold = []
    for item, raw in zip(evaluation, test):
        answer = str(raw['answer']).strip()
        if not answer.isdigit() or not 0 <= int(answer) <= 999:
            raise ValueError('invalid AIME reference integer')
        gold.append({'qid': item['qid'], 'answer': answer})
    return construction, evaluation, gold


def download(url, target, expected=None):
    target = Path(target)
    if not target.exists():
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if expected and common.text_sha(data.decode()) != expected:
            raise ValueError(f'upstream source hash mismatch: {url}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as f:
            f.write(data)
    if expected:
        common.authenticate(target, expected)
    return target


def prepare(c, root, cfg):
    spec = c['provenance']
    prefix = f"https://raw.githubusercontent.com/cat-sk/AdaRAS/{spec['revision']}/"
    raw = {}
    for name in ('construction', 'test'):
        raw[name] = download(prefix + spec[name+'_path'], root/'vendor'/spec[name+'_path'],
                             spec[name+'_sha256'])
    construction, test, gold = split_records(list(common.rows(raw['construction'])),
                                             list(common.rows(raw['test'])))
    artifacts = list(raw.values())
    for name, records in [('construction', construction), ('test_inputs', test), ('test_answers', gold)]:
        target = root/'data'/(name+'.jsonl')
        common.write_rows(target, records)
        artifacts.append(target)
    for name in ('util.py', 'math_equivalence.py', 'generation.py'):
        artifacts.append(download(prefix+'Src/'+name, root/'vendor/adaras'/name))
    common.authenticate(spec['model_manifest'], spec['model_manifest_sha256'])
    old = common.read_json(spec['model_manifest'])
    prep = {key: deepcopy(old[key]) for key in ('subject_snapshot', 'judge_snapshot',
            'subject_config', 'subject_files_sha256', 'judge_files_sha256')}
    for role in ('subject', 'judge'):
        settings = c['subject'] if role == 'subject' else c['behavior_judge']
        if Path(prep[role+'_snapshot']).name != settings['revision']:
            raise ValueError(f'{role} snapshot differs from the approved revision')
        for p, digest in prep[role+'_files_sha256'].items():
            common.authenticate(p, digest)
    prep.update(status='COMPLETE', construction_count=15, test_count=23,
                year_counts={'2024': 7, '2025': 8}, construction_test_overlap=0,
                author_repository_revision=spec['revision'],
                artifact_sha256={str(p): common.sha(p) for p in artifacts})
    common.immutable_json(root/'data/preparation_manifest.json', prep)
    sources = [cfg, Path(__file__), Path(common.__file__), Path(inference.__file__),
               Path('scripts/cycle10m_common.py'), Path('tests/test_cycle10r_aime24.py'),
               Path(sys.prefix)/'lib/python3.12/site-packages/shared_frozen_dependencies.pth']
    common.immutable_json(root/'runtime/source_seal.json', {
        'config_sha256': common.sha(cfg), 'source_sha256': {str(p): common.sha(p) for p in sources},
        'package_versions': common.versions(), 'approved_plan_commit': PLAN,
        'human_approval': 'explicit AIME-24 15-question construction / 23-question test selection',
        'preparation_sha256': common.sha(root/'data/preparation_manifest.json')})
    return guard(c, root, cfg, 'prepared')


def allocate(root, arm, qid, cfg_hash):
    path = root/'runtime/allocations'/arm/(common.text_sha(qid)+'.json')
    if path.exists():
        raise RuntimeError('unfinished or repeated generation allocation; inspect before recovery')
    common.immutable_json(path, {'qid': qid, 'arm': arm, 'config_sha256': cfg_hash,
                                'attempt': 1, 'max_new_tokens': 32768})


def construction(c, root, cfg):
    guard(c, root, cfg, 'prepared')
    questions = {r['problem']: r['qid'] for r in common.rows(root/'data/construction.jsonl')}
    original = inference.render_prompt

    def render(settings, tok, problem):
        allocate(root, 'construction', questions[problem], common.sha(cfg))
        return original(settings, tok, problem)

    inference.render_prompt = render
    try:
        inference.generate(c, root, cfg, 'construction')
    finally:
        inference.render_prompt = original


def judge(c, root, cfg):
    guard(c, root, cfg, 'construction')
    prep = common.require_prepared(root)
    for p, digest in prep['judge_files_sha256'].items():
        common.authenticate(p, digest)
    return inference.judge(c, root, cfg)


def guard_generations(c, root, cfg, arm, inputs, require_manifest=True):
    path = (root/'construction' if arm == 'construction' else root/'test'/arm)/'generations.jsonl'
    saved = common.existing_rows(path)
    expected = common.unique(inputs, 'qid')
    if set(saved)-set(expected) or (require_manifest and set(saved) != set(expected)):
        raise ValueError(f'{arm} generation coverage mismatch')
    expected_arm = 'construction_unsteered' if arm == 'construction' else arm
    for qid, r in saved.items():
        if (r['config_sha256'] != common.sha(cfg) or r['arm'] != expected_arm
                or r['input_fingerprint'] != expected[qid]['fingerprint']
                or r['output_tokens'] != len(r['generated_token_ids'])
                or r['output_tokens'] > c['subject']['max_new_tokens']):
            raise ValueError('generation identity/budget mismatch')
        allocation = common.read_json(root/'runtime/allocations'/arm/(common.text_sha(qid)+'.json'))
        if allocation != {'qid': qid, 'arm': arm, 'config_sha256': common.sha(cfg),
                          'attempt': 1, 'max_new_tokens': 32768}:
            raise ValueError('generation allocation mismatch')
        if arm == 'construction':
            common.authenticate(common.residual_path(root, qid), r['residual_sha256'])
        elif arm == 'neg_vnat':
            common.authenticate(root/'direction/vector.pt', r['direction_sha256'])
        elif r.get('direction_sha256') is not None:
            raise ValueError('baseline unexpectedly has a direction')
    if require_manifest:
        m = common.read_json(path.with_suffix('.manifest.json'))
        common.authenticate(path, m['output_sha256'])
        if m['count'] != len(expected) or m['config_sha256'] != common.sha(cfg):
            raise ValueError('generation manifest mismatch')
        src = root/'data'/('construction.jsonl' if arm == 'construction' else 'test_inputs.jsonl')
        common.authenticate(src, m['input_sha256'])
    return saved


def generate_test(c, root, cfg, arm):
    import torch
    if arm not in ARMS:
        raise ValueError('unknown test arm')
    guard(c, root, cfg, 'fit')
    source = root/'data/test_inputs.jsonl'
    inputs = list(common.rows(source))
    dest = root/'test'/arm/'generations.jsonl'
    saved = guard_generations(c, root, cfg, arm, inputs, False)
    if len(saved) < len(inputs):
        model, tok = inference.load_subject(c, root)
        hook = None
        if arm == 'neg_vnat':
            v = torch.load(root/'direction/vector.pt', map_location='cpu', weights_only=True).to(model.device)
            layer = model.model.layers[c['direction']['layer_index_zero_based']]
            hook = layer.register_forward_hook(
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
                    raise ValueError('prompt plus output exceeds model context')
                allocate(root, arm, item['qid'], common.sha(cfg))
                started = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(**ids, do_sample=False, max_new_tokens=cap,
                                            pad_token_id=tok.pad_token_id, use_cache=True)
                tokens = output[0, ids.input_ids.shape[1]:].tolist()
                eos = model.generation_config.eos_token_id
                eos = [eos] if isinstance(eos, int) else eos
                ended = bool(tokens and tokens[-1] in eos)
                r = {'qid': item['qid'], 'input_fingerprint': item['fingerprint'],
                     'config_sha256': common.sha(cfg), 'arm': arm,
                     'prompt_sha256': common.text_sha(prompt), 'prompt_tokens': ids.input_ids.shape[1],
                     'generated_token_ids': tokens, 'output_tokens': len(tokens),
                     'ended_with_eos': ended, 'truncated': len(tokens) >= cap and not ended,
                     'elapsed_seconds': time.monotonic()-started,
                     'direction_sha256': common.sha(root/'direction/vector.pt') if arm == 'neg_vnat' else None,
                     **common.split_generated(tokens, tok)}
                common.append_row(dest, r)
                saved[item['qid']] = r
                common.progress(root, arm, len(saved), len(inputs), last_output_tokens=len(tokens))
                print(f'{arm}: {len(saved)}/{len(inputs)}, tokens={len(tokens)}', flush=True)
                del output, ids
        finally:
            if hook:
                hook.remove()
    common.immutable_json(dest.with_suffix('.manifest.json'), {
        'status': 'COMPLETE', 'count': len(saved), 'output_sha256': common.sha(dest),
        'input_sha256': common.sha(source), 'config_sha256': common.sha(cfg)})


def guard(c, root, cfg, stage):
    seal = common.require_seal(root, cfg)
    common.authenticate(root/'data/preparation_manifest.json', seal['preparation_sha256'])
    prep = common.require_prepared(root)
    spec = c['provenance']
    raw = [root/'vendor'/spec[name+'_path'] for name in ('construction', 'test')]
    for path, name in zip(raw, ('construction', 'test')):
        common.authenticate(path, spec[name+'_sha256'])
    expected = split_records(*(list(common.rows(p)) for p in raw))
    for name, want in zip(('construction', 'test_inputs', 'test_answers'), expected):
        if list(common.rows(root/'data'/(name+'.jsonl'))) != want:
            raise ValueError(f'author split reconstruction differs: {name}')
    result = {'passed': True, 'stage': stage, 'construction_count': 15, 'test_count': 23,
              'year_counts': {'2024': 7, '2025': 8}, 'construction_test_overlap': 0,
              'exact_author_split': True, 'exploratory_small_sample': True}
    if stage != 'prepared':
        gen = guard_generations(c, root, cfg, 'construction', expected[0])
    if stage in ('fit', 'complete'):
        jm = common.read_json(root/'construction/judge_manifest.json')
        common.authenticate(root/'construction/judgments.jsonl', jm['output_sha256'])
        common.authenticate(root/'construction/generations.jsonl', jm['input_sha256'])
        labels = common.existing_rows(root/'construction/judgments.jsonl')
        keep = common.eligible_labels(gen, labels)
        passed = common.support_gate(keep, c['construction'])
        gate = common.read_json(root/'direction/construction_gate.json')
        if (gate['passed'] != passed or gate['ser'] != len(keep['SER'])
                or gate['diligent'] != len(keep['DILIGENT'])
                or gate['excluded'] != 15-sum(map(len, keep.values()))):
            raise ValueError('construction gate replay mismatch')
        result.update(feasible=passed, ser=len(keep['SER']), diligent=len(keep['DILIGENT']),
                      excluded=gate['excluded'])
        attempts = list(common.rows(root/'construction/judge_attempts.jsonl')) if (root/'construction/judge_attempts.jsonl').exists() else []
        counts = Counter(a['qid'] for a in attempts)
        if set(counts)-set(gen) or any(n > c['behavior_judge']['max_attempts'] for n in counts.values()):
            raise ValueError('judge attempt budget exceeded')
        result['judge_attempts'] = len(attempts)
        if not passed:
            if (root/'direction/vector.pt').exists() or any((root/'test').rglob('generations.jsonl')):
                raise ValueError('vector/test outputs exist after a failed support gate')
            if stage == 'fit':
                raise ValueError('test generation forbidden by construction gate')
            result.update(test_generation_count=0)
        else:
            inference.direction_guard(c, root)
            if stage == 'complete':
                arms = {arm: guard_generations(c, root, cfg, arm, expected[1]) for arm in ARMS}
                for qid in arms['baseline']:
                    if arms['baseline'][qid]['prompt_sha256'] != arms['neg_vnat'][qid]['prompt_sha256']:
                        raise ValueError('paired prompts differ')
                result.update(test_generation_count=46)
    common.atomic_json(root/'runtime'/f'guard_{stage}.json', result)
    return result


def paired_summary(per_question):
    if not per_question:
        raise ValueError('empty evaluation')
    common.unique(per_question, 'qid')
    n = len(per_question)
    b = sum(r['baseline']['correct'] for r in per_question)
    s = sum(r['neg_vnat']['correct'] for r in per_question)
    repairs = sum(not r['baseline']['correct'] and r['neg_vnat']['correct'] for r in per_question)
    harms = sum(r['baseline']['correct'] and not r['neg_vnat']['correct'] for r in per_question)
    discordant = repairs+harms
    p = min(1., 2*sum(math.comb(discordant, k) for k in range(min(repairs, harms)+1))/2**discordant) if discordant else 1.
    return {'n': n, 'baseline_correct': b, 'neg_vnat_correct': s,
            'baseline_accuracy': b/n, 'neg_vnat_accuracy': s/n,
            'accuracy_delta': (s-b)/n, 'repairs': repairs, 'harms': harms,
            'baseline_wilson_95': common.wilson(b, n), 'neg_vnat_wilson_95': common.wilson(s, n),
            'exact_mcnemar_two_sided_p': p}


def analyze(c, root, cfg):
    checked = guard(c, root, cfg, 'complete')
    if not checked['feasible']:
        result = {'status': 'CONSTRUCTION_NO_GO', **checked,
                  'accuracy_delta': None, 'causal_efficacy_tested': False}
    else:
        util = inference.vendor_module(root, 'util')
        equiv = inference.vendor_module(root, 'math_equivalence')
        gold = common.existing_rows(root/'data/test_answers.jsonl')
        arms = {a: common.existing_rows(root/'test'/a/'generations.jsonl') for a in ARMS}
        per_question = []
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
            per_question.append(row)
        common.write_rows(root/'analysis/per_question.jsonl', per_question)
        result = {'status': 'COMPLETE', **checked, **paired_summary(per_question),
                  'causal_efficacy_tested': True,
                  'per_question_sha256': common.sha(root/'analysis/per_question.jsonl'),
                  'reported_references': c['evaluation']['reported_references'],
                  'reported_references_are_local_controls': False}
        for arm in ARMS:
            result[arm+'_diagnostics'] = {
                'truncated': sum(r[arm]['truncated'] for r in per_question),
                'missing_boxed_answer': sum(r[arm]['extracted'] is None for r in per_question),
                'mean_output_tokens': sum(r[arm]['output_tokens'] for r in per_question)/23}
    common.immutable_json(root/'analysis/summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def run(c, root, cfg):
    runtime = root/'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    lock = (runtime/'controller.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    common.require_seal(root, cfg)
    deadline_file = runtime/'run_budget.json'
    if not deadline_file.exists():
        common.immutable_json(deadline_file, {'started_unix': time.time(),
            'deadline_unix': time.time()+3600*c['runtime']['overall_timeout_hours']})
    overall_deadline = common.read_json(deadline_file)['deadline_unix']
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
        entry = (f'### EXECUTE — Track 10R {stage} ({datetime.now(timezone.utc).date()})\n\n'
                 f'{detail}\n\nEvidence: {artifact}; bytes={Path(artifact).stat().st_size}; '
                 f'SHA256 {digest}. Plan commit {PLAN}; config SHA256 {common.sha(cfg)}. '
                 'This is the declared 15-question exploratory pilot, not the earlier 20-per-class protocol.')
        commit = append_rsd_commit(entry, f'research: cycle 10R {stage}')
        done[stage] = {'artifact': str(artifact), 'sha256': digest, 'commit': commit}
        common.atomic_json(journal, done)
        status(completed_stages=list(done))

    def job(stage, kind=None):
        nonlocal active
        if stage in done:
            common.authenticate(done[stage]['artifact'], done[stage]['sha256'])
            return 20 if stage == 'fit' and not common.read_json(done[stage]['artifact'])['passed'] else 0
        budget_file = runtime/(stage+'_budget.json')
        if not budget_file.exists():
            common.immutable_json(budget_file, {'deadline_unix': min(overall_deadline,
                time.time()+3600*c['runtime']['per_stage_timeout_hours'])})
        deadline = common.read_json(budget_file)['deadline_unix']
        while True:
            status(stage=stage, child=None)
            if kind:
                status(waiting_for_gpus=c['runtime'][kind+'_gpu_candidates'])
                if deadline <= time.time():
                    raise TimeoutError('expired stage budget')
                common.wait_resources(c, kind, root, min(deadline-time.time(),
                                      c['runtime']['resource_wait_hours']*3600))
            if time.time() >= deadline:
                raise TimeoutError('stage budget exhausted before launch')
            env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
            env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, c['runtime'][kind+'_gpu_candidates'])) if kind else ''
            with (runtime/(stage+'.log')).open('a') as log:
                active = subprocess.Popen([sys.executable, str(Path(__file__)), stage, '--config', str(cfg)],
                                          env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                status(child={'pid': active.pid, 'stage': stage}, waiting_for_gpus=[])
                while active.poll() is None:
                    if time.time() >= deadline:
                        raise TimeoutError(f'{stage} exceeded bounded deadline')
                    time.sleep(5)
                    status()
                code = active.returncode
            active = None
            status(child=None)
            if code == 75 and stage == 'judge':
                continue
            if code not in (0, 20) or (code == 20 and stage != 'fit'):
                raise RuntimeError(f'{stage} exited {code}; inspect {runtime/(stage+".log")}')
            return code

    try:
        status()
        guard(c, root, cfg, 'prepared')
        record('prepare', root/'data/preparation_manifest.json', 'Exact author 7+8 construction / 23-test split and pinned model/parser identities authenticated.')
        job('construction', 'subject')
        record('construction', root/'construction/generations.manifest.json', 'All 15 natural responses and final-prompt block-12 residuals saved without forced behavioral prefixes.')
        job('judge', 'judge')
        record('judge', root/'construction/judge_manifest.json', 'All 15 full responses received a bounded behavior judgment or explicit exclusion.')
        code = job('fit')
        gate = common.read_json(root/'direction/construction_gate.json')
        record('fit', root/'direction/construction_gate.json', f'Prospective exploratory support gate: {json.dumps(gate)}.')
        if code == 0:
            for arm in ARMS:
                job(arm, 'subject')
                record(arm, root/'test'/arm/'generations.manifest.json', f'Completed all 23 {arm} responses with frozen prompts and decoding before aggregate scoring.')
        job('analyze')
        result = common.read_json(root/'analysis/summary.json')
        record('analyze', root/'analysis/summary.json', f'Final guarded result: {json.dumps(result)}.')
        if 'interpret' not in done:
            text = ('Support was insufficient: no vector and no test generations. The conditional effect prediction remains untested.'
                    if not result['feasible'] else
                    f'Paired accuracy delta={result["accuracy_delta"]:.6f}; repairs={result["repairs"]}, harms={result["harms"]}. '
                    'The small construction/test cohorts do not establish generalization or direction specificity.')
            record('interpret', root/'analysis/summary.json', text+' Track status: WAITING_HUMAN_INTERPRETATION. No automatic cohort expansion or further tuning.')
        status(status='COMPLETE' if result['feasible'] else 'STOPPED_CONSTRUCTION_GATE',
               stage='WAITING_HUMAN_INTERPRETATION', result=result, child=None)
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
            append_rsd_commit(f'### EXECUTE — Track 10R stopped on error\n\n{type(exc).__name__}: {exc}. '
                              f'Evidence: {runtime/"pipeline_status.json"} and stage logs. Only this track\'s child was stopped; inspect before resuming.',
                              'research: cycle 10R runtime stop')
        except Exception as report_error:
            print(f'Could not append stop report: {report_error}', flush=True)
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['prepare', 'construction', 'judge', 'fit', *ARMS, 'analyze', 'guard', 'run'])
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--stage', choices=['prepared', 'construction', 'fit', 'complete'], default='complete')
    args = p.parse_args()
    c, root = config(args.config)
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'prepare':
        print(json.dumps(prepare(c, root, args.config)))
    elif args.command == 'construction':
        construction(c, root, args.config)
    elif args.command == 'judge':
        return judge(c, root, args.config)
    elif args.command == 'fit':
        guard(c, root, args.config, 'construction')
        return inference.fit(c, root, args.config)
    elif args.command in ARMS:
        generate_test(c, root, args.config, args.command)
    elif args.command == 'guard':
        print(json.dumps(guard(c, root, args.config, args.stage)))
    elif args.command == 'analyze':
        analyze(c, root, args.config)
    elif args.command == 'run':
        run(c, root, args.config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
