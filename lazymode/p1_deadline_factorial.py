"""Bounded C36 x thinking-budget study; frozen rules, no policy training."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

import numpy as np

from lazymode import p1_c36, sparse_correctness as parent
from lazymode.boxed_field_contract import extract
from lazymode.reasoning_answer_contract import grade_answer
from lazymode.evidence_steering.contracts import (
    GuardError, digest, immutable, read, require, rows, sha, write, write_rows,
)

CONFIG = 'configs/p1_deadline_v3.json'
ARMS = ('N', 'C', 'F', 'CF')
CORRECT, WRONG, UNKNOWN = parent.C, parent.W, 'UNRESOLVED'
SOURCE_FILES = list(dict.fromkeys(parent.SOURCE_FILES + [
    'lazymode/p1_c36.py', 'lazymode/p1_deadline_factorial.py',
    'scripts/run_p1_deadline_factorial.py', 'tests/test_p1_deadline_factorial.py',
]))


def configuration(path=CONFIG):
    c = read(path)
    require(c['track'] == 'P1-deadline-v3a-C36' and c['gpu'] == 7 and c['retries'] == 0,
            'Study/device/retry scope differs')
    require(c['checkpoint'] == 512 and c['forced_full_limit'] == 1539
            and c['controls'] == [198, 151668, 271], 'Budget operator differs')
    require(c['window'] == [64, 127] and c['alpha'] == .3 and c['top_k_neurons'] == 50,
            'Vector operator differs')
    require(c['dataset']['role_counts'] == {'qualification': 8, 'comparison': 128},
            'Question allocation differs')
    require((c['max_requests'], c['max_generated_tokens'], c['max_seconds'])
            == (552, 2000000, 86400), 'Approved resource bound differs')
    pc = read(c['parent_config'])
    require(all(c[k] == pc[k] for k in ['model', 'generation', 'thinking', 'prompt_suffix']),
            'Parent model or generation contract differs')
    return c, Path(c['root'])


def identity():
    return {p: sha(p) for p in SOURCE_FILES}


def versions():
    return {**parent.versions(), 'scipy': importlib.metadata.version('scipy')}


def authenticate(path=CONFIG):
    c, root = configuration(path)
    m = read(root/'data/manifest.json')
    require(m['config_sha256'] == sha(path) and m['sources'] == identity(), 'Code/config changed')
    require(m['versions'] == versions(), 'Runtime versions changed')
    for p, h in m['artifacts'].items():
        require(sha(p) == h, 'Frozen artifact changed: '+p)
    for p, size, stamp in m['model_files']:
        st = Path(p).stat()
        require(st.st_size == size and st.st_mtime_ns == stamp, 'Model file changed')
    return c, root, m


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    from lazymode.gsm8k_confirmation import historical_exclusions
    from lazymode.gsm8k_tasks import reference_check
    from lazymode.prefix_value_v2 import select_roots
    c, root = configuration(path)
    require(not (root/'data').exists(), 'Data preparation cannot repeat')
    p1_c36.verify(root, recompute=True)
    _, pr, pm = parent.authenticate(c['parent_config'])
    raw = read(c['dataset']['path'])
    require(sha(c['dataset']['path']) == c['dataset']['sha256'], 'Public data changed')
    excluded, audit = historical_exclusions(raw, root)
    audited = {r['path'] for r in audit if r['matched_questions']}
    required = {str(pr/f'data/{role}.inputs.jsonl') for role in ('qualification', 'construction', 'validation')}
    required |= {f'outputs/qwen_prefix_p1_v4/data/{role}.inputs.jsonl'
                 for role in ('pilot', 'fit', 'calibration', 'test')}
    require(required <= audited, 'Protected parent/P1 input role missing from exclusions')
    selected, available = select_roots(raw, excluded,
        {'qualification': 8, 'comparison': 128}, c['namespace'])
    tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
    require(tok.encode('\n</think>\n\n', add_special_tokens=False) == c['controls'],
            'Control tokenization differs')
    data, references = [], []
    for r in selected:
        source = raw[r['source_index']]
        messages = [{'role': 'user', 'content': source['question']+c['prompt_suffix']}]
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        require(len(ids) <= c['model']['max_prompt_tokens'], 'Prompt truncation forbidden')
        data.append({**r, 'question': source['question'], 'messages': messages,
                     'input_ids': ids, 'prompt_sha256': digest(ids)})
        references.append({'root_id': r['root_id'], 'role': r['role'], 'reference': reference_check(source)})
    require(len({r['root_id'] for r in data}) == 136, 'Question overlap')
    files = [Path(c['dataset']['path']), root/'candidate/C36.npy', root/'candidate/build.json',
             root/'reports/candidate.completed.json', Path(c['parent_config']), pr/'data/model_sha256.json']
    for role in ('qualification', 'comparison'):
        for kind, table in [('inputs', data), ('references', references)]:
            p = root/f'data/{role}.{kind}.jsonl'
            write_rows(p, [r for r in table if r['role'] == role], frozen=True)
            files.append(p)
    immutable(root/'data/exclusions.json', audit)
    files.append(root/'data/exclusions.json')
    immutable(root/'data/manifest.json', {'config_sha256': sha(path), 'sources': identity(),
              'versions': versions(), 'model_files': pm['model_files'],
              'artifacts': {str(p): sha(p) for p in files}})
    report = {'roles': c['dataset']['role_counts'], 'available_roots': available,
              'role_overlap': 0, 'audited_input_files': len(audit), 'model_calls': 0}
    immutable(root/'data/summary.json', report)
    return report


def seed(c, root_id, purpose='sample'):
    return int(digest([c['namespace'], purpose, root_id])[:15], 16)


def requests(c, root, stage):
    role = 'qualification' if stage == 'replay' else stage
    data = list(rows(root/f'data/{role}.inputs.jsonl'))
    if stage == 'replay':
        selected = set(read(root/'runtime/replay_roots.json')['root_ids'])
        data = [r for r in data if r['root_id'] in selected]
        require(len(data) == 2, 'Replay needs two fixed qualification roots')
    result = []
    for item in data:
        group = []
        for arm in ARMS:
            q = {'stage': stage, 'role': role, 'root_id': item['root_id'], 'arm': arm,
                 'seed': seed(c, item['root_id']), 'prompt_sha256': item['prompt_sha256']}
            group.append({**q, 'request_id': digest(q)[:24]})
        random.Random(seed(c, item['root_id'], 'order-'+stage)).shuffle(group)
        result.extend(group)
    return result


def output_limit(c, prompt_length, arm):
    limit = min(c['model']['max_new_tokens'], c['model']['context_limit']-prompt_length)
    return min(limit, c['forced_full_limit']) if arm in ('F', 'CF') else limit


def phase_counts(ids, controls, c):
    close_id = c['thinking']['close_id']
    close = ids.index(close_id) if close_id in ids else len(ids)
    ctrl = set(controls)
    require(len(ctrl) == len(controls) and all(0 <= x < len(ids) for x in ctrl), 'Invalid control positions')
    result = {'thinking_tokens': sum(i <= close and i not in ctrl for i in range(len(ids))),
              'answer_tokens': sum(i > close and i not in ctrl for i in range(len(ids))),
              'control_tokens': len(ctrl), 'first_close_index': close if close < len(ids) else None,
              'reopened_thinking': c['thinking']['open_id'] in ids[close+1:],
              'open_count': ids.count(c['thinking']['open_id']), 'close_count': ids.count(close_id)}
    require(sum(result[k] for k in ('thinking_tokens', 'answer_tokens', 'control_tokens')) == len(ids),
            'Full-cost conservation failed')
    return result


def eligible_prefix(ids, c):
    k = c['checkpoint']
    p = ids[:k]
    return (len(p) == k and p[0] == c['thinking']['open_id']
            and p.count(c['thinking']['open_id']) == 1
            and c['thinking']['close_id'] not in p
            and not any(x in c['thinking']['eos_ids'] for x in p))


class Decoder(parent.Decoder):
    def generate(self, ids, sample_seed, arm, vector):
        require(arm in ARMS, 'Unknown action')
        require(vector is not None, 'Frozen C36 is required')
        c, torch = self.c, self.torch
        started = time.monotonic()
        self.hooks.reset(False, vector if arm in ('C', 'CF') else None)
        gen = torch.Generator(device=self.device).manual_seed(sample_seed)
        response, controls, pending = [], [], []
        close, intervention = None, None
        limit = output_limit(c, len(ids), arm)
        with torch.inference_mode():
            logits, cache = self.forward(ids)
            while len(response) < limit:
                self.check()
                if arm in ('F', 'CF') and len(response) == c['checkpoint'] and eligible_prefix(response, c):
                    pending = list(c['controls'])
                    intervention = {'position': len(response), 'control_ids': list(pending)}
                if pending:
                    token = pending.pop(0)
                    controls.append(len(response))
                else:
                    scores = (logits/c['generation']['temperature']).unsqueeze(0)
                    for warp in self.warpers:
                        scores = warp(None, scores)
                    token = int(torch.multinomial(scores.softmax(-1), 1, generator=gen).item())
                response.append(token)
                if token in c['thinking']['eos_ids']:
                    break
                if token == c['thinking']['close_id'] and close is None:
                    close = len(response)-1
                    limit = min(limit, len(response)+c['model']['answer_tokens'])
                self.hooks.position = len(response)
                self.hooks.thinking = close is None and response[0] == c['thinking']['open_id']
                logits, cache = self.forward([token], cache)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        text = self.tok.decode(response, skip_special_tokens=True)
        return {'response_ids': response, 'response': text, 'response_sha256': digest(text),
                'stop_reason': 'eos' if response[-1] in c['thinking']['eos_ids'] else 'length_cap',
                'total_tokens': len(response), 'prompt_tokens': len(ids), 'seconds': time.monotonic()-started,
                'controls': controls, 'intervention': intervention,
                'phases': phase_counts(response, controls, c), 'updates': list(self.hooks.updates)}


def stage_records(root, stage):
    return [read(p) for p in sorted((root/f'records/{stage}').glob('*.json'))]


def verify_stage(c, root, m, stage, tok):
    expected = {q['request_id']: q for q in requests(c, root, stage)}
    records = stage_records(root, stage)
    require(len(records) == len(expected), 'Incomplete stage')
    require(len(list((root/f'attempts/{stage}').glob('*.json'))) == len(expected), 'Attempt denominator differs')
    role = 'qualification' if stage == 'replay' else stage
    inputs = {r['root_id']: r for r in rows(root/f'data/{role}.inputs.jsonl')}
    by = {(r['request']['root_id'], r['request']['arm']): r for r in records}
    require(len(by) == len(records), 'Duplicate root/arm')
    original = {(r['request']['root_id'], r['request']['arm']): r for r in stage_records(root, 'qualification')}
    for r in records:
        q = r['request']; ids = r['response_ids']; arm = q['arm']
        require(q == expected[q['request_id']] and r['manifest_sha256'] == digest(m), 'Request/manifest differs')
        attempt = read(root/f"attempts/{stage}/{q['request_id']}.json")
        require(attempt['request'] == q and attempt['allowance'] == output_limit(c, r['prompt_tokens'], arm),
                'Attempt changed')
        require(0 < len(ids) == r['total_tokens'] <= attempt['allowance'], 'Response cost/ceiling differs')
        require(r['prompt_tokens'] == len(inputs[q['root_id']]['input_ids']), 'Prompt size differs')
        require(tok.decode(ids, skip_special_tokens=True) == r['response']
                and digest(r['response']) == r['response_sha256'], 'Raw decoding changed')
        require((r['stop_reason'] == 'eos') == (ids[-1] in c['thinking']['eos_ids']), 'Stop reason differs')
        require(r['phases'] == phase_counts(ids, r['controls'], c), 'Phase accounting changed')
        close = r['phases']['first_close_index']
        require(close is None or len(ids)-close-1 <= c['model']['answer_tokens'], 'Post-close budget differs')
        should_force = arm in ('F', 'CF') and eligible_prefix(ids, c)
        wanted = list(range(c['checkpoint'], c['checkpoint']+len(c['controls']))) if should_force else []
        require(r['controls'] == wanted, 'Forced boundary differs')
        require([ids[i] for i in wanted] == (c['controls'] if wanted else []), 'Control IDs differ')
        require(r['intervention'] == ({'position': c['checkpoint'], 'control_ids': c['controls']}
                                      if wanted else None), 'Intervention metadata differs')
        positions = [j for j in range(c['window'][0], c['window'][1]+1)
                     if j < len(ids) and ids[0] == c['thinking']['open_id']
                     and c['thinking']['close_id'] not in ids[:j]]
        require(r['updates'] == (positions if arm in ('C', 'CF') else []), 'Vector timing differs')
        if stage == 'replay':
            base = original[q['root_id'], arm]
            require(all(r[k] == base[k] for k in ('response_ids', 'stop_reason', 'total_tokens',
                    'controls', 'intervention', 'phases', 'updates')), 'Exact replay failed')
    if stage != 'replay':
        for qid in inputs:
            n, v, f, cf = [by[qid, a] for a in ARMS]
            require(n['response_ids'][:64] == v['response_ids'][:64], 'Pre-vector prefix changed')
            for base, stopped in [(n, f), (v, cf)]:
                k = c['checkpoint']
                require(base['response_ids'][:k] == stopped['response_ids'][:k], 'Pre-budget prefix changed')
                if not eligible_prefix(base['response_ids'], c) and len(base['response_ids']) <= c['forced_full_limit']:
                    require(base['response_ids'] == stopped['response_ids'], 'Early-completion no-op changed')
    return records


def paired_binary(base, treated, worst_unknown=False):
    from scipy.stats import beta, binom
    require(len(base) == len(treated) > 0, 'Paired sample size differs')
    b = c = 0
    for x, y in zip(base, treated):
        if x['response_ids'] == y['response_ids']:
            require(x['label'] == y['label'], 'Identical output has inconsistent labels')
            continue
        a = int(x['label'] == CORRECT or (worst_unknown and x['label'] == UNKNOWN))
        z = int(y['label'] == CORRECT)
        b += int(z > a); c += int(z < a)
    p = float(binom.sf(b-1, b+c, .5)) if b+c else 1.0
    return {'n_roots': len(base), 'improved': b, 'damaged': c, 'delta': (b-c)/len(base),
            'p_one_sided': p, 'passed': b > c and p <= .05,
            'discordance_favors_treatment_lower95': float(beta.ppf(.05, b, c+1)) if b else 0.0,
            'worst_unknown': worst_unknown}


def cost_certificate(base, treated, bound):
    require(len(base) == len(treated) > 0, 'Cost sample size differs')
    x = np.asarray([r['total_tokens'] for r in base], dtype=float)
    y = np.asarray([r['total_tokens'] for r in treated], dtype=float)
    require(np.all(y <= bound) and np.all(x >= 0), 'Composed policy cost bound violated')
    z = x-y
    require(np.all(z >= -bound), 'Added cost exceeds bound')
    capped = np.minimum(z, bound)
    radius = bound*math.sqrt(2*math.log(20)/len(x))
    lower = float(capped.mean()-radius)
    return {'native_mean': float(x.mean()), 'treated_mean': float(y.mean()),
            'raw_mean_saving': float(z.mean()), 'relative_saving': float(1-y.mean()/x.mean()),
            'capped_mean_saving': float(capped.mean()), 'bound': bound,
            'lower95': lower, 'radius': radius, 'passed': lower > 0}


def audit_packet(root, stage, records):
    packet = {}
    for r in records:
        text = r['response']
        # Merely expose the literal answer region, never the parser or gold value.
        well_formed = (text.lstrip().startswith('<think>')
                       and text.count('<think>') == text.count('</think>') == 1
                       and text.index('<think>') < text.index('</think>'))
        visible = text.split('</think>', 1)[1] if well_formed else text
        packet[r['request']['request_id']] = {'response_sha256': r['response_sha256'],
            'stop_reason': r['stop_reason'], 'native_phase_pair_present': well_formed,
            'answer_text': visible}
    immutable(root/f'audits/{stage}.packet.json', packet)


def audit(path, stage, review_path):
    c, root, m = authenticate(path)
    require(stage in ('qualification', 'comparison'), 'Wrong audit stage')
    parent.check_seal(root, stage)
    records = stage_records(root, stage)
    review = read(review_path)
    expected = {r['request']['request_id']: r for r in records}
    require(set(review) == set(expected), 'Audit must cover every original response')
    errors = []
    for rid, r in expected.items():
        x, p = review[rid], extract(r['response'], r['stop_reason'])
        require(x['response_sha256'] == r['response_sha256'], 'Reviewed response differs')
        require(x.get('review_basis') == 'reference-hidden literal-field inspection', 'Audit provenance absent')
        if (x['status'], x['value']) != (p['status'], p['value']):
            errors.append(rid)
    target = root/f'audits/{stage}.review.json'
    immutable(target, review)
    report = {'stage': stage, 'n': len(records), 'errors': errors, 'passed': not errors,
              'reviewer': 'Codex; reference-hidden literal review, not independent human review'}
    immutable(root/f'reports/{stage}_audit.json', report)
    parent.seal(root, stage+'_audit', [target, root/f'reports/{stage}_audit.json'])
    return report


def graded_records(root, stage):
    refs = {r['root_id']: r['reference']['answer'] for r in rows(root/f'data/{stage}.references.jsonl')}
    result = []
    for r in stage_records(root, stage):
        parsed = extract(r['response'], r['stop_reason'])
        result.append({**r, 'parsed': parsed, 'label': grade_answer(parsed, refs[r['request']['root_id']])})
    return result


def analyze(path=CONFIG):
    c, root, m = authenticate(path)
    for name in ('qualification', 'replay', 'qualification_audit', 'comparison', 'comparison_audit'):
        parent.check_seal(root, name)
    require(read(root/'reports/qualification_gate.json')['passed'], 'Qualification did not pass')
    require(read(root/'reports/comparison_audit.json')['passed'], 'Final literal audit failed')
    rs = graded_records(root, 'comparison')
    qids = [r['root_id'] for r in rows(root/'data/comparison.inputs.jsonl')]
    require(len(rs) == 4*len(qids) == 512, 'Full comparison required')
    by = {(r['request']['root_id'], r['request']['arm']): r for r in rs}
    arms = {a: [by[q, a] for q in qids] for a in ARMS}
    reports = {a: parent.summary(records) for a, records in arms.items()}
    for a, records in arms.items():
        reports[a]['interventions'] = sum(r['intervention'] is not None for r in records)
        reports[a]['mean_phase_tokens'] = {k: float(np.mean([r['phases'][k] for r in records]))
            for k in ('thinking_tokens', 'answer_tokens', 'control_tokens')}
    accuracy = paired_binary(arms['N'], arms['CF'])
    worst = paired_binary(arms['N'], arms['CF'], True)
    cost = cost_certificate(arms['N'], arms['CF'], c['forced_full_limit'])
    measurement = not any(r['phases']['reopened_thinking'] for a in ('F', 'CF') for r in arms[a])
    secondary = {}
    for a, b in [('N', 'C'), ('N', 'F'), ('F', 'CF'), ('C', 'CF')]:
        # Descriptive only; the fixed CF-vs-N primary cannot be replaced.
        secondary[b+'-vs-'+a] = {'accuracy_delta': reports[b]['accuracy']-reports[a]['accuracy'],
            'token_ratio': reports[b]['mean_tokens']/reports[a]['mean_tokens'],
            'transitions': dict(Counter(x['label']+' -> '+y['label'] for x, y in zip(arms[a], arms[b])))}
    report = {'arms': reports, 'primary_accuracy': accuracy, 'unknown_robust_accuracy': worst,
        'primary_cost': cost, 'measurement_passed': measurement,
        'primary_transitions': dict(Counter(x['label']+' -> '+y['label'] for x, y in zip(arms['N'], arms['CF']))),
        'joint_passed': measurement and accuracy['passed'] and worst['passed'] and cost['passed'],
        'secondary_descriptive': secondary,
        'accuracy_interaction': reports['CF']['accuracy']-reports['F']['accuracy']-reports['C']['accuracy']+reports['N']['accuracy'],
        'scope': 'Exploratory C36, one seed per independent root; token savings are not a latency claim'}
    immutable(root/'reports/comparison_effects.json', report)
    parent.seal(root, 'result', [root/'reports/comparison_effects.json'])
    return report


def verify(path=CONFIG):
    from transformers import AutoTokenizer
    c, root, m = authenticate(path)
    p1_c36.verify(root)
    tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
    counts, tokens = {}, 0
    for stage in ('qualification', 'replay', 'comparison'):
        if (root/f'reports/{stage}.completed.json').exists():
            parent.check_seal(root, stage)
            rs = verify_stage(c, root, m, stage, tok)
            counts[stage] = len(rs); tokens += sum(r['total_tokens'] for r in rs)
    if (root/'runtime/budget.json').exists():
        b = read(root/'runtime/budget.json')
        n_attempts = sum(1 for _ in (root/'attempts').glob('*/*.json'))
        n_records = sum(1 for _ in (root/'records').glob('*/*.json'))
        require(n_attempts == n_records == b['requests'] == sum(counts.values()), 'Incomplete ledger')
        require(b['reserved'] == 0 and b['tokens'] == tokens <= c['max_generated_tokens'], 'Token ledger differs')
        require(b['requests'] <= c['max_requests'], 'Request limit exceeded')
    return {'verified': True, 'stages': counts, 'charged_tokens': tokens}


@contextmanager
def gpu_lease(c):
    with open(f"/tmp/lazymode_cycle20_gpu_{os.getuid()}_{c['gpu']}.lock", 'a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        used = int(subprocess.check_output(['nvidia-smi', '-i', str(c['gpu']),
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        require(used < 1000, 'GPU7 is occupied')
        yield


def run(path=CONFIG):
    c, root, m = authenticate(path)
    p1_c36.verify(root)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == str(c['gpu']), 'GPU isolation differs')
    require(not (root/'runtime/run.started.json').exists(), 'Automatic restarts/retries forbidden')
    wall_deadline = datetime.fromisoformat(c['deadline_utc']).timestamp()-c['interpretation_reserve_seconds']
    require(time.time()+c['max_seconds'] < wall_deadline, 'Full run cannot leave interpretation reserve')
    with gpu_lease(c):
        start = time.time()
        immutable(root/'runtime/run.started.json', {'time': start, 'pid': os.getpid()})
        write(root/'runtime/budget.json', {'requests': 0, 'tokens': 0, 'reserved': 0, 'started': start})
        last_disk_check = 0.0

        def check():
            nonlocal last_disk_check
            require(time.time()-start < c['max_seconds'] and time.time() < wall_deadline, 'Subject time bound')
            if time.monotonic()-last_disk_check > 60:
                require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) <= c['max_artifact_bytes'],
                        'Artifact bound')
                last_disk_check = time.monotonic()

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(c['threads']); torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(c['model']['snapshot'], local_files_only=True,
            torch_dtype=torch.float32, attn_implementation='sdpa', device_map={'': 0}).eval()
        vector = torch.tensor(np.load(root/'candidate/C36.npy', allow_pickle=False)*c['alpha'], device='cuda')
        dec = Decoder(model, tok, c, check)

        def status(state, stage, **extra):
            write(root/'status.json', {'state': state, 'stage': stage, 'pid': os.getpid(),
                                       'time': time.time(), **extra})

        def execute(stage):
            authenticate(path)
            immutable(root/f'runtime/{stage}.started.json', {'time': time.time(), 'pid': os.getpid()})
            role = 'qualification' if stage == 'replay' else stage
            items = {r['root_id']: r for r in rows(root/f'data/{role}.inputs.jsonl')}
            todo = requests(c, root, stage)
            status('RUNNING', stage, completed=0, total=len(todo))
            for done, req in enumerate(todo, 1):
                check()
                item = items[req['root_id']]
                allowance = output_limit(c, len(item['input_ids']), req['arm'])
                b = read(root/'runtime/budget.json')
                require(b['requests']+1 <= c['max_requests'] and b['tokens']+b['reserved']+allowance
                        <= c['max_generated_tokens'], 'Generation budget exhausted')
                ap = root/f"attempts/{stage}/{req['request_id']}.json"
                require(not ap.exists(), 'Request retries forbidden')
                immutable(ap, {'request': req, 'allowance': allowance, 'time': time.time()})
                b['requests'] += 1; b['reserved'] += allowance
                write(root/'runtime/budget.json', b)
                record = dec.generate(item['input_ids'], req['seed'], req['arm'], vector)
                record.update(request=req, manifest_sha256=digest(m))
                immutable(root/f"records/{stage}/{req['request_id']}.json", record)
                require(record['total_tokens'] <= allowance, 'Request ceiling exceeded')
                b['tokens'] += record['total_tokens']; b['reserved'] -= allowance
                write(root/'runtime/budget.json', b)
                status('RUNNING', stage, completed=done, total=len(todo))
                print(json.dumps({'stage': stage, 'completed': done, 'total': len(todo),
                                  'charged_tokens': b['tokens']}), flush=True)
            rs = verify_stage(c, root, m, stage, tok)
            files = [*list((root/f'records/{stage}').glob('*.json')),
                     *list((root/f'attempts/{stage}').glob('*.json'))]
            if stage != 'replay':
                audit_packet(root, stage, rs); files.append(root/f'audits/{stage}.packet.json')
            parent.seal(root, stage, files)
            return rs

        def wait_audit(stage):
            status('AWAITING_LITERAL_AUDIT', stage)
            while not (root/f'reports/{stage}_audit.completed.json').exists():
                check(); time.sleep(1)
            parent.check_seal(root, stage+'_audit')
            return read(root/f'reports/{stage}_audit.json')['passed']

        def finish(state, stage):
            verification = verify(path)
            status(state, stage, verification=verification)
            immutable(root/'runtime/completion.json', {'status': read(root/'status.json'),
                        'verification': verification, 'elapsed_seconds': time.time()-start})

        try:
            qrs = execute('qualification')
            by = {(r['request']['root_id'], r['request']['arm']): r for r in qrs}
            selected = [q['root_id'] for q in rows(root/'data/qualification.inputs.jsonl')
                        if all(eligible_prefix(by[q['root_id'], a]['response_ids'], c) for a in ('N', 'C'))][:2]
            if len(selected) != 2:
                return finish('REPLAY_SUPPORT_NO_GO', 'qualification')
            immutable(root/'runtime/replay_roots.json', {'root_ids': selected})
            execute('replay')
            literal_ok = wait_audit('qualification')
            coverage = sum(extract(r['response'], r['stop_reason'])['status'] == 'COMMITTED' for r in qrs)/len(qrs)
            no_reopen = not any(r['phases']['reopened_thinking'] for r in qrs if r['request']['arm'] in ('F', 'CF'))
            gate = {'passed': literal_ok and no_reopen and coverage >= c['min_qualification_coverage'],
                    'literal_audit': literal_ok, 'coverage': coverage, 'no_reopen': no_reopen}
            immutable(root/'reports/qualification_gate.json', gate)
            parent.seal(root, 'qualification_gate', [root/'reports/qualification_gate.json'])
            if not gate['passed']:
                return finish('MEASUREMENT_NO_GO', 'qualification')
            execute('comparison')
            if not wait_audit('comparison'):
                return finish('MEASUREMENT_NO_GO', 'comparison')
            result = analyze(path)
            finish('JOINT_PASS' if result['joint_passed'] else 'JOINT_NOT_ESTABLISHED', 'complete')
        finally:
            dec.hooks.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=CONFIG)
    parser.add_argument('command', choices=['prepare', 'run', 'audit', 'analyze', 'verify', 'guard'])
    parser.add_argument('--stage', choices=['qualification', 'comparison'])
    parser.add_argument('--review')
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise GuardError('Signal '+str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.command == 'prepare': result = prepare(args.config)
        elif args.command == 'run': result = run(args.config)
        elif args.command == 'audit': result = audit(args.config, args.stage, args.review)
        elif args.command == 'analyze': result = analyze(args.config)
        else: result = verify(args.config)
    except Exception as exc:
        if args.command == 'run':
            _, root = configuration(args.config)
            write(root/'status.json', {'state': 'BLOCKED', 'reason': str(exc), 'pid': os.getpid(), 'time': time.time()})
        raise
    if result is not None:
        print(json.dumps(result, indent=2), flush=True)
