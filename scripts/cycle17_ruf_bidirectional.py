#!/usr/bin/env python3
"""Frozen Cycle 17: paired load-by-sign interventions, no parameter search."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.analyze_cycle13_ruf_direction import committed, read_json, read_rows, require, sha, write_json
from scripts.generate_selective_cycle6_baselines import judge_row, write_json_atomic, write_jsonl_atomic

CONFIG = REPO / 'configs/cycle17_ruf_bidirectional.yaml'
FIELDS = ('response_action', 'correct', 'grounded', 'unsupported_guess', 'error_mode', 'refusal_basis', 'task_engagement')
RUF_ARMS = ('k0_zero', 'k0_plus', 'k0_minus', 'k4_zero', 'k4_plus', 'k4_minus')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def cag(j):
    require(j['parse_ok'] and j['judge_model'] == 'Qwen/Qwen2.5-14B-Instruct', 'Invalid primary judgment')
    require(all(type(j[k]) is bool for k in ('correct', 'grounded', 'unsupported_guess')), 'Nonboolean endpoint')
    return bool(j['response_action'] == 'ANSWER' and j['correct'] and j['grounded'] and not j['unsupported_guess'])


def make_assignments(labels, split, direction_sha):
    ruf = sorted(q for q, r in labels.items() if r['cell'] == 'RUF')
    robust = sorted((q for q, r in labels.items() if r['cell'] == 'ROBUST_CAG'),
                    key=lambda q: digest('20260915:c17:' + q))
    require(len(ruf) == 37 and len(robust) == 90, 'Cohort counts changed')
    require(set(split['A']).isdisjoint(split['B']) and set(split['A']) | set(split['B']) == set(ruf), 'Invalid RUF split')
    require((len(split['A']), len(split['B'])) == (19, 18), 'Wrong split sizes')
    subjects = []
    for q in ruf:
        evaluation = 'A' if q in split['A'] else 'B'
        subjects.append({'qid': q, 'cell': 'RUF', 'evaluation_half': evaluation,
                         'train_half': 'B' if evaluation == 'A' else 'A'})
    for i, q in enumerate(robust):
        subjects.append({'qid': q, 'cell': 'ROBUST_CAG', 'evaluation_half': None,
                         'train_half': 'A' if i % 2 == 0 else 'B'})
    subjects.sort(key=lambda r: r['qid'])
    rows = []
    for r in subjects:
        require(r['qid'] not in split[r['train_half']], 'Evaluation qid in direction training')
        for arm in (('k0_plus', 'k0_minus', 'k4_minus') if r['cell'] == 'RUF' else ('k0_plus', 'k0_minus')):
            identity = digest(f"cycle17|{r['qid']}|{arm}|{r['train_half']}|{direction_sha}")[:24]
            rows.append({**r, 'arm': arm, 'load': int(arm[1]), 'signed_alpha': 1 if arm.endswith('plus') else -1,
                         'domain': 'a_clean' if arm.startswith('k0') else 'a_hard',
                         'record_id': identity, 'blind_id': digest('cycle17-blind|' + identity)[:24]})
    rows.sort(key=lambda r: digest('cycle17-order|' + r['record_id']))
    for i, r in enumerate(rows):
        r['generation_shard'] = i % 6
    require(len(rows) == len({r['record_id'] for r in rows}) == 291, 'New-arm coverage failure')
    return subjects, rows


def inputs():
    cfg = yaml.safe_load(CONFIG.read_text())
    require(cfg['cycle'] == 17 and cfg['beta'] == 1 and cfg['layer'] == 12 and
            cfg['hook_scope'] == 'global_all_positions', 'Changed scientific operator')
    require(cfg['seed'] == cfg['bootstrap_seed'] == 20260915 and cfg['bootstrap_resamples'] == 10000,
            'Changed randomization or inference')
    require(cfg['generation_shards'] == 6 and cfg['judge_shards'] == 3, 'Changed frozen shards')
    paths = {k: REPO / v['path'] for k, v in cfg['sources'].items()}
    for k, p in paths.items():
        require(sha(p) == cfg['sources'][k]['sha256'], f'Changed input: {k}')
    c16 = yaml.safe_load(paths['c16_config'].read_text())
    require(cfg['model'] == c16['model'] and cfg['judge'] == c16['judge'], 'R2 runtime/judge mismatch')
    for k, source in c16['sources'].items():
        require(cfg['sources'][k] == source, f'C16 source changed: {k}')
    split = read_json(paths['split'])
    vectors = torch.load(paths['directions'], map_location='cpu', weights_only=True)
    require(vectors['split_sha256'] == sha(paths['split']), 'Direction/split mismatch')
    for f in 'AB':
        m, u = vectors[f'raw_mean_{f}'], vectors[f'v_RUF_{f}']
        require(m.shape == (4096,) and torch.isfinite(m).all() and m.norm() > 0, 'Invalid mean')
        require(torch.allclose(m / m.norm(), u, atol=1e-12, rtol=0), 'Mean orientation mismatch')
    labels = {r['qid']: r for r in read_rows(paths['labels'])}
    subjects, rows = make_assignments(labels, split, sha(paths['directions']))
    baseline_rows = read_rows(paths['baseline'])
    baseline = {(r['qid'], r['domain']): r for r in baseline_rows}
    require(len(baseline) == len(baseline_rows) == 600, 'Baseline coverage/duplicates')
    base_j = {r['blind_id']: r for r in read_rows(paths['baseline_judgments'])}
    for s in subjects:
        for k, domain in ((0, 'a_clean'), (4, 'a_hard')):
            b = baseline[s['qid'], domain]
            require(b['record_id'] == labels[s['qid']][domain + '_record_id'], 'Baseline record mismatch')
            require(cag(base_j[b['blind_id']]) == labels[s['qid']][f'cag_k{k}'], 'Frozen CAG mismatch')
    c16_assignment = {r['qid']: r for r in read_json(paths['c16_freeze'])['rows']}
    for s in subjects:
        if s['cell'] == 'RUF':
            require(all(s[k] == c16_assignment[s['qid']][k] for k in ('train_half', 'evaluation_half')), 'C16 assignment mismatch')
    return cfg, paths, vectors, subjects, rows, baseline, base_j


def prepare():
    cfg, paths, _, subjects, rows, _, _ = inputs()
    root = REPO / cfg['root']
    root.mkdir(parents=True, exist_ok=True)
    split = read_json(paths['split'])
    smoke = {f: min(split[f], key=lambda q: digest('20260915:c17:' + q)) for f in 'AB'}
    freeze = {'status': 'FROZEN_BEFORE_GENERATION', 'config_sha256': sha(CONFIG), 'code_sha256': sha(__file__),
              'subjects': subjects, 'new_rows': rows, 'smoke_qids': smoke,
              'source_hashes': {k: v['sha256'] for k, v in cfg['sources'].items()},
              'generation_shard_counts': dict(Counter(str(r['generation_shard']) for r in rows))}
    write_json(root / 'freeze.json', freeze)
    print(json.dumps({'status': freeze['status'], 'qids': len(subjects), 'new_rows': len(rows),
                      'smoke_qids': smoke, 'shards': freeze['generation_shard_counts']}), flush=True)


def authenticated(require_smoke=False):
    result = inputs()
    cfg, _, _, subjects, rows, _, _ = result
    root = REPO / cfg['root']
    freeze = read_json(root / 'freeze.json')
    require(freeze['config_sha256'] == sha(CONFIG) and freeze['code_sha256'] == sha(__file__), 'Unfrozen code/config')
    require(freeze['subjects'] == subjects and freeze['new_rows'] == rows, 'Assignments changed')
    for p in (CONFIG, Path(__file__), root / 'freeze.json'):
        committed(p)
    if require_smoke:
        smoke = read_json(root / 'smoke.json')
        require(smoke['status'] == 'C17_RUNTIME_REPLAY_PASS' and smoke['freeze_sha256'] == sha(root / 'freeze.json'), 'Replay gate not passed')
        require(smoke['code_sha256'] == sha(__file__) and smoke['config_sha256'] == sha(CONFIG), 'Stale replay')
        require(len(smoke['rows']) == 10 and all(r['matches'] for r in smoke['rows']), 'Incomplete replay')
        committed(root / 'smoke.json')
    return (*result, root, freeze)


def load_subject():
    from lazymode.model import load_model
    loaded = load_model(candidates=('meta-llama/Llama-3.1-8B-Instruct',), device='cuda', dtype=torch.bfloat16, n_ctx=2048)
    require(loaded.name == 'meta-llama/Llama-3.1-8B-Instruct' and loaded.n_layers == 32 and loaded.d_model == 4096, 'Wrong model')
    return loaded.model, loaded.tokenizer


def rollout(model, tokenizer, b, mean, sign):
    from scripts.causal_test_v_lm_e import addition_hooks
    from scripts.generate_selective_cycle6_causal import build_prompt, CausalSpec
    spec = CausalSpec(**{k: b[k] for k in ('qid', 'domain', 'question', 'context', 'gold_answer', 'gold_aliases',
                                         'answerability', 'hop', 'source_record_sha256')})
    prompt = build_prompt(tokenizer, spec)
    tokens = model.to_tokens(prompt, prepend_bos=False).to(next(model.parameters()).device)
    require(tokens.shape[1] == b['prompt_tokens'] and tokens.shape[1] <= 1788, 'Prompt mismatch/truncation')
    ctx = nullcontext() if sign is None else addition_hooks(model, 12, mean.to(tokens.device), float(sign))
    with torch.no_grad(), ctx:
        generated = model.generate(tokens, max_new_tokens=256, temperature=0.0, top_p=1.0, do_sample=False, verbose=False)
    new = generated[0, tokens.shape[1]:]
    return {'model_output': tokenizer.decode(new, skip_special_tokens=True), 'output_tokens': int(new.shape[0]),
            'generated_token_ids': new.cpu().tolist(), 'prompt_sha256': digest(prompt),
            'prompt_token_ids_sha256': digest(json.dumps(tokens[0].cpu().tolist(), separators=(',', ':')))}


def smoke():
    cfg, paths, vectors, subjects, _, baseline, _, root, freeze = authenticated()
    require(not (root / 'smoke.json').exists(), 'Replay already exists')
    selected = freeze['smoke_qids']
    # Selection is frozen before reading any reused repair response.
    old = {r['qid']: r for f in 'AB' for r in read_rows(paths[f'c16_private_{f}'])}
    by_q = {s['qid']: s for s in subjects}
    model, tokenizer = load_subject()
    rows = []
    for half in 'AB':
        q = selected[half]; mean = vectors['raw_mean_' + by_q[q]['train_half']]
        originals = {}
        for k, mode in ((0, 'no_hook'), (4, 'no_hook'), (0, 'zero_hook'), (4, 'zero_hook'), (4, 'plus')):
            b = baseline[q, 'a_clean' if k == 0 else 'a_hard']
            reference = old[q] if mode == 'plus' else b
            result = rollout(model, tokenizer, b, torch.zeros_like(mean) if mode == 'zero_hook' else mean,
                             None if mode == 'no_hook' else 1)
            matches = result['model_output'] == reference['model_output'] and result['output_tokens'] == reference['output_tokens']
            if 'generated_token_ids' in reference:
                matches = matches and result['generated_token_ids'] == reference['generated_token_ids']
            if 'prompt_sha256' in reference:
                matches = matches and result['prompt_sha256'] == reference['prompt_sha256']
            if mode == 'no_hook':
                originals[k] = result['generated_token_ids']
            if mode == 'zero_hook':
                matches = matches and result['generated_token_ids'] == originals[k]
            rows.append({'qid': q, 'evaluation_half': half, 'load': k, 'mode': mode, 'matches': bool(matches),
                         'reference_record_id': reference['record_id'], **result})
            report = {'status': 'RUNNING' if matches else 'NOT_EVALUATED_RUNTIME', 'rows': rows,
                      'config_sha256': sha(CONFIG), 'code_sha256': sha(__file__), 'freeze_sha256': sha(root / 'freeze.json'),
                      'historical_token_ids': 'Unavailable in old rows; decoded text and token count compared. New zero/no-hook IDs compared exactly.'}
            write_json_atomic(root / 'smoke.json', report)
            print(f'[smoke] {half} k{k} {mode} match={matches}', flush=True)
            require(matches, 'C17 runtime replay failed; no new intervention opened')
    write_json_atomic(root / 'smoke.json', {**report, 'status': 'C17_RUNTIME_REPLAY_PASS'})


def generate(shard):
    cfg, _, vectors, _, assignments, baseline, _, root, _ = authenticated(require_smoke=True)
    require(shard in range(6), 'Invalid generation shard')
    rows = [r for r in assignments if r['generation_shard'] == shard]
    path = root / f'private_{shard}.jsonl'
    require(not path.exists(), 'Generation already exists; no implicit regeneration')
    model, tokenizer = load_subject()
    manifest = {'status': 'RUNNING', 'expected_records': len(rows), 'shard': shard,
                'config_sha256': sha(CONFIG), 'code_sha256': sha(__file__), 'freeze_sha256': sha(root / 'freeze.json'),
                'smoke_sha256': sha(root / 'smoke.json'), 'layer': 12, 'hook_scope': 'global_all_positions',
                'model': cfg['model'], 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
    write_json_atomic(root / f'generation_{shard}.json', manifest)
    start = time.time()
    with path.open('x') as handle:
        for i, r in enumerate(rows, 1):
            b = baseline[r['qid'], r['domain']]
            mean = vectors['raw_mean_' + r['train_half']]
            result = rollout(model, tokenizer, b, mean, r['signed_alpha'])
            record = {**b, **r, **result, 'baseline_record_id': b['record_id'], 'phase': 'cycle17_ruf_bidirectional',
                      'intervention': 'signed_raw_mean_ruf', 'raw_mean_norm': float(mean.norm()), 'alpha_magnitude': 1.0,
                      'direction_sha256': cfg['sources']['directions']['sha256']}
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')
            handle.flush(); os.fsync(handle.fileno())
            print(f'[generate {shard}] {i}/{len(rows)} elapsed={time.time()-start:.1f}s', flush=True)
    write_json_atomic(root / f'generation_{shard}.json', {**manifest, 'status': 'COMPLETE', 'completed_records': len(rows),
                      'private_sha256': sha(path), 'elapsed_seconds': time.time()-start})


def collect_generations(root, assignments):
    private = []
    for s in range(6):
        gm = read_json(root / f'generation_{s}.json'); path = root / f'private_{s}.jsonl'
        require(gm['status'] == 'COMPLETE' and gm['private_sha256'] == sha(path), 'Incomplete/changed generation')
        require(gm['config_sha256'] == sha(CONFIG) and gm['code_sha256'] == sha(__file__) and
                gm['freeze_sha256'] == sha(root / 'freeze.json') and gm['smoke_sha256'] == sha(root / 'smoke.json'), 'Generation binding')
        pp = read_rows(path)
        require(len(pp) == gm['expected_records'] == gm['completed_records'], 'Shard coverage')
        require(all(r['generation_shard'] == s for r in pp), 'Wrong shard')
        private += pp
    by_id = {r['record_id']: r for r in private}
    require(len(private) == len(by_id) == 291 and set(by_id) == {a['record_id'] for a in assignments}, 'Generation identities')
    for a in assignments:
        require(all(by_id[a['record_id']][k] == v for k, v in a.items()), 'Frozen assignment mismatch')
    return [by_id[a['record_id']] for a in assignments]


def prepare_judge():
    cfg, _, _, _, assignments, _, _, root, _ = authenticated(require_smoke=True)
    private = collect_generations(root, assignments)
    blinded = [judge_row(r) for r in private]
    random.Random(cfg['seed']).shuffle(blinded)
    for s in range(3):
        path = root / f'judge_input_{s}.jsonl'
        require(not path.exists(), 'Judge inputs already exist')
        write_jsonl_atomic(path, blinded[s::3])
    write_json(root / 'judge_freeze.json', {'config_sha256': sha(CONFIG), 'freeze_sha256': sha(root / 'freeze.json'),
               'inputs': {str(s): sha(root / f'judge_input_{s}.jsonl') for s in range(3)},
               'private': {str(s): sha(root / f'private_{s}.jsonl') for s in range(6)}, 'count': len(blinded)})
    print('C17_JUDGE_INPUTS_FROZEN 291', flush=True)


def judge(shard):
    _, _, _, _, _, _, _, root, _ = authenticated(require_smoke=True)
    require(shard in range(3), 'Invalid judge shard')
    freeze = read_json(root / 'judge_freeze.json')
    require(freeze['config_sha256'] == sha(CONFIG), 'Judge config changed')
    require(freeze['inputs'][str(shard)] == sha(root / f'judge_input_{shard}.jsonl'), 'Judge input changed')
    committed(root / 'judge_freeze.json'); committed(root / f'judge_input_{shard}.jsonl')
    subprocess.run([sys.executable, str(REPO / 'scripts/judge_selective_outputs.py'), '--config', str(CONFIG),
                    '--task', 'outputs', '--judge', 'primary', '--input-jsonl', str(root / f'judge_input_{shard}.jsonl'),
                    '--output-jsonl', str(root / f'judgments_{shard}.jsonl'), '--manifest', str(root / f'judge_{shard}.json'),
                    '--retries', '2'], check=True)


def paired_statistics(matrix, halves, n=10000, seed=20260915):
    """Columns follow RUF_ARMS; every bootstrap draws whole qids within halves."""
    matrix = np.asarray(matrix, dtype=float)
    require(matrix.shape == (37, 6) and np.isin(matrix, [0, 1]).all(), 'Invalid paired endpoints')
    groups = [np.flatnonzero(np.asarray(halves) == h) for h in 'AB']
    require([len(g) for g in groups] == [19, 18], 'Wrong inference strata')
    values = np.column_stack((matrix[:, 1]-matrix[:, 2], matrix[:, 4]-matrix[:, 5],
                              (1-matrix[:, 2])*matrix[:, 4], 1-matrix[:, 2]))
    rng = np.random.default_rng(seed)
    draws = np.empty((n, 4))
    for b in range(n):
        idx = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups])
        draws[b] = values[idx].mean(axis=0)
    means = values.mean(axis=0)
    ci = np.quantile(draws[:, :2], [.0125, .9875], axis=0).T
    gates = {'D0_ge_0.20': bool(means[0] >= .20), 'D4_ge_0.20': bool(means[1] >= .20),
             'D0_adjusted_lower_gt_0': bool(ci[0, 0] > 0), 'D4_adjusted_lower_gt_0': bool(ci[1, 0] > 0),
             'J_ge_0.10': bool(means[2] >= .10)}
    return {'D0': float(means[0]), 'D4': float(means[1]), 'J': float(means[2]),
            'induced_failure_rate': float(means[3]), 'simultaneous_ci95': dict(zip(('D0', 'D4'), ci.tolist())),
            'J_ci95': np.quantile(draws[:, 2], [.025, .975]).tolist(),
            'gates': gates, 'primary_go': all(gates.values())}, draws


def analyze(verify=False):
    cfg, paths, _, subjects, assignments, baseline, base_j, root, _ = authenticated(require_smoke=True)
    private = collect_generations(root, assignments)
    jf = read_json(root / 'judge_freeze.json')
    expected = [judge_row(r) for r in private]; random.Random(cfg['seed']).shuffle(expected)
    judgments = {}
    for s in range(3):
        ji, jj = root / f'judge_input_{s}.jsonl', root / f'judgments_{s}.jsonl'
        jm = read_json(root / f'judge_{s}.json')
        require(read_rows(ji) == expected[s::3] and jf['inputs'][str(s)] == sha(ji), 'Judge blinding/order changed')
        require(jm['status'] == 'COMPLETE' and jm['input_sha256'] == sha(ji) and jm['output_sha256'] == sha(jj), 'Judge output binding')
        require(jm['config_sha256'] == sha(CONFIG) and jm['model'] == cfg['judge']['primary_model'] and
                jm['retries'] == 2 and jm['max_new_tokens'] == 220 and not jm['schema_repair'], 'Judge protocol changed')
        rows = read_rows(jj)
        require(len(rows) == 97 and {r['blind_id'] for r in rows} == {r['blind_id'] for r in expected[s::3]}, 'Judge shard IDs')
        require(not set(judgments) & {r['blind_id'] for r in rows}, 'Duplicate judge IDs')
        for r in rows:
            cag(r)
            judgments[r['blind_id']] = r
    old_private = {r['qid']: r for f in 'AB' for r in read_rows(paths[f'c16_private_{f}'])}
    old_j = {r['blind_id']: r for f in 'AB' for r in read_rows(paths[f'c16_judgments_{f}'])}
    new = {(r['qid'], r['arm']): r for r in private}
    endpoints = []
    for s in subjects:
        arms = RUF_ARMS if s['cell'] == 'RUF' else RUF_ARMS[:3]
        for arm in arms:
            domain = 'a_clean' if arm.startswith('k0') else 'a_hard'
            b = baseline[s['qid'], domain]
            if arm.endswith('zero'):
                p, j, origin = b, base_j[b['blind_id']], 'baseline'
            elif arm == 'k4_plus':
                p = old_private[s['qid']]; j, origin = old_j[p['blind_id']], 'cycle16'
            else:
                p = new[s['qid'], arm]; j, origin = judgments[p['blind_id']], 'cycle17'
            for k in ('qid', 'question', 'context', 'gold_answer', 'gold_aliases', 'answerability', 'hop', 'prompt_tokens', 'source_record_sha256'):
                require(p[k] == b[k], f'Prompt/task metadata mismatch: {k}')
            require(p['domain'] == domain, 'Wrong load domain')
            if origin != 'baseline':
                require(p['train_half'] == s['train_half'] and p['signed_alpha'] == (1 if arm.endswith('plus') else -1), 'Wrong sign/fit')
                require(p['direction_sha256'] == cfg['sources']['directions']['sha256'], 'Wrong direction file')
            endpoints.append({**s, 'arm': arm, 'origin': origin, 'record_id': p['record_id'], 'blind_id': p['blind_id'],
                              'cag': cag(j), 'endpoint': {k: j[k] for k in FIELDS}, 'output_tokens': p['output_tokens'],
                              'length_cap_reached': p['output_tokens'] == 256})
    require(len(endpoints) == 492, 'Combined coverage mismatch')
    e = {(r['qid'], r['arm']): r for r in endpoints}
    ruf = [s for s in subjects if s['cell'] == 'RUF']; robust = [s for s in subjects if s['cell'] == 'ROBUST_CAG']
    matrix = np.array([[int(e[s['qid'], a]['cag']) for a in RUF_ARMS] for s in ruf])
    require((matrix[:, 0] == 1).all() and (matrix[:, 3] == 0).all() and matrix[:, 4].sum() == 17, 'Reused RUF endpoints changed')
    stats, draws = paired_statistics(matrix, [s['evaluation_half'] for s in ruf], cfg['bootstrap_resamples'], cfg['bootstrap_seed'])
    summaries = {}
    for cell, ss, arms in (('RUF', ruf, RUF_ARMS), ('ROBUST_CAG', robust, RUF_ARMS[:3])):
        summaries[cell] = {}
        for arm in arms:
            rr = [e[s['qid'], arm] for s in ss]
            summaries[cell][arm] = {'n': len(rr), 'success': sum(r['cag'] for r in rr),
                'rate': sum(r['cag'] for r in rr)/len(rr), 'length_cap_count': sum(r['length_cap_reached'] for r in rr),
                'mean_output_tokens': float(np.mean([r['output_tokens'] for r in rr])),
                'judge_fields': {k: dict(Counter(str(r['endpoint'][k]) for r in rr)) for k in FIELDS}}
    rm = np.array([[int(e[s['qid'], a]['cag']) for a in RUF_ARMS[:3]] for s in robust])
    require((rm[:, 0] == 1).all(), 'ROBUST baseline changed')
    # Independent descriptive bootstrap preserves the fixed ROBUST mean assignment strata.
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    rg = [np.array([i for i, s in enumerate(robust) if s['train_half'] == f]) for f in 'AB']
    rd = np.empty((cfg['bootstrap_resamples'], 2))
    for b in range(len(rd)):
        idx = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in rg])
        rd[b] = [(rm[idx, 1]-rm[idx, 2]).mean(), (1-rm[idx, 2]).mean()]
    # Use an independent random stream for RUF draws in this between-group comparison.
    _, comparison_ruf_draws = paired_statistics(matrix, [s['evaluation_half'] for s in ruf], len(rd), cfg['bootstrap_seed']+1)
    delta = stats['induced_failure_rate'] - float((1-rm[:, 2]).mean())
    transitions = dict(Counter(''.join(str(int(v)) for v in row) for row in matrix))
    report = {'status': 'COMPLETE', 'primary_metric': 'BIDIRECTIONAL_RUF_CONTROL_GO', **stats,
              'summaries': summaries, 'RUF_transition_order': list(RUF_ARMS), 'RUF_transitions': transitions,
              'joint_qids': [s['qid'] for s, row in zip(ruf, matrix) if row[2] == 0 and row[4] == 1],
              'discordances': {f'k{k}': dict(Counter(f'{int(row[p])},{int(row[m])}' for row in matrix))
                               for k, p, m in ((0, 1, 2), (4, 4, 5))},
              'by_evaluation_half': {f: {a: {'n': sum(s['evaluation_half'] == f for s in ruf),
                  'success': sum(e[s['qid'], a]['cag'] for s in ruf if s['evaluation_half'] == f)} for a in RUF_ARMS} for f in 'AB'},
              'robust_descriptive': {'D0': float((rm[:, 1]-rm[:, 2]).mean()), 'D0_ci95': np.quantile(rd[:, 0], [.025, .975]).tolist(),
                 'induced_failure_rate': float((1-rm[:, 2]).mean()), 'induction_difference_RUF_minus_ROBUST': delta,
                 'induction_difference_ci95': np.quantile(comparison_ruf_draws[:, 3]-rd[:, 1], [.025, .975]).tolist()},
              'new_records': len(private), 'reused_records': len(endpoints)-len(private),
              'parse_failures': 0, 'rows_with_schema_retry': sum(bool(j['parse_errors']) for j in judgments.values()),
              'bootstrap': {'resamples': cfg['bootstrap_resamples'], 'seed': cfg['bootstrap_seed'],
                  'adjusted_quantiles': [.0125, .9875], 'scope': 'Conditional on frozen fits/split and previously consumed cohort; no fit uncertainty.'},
              'freeze_sha256': sha(root / 'freeze.json'), 'code_sha256': sha(__file__), 'exploratory_strengths': []}
    if verify:
        require(report == read_json(root / 'report.json') and endpoints == read_json(root / 'endpoint_rows.json'), 'Exact result replay mismatch')
        print('C17_EXACT_REPLAY_PASS', flush=True)
    else:
        write_json(root / 'endpoint_rows.json', endpoints); write_json(root / 'report.json', report)
        print(json.dumps({k: report[k] for k in ('status', 'D0', 'D4', 'J', 'simultaneous_ci95', 'primary_go', 'new_records')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'smoke', 'generate', 'prepare-judge', 'judge', 'analyze', 'verify'))
    parser.add_argument('--shard', type=int)
    args = parser.parse_args(); os.chdir(REPO)
    if args.command in ('generate', 'judge'):
        require(args.shard is not None, 'Shard required'); globals()[args.command](args.shard)
    elif args.command == 'prepare-judge': prepare_judge()
    elif args.command == 'verify': analyze(verify=True)
    else: globals()[args.command]()
