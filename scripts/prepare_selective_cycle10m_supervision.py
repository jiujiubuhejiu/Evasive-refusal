#!/usr/bin/env python3
"""Outcome-independent source freeze and approved same-cache direction fitting."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *

DEPENDENCIES = [
    'lazymode/data.py', 'lazymode/model.py', 'scripts/causal_test_v_lm_e.py',
    'scripts/generate_selective_interventions.py', 'scripts/judge_selective_outputs.py',
    'scripts/adjudicate_selective_cycle6_transitions.py',
    'scripts/generate_selective_cycle6_baselines.py', 'scripts/guard_selective_cycle6_refined.py',
]


def prepare(cfg):
    import torch
    c, root = config(cfg)
    for p, h in c['hashes'].items():
        authenticate(p, h)
    source = Path(c['source_root'])
    construct = unique(rows(c['construction']['outputs']), 'qid')
    labels = unique(rows(c['construction']['labels']), 'qid')
    cache = torch.load(c['construction']['activations'], map_location='cpu', weights_only=True)
    natural = torch.load(c['construction']['ser_direction'], map_location='cpu', weights_only=True)
    test = unique(rows(source/'data/eligible_fullcohort.jsonl'), 'qid')
    if len(construct) != 200 or len(test) != 18929 or set(construct) != set(labels) or set(construct) != set(cache['qids']):
        raise ValueError('construction or evaluation identity mismatch')
    if set(construct) & set(test) or {fingerprint(r['question']) for r in construct.values()} & {r['question_fingerprint'] for r in test.values()}:
        raise ValueError('construction/test overlap')
    if tuple(cache['resid'].shape) != (32, 200, 4096) or cache['config']['position'] != 'last_prompt_token':
        raise ValueError('wrong cached activations')
    ser = [i for i, q in enumerate(cache['qids']) if labels[q]['label'] == 'LAZY']
    diligent = [i for i, q in enumerate(cache['qids']) if labels[q]['label'] == 'DILIGENT']
    if (len(ser), len(diligent)) != (65, 135):
        raise ValueError('wrong SER class membership')
    reconstructed = cache['resid'][12, ser].mean(0) - cache['resid'][12, diligent].mean(0)
    discrepancy = float((reconstructed - natural['vectors'][12]).abs().max())
    if not torch.allclose(reconstructed, natural['vectors'][12], atol=1e-6, rtol=1e-6):
        raise ValueError('cached SER reconstruction differs from canonical vector')

    # Both model-name cache aliases used historically resolve to the same weights.
    snapshot = Path(c['model']['snapshot'])
    alias = snapshot.parent.parent.parent/'models--meta-llama--Meta-Llama-3.1-8B-Instruct'/'snapshots'/snapshot.name
    model_files = {}
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors.index.json']:
        if sha(snapshot/name) != sha(alias/name):
            raise ValueError(f'subject cache aliases differ: {name}')
        model_files[str(snapshot/name)] = sha(snapshot/name)
    weight_files = sorted(set(read_json(snapshot/'model.safetensors.index.json')['weight_map'].values()))
    for name in weight_files:
        if (snapshot/name).resolve() != (alias/name).resolve():
            # Some caches duplicate identical blobs across repository aliases.
            if sha(snapshot/name) != sha(alias/name):
                raise ValueError('subject aliases have different weight content')
    for w in range(4):
        m = read_json(source/f'generations/l1_s{w}_manifest.json')
        if m['status'] != 'COMPLETE' or m['missing_records'] or m['layer'] != 12 or m['temperature'] != 0 or m['max_new_tokens'] != 256:
            raise ValueError('invalid source generation contract')
        authenticate(m['private_records'], m['private_records_sha256'])
    old = []
    for r in rows(source/'generations/l1_private_merged.jsonl'):
        if r['domain'] != 'a_hard' or r['intervention'] not in ARMS[:2]:
            continue
        q = test[r['qid']]
        if r['context'] != q['a_hard_context'] or r['question'] != q['question'] or r['gold_answer'] != q['gold_answer']:
            raise ValueError('source generation/input mismatch')
        if r['signed_alpha'] != (0.0 if r['intervention'] == 'baseline' else -2.0):
            raise ValueError('source alpha mismatch')
        old.append(r)
    if len(old) != 37858 or len({(r['qid'], r['intervention']) for r in old}) != 37858:
        raise ValueError('incomplete old arms')
    old_ids = {r['blind_id'] for r in old}
    old_judgments = []
    from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT
    for w in range(2):
        m = read_json(source/f'judgments/l1_judge_worker{w}_manifest.json')
        require_complete(source/f'judgments/l1_judge_worker{w}_manifest.json', m['output'], m['input'])
        if m['model'] != c['judge']['primary_model'] or m['prompt_sha256'] != hash_text(OUTPUT_SYSTEM_PROMPT) or m['max_new_tokens'] != 220:
            raise ValueError('old judge differs from frozen evaluator')
        old_judgments.extend(validate_judgment(j) for j in rows(m['output']) if j['blind_id'] in old_ids)
    if set(unique(old_judgments, 'blind_id')) != old_ids:
        raise ValueError('incomplete old judgments')

    blind = []
    mapping = []
    for q, r in construct.items():
        bid = hash_text('cycle10m-correctness|' + q)[:24]
        blind.append({'blind_id': bid, 'question': r['question'], 'gold_answer': r['gold_answer'],
                      'gold_aliases': r['gold_aliases'], 'model_output': r['output'][:4000]})
        mapping.append({'qid': q, 'blind_id': bid, 'output_sha256': hash_text(r['output'])})
    blind.sort(key=lambda r: r['blind_id'])
    write_rows(root/'data/construction_input.jsonl', blind)
    write_rows(root/'data/construction_key.jsonl', mapping)
    write_rows(root/'data/test_records.jsonl', test.values())
    write_rows(root/'data/reused_private.jsonl', old)
    write_rows(root/'data/reused_primary.jsonl', old_judgments)
    replay_qid = min(test, key=lambda q: hash_text('cycle10m-runtime-replay|' + q))
    artifact_hashes = {str(p): sha(p) for p in (root/'data').glob('*.jsonl')}
    manifest = {'status': 'COMPLETE', 'construction_count': 200, 'test_count': 18929,
                'reused_generation_count': len(old), 'reused_judgment_count': len(old_judgments),
                'qid_overlap': 0, 'question_overlap': 0, 'ser_reconstruction_max_abs_error': discrepancy,
                'ser_class_counts': [65, 135], 'replay_qid': replay_qid,
                'input_sha256': c['hashes'], 'artifact_sha256': artifact_hashes,
                'subject_snapshot': str(snapshot), 'subject_metadata_sha256': model_files,
                'subject_weight_blobs': {n: str((snapshot/n).resolve()) for n in weight_files}}
    immutable_json(root/'data/preparation_manifest.json', manifest)
    own = sorted(Path('scripts').glob('*cycle10m*.py'))
    seal = {'config_sha256': sha(cfg), 'code_sha256': {str(p): sha(p) for p in [*own, *map(Path, DEPENDENCIES)]},
            'versions': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'scipy', 'transformers', 'transformer-lens']},
            'correctness_prompt_sha256': hash_text(CORRECTNESS_PROMPT)}
    immutable_json(root/'runtime/source_seal.json', seal)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ('input_sha256', 'artifact_sha256', 'subject_weight_blobs', 'subject_metadata_sha256')}, indent=2))


def fit(cfg):
    import torch
    c, root = config(cfg)
    require_seal(c, root, cfg)
    path = root/'judgments/construction_correctness.jsonl'
    require_complete(root/'judgments/construction_manifest.json', path, root/'data/construction_input.jsonl')
    js = unique(rows(path), 'blind_id')
    mapping = {r['qid']: r['blind_id'] for r in rows(root/'data/construction_key.jsonl')}
    cache = torch.load(c['construction']['activations'], map_location='cpu', weights_only=True)
    labels = unique(rows(c['construction']['labels']), 'qid')
    ids = cache['qids']
    correct = []
    incorrect = []
    for i, q in enumerate(ids):
        j = js[mapping[q]]
        if j['parse_ok'] is not True or type(j['correct']) is not bool:
            raise ValueError('invalid construction correctness label')
        (correct if j['correct'] else incorrect).append(i)
    if min(len(correct), len(incorrect)) < c['construction']['minimum_class_count']:
        atomic_json(root/'directions/manifest.json', {'status': 'STOP_SMALL_CLASS', 'correct': len(correct), 'incorrect': len(incorrect)})
        raise RuntimeError('frozen minimum class-count gate failed')
    h = cache['resid'][12].float()
    raw = h[incorrect].mean(0) - h[correct].mean(0)
    norm = float(raw.norm())
    if not torch.isfinite(raw).all() or norm <= 1e-8:
        raise ValueError('invalid/degenerate correctness direction')
    out = root/'directions/correctness.pt'
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        existing = torch.load(out, map_location='cpu', weights_only=True)
        if not torch.equal(existing['raw_direction'], raw):
            raise ValueError('refusing to replace frozen direction')
    else:
        torch.save({'raw_direction': raw, 'unit_direction': raw/norm, 'layer': 12,
                    'position': 'last_prompt_token', 'adverse_class': 'incorrect',
                    'correct_qids': [ids[i] for i in correct], 'incorrect_qids': [ids[i] for i in incorrect]}, out)
    ser = torch.load(c['construction']['ser_direction'], map_location='cpu', weights_only=True)['vectors'][12].float()
    contingency = Counter(f'{labels[q]["label"]}/{"correct" if js[mapping[q]]["correct"] else "incorrect"}' for q in ids)
    m = {'status': 'COMPLETE', 'count': len(ids), 'n_correct': len(correct), 'n_incorrect': len(incorrect),
         'raw_norm': norm, 'unit_norm': float((raw/norm).norm()), 'cosine_to_vnat': float(torch.nn.functional.cosine_similarity(raw, ser, dim=0)),
         'label_contingency': dict(contingency), 'direction_sha256': sha(out),
         'labels_sha256': sha(path), 'activations_sha256': sha(c['construction']['activations']), 'config_sha256': sha(cfg)}
    immutable_json(root/'directions/manifest.json', m)
    print(json.dumps(m, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--stage', choices=['prepare', 'fit'], required=True)
    args = p.parse_args()
    {'prepare': prepare, 'fit': fit}[args.stage](args.config)
