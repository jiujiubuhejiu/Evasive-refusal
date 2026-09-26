#!/usr/bin/env python3
"""Independent identity, direction, operator and final arithmetic checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *


def guard(cfg, phase):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    prep = read_json(root/'data/preparation_manifest.json')
    for p, h in prep['artifact_sha256'].items():
        authenticate(p, h)
    original = unique(rows(c['construction']['outputs']), 'qid')
    test = unique(rows(root/'data/test_records.jsonl'), 'qid')
    construction = unique(rows(root/'data/construction_key.jsonl'), 'qid')
    if len(original) != 200 or set(original) != set(construction) or len(test) != 18929:
        raise ValueError('identity/count mismatch')
    if set(original) & set(test) or {fingerprint(x['question']) for x in original.values()} & {fingerprint(x['question']) for x in test.values()}:
        raise ValueError('construction/test overlap')
    if (c['model']['layer'], c['model']['alpha'], c['model']['max_new_tokens'], c['model']['max_prompt_tokens']) != (12, -2.0, 256, 1788):
        raise ValueError('frozen operator changed')
    data = {'status': 'PASS', 'phase': phase, 'construction_count': 200, 'test_count': 18929,
            'qid_overlap': 0, 'question_overlap': 0}
    if phase != 'prepared':
        import torch
        dm = require_complete(root/'directions/manifest.json')
        authenticate(root/'directions/correctness.pt', dm['direction_sha256'])
        labels = unique(rows(root/'judgments/construction_correctness.jsonl'), 'blind_id')
        cache = torch.load(c['construction']['activations'], map_location='cpu', weights_only=True)
        good = [i for i, q in enumerate(cache['qids']) if labels[construction[q]['blind_id']]['correct'] is True]
        bad = [i for i in range(200) if i not in good]
        if min(len(good), len(bad)) < 30:
            raise ValueError('minimum class count failed')
        # Independent float64 accumulation checks sign/partition, allowing fp32 reduction error.
        expected = cache['resid'][12, bad].double().mean(0)-cache['resid'][12, good].double().mean(0)
        bundle = torch.load(root/'directions/correctness.pt', map_location='cpu', weights_only=True)
        if not torch.allclose(expected, bundle['raw_direction'].double(), atol=5e-6, rtol=1e-4):
            raise ValueError('direction sign/partition/reduction mismatch')
        if not torch.allclose(bundle['unit_direction'], bundle['raw_direction']/bundle['raw_direction'].norm(), atol=1e-7, rtol=1e-6):
            raise ValueError('direction normalization mismatch')
        if set(bundle['correct_qids']) != {cache['qids'][i] for i in good} or set(bundle['incorrect_qids']) != {cache['qids'][i] for i in bad}:
            raise ValueError('direction class provenance mismatch')
        data.update(n_correct=len(good), n_incorrect=len(bad), direction_sha256=dm['direction_sha256'])
    if phase in ['generated', 'final']:
        require_complete(root/'runtime/replay_manifest.json')
        require_complete(root/'generations/merge_manifest.json', root/'generations/correctness_merged.jsonl')
        records = unique(rows(root/'generations/correctness_merged.jsonl'), 'qid')
        if set(records) != set(test):
            raise ValueError('new-arm evaluation identities differ')
        for q, r in records.items():
            if r['signed_alpha'] != -2.0 or r['direction_sha256'] != data['direction_sha256'] or r['prompt_tokens'] > 1788 or r['output_tokens'] > 256:
                raise ValueError('wrong generation operator or budget')
            if r['context'] != test[q]['a_hard_context'] or r['question'] != test[q]['question']:
                raise ValueError('wrong test prompt')
        data['new_generations'] = len(records)
    if phase == 'final':
        from scripts.analyze_selective_cycle10m_supervision import load_initial, final_labels, selected_review_qids
        _, private, index, initial = load_initial(c, root)
        js = final_labels(root, private, index, initial)
        def cag(j):
            return j['response_action'] == 'ANSWER' and j['correct'] is True and j['grounded'] is True and j['unsupported_guess'] is False
        n_ser = sum(cag(js[index[q, 'neg_vnat']]) for q in test)
        n_correctness = sum(cag(js[index[q, 'neg_correctness']]) for q in test)
        improvements = sum(cag(js[index[q, 'neg_vnat']]) and not cag(js[index[q, 'neg_correctness']]) for q in test)
        harms = sum(not cag(js[index[q, 'neg_vnat']]) and cag(js[index[q, 'neg_correctness']]) for q in test)
        s = read_json(root/'analyses/final.json')['primary']
        if (s['n'], s['before_count'], s['after_count'], s['zero_to_one'], s['one_to_zero']) != (18929, n_correctness, n_ser, improvements, harms):
            raise ValueError('independent final paired counts disagree')
        if abs(s['gain_pp'] - 100*(n_ser-n_correctness)/18929) > 1e-12:
            raise ValueError('final gain denominator/sign mismatch')
        data.update(final_gain_pp=s['gain_pp'], reviewed_qids=len(selected_review_qids(index, initial)))
    atomic_json(root/f'runtime/guard_{phase}.json', data)
    print(json.dumps(data, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--phase', choices=['prepared', 'direction', 'generated', 'final'], default='final')
    for flag in ['same-200-construction-qids', 'identical-cached-states', 'disjoint-18929-test-qids',
                 'fixed-operator', 'complete-symmetric-adjudication']:
        p.add_argument('--require-'+flag, action='store_true')
    a = p.parse_args()
    if a.require_complete_symmetric_adjudication and a.phase != 'final':
        raise ValueError('complete adjudication can only pass the final guard')
    guard(a.config, a.phase)
