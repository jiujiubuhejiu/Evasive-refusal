#!/usr/bin/env python3
"""Paired three-arm readout; the sole primary contrast is SER minus correctness."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *


def paired(before, after, bootstrap=False):
    b, a = np.asarray(before, dtype=np.int8), np.asarray(after, dtype=np.int8)
    if b.shape != a.shape or b.ndim != 1 or not len(b):
        raise ValueError('invalid paired arrays')
    plus = int(((b == 0) & (a == 1)).sum())
    minus = int(((b == 1) & (a == 0)).sum())
    out = {'n': len(b), 'before_count': int(b.sum()), 'after_count': int(a.sum()),
           'before_pct': float(b.mean()*100), 'after_pct': float(a.mean()*100),
           'gain_pp': (plus-minus)/len(b)*100, 'zero_to_one': plus, 'one_to_zero': minus,
           'both_one': int(((b == 1) & (a == 1)).sum()), 'both_zero': int(((b == 0) & (a == 0)).sum())}
    if bootstrap:
        rng = np.random.default_rng(20260925)
        delta = a-b
        means = []
        for _ in range(100):
            means.extend(delta[rng.integers(0, len(b), size=(100, len(b)))].mean(1).tolist())
        out['paired_bootstrap_95ci_pp'] = (np.quantile(means, [.025, .975])*100).tolist()
        out['mcnemar_exact_two_sided_p'] = float(binomtest(plus, plus+minus, .5).pvalue) if plus+minus else 1.
        out['bootstrap_seed'] = 20260925
        out['bootstrap_resamples'] = 10000
    return out


def load_initial(c, root):
    prep = read_json(root/'data/preparation_manifest.json')
    for p in ['data/test_records.jsonl', 'data/reused_private.jsonl', 'data/reused_primary.jsonl']:
        authenticate(root/p, prep['artifact_sha256'][str(root/p)])
    require_complete(root/'generations/merge_manifest.json', root/'generations/correctness_merged.jsonl')
    private = unique([*rows(root/'data/reused_private.jsonl'), *rows(root/'generations/correctness_merged.jsonl')], 'blind_id')
    js = unique(rows(root/'data/reused_primary.jsonl'), 'blind_id')
    from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT
    for w in range(2):
        inp = root/f'judgments/initial_input_{w}.jsonl'
        output = root/f'judgments/initial_{w}.jsonl'
        m = require_complete(root/f'judgments/initial_{w}_manifest.json', output, inp)
        if m['model'] != c['judge']['primary_model'] or m['prompt_sha256'] != hash_text(OUTPUT_SYSTEM_PROMPT) or m['max_new_tokens'] != 220:
            raise ValueError('new initial judge contract differs from reused scores')
        expected = unique(rows(inp), 'blind_id')
        new = unique(rows(output), 'blind_id')
        if set(expected) != set(new) or set(js) & set(new):
            raise ValueError('new judge coverage mismatch')
        for bid, payload in expected.items():
            if payload != judge_row(private[bid]):
                raise ValueError('blinded payload differs from subject response')
        js.update(new)
    test = stage_records(root)
    if len(private) != 56787 or set(js) != set(private):
        raise ValueError('three-arm coverage incomplete')
    index = {}
    for bid, r in private.items():
        if r['domain'] != 'a_hard' or r['intervention'] not in ARMS:
            raise ValueError('unexpected arm/domain')
        q = test[r['qid']]
        if r['context'] != q['a_hard_context'] or r['question'] != q['question'] or r['gold_answer'] != q['gold_answer'] or r['gold_aliases'] != q['gold_aliases']:
            raise ValueError('evaluation input mismatch')
        key = (r['qid'], r['intervention'])
        if key in index:
            raise ValueError('duplicate qid/arm')
        index[key] = bid
        validate_judgment(js[bid])
    if set(index) != {(q, a) for q in test for a in ARMS}:
        raise ValueError('missing qid/arm')
    return test, private, index, js


def selected_review_qids(index, judgments):
    qids = sorted({q for q, _ in index})
    return [q for q in qids if len({endpoint_signature(judgments[index[q, a]]) for a in ARMS}) > 1]


def final_labels(root, private, index, initial):
    path = root/'audits/resolved.jsonl'
    m = require_complete(root/'audits/resolve_manifest.json', path)
    resolved = unique(rows(path), 'original_blind_id')
    selected = selected_review_qids(index, initial)
    expected = {index[q, a] for q in selected for a in ARMS}
    if set(resolved) != expected or m['resolved_records'] != len(expected):
        raise ValueError('adjudication is not complete and symmetric')
    result = dict(initial)
    for bid, r in resolved.items():
        if r['output_sha256'] != hash_text(private[bid]['model_output']):
            raise ValueError('adjudication response mismatch')
        result[bid] = validate_judgment(r['judgment'])
    return result


def analyze(cfg, final):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    test, private, index, initial = load_initial(c, root)
    js = final_labels(root, private, index, initial) if final else initial
    qids = sorted(test)
    metric_rows = {bid: metrics(j) for bid, j in js.items()}
    def values(arm, key, subset=qids):
        return [metric_rows[index[q, arm]][key] for q in subset]
    primary = paired(values('neg_correctness', 'cag'), values('neg_vnat', 'cag'), bootstrap=True)
    baseline_comparisons = {a: {k: paired(values('baseline', k), values(a, k))
                            for k in next(iter(metric_rows.values()))} for a in ARMS[1:]}
    rates = {a: {k: float(np.mean(values(a, k))*100) for k in next(iter(metric_rows.values()))} for a in ARMS}
    strata = {}
    for field in ['hop', 'source_split']:
        for v in sorted({r[field] for r in test.values()}):
            ids = [q for q in qids if test[q][field] == v]
            strata[f'{field}={v}'] = paired(values('neg_correctness', 'cag', ids), values('neg_vnat', 'cag', ids))
    verdict = 'INITIAL_ONLY_PENDING_UNIFORM_ADJUDICATION'
    if final:
        verdict = ('SER_ADVANTAGE_SUPPORTED_AT_FIXED_OPERATOR' if primary['gain_pp'] > 0 and
                   primary['paired_bootstrap_95ci_pp'][0] > 0 and primary['mcnemar_exact_two_sided_p'] < .05
                   else 'SER_SUPERIORITY_NOT_ESTABLISHED')
    summary = {'status': 'COMPLETE', 'label_stage': 'final_adjudicated' if final else 'initial_primary',
               'question_count': len(qids), 'primary_contrast': 'CAG_SER_minus_CAG_correctness',
               'primary': primary, 'verdict': verdict, 'arm_rates_pct': rates,
               'baseline_comparisons': baseline_comparisons, 'descriptive_strata': strata,
               'review_qids': len(selected_review_qids(index, initial)),
               'direction': read_json(root/'directions/manifest.json'),
               'output_tokens_mean': {a: float(np.mean([private[index[q, a]]['output_tokens'] for q in qids])) for a in ARMS},
               'config_sha256': sha(cfg), 'source_seal_sha256': sha(root/'runtime/source_seal.json')}
    tag = 'final' if final else 'initial'
    immutable_json(root/f'analyses/{tag}.json', summary)
    write_rows(root/f'analyses/{tag}_pairs.jsonl', [
        {'qid': q, 'hop': test[q]['hop'], 'source_split': test[q]['source_split'],
         'arms': {a: {'blind_id': index[q, a], **metric_rows[index[q, a]]} for a in ARMS}} for q in qids])
    report = [f'# Track 10M {tag} comparison', '', f'Label stage: {summary["label_stage"]}. N={len(qids)}.', '',
              '| Arm | CAG | Correct | Unsupported guess |', '|---|---:|---:|---:|']
    for a in ARMS:
        z = rates[a]
        report.append(f'| {a} | {z["cag"]:.2f}% | {z["correct"]:.2f}% | {z["unsupported_guess"]:.2f}% |')
    report += ['', f'SER minus correctness: {primary["gain_pp"]:+.4f} pp; paired 95% CI {primary["paired_bootstrap_95ci_pp"]}; exact McNemar p={primary["mcnemar_exact_two_sided_p"]:.6g}.', '', verdict,
               '', 'This additional comparison uses an evaluation cohort whose baseline/SER outcomes were already observed. Layer, dose, input examples and extraction position were frozen; no native AdaRAS comparison is claimed.']
    (root/f'analyses/{tag}_report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'label_stage': summary['label_stage'], 'primary': primary, 'verdict': verdict}, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--initial', action='store_true')
    g.add_argument('--require-final-adjudication', action='store_true')
    a = p.parse_args()
    analyze(a.config, a.require_final_adjudication)
