#!/usr/bin/env python3
"""Bounded, CPU-only audit of sealed Cycle31 construction; never writes a vector."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.sparse_correctness import construct, SOURCE_FILES
from lazymode.evidence_steering.contracts import GuardError

PARENT = Path('outputs/sparse_correctness_cycle31')
OUT = Path('outputs/construction_audit_cycle32')
C, W, U = 'CORRECT_COMMITTED', 'WRONG_COMMITTED', 'UNRESOLVED'


def read(p):
    return json.loads(Path(p).read_text())


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    with p.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def hashfile(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def inventory():
    paths = list(PARENT.rglob('*')) + [Path(p) for p in SOURCE_FILES]
    paths += [Path('configs/sparse_correctness_cycle31.json')]
    return {str(p): hashfile(p) for p in sorted(set(paths)) if p.is_file()}


def records():
    by = defaultdict(list)
    for p in sorted((PARENT/'records/construction').glob('*.json')):
        r = read(p)
        by[r['request']['root_id']].append(r)
    assert len(by) == 320 and all(len(v) == 8 for v in by.values())
    return by


def prepare():
    assert not OUT.exists(), 'Audit output already exists'
    save('parent_before.json', inventory())
    inputs = {r['root_id']: r for r in map(json.loads, (PARENT/'data/construction.inputs.jsonl').read_text().splitlines())}
    config = read('configs/sparse_correctness_cycle31.json')
    source = read(config['dataset']['path'])
    groups = records()
    mixed = {x['root_id'] for x in read(PARENT/'reports/fit.json')['included']}
    blind, cases = [], []
    for q, rs in sorted(groups.items()):
        labels = Counter(r['label'] for r in rs)
        category = 'mixed' if q in mixed else ('all_wrong' if labels[W] == 8 else ('unresolved_nonmixed' if labels[U] else 'all_correct'))
        for r in rs:
            if r['label'] == U:
                body = r['response'].split('</think>', 1)
                blind.append({'request_id': r['request']['request_id'], 'root_id': q,
                    'stop_reason': r['stop_reason'], 'reason': r['parsed']['reason'],
                    'answer_body': body[1] if len(body) == 2 else None,
                    'tail_without_close': r['response'][-2500:] if len(body) == 1 else None})
        if category != 'all_correct':
            src = source[inputs[q]['source_index']]
            views = []
            for r in sorted(rs, key=lambda x: x['request']['sample']):
                body = r['response'].split('</think>', 1)
                views.append({'request_id': r['request']['request_id'], 'sample': r['request']['sample'],
                    'label': r['label'], 'parsed': r['parsed'], 'tokens': r['total_tokens'],
                    'stop_reason': r['stop_reason'], 'answer_body': body[1] if len(body) == 2 else None})
            cases.append({'root_id': q, 'category': category, 'question': src['question'],
                          'reference_solution': src['answer'], 'labels': dict(labels), 'responses': views})
    assert len(blind) == 14
    save('unresolved_blind.json', blind)
    save('cases.json', cases)
    print(json.dumps({'cases': len(cases), 'categories': dict(Counter(x['category'] for x in cases)), 'unresolved': len(blind)}))


def choose(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def mixed_probability(labels, k):
    n = len(labels)
    c, w, u = (labels.count(x) for x in (C, W, U))
    return 1 - choose(n-c, k)/choose(n, k) - choose(n-w, k)/choose(n, k) + choose(u, k)/choose(n, k)


def cosine(a, b):
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a.ravel(), b.ravel()) / den) if den > 0 else None


def vector(p, n):
    raw = p.mean(axis=0) - n.mean(axis=0)
    polarity = int(np.count_nonzero(p.mean(axis=0) * n.mean(axis=0) < 0))
    try:
        v, details = construct(p, n, 50)
        return raw, v, details
    except GuardError as exc:
        return raw, None, {'polarity_coordinates': polarity, 'failure': str(exc)}


def compare(a, b):
    raw_a, v_a, _ = a
    raw_b, v_b, _ = b
    result = {'raw_cosine': cosine(raw_a, raw_b), 'sparse_cosine': None, 'jaccard': None}
    if v_a is not None and v_b is not None:
        aa, bb = set(np.flatnonzero(v_a)), set(np.flatnonzero(v_b))
        result.update(sparse_cosine=cosine(v_a, v_b), jaccard=len(aa & bb)/len(aa | bb))
    return result


def stats(values):
    valid = [x for x in values if x is not None]
    return {'n': len(valid), 'missing': len(values)-len(valid),
        'min': min(valid) if valid else None,
        'quantiles_05_50_95': np.quantile(valid, [.05,.5,.95]).tolist() if valid else None}


def geometry(excluded):
    inclusion = [r for r in read(PARENT/'reports/fit.json')['included'] if r['root_id'] not in excluded]
    qids, pos, neg = [], [], []
    for r in inclusion:
        qids.append(r['root_id'])
        for field, dest in [('positive', pos), ('negative', neg)]:
            arrays = [np.load(PARENT/'activations'/f'{rid}.npy', allow_pickle=False) for rid in r[field]]
            assert all(a.shape == (28, 6144) and np.isfinite(a).all() for a in arrays)
            dest.append(np.mean(arrays, axis=0))
    p, n = np.stack(pos), np.stack(neg)
    full = vector(p, n)
    loo = []
    for i, q in enumerate(qids):
        keep = np.arange(len(qids)) != i
        v = vector(p[keep], n[keep])
        loo.append({'removed': q, **compare(full, v), 'polarity_coordinates': v[2]['polarity_coordinates']})
    rng = np.random.default_rng(20261007)
    halves, boots = [], []
    retention = Counter()
    for rep in range(200):
        order = rng.permutation(len(qids)); cut = len(qids)//2
        a, b = order[:cut], order[cut:]
        assert not set(a) & set(b) and len(a)+len(b) == len(qids)
        va, vb = vector(p[a], n[a]), vector(p[b], n[b])
        halves.append({'replicate': rep, **compare(va, vb),
            'left_polarity': va[2]['polarity_coordinates'], 'right_polarity': vb[2]['polarity_coordinates']})
    for rep in range(200):
        ids = rng.integers(0, len(qids), len(qids)); v = vector(p[ids], n[ids])
        boots.append({'replicate': rep, **compare(full, v), 'polarity_coordinates': v[2]['polarity_coordinates']})
        if v[1] is not None:
            retention.update(map(int, np.flatnonzero(v[1])))
    d = p-n
    contribution = [{'root_id': q, 'contrast_norm': float(np.linalg.norm(x)),
        'cosine_to_full_raw': cosine(x, full[0]),
        'projection_fraction': float(np.dot(x.ravel(), full[0].ravel())/(len(qids)*np.sum(full[0]**2)))} for q, x in zip(qids, d)]
    summary = {'n_questions': len(qids), 'excluded': sorted(excluded), 'raw_norm': float(np.linalg.norm(full[0])),
        'sparse': full[2], 'leave_one_out': {}, 'split_half': {}, 'bootstrap': {},
        'full_coordinate_bootstrap_retention': {str(i): retention[i]/200 for i in full[2].get('selected_flat_indices', [])}}
    for name, rows in [('leave_one_out', loo), ('split_half', halves), ('bootstrap', boots)]:
        summary[name] = {field: stats([r[field] for r in rows]) for field in ['raw_cosine','sparse_cosine','jaccard']}
    return {'summary': summary, 'contributions': contribution, 'leave_one_out': loo, 'split_half': halves, 'bootstrap': boots}


def analyze(clean=False):
    excluded = set()
    if clean:
        for r in read(OUT/'semantic_review.json'):
            if r['reference_quality'] != 'valid':
                excluded.add(r['root_id'])
    result = geometry(excluded)
    save('geometry_clean.json' if clean else 'geometry_original.json', result)
    print(json.dumps(result['summary'], indent=2))
    if not clean:
        groups = records()
        expected = {str(k): sum(mixed_probability([r['label'] for r in rs], k) for rs in groups.values()) for k in (2,4,6,8)}
        save('sampling.json', {'expected_mixed_from_existing_eight': expected,
            'observed_question_outcome_histogram': dict(Counter(','.join(str(sum(r['label']==x for r in rs)) for x in (C,W,U)) for rs in groups.values())),
            'binary_iid_examples': {str(p): {str(k): 1-p**k-(1-p)**k for k in (2,4,8,16)} for p in (.01,.1,.25,.5,.75,.9,.99)},
            'warning': 'Subsample expectations are descriptive of these eight outputs, not prospective yields from further sampling.'})


def selftest():
    for labs in ([C]*8, [W]*8, [C]*3+[W]*4+[U], [C]*4+[U]*4):
        for k in (2,4,6,8):
            brute = np.mean([C in x and W in x for x in combinations(labs,k)])
            assert abs(brute-mixed_probability(list(labs),k)) < 1e-12
    p = np.tile(np.arange(1,61,dtype=np.float32),(6,1,1)); n = -p
    f = vector(p,n); assert f[1] is not None
    assert abs(compare(f,vector(p[:3],n[:3]))['sparse_cosine']-1) < 1e-6
    assert abs(compare(f,vector(n,p))['sparse_cosine']+1) < 1e-6
    assert vector(p,p)[1] is None and compare(vector(p,p),f)['sparse_cosine'] is None
    assert abs(sum(x for x in [np.dot(z.ravel(),f[0].ravel())/(6*np.sum(f[0]**2)) for z in p-n])-1)<1e-6
    print('PASS: subset enumeration, identical/opposite contrasts, polarity failure and contribution accounting')


def verify():
    before = read(OUT/'parent_before.json'); after = inventory()
    assert before == after, 'Parent changed during audit'
    save('verification.json', {'parent_files': len(before), 'changed': [], 'verified': True,
        'subject_calls': 0, 'candidate_exported': False})
    print('PASS: parent inventory unchanged')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare','analyze','clean','selftest','verify'])
    action = parser.parse_args().action
    {'prepare': prepare, 'analyze': analyze, 'clean': lambda: analyze(True), 'selftest': selftest, 'verify': verify}[action]()
