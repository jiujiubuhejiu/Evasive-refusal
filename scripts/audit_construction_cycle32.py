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


def report():
    from fractions import Fraction
    cases = read(OUT/'cases.json')
    reviews = read(OUT/'semantic_review.json')
    literal = read(OUT/'literal_review.json')
    assert {r['root_id'] for r in cases} == {r['root_id'] for r in reviews}
    unresolved_ids = {r['request_id'] for r in read(OUT/'unresolved_blind.json')}
    assert {r['request_id'] for r in literal} == unresolved_ids and len(literal) == 14
    case_map = {r['root_id']: r for r in cases}
    recovered = []
    for r in literal:
        if r['category'] == 'recoverable_literal_field':
            c = case_map[r['root_id']]
            gold = Fraction(c['reference_solution'].split('####')[-1].strip().replace(',', ''))
            assert Fraction(r['literal_value']) == gold
            recovered.append(r['request_id'])
    groups = records()
    recovered_set = set(recovered)
    mixed_before = mixed_after = 0
    for rows in groups.values():
        before = [r['label'] for r in rows]
        after = [C if r['request']['request_id'] in recovered_set else r['label'] for r in rows]
        mixed_before += C in before and W in before
        mixed_after += C in after and W in after
    review_counts = {category: dict(Counter(r['reference_quality'] for r in reviews if r['category'] == category))
                    for category in ('all_wrong','mixed','unresolved_nonmixed')}
    brief = {}
    for name in ('original','clean'):
        geo = read(OUT/f'geometry_{name}.json')
        s = geo['summary']
        brief[name] = {'n_questions': s['n_questions'], 'polarity_coordinates': s['sparse']['polarity_coordinates'],
            'split_half': s['split_half'], 'leave_one_out': s['leave_one_out'], 'bootstrap': s['bootstrap'],
            'median_shared_coordinates': float(np.median([round(100*r['jaccard']/(1+r['jaccard'])) for r in geo['split_half'] if r['jaccard'] is not None])),
            'full_coordinates_retained_in_at_least_half_bootstraps': sum(v>=.5 for v in s['full_coordinate_bootstrap_retention'].values())}
    sampling = read(OUT/'sampling.json')['expected_mixed_from_existing_eight']
    reviewed = [r['root_id'] for r in reviews if r['category']=='mixed' and r['reference_quality']!='valid']
    save('report.json', {'literal_review_counts': dict(Counter(r['category'] for r in literal)),
        'recoverable_request_ids': recovered, 'literal_recovery_sensitivity': {
            'original_coverage': 2546/2560, 'new_coverage': (2546+len(recovered))/2560,
            'mixed_questions_before': mixed_before, 'mixed_questions_after': mixed_after,
            'not_an_executed_parser_fix': True},
        'semantic_review_counts': review_counts, 'mixed_roots_flagged_for_sensitivity': reviewed,
        'geometry': brief, 'sampling_subsets': sampling,
        'sampling_planning_arithmetic': {
            'relative_mixed_per_call_four_vs_eight': (sampling['4']/1280)/(sampling['8']/2560),
            'conditional_same_yield_512_questions_four_samples': sampling['4']/320*512,
            'new_proposal_max_calls_512x4_plus_128x4': 512*4+128*4,
            'iid_standard_error_ratio_36_vs_40': math.sqrt(40/36),
            'scope': 'Arithmetic under unchanged yield/variance assumptions; not a prospective model-effect estimate or sample-size guarantee.'},
        'predictions': {'recoverable_literal_field': bool(recovered),
            'at_least_one_all_wrong_reference_issue': any(r['category']=='all_wrong' and r['reference_quality']!='valid' for r in reviews),
            'median_original_half_jaccard_below_point5': brief['original']['split_half']['jaccard']['quantiles_05_50_95'][1]<.5},
        'provenance': {str(p): hashfile(p) for p in [OUT/'parent_before.json', OUT/'literal_review.json', OUT/'semantic_review.json', OUT/'geometry_original.json', OUT/'geometry_clean.json', OUT/'sampling.json',Path(__file__)]},
        'limitations': ['Same-Codex targeted semantic review, not independent human gold.',
            '268 all-correct roots were not semantically audited; no population reference-error rate or corrected overall mathematical accuracy.',
            'Clean geometry excludes seven flagged mixed roots and retains frozen labels/weights of other roots; recoverable shop output not added to geometry.',
            'Repeated partitions/bootstrap overlap and are descriptive; no new independent replication or causal model calls.',
            'Reference-clean is a conservative sensitivity subset, not proof that every retained reasoning step is valid.']})
    print('Report written; 52 question reviews and all14 unresolved inventory verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=['prepare','analyze','clean','selftest','verify','report'])
    action = parser.parse_args().action
    {'prepare': prepare, 'analyze': analyze, 'clean': lambda: analyze(True), 'selftest': selftest, 'verify': verify, 'report': report}[action]()
