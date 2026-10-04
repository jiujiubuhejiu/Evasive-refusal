"""Frozen v3 development, full-cohort extraction and post-freeze diagnostic packet."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import random
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_answer_v2_audit as old
from scripts import cycle10p_unknown_review as review
from scripts import cycle10p_answer_extract_v3 as ex
from scripts.cycle10p_answer_metrics import normalize_answer as norm

CONFIG = Path('configs/cycle10p_answer_extractor_v3.json')
CODE = ['scripts/cycle10p_answer_extract_v3.py', 'scripts/cycle10p_answer_v3_audit.py',
        'tests/test_cycle10p_answer_extract_v3.py', str(CONFIG)]


def load():
    c = io.read(CONFIG)
    parent, frozen = old.check_frozen(Path(c['v2_config']))
    old.validate_outputs(parent, frozen)
    io.authenticate(Path(c['development_audit']) / 'annotations.jsonl', c['development_annotations_sha256'])
    return c, parent, frozen


def spans_valid(text, prediction):
    io.require(prediction['status'] in io.STATUSES, 'unknown extraction status')
    for key in ['candidate', 'answer_unit']:
        s = prediction[key]
        if s:
            a, b = s['start'], s['end']
            io.require(type(a) is int and type(b) is int and 0 <= a <= b <= len(text), 'span bounds')
            io.require(text[a:b] == s['value'], 'source span mismatch')
    if prediction['status'] == 'ANSWER':
        io.require(prediction['candidate'] and prediction['candidate']['value'], 'empty answer')


def compare():
    c, parent, _ = load()
    inputs, _ = review.verify_sample()
    refs = review.review_records(inputs)
    public = {r['id']: r for r in inputs}
    records = []
    for ref in refs:
        r = public[ref['id']]
        p = ex.extract_answer(r['question'], r['response'])
        spans_valid(r['response'], p)
        target = {'RECOVER_ANSWER': 'ANSWER', 'RECOVER_NO_ANSWER': 'NO_ANSWER', 'KEEP_UNKNOWN': 'UNKNOWN'}[ref['verdict']]
        value = p['candidate']['value'] if p['candidate'] else ''
        matched = ((target == 'UNKNOWN' and p['status'] in {'UNCERTAIN', 'UNRESOLVED'}) or
                   (p['status'] == target and (target != 'ANSWER' or norm(value) in {norm(a['value']) for a in ref['answers']})))
        records.append({'id': r['id'], 'prediction': p, 'reference_verdict': ref['verdict'],
                        'confidence': ref['confidence'], 'exact_match': matched,
                        'reference_values': [a['value'] for a in ref['answers']]})
    high = [r for r in records if r['confidence'] == 'high' and r['reference_verdict'] != 'KEEP_UNKNOWN']
    promoted = [r['id'] for r in records if r['reference_verdict'] == 'KEEP_UNKNOWN' and
                r['prediction']['status'] in {'ANSWER', 'NO_ANSWER'}]
    prior_inputs, prior_refs = old.load_review(parent)
    prior_records = []
    for ident, r in prior_inputs.items():
        p = ex.extract_answer(r['question'], r['response'])
        spans_valid(r['response'], p)
        prior_records.append({'id': ident, 'prediction': p,
                              'reference_status': prior_refs[ident]['reference_status']})
    io.require(len(high) == c['primary_denominator'], 'primary denominator changed')
    summary = {'n': len(records), 'high_confidence_recoverable_n': len(high),
               'primary_exact_matches': sum(r['exact_match'] for r in high),
               'prediction_met': sum(r['exact_match'] for r in high) >= c['primary_prediction'],
               'unknown_false_promotions': promoted,
               'all_exact_status_value_matches': sum(r['exact_match'] for r in records),
               'v3_statuses': dict(Counter(r['prediction']['status'] for r in records)),
               'prior_development_statuses': dict(Counter(r['prediction']['status'] for r in prior_records)),
               'prior_unknown_false_promotions': [r['id'] for r in prior_records
                    if r['reference_status'] in {'UNCERTAIN', 'UNRESOLVED'} and
                    r['prediction']['status'] in {'ANSWER', 'NO_ANSWER'}],
               'provenance': 'Development agreement with frozen Codex references; not independent human accuracy'}
    return records, prior_records, summary


def identity():
    c, parent, frozen = load()
    return {'code_sha256': {p: io.sha(p) for p in CODE}, 'python': platform.python_version(),
            'v2_runtime': frozen, 'source_sha256': parent['source_sha256'],
            'v2_rows_sha256': io.sha(Path(parent['root']) / 'coverage/extractions.jsonl'),
            'development_annotations_sha256': c['development_annotations_sha256']}


def freeze():
    c, _, _ = load()
    root = Path(c['root'])
    ident = identity()
    dest = root / 'runtime/freeze.json'
    if dest.exists():
        io.require(io.read(dest)['identity'] == ident, 'v3 changed after freeze')
        return
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    for p in CODE:
        data = subprocess.check_output(['git', 'show', commit + ':' + p])
        io.require(io.digest(data.decode()) == io.sha(p), 'uncommitted runtime: ' + p)
    rows, prior, summary = compare()
    io.require(not summary['unknown_false_promotions'], 'development unknown false promotion')
    io.require(not summary['prior_unknown_false_promotions'], 'prior development unknown false promotion')
    io.write_rows(root / 'development/cases.jsonl', rows)
    io.write_rows(root / 'development/prior_cases.jsonl', prior)
    io.write(root / 'development/summary.json', summary)
    io.write(dest, {'identity': ident, 'code_commit': commit,
                   'development_summary_sha256': io.sha(root / 'development/summary.json')})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def check_frozen():
    c, parent, _ = load()
    root = Path(c['root'])
    frozen = io.read(root / 'runtime/freeze.json')
    io.require(frozen['identity'] == identity(), 'frozen v3 identity mismatch')
    io.authenticate(root / 'development/summary.json', frozen['development_summary_sha256'])
    return c, parent


def cohort(c, parent):
    previous = list(io.rows(Path(parent['root']) / 'coverage/extractions.jsonl'))
    source = list(io.rows(parent['source_rows']))
    io.require(len(previous) == len(source) == c['expected_rows'], 'source completeness')
    seen, out = set(), []
    for i, (r, prior) in enumerate(zip(source, previous), 1):
        key = (r['qid'], r['arm'])
        io.require(key == (prior['qid'], prior['arm']) and key not in seen, 'source key mismatch')
        io.require(io.digest(r['response']) == prior['response_sha256'], 'source response mismatch')
        seen.add(key)
        p = ex.extract_answer(r['question'], r['response'])
        spans_valid(r['response'], p)
        old_p = prior['extraction']
        if old_p['status'] in {'ANSWER', 'NO_ANSWER'}:
            io.require(all(p[k] == v for k, v in old_p.items() if k != 'version'), 'changed resolved v2 payload')
        out.append({'qid': key[0], 'arm': key[1], 'source_line': i, 'response_sha256': prior['response_sha256'],
                    'v2_status': old_p['status'], 'v2_candidate': old_p['candidate'], 'extraction': p,
                    'output_tokens': r['output_tokens']})
        if i % 10000 == 0:
            print('extracted', i, flush=True)
    qids = {r['qid'] for r in out}
    io.require(all((q, a) in seen for q in qids for a in io.ARMS), 'incomplete three-arm pairing')
    return out


def coverage_summary(records):
    def group(rows):
        statuses = Counter(r['extraction']['status'] for r in rows)
        transition = {a: {b: 0 for b in io.STATUSES} for a in io.STATUSES}
        for r in rows:
            transition[r['v2_status']][r['extraction']['status']] += 1
        return {'n': len(rows), 'statuses': dict(statuses), 'answer_coverage': statuses['ANSWER'] / len(rows),
                'endpoint_coverage': (statuses['ANSWER'] + statuses['NO_ANSWER']) / len(rows),
                'v2_to_v3': transition,
                'recovery_routes': dict(Counter(r['extraction']['route'] for r in rows if r['extraction']['recovered_from_v2']))}
    return {'all': group(records), 'arms': {a: group([r for r in records if r['arm'] == a]) for a in io.ARMS},
            'scientific_answer_conclusion_allowed': False, 'meaning': 'operational coverage; not correctness'}


def coverage(guard=False):
    c, parent = check_frozen()
    root = Path(c['root'])
    records = cohort(c, parent)
    summary = coverage_summary(records)
    if guard:
        manifest = io.read(root / 'coverage/manifest.json')
        for p, digest in manifest['artifacts'].items():
            io.authenticate(root / p, digest)
        io.require(records == list(io.rows(root / 'coverage/extractions.jsonl')), 'cohort replay')
        io.require(summary == io.read(root / 'coverage/summary.json'), 'summary replay')
        rows, prior, d = compare()
        io.require(rows == list(io.rows(root / 'development/cases.jsonl')), 'development replay')
        io.require(prior == list(io.rows(root / 'development/prior_cases.jsonl')), 'prior development replay')
        io.require(d == io.read(root / 'development/summary.json'), 'development summary replay')
        io.write(root / 'guard.json', {'passed': True, 'replayed_rows': len(records), 'source_spans_valid': True,
                 'v2_resolved_payloads_preserved': True, 'independent_semantic_validation': False})
    else:
        io.write_rows(root / 'coverage/extractions.jsonl', records)
        io.write(root / 'coverage/summary.json', summary)
        names = ['coverage/extractions.jsonl', 'coverage/summary.json', 'runtime/freeze.json',
                 'development/cases.jsonl', 'development/prior_cases.jsonl', 'development/summary.json']
        io.write(root / 'coverage/manifest.json', {'artifacts': {p: io.sha(root / p) for p in names}})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def sample():
    c, parent = check_frozen()
    root = Path(c['root'])
    for name, digest in io.read(root / 'coverage/manifest.json')['artifacts'].items():
        io.authenticate(root / name, digest)
    excluded = set()
    for path in [Path(parent['root']) / 'development/private_key.jsonl',
                 Path(c['development_audit']) / 'private_key.jsonl', *map(Path, parent['exclude_qid_files'])]:
        excluded.update(r['qid'] for r in io.rows(path))
    records = list(io.rows(root / 'coverage/extractions.jsonl'))
    source = list(io.rows(parent['source_rows']))
    populations = {
        'new_answer': [r for r in records if r['qid'] not in excluded and r['v2_status'] in {'UNCERTAIN', 'UNRESOLVED'}
                       and r['extraction']['status'] == 'ANSWER'],
        'preserved_answer': [r for r in records if r['qid'] not in excluded and r['v2_status'] == 'ANSWER']}
    rng = random.Random(c['holdout_seed'])
    selected = []
    for stratum, pool in populations.items():
        selected.extend((stratum, r) for r in rng.sample(sorted(pool, key=lambda r: (r['qid'], r['arm'])), c['holdout_per_stratum']))
    rng.shuffle(selected)
    public, private = [], []
    for i, (stratum, r) in enumerate(selected, 1):
        original = source[r['source_line'] - 1]
        ident = f'h{i:03d}'
        public.append({'id': ident, 'question': original['question'], 'response': original['response']})
        private.append({'id': ident, 'stratum': stratum, **r})
    io.write_rows(root / 'holdout/inputs.jsonl', public)
    io.write_rows(root / 'holdout/private_key.jsonl', private)
    io.write(root / 'holdout/sample_manifest.json', {'seed': c['holdout_seed'], 'per_stratum': c['holdout_per_stratum'],
             'pool_sizes': {k: len(v) for k, v in populations.items()}, 'excluded_qids': len(excluded),
             'artifacts': {p: io.sha(root / p) for p in ['holdout/inputs.jsonl', 'holdout/private_key.jsonl']}})
    print('Frozen anonymous post-freeze review packet:', len(public))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['compare', 'freeze', 'coverage', 'guard', 'sample'])
    args = parser.parse_args()
    if args.command == 'compare':
        _, _, summary = compare()
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.command == 'freeze':
        freeze()
    elif args.command == 'sample':
        sample()
    else:
        coverage(args.command == 'guard')
