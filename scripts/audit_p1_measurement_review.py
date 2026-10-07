#!/usr/bin/env python3
"""Fixed, post-hoc numeric-field sensitivity audit; never rewrite P1 evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.boxed_field_contract import extract
from lazymode.reasoning_answer_contract import grade_answer
from lazymode.prefix_value_v2 import replay_policy

PARENT = Path('outputs/qwen_prefix_p1_v4')
ROOT = Path('outputs/p1_measurement_review')
SOURCES = [
    'scripts/audit_p1_measurement_review.py', 'lazymode/boxed_field_contract.py',
    'lazymode/reasoning_answer_contract.py', 'lazymode/prefix_value_v2.py',
    'configs/qwen_prefix_p1_v4.json',
]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + '\n'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def identity():
    files = sorted(p for p in PARENT.rglob('*') if p.is_file())
    records = sorted((PARENT/'records').glob('*/*.json'))
    require(len(records) == 422, 'Original complete inventory differs')
    require(not list((PARENT/'records/test').glob('*.json'))
            and not list((PARENT/'attempts/test').glob('*.json')), 'Protected test opened')
    return {
        'design': 'Single frozen boxed-field sensitivity, no model calls or policy search',
        'prediction': 'Selected P fit verified gain disappears under boxed-field extraction',
        'sources': {p: sha(p) for p in SOURCES},
        'original_files': {str(p): sha(p) for p in files},
    }, records


def summary(rs):
    labels = Counter(r['new_label'] for r in rs)
    return {'n': len(rs), 'labels': dict(labels),
            'accuracy': labels['CORRECT_COMMITTED']/len(rs),
            'coverage': 1-labels['UNRESOLVED']/len(rs),
            'mean_tokens': sum(r['total_tokens'] for r in rs)/len(rs)}


def pairs_summary(pairs):
    native, treated = zip(*pairs)
    b, t = summary(native), summary(treated)
    roots = {r['root_id'] for r in native}
    harms = {b['root_id'] for b, t in pairs
             if b['new_label'] == 'CORRECT_COMMITTED' and t['new_label'] != 'CORRECT_COMMITTED'}
    return {'native': b, 'policy': t, 'delta_accuracy': t['accuracy']-b['accuracy'],
            'token_ratio': t['mean_tokens']/b['mean_tokens'],
            'harm_roots': len(harms), 'roots': len(roots), 'harm_root_rate': len(harms)/len(roots),
            'transitions': dict(Counter(b['new_label']+' -> '+t['new_label'] for b, t in pairs))}


def calculate(paths):
    # Reference-free extraction of every record precedes opening the reference files.
    extracted = []
    for path in paths:
        r = read(path)
        parsed = extract(r['response'], r['stop_reason'])
        if parsed['span']:
            require(r['response'][slice(*parsed['span'])] == parsed['raw'], 'Literal span differs')
        require(sum(r['phases'][k] for k in ('thinking_tokens', 'answer_tokens', 'control_tokens'))
                == r['total_tokens'], 'Phase sum differs')
        extracted.append((path, r, parsed))
    gold = {}
    for stage in ('pilot', 'fit', 'calibration'):
        for line in (PARENT/f'data/{stage}.references.jsonl').read_text().splitlines():
            r = json.loads(line)
            gold[r['root_id']] = r['reference']['answer']
    rows, review = [], []
    for path, r, parsed in extracted:
        req = r['request']
        label = grade_answer(parsed, gold[req['root_id']])
        changed = (label != r['label'] or parsed['status'] != r['parsed']['status']
                   or parsed['value'] != r['parsed']['value'])
        row = {'request_id': r['request_id'], 'path': str(path), 'sha256': sha(path),
               'root_id': req['root_id'], 'stage': req['role'], 'name': req['name'],
               'old_label': r['label'], 'new_label': label, 'old_reason': r['parsed']['reason'],
               'old_value': r['parsed']['value'], 'new_parsed': parsed, 'changed': changed,
               'total_tokens': r['total_tokens'], 'charged_tokens': r['charged_tokens'],
               'phases': r['phases'], 'intervention': r['intervention']}
        rows.append(row)
        if changed:
            review.append({'request_id': r['request_id'], 'source_sha256': sha(path),
                           'response': r['response'], 'stop_reason': r['stop_reason']})
    by_id = {r['request_id']: r for r in rows}
    policy = read(PARENT/'reports/policy.json')
    fit = {}
    for arm in ('P', 'U'):
        pairs = []
        for path in sorted((PARENT/'families/fit').glob('*.json')):
            family = read(path)
            selected = replay_policy(family, policy[arm])
            pairs.append((by_id[family['native']['request_id']], by_id[selected['request_id']]))
        require(len(pairs) == 48, 'Fit denominator differs')
        fit[arm] = pairs_summary(pairs)
    calibration = {a: {} for a in ('N', 'P', 'U', 'R')}
    for r in rows:
        if r['stage'] == 'calibration':
            arm, seed = r['name'].split(':')
            calibration[arm][r['root_id'], seed] = r
    keys = sorted(calibration['N'])
    require(len(keys) == 48 and all(set(v) == set(keys) for v in calibration.values()),
            'Calibration blocks differ')
    comparisons = {a: pairs_summary([(calibration['N'][k], calibration[a][k]) for k in keys])
                   for a in ('P', 'U', 'R')}
    c = read('configs/qwen_prefix_p1_v4.json')
    f, p = fit['P'], comparisons['P']
    fit_gates = {'accuracy': f['delta_accuracy']+1e-12 >= c['policy']['fit_accuracy_gain'],
                 'cost': f['token_ratio'] <= c['policy']['fit_cost_ratio'],
                 'harm': f['harm_root_rate'] <= c['policy']['maximum_root_harm']}
    cal_gates = {'accuracy': p['delta_accuracy'] >= 0,
                 'cost': p['token_ratio'] <= c['policy']['calibration_cost_ratio'],
                 'harm': p['harm_root_rate'] <= c['policy']['maximum_root_harm'],
                 'coverage': all(summary(list(v.values()))['coverage'] >= c['guards']['coverage']
                                 for v in calibration.values())}
    per_arm = defaultdict(list)
    for r in rows:
        arm = r['name'].split(':')[-1] if r['stage'] != 'calibration' else r['name'].split(':')[0]
        if r['name'].startswith('replay-'):
            arm = 'replay'
        per_arm[r['stage']+'/'+arm].append(r)
    report = {'post_hoc_sensitivity_only': True, 'model_calls': 0, 'records': len(rows),
              'original_status': read(PARENT/'status.json'), 'old_labels_unchanged': True,
              'policy_refitted': False, 'test_attempts': 0,
              'label_transitions': dict(Counter(r['old_label']+' -> '+r['new_label'] for r in rows)),
              'changed_records': sum(r['changed'] for r in rows),
              'per_stage_arm': {k: summary(v) for k, v in per_arm.items()},
              'fit_fixed_policy': fit, 'calibration_vs_native': comparisons,
              'fit_sensitivity_gates': fit_gates, 'calibration_sensitivity_gates': cal_gates,
              'total_charged_tokens': sum(r['charged_tokens'] for r in rows),
              'total_complete_response_tokens': sum(r['total_tokens'] for r in rows),
              'prediction_supported': abs(f['delta_accuracy']) < 1e-12,
              'limitations': ['Alternative boxed-field endpoint; not an independent semantic gold standard.',
                              'No confirmatory replacement of historical CALIBRATION_NO_GO.',
                              'Reference-omitted manual review retains previous reviewer exposure.']}
    return {'records.json': rows, 'changed_field_review_packet.json': review, 'report.json': report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'verify'))
    args = parser.parse_args()
    manifest, paths = identity()
    if args.command == 'run':
        ROOT.mkdir(exist_ok=False)
        (ROOT/'manifest.json').write_text(encode(manifest))
    else:
        require(read(ROOT/'manifest.json') == manifest, 'Audit or parent identity changed')
    outputs = calculate(paths)
    for name, value in outputs.items():
        if args.command == 'run':
            with (ROOT/name).open('x') as f:
                f.write(encode(value))
        else:
            require((ROOT/name).read_text() == encode(value), 'Audit replay differs: '+name)
    require(identity()[0] == manifest, 'Original files changed during review')
    completed = {name: sha(ROOT/name) for name in ('manifest.json', *outputs)}
    if args.command == 'run':
        with (ROOT/'completed.json').open('x') as f:
            f.write(encode(completed))
    else:
        require(read(ROOT/'completed.json') == completed, 'Completion seal differs')
    require(sum(p.stat().st_size for p in ROOT.glob('*') if p.is_file()) <= 10*1024**2,
            'Audit size bound exceeded')
    print(encode(outputs['report.json']))


if __name__ == '__main__':
    main()
