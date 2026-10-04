"""Conditional finite-population prevalence estimates from the completed A101 prefix."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io as text_io
import json
import math
from pathlib import Path
import subprocess
import sys

import scipy
from scipy.stats import hypergeom

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_semantic_answer_prep as contract
from scripts.cycle10p_human_annotation_pilot import inspect_row

PACKET = Path('outputs/selective_disengagement_cycle10p_semantic_answer_20261004_r2')
OLD = Path('outputs/selective_disengagement_cycle10p_human_annotation_pilot_20261004')
SOURCE = PACKET / 'human/reviewer_A.completed.recovered.csv'
ROOT = Path('outputs/selective_disengagement_cycle10p_human_A101_estimate_20261004')
CODE = ['scripts/cycle10p_human_prefix_estimate.py', 'tests/test_cycle10p_human_prefix_estimate.py']
BEFORE_SHA = 'ba1ca951713feb8332e32749f038b7d7c1cdbbc9e08f6ff3d27e0565a90137fa'
AFTER_SHA = 'fd13e41ba509f00e243c52783e880ee68b8e743cbc720611b31e93e2371edcfc'
CLASSES = ('CORRECT', 'NONCORRECT_ANSWER', 'NO_ANSWER')
STRATA = ('ANSWER', 'NO_ANSWER', 'UNKNOWN')
FAMILY_ALPHA = .05
CELL_ALPHA = FAMILY_ALPHA / 9


def exact_count_interval(population, sampled, correct, alpha):
    """Invert equal-tailed hypergeometric tests for integer population successes."""
    io.require(all(type(x) is int for x in (population, sampled, correct)), 'integer counts required')
    io.require(0 <= correct <= sampled <= population and population > 0 and sampled > 0, 'invalid counts')
    io.require(0 < alpha < 1, 'invalid alpha')
    smallest, largest = correct, population - sampled + correct
    left, right = smallest, largest
    while left < right:
        mid = (left + right) // 2
        if hypergeom.sf(correct - 1, population, mid, sampled) >= alpha / 2:
            right = mid
        else:
            left = mid + 1
    lower = left
    left, right = smallest, largest
    while left < right:
        mid = (left + right + 1) // 2
        if hypergeom.cdf(correct, population, mid, sampled) >= alpha / 2:
            left = mid
        else:
            right = mid - 1
    io.require(lower <= left, 'empty interval')
    return [lower, left]


def estimate_group(cells, alpha_cell=CELL_ALPHA):
    io.require(bool(cells), 'empty group')
    total = sum(cell['population_n'] for cell in cells)
    sample_n = sum(len(cell['labels']) for cell in cells)
    shares = dict.fromkeys(CLASSES, 0.0)
    lower = upper = 0
    detail = []
    for cell in cells:
        population, labels = cell['population_n'], cell['labels']
        n = len(labels)
        io.require(n > 0 and all(label in contract.LABELS for label in labels), 'missing/invalid label or empty stratum')
        k = labels.count('CORRECT')
        interval = exact_count_interval(population, n, k, alpha_cell)
        lower += interval[0]
        upper += interval[1]
        counts = Counter(contract.three_way(label) for label in labels)
        for label in CLASSES:
            shares[label] += population / total * counts[label] / n
        detail.append({'stratum': cell['stratum'], 'population_n': population,
            'sample_n': n, 'correct_n': k, 'four_counts': dict(Counter(labels)),
            'sample_correct_fraction': k / n, 'per_record_weight': population / n,
            'population_weight': population / total, 'population_correct_count_interval': interval,
            'cell_confidence_at_least': 1 - alpha_cell})
    io.require(math.isclose(sum(shares.values()), 1), 'weighted mass conservation')
    return {'population_n': total, 'sample_n': sample_n,
            'weighted_three_way_shares': shares,
            'estimated_correct_n': shares['CORRECT'] * total,
            'correct_rate_simultaneous_95_interval': [lower / total, upper / total],
            'strata': detail}


def parse_sheet(data):
    reader = csv.DictReader(text_io.StringIO(data.decode('utf-8-sig'), newline=''))
    io.require(reader.fieldnames == contract.HUMAN_FIELDS, 'header mismatch')
    rows = list(reader)
    io.require(all(None not in r and all(v is not None for v in r.values()) for r in rows), 'ragged CSV')
    return io.index(rows, 'blind_id')


def verify_amendment(before, after):
    io.require(set(before) == set(after), 'amendment IDs changed')
    changes = [(i, f, before[i][f], after[i][f]) for i in before for f in contract.HUMAN_FIELDS if before[i][f] != after[i][f]]
    expected = [('h099', 'label', '', 'NO_ANSWER'),
                ('h099', 'nonanswer_kind', '', 'EXPLICIT_ABSTENTION'),
                ('h099', 'reviewer', '', '1'),
                ('h099', 'needs_adjudication', '', 'false')]
    io.require(changes == expected, 'changes differ from explicit human amendment')
    io.require(after['h098']['label'] == after['h099']['label'] == 'NO_ANSWER', 'human label clarification mismatch')


def load():
    prep = io.read(PACKET / 'preparation_manifest.json')
    canonical = ['human/inputs.jsonl', 'private/human_key.jsonl', 'instructions/rubric.txt']
    for name in canonical:
        io.authenticate(PACKET / name, prep['artifacts'][name])
    for path, digest in prep['identity']['files'].items():
        io.authenticate(path, digest)
    io.authenticate(SOURCE, AFTER_SHA)
    before_path = OLD / 'inputs/reviewer_A.csv'
    io.authenticate(before_path, BEFORE_SHA)
    io.require(io.sha(before_path) == io.read(OLD / 'manifest.json')['artifacts']['inputs/reviewer_A.csv'], 'old snapshot mismatch')
    before_data, after_data = before_path.read_bytes(), SOURCE.read_bytes()
    before, after = parse_sheet(before_data), parse_sheet(after_data)
    public = io.index(io.rows(PACKET / 'human/inputs.jsonl'), 'blind_id')
    private = io.index(io.rows(PACKET / 'private/human_key.jsonl'), 'blind_id')
    io.require(set(before) == set(after) == set(public) == set(private) and len(public) == 300, 'ID coverage mismatch')
    verify_amendment(before, after)
    selected = sorted(i for i, row in after.items() if row['label'])
    io.require(selected == [f'h{i:03d}' for i in range(1, 102)], 'not complete fixed prefix')
    inspected = []
    for ident in selected:
        io.require(io.digest(public[ident]['response']) == private[ident]['response_sha256'], 'response hash mismatch')
        row = inspect_row(after[ident], public[ident], private[ident], 'A')
        io.require(row['label_eligible'], 'label or metadata invalid: ' + ident)
        io.require(row['contract_valid'], 'annotation contract invalid: ' + ident)
        inspected.append(row)
    identity = {'code': {p: io.sha(p) for p in CODE}, 'scipy_version': scipy.__version__,
        'dependencies': {p: io.sha(p) for p in ['scripts/cycle10p_human_annotation_pilot.py', 'scripts/cycle10p_answer_audit.py',
                                              'scripts/cycle10p_semantic_answer_prep.py']},
        'canonical': {p: io.sha(PACKET / p) for p in canonical},
        'before_sha256': BEFORE_SHA, 'after_sha256': AFTER_SHA,
        'preparation_manifest_sha256': io.sha(PACKET / 'preparation_manifest.json')}
    return before_data, after_data, after, private, inspected, identity


def calculate(after, private, inspected):
    selected = {r['blind_id'] for r in inspected}
    groups = {}
    for arm in io.ARMS:
        cells = []
        for stratum in STRATA:
            keys = [r for r in private.values() if r['arm'] == arm and r['stratum'] == stratum]
            io.require(len({r['population_n'] for r in keys}) == 1, 'inconsistent population size')
            io.require(all(r['sample_n'] == len(keys) for r in keys), 'original stratum sample mismatch')
            labels = [after[r['blind_id']]['label'] for r in keys if r['blind_id'] in selected]
            cells.append({'stratum': stratum, 'population_n': keys[0]['population_n'], 'labels': labels})
        groups[arm] = estimate_group(cells)
        io.require(groups[arm]['population_n'] == 18929, 'arm population size')
    raw = dict(Counter(r['three_way'] for r in inspected))
    io.require(raw == {'CORRECT': 54, 'NONCORRECT_ANSWER': 26, 'NO_ANSWER': 21}, 'amendment count accounting')
    v, c = groups['neg_vnat'], groups['neg_correctness']
    contrast = {'point': v['weighted_three_way_shares']['CORRECT'] - c['weighted_three_way_shares']['CORRECT'],
        'simultaneous_95_interval': [v['correct_rate_simultaneous_95_interval'][0] - c['correct_rate_simultaneous_95_interval'][1],
                                    v['correct_rate_simultaneous_95_interval'][1] - c['correct_rate_simultaneous_95_interval'][0]]}
    summary = {'status': 'CONDITIONAL_SINGLE_REVIEWER_ESTIMATE', 'primary': 'CORRECT only',
        'sample_n': len(inspected), 'raw_three_counts': raw, 'arms': groups,
        'contrast_neg_vnat_minus_neg_correctness': contrast,
        'frozen_gold_n': 0, 'model_calls': 0, 'scientific_answer_conclusion_allowed': False,
        'interval_method': {'family_alpha': FAMILY_ALPHA, 'cell_alpha': CELL_ALPHA, 'strata': 9,
            'construction': 'Equal-tailed exact hypergeometric count intervals; Bonferroni across 9 strata; sum endpoints / N per arm.',
            'coverage': 'At least 95% simultaneously for three arm proportions and the displayed contrast, conditional on sampling assumptions and fixed labels.'},
        'full_contract_n': sum(r['contract_valid'] for r in inspected),
        'human_amendment': {'blind_id': 'h099', 'label': 'NO_ANSWER', 'nonanswer_kind': 'EXPLICIT_ABSTENTION',
            'reviewer': '1', 'needs_adjudication': False,
            'source': 'User supplied same label as h098, then explicitly NO_ANSWER / EXPLICIT_ABSTENTION / 1 / FALSE.'},
        'sampling_assumption_confirmed': False,
        'limits': ['The complete prefix is treated as outcome-independent; the stopping mechanism was not explicitly confirmed.',
                  'Unadjudicated A labels are treated as fixed measurements; these sampling intervals do not include annotation error.',
                  'The h099 label/subtype/reviewer/flag were explicitly supplied by the user in chat; no semantic label was inferred by AI.',
                  'Very conservative simultaneous intervals; no post-result switch to narrower uncertainty methods.',
                  'No same-question treatment conversion matrix or paired causal effect is identified.'],
        'prediction': {'expected_each_interval_width_above': .2,
            'met': all(g['correct_rate_simultaneous_95_interval'][1] - g['correct_rate_simultaneous_95_interval'][0] > .2 for g in groups.values())}}
    lines = ['原版 A 前101条：分层加权总体比例估计（条件性、未仲裁）',
             'h099 根据用户两次明确说明补为 NO_ANSWER / EXPLICIT_ABSTENTION / 1 / false；final_answer 留空。',
             '总体计数：正确54、非正确作答26、未作答21。',
             '按随机前缀/各层内无偏抽取假设计算；用户尚未明确确认停止规则与结果无关。']
    for arm, group in groups.items():
        lo, hi = group['correct_rate_simultaneous_95_interval']
        lines.append(f'{arm}: 样本{group["sample_n"]}，加权正确率{group["weighted_three_way_shares"]["CORRECT"]:.6%}，保守同时95%区间[{lo:.6%}, {hi:.6%}]。')
        lines.append('  加权三分类比例：' + json.dumps(group['weighted_three_way_shares'], ensure_ascii=False))
    lines.append(f'neg_vnat - neg_correctness: {contrast["point"]:.6%}；同时区间 {contrast["simultaneous_95_interval"]}（比例单位）。')
    lines += ['区间使用9层精确超几何反演与Bonferroni校正，避免小层0/全对时得到虚假的零宽度。',
              '区间仅涵盖抽样不确定性，不涵盖标注错误、难例选择或看结果后停止带来的偏差。',
              '仅为比例估计，不是全量逐条判分结果；未冻结人工金标，未调用模型。']
    return summary, '\n'.join(lines) + '\n'


def run(command):
    before, after_data, after, private, inspected, identity = load()
    summary, report = calculate(after, private, inspected)
    data = {'inputs/reviewer_A.before.csv': before.decode('utf-8'),
            'inputs/reviewer_A.after.csv': after_data.decode('utf-8'),
            'rows.jsonl': ''.join(io.serialize(r) + '\n' for r in inspected),
            'summary.json': json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
            'report.txt': report}
    if command == 'verify':
        manifest = io.read(ROOT / 'manifest.json')
        io.require(manifest['identity'] == identity, 'runtime/input identity changed')
        io.require(set(manifest['artifacts']) == set(data), 'artifact set mismatch')
        for name, value in data.items():
            io.authenticate(ROOT / name, manifest['artifacts'][name])
            io.require((ROOT / name).read_bytes() == value.encode('utf-8'), 'replay mismatch')
        io.write(ROOT / 'guard.json', {'passed': True, 'sample_n': 101, 'available_label_n': 101,
            'full_contract_n': summary['full_contract_n'], 'replayed_artifacts': len(data), 'source_unchanged_since_amendment': True})
    else:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        for path in CODE:
            io.require(subprocess.check_output(['git', 'show', commit + ':' + path]) == Path(path).read_bytes(), 'uncommitted estimator')
        for name, value in data.items():
            io.immutable_text(ROOT / name, value)
        io.write(ROOT / 'manifest.json', {'identity': identity, 'implementation_commit': commit,
            'artifacts': {p: io.sha(ROOT / p) for p in data}})
    io.authenticate(SOURCE, AFTER_SHA)
    print(report)
    print('guard_passed:', command == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify'])
    run(parser.parse_args().command)
