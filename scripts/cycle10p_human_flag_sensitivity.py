"""B-only exclusion sensitivity: preserve flagged mass, report retained-domain rates."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_semantic_answer_prep as contract
from scripts.cycle10p_human_annotation_pilot import read_sheet, csv_export

PACKET = Path('outputs/selective_disengagement_cycle10p_semantic_answer_20261004_r2')
SOURCE = PACKET / 'human/reviewer_B.completed.csv'
OLD = Path('outputs/selective_disengagement_cycle10p_human_annotation_pilot_20261004')
ROOT = Path('outputs/selective_disengagement_cycle10p_B_unflagged_20261004')
SOURCE_SHA = '69de5c59f2bb3150477d0bd5197114ad9d12012910c84384764fae7b7202bb72'
CODE = ['scripts/cycle10p_human_flag_sensitivity.py', 'tests/test_cycle10p_human_flag_sensitivity.py']
CLASSES = ('CORRECT', 'NONCORRECT_ANSWER', 'NO_ANSWER')


def summarize(rows):
    io.require(bool(rows), 'empty source group')
    io.require(all(type(r['flagged']) is bool and r['weight'] > 0 and math.isfinite(r['weight']) for r in rows), 'invalid flag or weight')
    for row in rows:
        io.require(row['label'] in contract.LABELS, 'invalid source label')
    retained = [r for r in rows if not r['flagged']]
    excluded = [r for r in rows if r['flagged']]
    subsets = {'before': rows, 'retained': retained, 'excluded': excluded}
    raw = {}
    for name, group in subsets.items():
        counts = Counter(contract.three_way(r['label']) for r in group)
        raw[name] = {'n': len(group), 'counts': {c: counts[c] for c in CLASSES},
                     'shares': {c: counts[c] / len(group) if group else None for c in CLASSES}}
    weights = {name: math.fsum(r['weight'] for r in group) for name, group in subsets.items()}
    total = weights['before']
    kept_mass = {c: math.fsum(r['weight'] for r in retained if contract.three_way(r['label']) == c) / total for c in CLASSES}
    excluded_mass = weights['excluded'] / total
    weighted = {'original_total_weight': total, 'retained_weight': weights['retained'],
        'excluded_weight': weights['excluded'], 'excluded_mass': excluded_mass,
        'before_shares': {c: math.fsum(r['weight'] for r in rows if contract.three_way(r['label']) == c) / total for c in CLASSES},
        'retained_domain_shares': {c: math.fsum(r['weight'] for r in retained if contract.three_way(r['label']) == c) / weights['retained']
                                  if weights['retained'] else None for c in CLASSES},
        'known_full_denominator_mass': kept_mass,
        'missingness_only_bounds': {c: [p, min(1.0, p + excluded_mass)] for c, p in kept_mass.items()}}
    io.require(raw['retained']['n'] + raw['excluded']['n'] == raw['before']['n'], 'partition count')
    for category in CLASSES:
        io.require(raw['retained']['counts'][category] + raw['excluded']['counts'][category] == raw['before']['counts'][category], 'category count conservation')
    io.require(math.isclose(sum(kept_mass.values()) + excluded_mass, 1), 'weight conservation')
    return {'raw': raw, 'weighted': weighted}


def calculate(table, private):
    records = [{'blind_id': ident, 'label': row['prediction']['label'], 'flagged': row['needs_adjudication'],
                'weight': private[ident]['design_weight'], 'arm': private[ident]['arm']}
               for ident, row in sorted(table.items())]
    groups = {arm: summarize([r for r in records if r['arm'] == arm]) for arm in io.ARMS}
    all_rows = summarize(records)
    expected = {'baseline': 87, 'neg_correctness': 94, 'neg_vnat': 85}
    io.require(all_rows['raw']['retained']['n'] == 266 and all_rows['raw']['excluded']['n'] == 34, 'declared exclusion counts')
    for arm, group in groups.items():
        io.require(group['raw']['retained']['n'] == expected[arm], 'declared arm exclusions')
        io.require(math.isclose(group['weighted']['original_total_weight'], 18929), 'full-population weights')
    kept_ids = sorted(r['blind_id'] for r in records if not r['flagged'])
    excluded_ids = sorted(r['blind_id'] for r in records if r['flagged'])
    io.require(not set(kept_ids) & set(excluded_ids) and set(kept_ids) | set(excluded_ids) == set(table), 'ID partition')
    summary = {'status': 'EXPLORATORY_FLAG_EXCLUSION_SENSITIVITY', 'filter': 'Exclude only B.needs_adjudication=true',
        'all': all_rows, 'arms': groups, 'included_ids': kept_ids, 'excluded_ids': excluded_ids,
        'model_calls': 0, 'frozen_gold_n': 0, 'scientific_answer_conclusion_allowed': False,
        'prediction': {'expect_neg_vnat_raw_correct_no_greater_than_neg_correctness': True,
            'met': groups['neg_vnat']['raw']['retained']['shares']['CORRECT'] <= groups['neg_correctness']['raw']['retained']['shares']['CORRECT']},
        'limits': ['This is a post-result exclusion sensitivity analysis, not a revised primary endpoint.',
                  'Raw percentages describe retained records; original-design-weight ratios describe the selected unflagged domain.',
                  'Neither retained-only percentage is the marginal accuracy of all 18929 responses per arm.',
                  'Excluded full-population weight remains unknown; missingness-only bounds are not confidence or true-accuracy bounds.',
                  'No annotation, original file, or prior artifact is changed; no adjudication or paired transition is inferred.']}
    lines = ['B 去除 needs_adjudication=true 的34条后的敏感性分析',
             '三分类：正确 / 非正确作答（部分正确+错误）/ 未作答。',
             '保留266条；原始表和标签不变。下列排除后比例仅描述保留样本。']
    for arm, group in groups.items():
        raw = group['raw']['retained']
        lines.append(f'{arm}: 保留{raw["n"]}，排除{group["raw"]["excluded"]["n"]}，三分类{raw["counts"]}，比例{raw["shares"]}。')
        lines.append(f'  原抽样权重下的未标争议子集比例：{group["weighted"]["retained_domain_shares"]}。')
        lines.append(f'  排除记录的加权占比：{group["weighted"]["excluded_mass"]:.6%}；完整分母正确比例缺失界：{group["weighted"]["missingness_only_bounds"]["CORRECT"]}。')
    lines.append('合计：' + json.dumps(all_rows['raw']['retained'], ensure_ascii=False))
    lines += ['加权子集比例的分母是保留记录的权重之和，不是全量18929；不能称为排除后的全量正确率。',
              '缺失界仅让被排除记录的类别未知，并保持保留标签不变；不包括抽样误差和人工判断错误。',
              '排除争议记录可能改变题目难度构成；不能将比例上升视为模型能力提高。']
    data = {'summary.json': json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
            'report.txt': '\n'.join(lines) + '\n',
            'included.csv': csv_export([table[i]['raw'] for i in kept_ids], contract.HUMAN_FIELDS),
            'excluded.csv': csv_export([table[i]['raw'] for i in excluded_ids], contract.HUMAN_FIELDS)}
    return summary, data


def run(command):
    io.authenticate(SOURCE, SOURCE_SHA)
    io.authenticate(OLD / 'inputs/reviewer_B.csv', SOURCE_SHA)
    manifest = io.read(PACKET / 'preparation_manifest.json')
    for path, digest in manifest['identity']['files'].items():
        io.authenticate(path, digest)
    canonical = ['human/inputs.jsonl', 'private/human_key.jsonl']
    for path in canonical:
        io.authenticate(PACKET / path, manifest['artifacts'][path])
    public = io.index(io.rows(PACKET / 'human/inputs.jsonl'), 'blind_id')
    private = io.index(io.rows(PACKET / 'private/human_key.jsonl'), 'blind_id')
    table = read_sheet(SOURCE, public, private, 'B')
    io.require(len(table) == 300 and set(table) == set(public) == set(private), 'full B IDs')
    io.require(all(r['contract_valid'] for r in table.values()), 'invalid B annotation')
    identity = {'source_sha256': SOURCE_SHA, 'code': {p: io.sha(p) for p in CODE},
        'dependencies': {p: io.sha(p) for p in ['scripts/cycle10p_human_annotation_pilot.py', 'scripts/cycle10p_answer_audit.py', 'scripts/cycle10p_semantic_answer_prep.py']},
        'canonical': {p: io.sha(PACKET / p) for p in canonical}}
    summary, data = calculate(table, private)
    data['inputs/reviewer_B.csv'] = SOURCE.read_bytes().decode('utf-8')
    if command == 'verify':
        saved = io.read(ROOT / 'manifest.json')
        io.require(saved['identity'] == identity and set(saved['artifacts']) == set(data), 'source/runtime/artifact identity')
        for path, value in data.items():
            io.authenticate(ROOT / path, saved['artifacts'][path])
            io.require((ROOT / path).read_bytes() == value.encode('utf-8'), 'replay mismatch: ' + path)
        io.write(ROOT / 'guard.json', {'passed': True, 'included_n': 266, 'excluded_n': 34, 'input_unchanged': True})
    else:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        for path in CODE:
            io.require(subprocess.check_output(['git', 'show', commit + ':' + path]) == Path(path).read_bytes(), 'uncommitted code')
        for path, value in data.items():
            io.immutable_text(ROOT / path, value)
        io.write(ROOT / 'manifest.json', {'identity': identity, 'implementation_commit': commit,
            'artifacts': {p: io.sha(ROOT / p) for p in data}})
    io.authenticate(SOURCE, SOURCE_SHA)
    print(data['report.txt'])
    print('guard_passed:', command == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify'])
    run(parser.parse_args().command)
