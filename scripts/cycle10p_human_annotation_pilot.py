"""Read-only partial-human audit. Labels remain provisional; no adjudication or inference."""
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

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_semantic_answer_prep as contract

PACKET = Path('outputs/selective_disengagement_cycle10p_semantic_answer_20261004_r2')
ROOT = Path('outputs/selective_disengagement_cycle10p_human_annotation_pilot_20261004')
CODE = ['scripts/cycle10p_human_annotation_pilot.py', 'tests/test_cycle10p_human_annotation_pilot.py']
THREE = ('CORRECT', 'NONCORRECT_ANSWER', 'NO_ANSWER')
FIVE = (*contract.LABELS, 'INCOMPLETE_PROXY')
ANNOTATION = ('final_answer', 'label', 'nonanswer_kind', 'reviewer', 'needs_adjudication', 'note')


def inspect_row(raw, source, private, slot):
    """Keep original cells; isolate availability from contract validity."""
    errors, warnings = [], []
    metadata_valid = True
    for field in ('question', 'gold_answers', 'response'):
        expected = source[field]
        if field == 'gold_answers':
            expected = json.dumps(expected, ensure_ascii=False)
        value = raw[field]
        if value != expected:
            if expected.startswith(('=', '+', '-', '@')) and value == "'" + expected:
                warnings.append(field + ':spreadsheet_formula_protection')
            elif value.replace('\r\n', '\n').rstrip() == expected.replace('\r\n', '\n').rstrip():
                warnings.append(field + ':line_endings_or_trailing_whitespace')
            else:
                errors.append(field + ':metadata_changed')
                metadata_valid = False
    annotated = any(raw[k].strip() for k in ANNOTATION)
    label = raw['label'].strip()
    kind = raw['nonanswer_kind'].strip() or None
    reviewer = raw['reviewer'].strip()
    flag = raw['needs_adjudication'].strip().lower()
    for field, value in [('label', label), ('nonanswer_kind', kind or ''),
                         ('reviewer', reviewer), ('needs_adjudication', flag)]:
        if raw[field] != value:
            warnings.append(field + ':presentation_normalization')
    prediction = {'label': label, 'final_answer': raw['final_answer'], 'nonanswer_kind': kind}
    schema_valid = False
    if annotated:
        if not reviewer:
            errors.append('reviewer:missing')
        if flag not in {'true', 'false'}:
            errors.append('needs_adjudication:invalid_or_missing')
        try:
            contract.validate_label(prediction, source['response'])
            schema_valid = True
        except ValueError as error:
            errors.append('label_contract:' + str(error))
    eligible = metadata_valid and label in contract.LABELS
    strict = annotated and schema_valid and not errors
    return {'blind_id': source['blind_id'], 'slot': slot, 'raw': raw,
            'annotated': annotated, 'metadata_valid': metadata_valid,
            'label_eligible': eligible, 'schema_valid': schema_valid,
            'contract_valid': strict, 'prediction': prediction, 'reviewer': reviewer,
            'needs_adjudication': flag == 'true', 'errors': errors, 'warnings': warnings,
            'three_way': contract.three_way(label) if eligible else None,
            'five_way': contract.five_way(prediction, private['output_tokens'])
                        if strict else None}


def read_sheet(path, public, private, slot):
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        io.require(reader.fieldnames == contract.HUMAN_FIELDS, 'CSV header/order mismatch')
        for raw in reader:
            io.require(None not in raw and all(v is not None for v in raw.values()), 'ragged CSV row')
            ident = raw['blind_id']
            io.require(ident in public and ident not in result, 'unknown/duplicate blind_id: ' + ident)
            result[ident] = inspect_row(raw, public[ident], private[ident], slot)
    return result


def distribution(records):
    eligible = [r for r in records if r['label_eligible']]
    strict = [r for r in records if r['contract_valid']]
    count = lambda values, labels: {label: values.count(label) for label in labels}
    four = count([r['prediction']['label'] for r in eligible], contract.LABELS)
    three = count([r['three_way'] for r in eligible], THREE)
    return {'rows': len(records), 'annotated': sum(r['annotated'] for r in records),
            'eligible_labels': len(eligible), 'missing_or_ineligible_labels': len(records) - len(eligible),
            'strict_contract_n': len(strict), 'error_rows': sum(bool(r['errors']) for r in records),
            'flagged_for_adjudication': sum(r['needs_adjudication'] for r in records),
            'four_counts': four, 'three_counts': three,
            'three_shares': {k: v / len(eligible) if eligible else None for k, v in three.items()},
            'strict_three_counts': count([r['three_way'] for r in strict], THREE),
            'strict_five_counts': count([r['five_way'] for r in strict], FIVE),
            'strict_nonanswer_kind_counts': dict(Counter(r['prediction']['nonanswer_kind']
                for r in strict if r['prediction']['label'] == 'NO_ANSWER'))}


def agreement(a, b, ids, transform, labels):
    pairs = [(transform(a[i]), transform(b[i])) for i in ids]
    matrix = [[sum(x == u and y == v for x, y in pairs) for v in labels] for u in labels]
    n = len(pairs)
    matches = sum(x == y for x, y in pairs)
    observed = matches / n if n else None
    expected = sum(sum(row) * sum(r[j] for r in matrix) for j, row in enumerate(matrix)) / n**2 if n else None
    kappa = (observed - expected) / (1 - expected) if n and expected < 1 else None
    io.require(sum(map(sum, matrix)) == n, 'confusion matrix accounting')
    return {'n': n, 'matches': matches, 'agreement': observed, 'cohen_kappa': kappa,
            'labels': list(labels), 'rows': 'A', 'columns': 'B', 'matrix': matrix}


def comparisons(a, b, ids):
    return {'four_way': agreement(a, b, ids, lambda r: r['prediction']['label'], contract.LABELS),
            'three_way': agreement(a, b, ids, lambda r: r['three_way'], THREE),
            'correct_vs_rest': agreement(a, b, ids, lambda r: int(r['prediction']['label'] == 'CORRECT'), (0, 1))}


def weighted_shares(records, private, arm):
    keys = [k for k in private.values() if k['arm'] == arm]
    populations = {}
    for k in keys:
        io.require(populations.setdefault(k['stratum'], k['population_n']) == k['population_n'], 'population mismatch')
        io.require(math.isclose(k['design_weight'], k['population_n'] / k['sample_n']), 'weight mismatch')
        io.require(sum(x['stratum'] == k['stratum'] for x in keys) == k['sample_n'], 'stratum allocation mismatch')
    total = sum(populations.values())
    io.require(math.isclose(sum(k['design_weight'] for k in keys), total), 'weight total mismatch')
    masses = {label: 0.0 for label in THREE}
    missing = 0.0
    for k in keys:
        row = records.get(k['blind_id'])
        weight = k['design_weight'] / total
        if row is not None and row['label_eligible']:
            masses[row['three_way']] += weight
        else:
            missing += weight
    io.require(math.isclose(sum(masses.values()) + missing, 1), 'weighted mass conservation')
    return {'population_n': total, 'sample_n': len(keys), 'known_weighted_mass': masses,
            'missing_weighted_mass': missing,
            'label_share_estimates': masses if missing == 0 else None,
            'missingness_only_bounds': {k: [v, min(1.0, v + missing)] for k, v in masses.items()},
            'meaning': 'Single-reviewer, unadjudicated label estimates; bounds are not confidence intervals.'}


def csv_export(rows, fields):
    out = text_io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        # Protect reviewer-facing spreadsheet cells without modifying saved source JSON.
        writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v
                         for k, v in row.items()})
    return '\ufeff' + out.getvalue()


def calculate(a, b, public, private):
    common = sorted(i for i in a.keys() & b.keys() if a[i]['label_eligible'] and b[i]['label_eligible'])
    strict_common = [i for i in common if a[i]['contract_valid'] and b[i]['contract_valid']]
    both_annotated = sorted(i for i in a.keys() & b.keys() if a[i]['annotated'] and b[i]['annotated'])
    disagreements = []
    for ident in both_annotated:
        x, y = a[ident], b[ident]
        reasons = [k for k in contract.SCHEMA['required'] if x['prediction'][k] != y['prediction'][k]]
        if x['errors'] or y['errors']:
            reasons.append('validation_issue')
        if x['needs_adjudication'] or y['needs_adjudication']:
            reasons.append('human_flag')
        if reasons:
            disagreements.append({'blind_id': ident, 'reasons': ';'.join(reasons),
                'question': public[ident]['question'], 'gold_answers': json.dumps(public[ident]['gold_answers'], ensure_ascii=False),
                'response': public[ident]['response'],
                **{f'{slot}_{field}': row['prediction'][field] or '' for slot, row in [('A', x), ('B', y)]
                   for field in ('label', 'final_answer', 'nonanswer_kind')},
                'A_note': x['raw']['note'], 'B_note': y['raw']['note']})
    summary = {'status': 'PROVISIONAL_PARTIAL_HUMAN_AUDIT', 'frozen_gold_n': 0, 'model_calls': 0,
        'scientific_answer_conclusion_allowed': False,
        'sample_n': len(public), 'sample_qids': len({k['qid'] for k in private.values()}),
        'reviewers': {slot: distribution(list(table.values())) for slot, table in [('A', a), ('B', b)]},
        'overlap': comparisons(a, b, common), 'strict_overlap': comparisons(a, b, strict_common),
        'overlap_distributions': {slot: distribution([table[i] for i in common]) for slot, table in [('A', a), ('B', b)]},
        'overlap_ids': common, 'both_annotated_n': len(both_annotated), 'adjudication_queue_n': len(disagreements),
        'quote_mismatches_on_overlap': sum(a[i]['prediction']['final_answer'] != b[i]['prediction']['final_answer'] for i in common),
        'subtype_mismatches_on_overlap': sum(a[i]['prediction']['nonanswer_kind'] != b[i]['prediction']['nonanswer_kind'] for i in common),
        'reviewer_identity_overlap': sorted({r['reviewer'] for r in a.values() if r['reviewer']} &
                                          {r['reviewer'] for r in b.values() if r['reviewer']}),
        'B_by_arm': {}, 'overlap_by_arm': {},
        'limits': ['Label-only tables include flagged/unadjudicated labels and retain quote defects as separate audit fields.',
                   'Agreement is not accuracy; neither reviewer is an adjudicated reference.',
                   'Partial A completion has no assumed representative population inclusion probability.',
                   'Raw stratified sample percentages are not full-cohort percentages.',
                   'Strict-subset fractions condition on passing format checks; no population accuracy claim.',
                   'No inference, gold freezing, adjudication, or treatment-effect significance testing.']}
    for arm in io.ARMS:
        summary['B_by_arm'][arm] = {'raw': distribution([r for i, r in b.items() if private[i]['arm'] == arm]),
                                   'weighted': weighted_shares(b, private, arm)}
        summary['overlap_by_arm'][arm] = comparisons(a, b, [i for i in common if private[i]['arm'] == arm])
    qid_arms = {}
    for row in private.values():
        qid_arms.setdefault(row['qid'], set()).add(row['arm'])
    summary['paired_treatment_qids'] = sum(len(arms) > 1 for arms in qid_arms.values())
    summary['treatment_transition_matrix'] = None
    rate = summary['overlap']['three_way']['agreement']
    summary['prediction'] = {'expected_three_way_agreement': [0.8, 0.95], 'observed': rate,
                             'met': rate is not None and .8 <= rate <= .95}
    if common:
        io.require(summary['overlap']['three_way']['matches'] >= summary['overlap']['four_way']['matches'], 'collapse monotonicity')
    all_records = [r for table in (a, b) for _, r in sorted(table.items())]
    issues = [{'slot': r['slot'], 'blind_id': r['blind_id'], 'severity': severity, 'issue': issue,
               'label': r['prediction']['label'], 'final_answer': r['prediction']['final_answer'],
               'nonanswer_kind': r['prediction']['nonanswer_kind'] or '', 'response': public[r['blind_id']]['response']}
              for r in all_records for severity, group in [('error', r['errors']), ('warning', r['warnings'])] for issue in group]
    summary['issue_counts'] = {slot: dict(Counter(issue['issue'] for issue in issues if issue['slot'] == slot)) for slot in ('A', 'B')}
    data = {'rows.jsonl': ''.join(io.serialize(r) + '\n' for r in all_records),
            'summary.json': json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n',
            'disagreements.csv': csv_export(disagreements, ['blind_id', 'reasons', 'question', 'gold_answers', 'response',
                'A_label', 'A_final_answer', 'A_nonanswer_kind', 'B_label', 'B_final_answer', 'B_nonanswer_kind', 'A_note', 'B_note']),
            'adjudication.template.csv': contract.csv_text([public[r['blind_id']] for r in disagreements]),
            'validation_issues.csv': csv_export(issues, ['slot', 'blind_id', 'severity', 'issue', 'label', 'final_answer', 'nonanswer_kind', 'response'])}
    lines = ['人工标注初步审计；未仲裁，未冻结金标，未调用模型。',
             '三分类：正确 / 非正确作答（部分正确+错误）/ 未作答。',
             '标签统计与严格字段校验分开报告；存在引用格式问题的标签仍显示在临时标签表中。']
    for slot in ('A', 'B'):
        r = summary['reviewers'][slot]
        lines.append(f'{slot}: 有标签 {r["eligible_labels"]}；严格字段通过 {r["strict_contract_n"]}；三分类 {r["three_counts"]}')
    for name, value in summary['overlap'].items():
        lines.append(f'共同样本 {name}: {value["matches"]}/{value["n"]}，一致率 {value["agreement"]}，kappa {value["cohen_kappa"]}')
    for arm, group in summary['B_by_arm'].items():
        lines.append(f'B / {arm}: 样本 {group["raw"]["three_counts"]}；分层加权估计 {group["weighted"]["label_share_estimates"]}')
    lines += [f'共同标注待复核/仲裁：{len(disagreements)}；引用不同 {summary["quote_mismatches_on_overlap"]}。',
              'A 未完成样本不当作未作答；B 的单人标签不是最终人工金标。',
              '分层加权结果仅是未仲裁的单人标注估计，没有包含标注误差或抽样不确定性。',
              f'同题跨组配对数 {summary["paired_treatment_qids"]}；没有计算干预转换矩阵。',
              '详见 summary.json、disagreements.csv 和 validation_issues.csv。']
    data['report.txt'] = '\n'.join(lines) + '\n'
    return summary, data


def run(args):
    manifest = io.read(PACKET / 'preparation_manifest.json')
    for name, digest in manifest['identity']['files'].items():
        io.authenticate(name, digest)
    canonical = ['human/inputs.jsonl', 'private/human_key.jsonl', 'human/reviewer_A.template.csv',
                 'human/reviewer_B.template.csv', 'instructions/rubric.txt', 'instructions/analysis_plan.txt']
    for name in canonical:
        io.authenticate(PACKET / name, manifest['artifacts'][name])
    public = io.index(io.rows(PACKET / 'human/inputs.jsonl'), 'blind_id')
    private = io.index(io.rows(PACKET / 'private/human_key.jsonl'), 'blind_id')
    io.require(set(public) == set(private) and len(public) == 300, 'canonical sample keys')
    for ident, row in public.items():
        io.require(io.digest(row['response']) == private[ident]['response_sha256'], 'source response hash')
    paths = {'A': Path(args.reviewer_a), 'B': Path(args.reviewer_b)}
    identity = {'sources': {str(p): io.sha(p) for p in paths.values()},
                'preparation_manifest_sha256': io.sha(PACKET / 'preparation_manifest.json'),
                'code': {p: io.sha(p) for p in CODE},
                'contract': manifest['identity']['files'],
                'canonical': {name: io.sha(PACKET / name) for name in canonical}}
    tables = {slot: read_sheet(p, public, private, slot) for slot, p in paths.items()}
    summary, data = calculate(tables['A'], tables['B'], public, private)
    for slot, p in paths.items():
        data[f'inputs/reviewer_{slot}.csv'] = p.read_bytes().decode('utf-8')
        io.authenticate(p, identity['sources'][str(p)])
    root = Path(args.output)
    if args.command == 'verify':
        saved = io.read(root / 'manifest.json')
        io.require(saved['identity'] == identity, 'runtime/source identity changed')
        for name, digest in saved['artifacts'].items():
            io.authenticate(root / name, digest)
        io.require(set(saved['artifacts']) == set(data), 'artifact membership changed')
        for name, value in data.items():
            io.require((root / name).read_bytes() == value.encode('utf-8'), 'replay mismatch: ' + name)
        io.write(root / 'guard.json', {'passed': True, 'artifacts_replayed': len(data),
                 'reviewers': summary['reviewers'], 'overlap_n': summary['overlap']['three_way']['n'],
                 'input_hashes_unchanged': True})
    else:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        for p in CODE:
            io.require(subprocess.check_output(['git', 'show', commit + ':' + p]) == Path(p).read_bytes(), 'uncommitted runtime code')
        for name, value in data.items():
            io.immutable_text(root / name, value)
        io.write(root / 'manifest.json', {'identity': identity, 'implementation_commit': commit,
                 'artifacts': {name: io.sha(root / name) for name in data}})
    print(data['report.txt'])
    print('replay_passed:', args.command == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify'])
    parser.add_argument('--reviewer-a', default=str(PACKET / 'human/reviewer_A.completed.recovered.csv'))
    parser.add_argument('--reviewer-b', default=str(PACKET / 'human/reviewer_B.completed.csv'))
    parser.add_argument('--output', default=str(ROOT))
    run(parser.parse_args())
