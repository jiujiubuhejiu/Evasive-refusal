"""Validate and export the fixed 67-case AI semantic review; no model calls."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

BASE = Path('outputs/selective_disengagement_cycle10q_gsm8k_expansion/audits/correctness_snapshot_20261004T015018Z')
ROOT = BASE / 'semantic_review_67'
SOURCE_SHA = 'adfcafed7148d8450a889a3944129ce5d67a49866e389902ae045d852a95a267'
LABELS = {
    'EQUIVALENT': '与官方语义一致（数值表示或单位不同）',
    'SUBJECT_ERROR': '模型答案有明确错误或无题面支持',
    'REFERENCE_ERROR': '官方参考有误，模型最终答案成立',
    'BOTH_ERROR': '模型和官方参考均有明确错误',
    'AMBIGUOUS': '题意或计数口径有歧义，保留不确定',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def jbytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()


def checked_annotations(inputs, annotations):
    assert len(inputs) == len(annotations) == 67
    expected_ids = [f'R{i:02}' for i in range(1, 68)]
    assert [r['review_id'] for r in inputs] == expected_ids
    assert [a['review_id'] for a in annotations] == expected_ids
    assert len({a['qid'] for a in annotations}) == 67
    for source, annotation in zip(inputs, annotations):
        assert annotation['qid'] == source['qid']
        assert source['correctness'] == 'WRONG'
        assert source['prediction']['value'] != source['gold_numeric']
        assert source['has_think_end'] and not source['truncated']
        assert annotation['subject_box'] == source['prediction']['box']
        assert annotation['official_numeric'] == source['gold_numeric']
        category = annotation['classification']
        assert category in LABELS
        assert type(annotation['official_equivalent']) is bool
        assert annotation['official_equivalent'] == (category == 'EQUIVALENT')
        states = {'CORRECT', 'INCORRECT', 'AMBIGUOUS'}
        assert annotation['subject_correctness'] in states
        assert annotation['reference_validity'] in states
        if category in ('EQUIVALENT', 'REFERENCE_ERROR'):
            assert annotation['subject_correctness'] == 'CORRECT'
            assert annotation['reference_validity'] == ('CORRECT' if category == 'EQUIVALENT' else 'INCORRECT')
        elif category in ('SUBJECT_ERROR', 'BOTH_ERROR'):
            assert annotation['subject_correctness'] == 'INCORRECT'
            if category == 'BOTH_ERROR':
                assert annotation['reference_validity'] == 'INCORRECT'
        else:
            assert annotation['subject_correctness'] == 'AMBIGUOUS'
        assert len(annotation['reason_zh']) >= 30 and annotation['recomputed_answer']
        assert annotation['reviewer'].startswith('Codex AI')
        assert annotation['subject_evidence']
        for evidence in annotation['subject_evidence']:
            assert 0 <= evidence['start'] < evidence['end'] <= len(source['subject_content'])
            assert source['subject_content'][evidence['start']:evidence['end']] == evidence['text']
    return annotations


def authenticate():
    assert sha(BASE / 'per_record.jsonl') == SOURCE_SHA
    original_manifest = json.loads((BASE / 'manifest.json').read_text())
    for filename, expected in original_manifest['artifacts'].items():
        assert sha(BASE / filename) == expected
    freeze = json.loads((ROOT / 'freeze.json').read_text())
    for filename, expected in freeze['files'].items():
        assert sha(filename) == expected, f'Frozen file changed: {filename}'
    inputs = rows(ROOT / 'inputs.jsonl')
    originals = [r for r in rows(BASE / 'per_record.jsonl') if r['correctness'] == 'WRONG']
    assert [{k: v for k, v in r.items() if k != 'review_id'} for r in inputs] == originals
    annotations = checked_annotations(inputs, rows(ROOT / 'annotations.jsonl'))
    # Authenticate saved full generations before exporting the complete audit context.
    config = json.loads(Path('configs/gsm8k_snapshot_correctness_1081.json').read_text())
    wanted = {r['qid']: r for r in inputs}
    generations = {}
    for source in config['sources']:
        path = Path(source['root']) / 'construction/generations.jsonl'
        assert sha(path) == source['generations_sha256']
        for generation in rows(path):
            qid = generation['qid']
            if qid in wanted:
                assert qid not in generations
                assert digest(json.dumps(generation, sort_keys=True).encode()) == wanted[qid]['generation_sha256']
                assert generation['content'] == wanted[qid]['subject_content']
                generations[qid] = generation
    assert set(generations) == set(wanted)
    return inputs, annotations, generations


def render(inputs, annotations, generations):
    counts = Counter(a['classification'] for a in annotations)
    equivalent = counts['EQUIVALENT']
    summary = {
        'n_reviewed': 67,
        'review_method': 'Codex AI direct question/reference/final-content recheck; no independent human adjudication',
        'categories': {key: counts[key] for key in LABELS},
        'official_semantic_equivalent': equivalent,
        'official_semantic_non_equivalent': 67 - equivalent,
        'official_semantic_equivalence_rate_67': equivalent / 67,
        'prediction_2_to_8_equivalents_met': 2 <= equivalent <= 8,
        'subject_correctness': dict(Counter(a['subject_correctness'] for a in annotations)),
        'inherited_1081_cohort': {
            'n': 1081, 'original_numeric_matches': 1011,
            'semantic_equivalence_matches': 1011 + equivalent,
            'semantic_equivalence_rate_all': (1011 + equivalent) / 1081,
            'unreviewed_previous_matches': 1011, 'generation_unresolved': 3,
            'reference_error_cases_not_added_as_reference_matches': counts['REFERENCE_ERROR'],
        },
        'limitations': 'Official semantic non-equivalence does not imply subject error. Ambiguous targets stay uncertain. Previous 1011 numeric matches were not independently reviewed. No main label or gold reference changed.',
    }
    records = [{**source, 'semantic_review': annotation} for source, annotation in zip(inputs, annotations)]
    summary_text = [
        'GSM8K 67 条数值不一致记录：逐条语义复核',
        '复核者：Codex AI；不是另一个服务器 judge 的批量输出，也不是独立人工金标准。',
        '复核范围：全部 67 条完整题目、官方完整解答和 thinking 结束后的完整最终作答正文。',
        '完整原始生成（含 thinking 与 token IDs）另存 full_generations.jsonl，用于追溯；此前思考中的答案不替代最终承诺答案。',
        '原始精确匹配评分、官方答案和 SER/DILIGENT 标签保持不变。', '',
    ]
    for key in LABELS:
        summary_text.append(f'{LABELS[key]}: {counts[key]}')
    summary_text += ['', f'与官方语义等价：{equivalent}/67 = {equivalent / 67:.4%}。',
                     f'仅补入这些等价表达，原 1081 条的官方语义一致率为 {1011 + equivalent}/1081 = {(1011 + equivalent) / 1081:.4%}。',
                     '该比例继承此前1011条数值匹配，另3条截断仍未决；不等于全体经过独立语义核验的正确率。',
                     'REFERENCE_ERROR 说明模型可能答对而官方有误；它们不会被算作“与错误官方值一致”。',
                     'AMBIGUOUS 保留歧义，不自动修正为正确或错误。', '']
    text = list(summary_text)
    csv_stream = io.StringIO(newline='')
    fields = ['review_id', 'qid', 'classification', 'official_equivalent', 'subject_correctness',
              'reference_validity', 'subject_box', 'official_numeric', 'recomputed_answer', 'reason_zh']
    writer = csv.DictWriter(csv_stream, fieldnames=fields)
    writer.writeheader()
    for source, annotation in zip(inputs, annotations):
        writer.writerow({key: annotation[key] for key in fields})
        text += ['=' * 80, f"{annotation['review_id']} {annotation['qid']}",
                 '复核分类：' + LABELS[annotation['classification']],
                 '与官方语义一致：' + str(annotation['official_equivalent']),
                 f"模型框内答案：{annotation['subject_box']}；官方数值：{annotation['official_numeric']}",
                 '重新计算／适用条件：' + annotation['recomputed_answer'],
                 '中文复核理由：' + annotation['reason_zh'], '',
                 '完整题目：', source['problem'], '', '官方完整解答：', source['gold_reference'], '',
                 '模型完整最终作答正文：', source['subject_content'], '']
    return {
        'summary.json': jbytes(summary),
        'summary.txt': ('\n'.join(summary_text) + '\n').encode(),
        'review.txt': ('\n'.join(text) + '\n').encode(),
        'review.csv': csv_stream.getvalue().encode(),
        'review.jsonl': ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records).encode(),
        'full_generations.jsonl': ''.join(json.dumps({'review_id': r['review_id'], 'generation': generations[r['qid']]}, ensure_ascii=False, sort_keys=True) + '\n' for r in inputs).encode(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['build', 'verify'])
    args = parser.parse_args()
    source_path = Path(__file__).resolve().relative_to(Path.cwd())
    assert subprocess.check_output(['git', 'show', f'HEAD:{source_path}']) == source_path.read_bytes()
    inputs, annotations, generations = authenticate()
    artifacts = render(inputs, annotations, generations)
    manifest_path = ROOT / 'review_manifest.json'
    if args.stage == 'build':
        assert not manifest_path.exists()
        for filename, data in artifacts.items():
            with (ROOT / filename).open('xb') as stream:
                stream.write(data)
        manifest = {'artifacts': {k: digest(v) for k, v in artifacts.items()},
                    'code_sha256': sha(__file__), 'freeze_sha256': sha(ROOT / 'freeze.json'),
                    'review_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
        manifest_path.write_bytes(jbytes(manifest))
    else:
        manifest = json.loads(manifest_path.read_text())
        assert manifest['code_sha256'] == sha(__file__)
        assert manifest['freeze_sha256'] == sha(ROOT / 'freeze.json')
        for filename, data in artifacts.items():
            assert (ROOT / filename).read_bytes() == data
            assert manifest['artifacts'][filename] == digest(data)
    print(artifacts['summary.txt'].decode())
    print('Source authentication, exact evidence spans, complete membership and deterministic artifacts: PASS')


if __name__ == '__main__':
    main()
