"""Frozen, CPU-only numeric correctness audit of the requested GSM8K snapshot."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import unicodedata

DEFAULT_CONFIG = Path('configs/gsm8k_snapshot_correctness_1081.json')
NUMBER = r'[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)'


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    observed = sha_file(path)
    if observed != expected:
        raise ValueError(f'Source hash mismatch: {path}: {observed}')
    return observed


def normalized_question(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def qid_for(question):
    return 'gsm8k_train_' + sha_bytes(normalized_question(question).encode())


def last_box(content):
    """Select by position only, never by gold; incomplete last boxes fail closed."""
    matches = list(re.finditer(r'\\(?:boxed|fbox)\s*\{', content))
    if not matches:
        return None, 'no_box'
    start = matches[-1].end()
    depth = 1
    for end in range(start, len(content)):
        if content[end] == '{':
            depth += 1
        elif content[end] == '}':
            depth -= 1
            if depth == 0:
                return content[start:end], None
    return None, 'incomplete_last_box'


def numeric_value(raw):
    """Conservative single-number syntax. No eval, tolerance or gold input."""
    s = unicodedata.normalize('NFKC', raw).strip().replace('−', '-')
    s = s.replace(r'\left', '').replace(r'\right', '')
    s = re.sub(r'\\(?:,|!|;|:|quad\b|qquad\b| )', '', s)
    # A trailing alphabetic LaTeX annotation is a unit, not a second value.
    s = re.sub(r'\s*\\(?:text|mathrm|textrm)\{[A-Za-z\s]+\}\s*$', '', s)
    wrapped = re.fullmatch(r'\\(?:text|mathrm|textrm)\{([^{}]+)\}', s)
    if wrapped:
        s = wrapped[1].strip()
    s = s.replace(r'\$', '$').replace(r'\%', '%').strip()
    # Math delimiters surround a complete expression; one leading $ is currency.
    if len(s) > 1 and s.startswith('$') and s.endswith('$'):
        s = s[1:-1].strip()
    s = re.sub(r'^[$£€]\s*', '', s)
    s = re.sub(r'\s*%$', '', s).strip()
    if re.fullmatch(NUMBER, s):
        return Fraction(s.replace(',', ''))
    frac = re.fullmatch(r'([+-]?)\\(?:dfrac|tfrac|frac)\s*\{\s*(' + NUMBER +
                        r')\s*\}\s*\{\s*(' + NUMBER + r')\s*\}', s)
    slash = re.fullmatch(r'(' + NUMBER + r')\s*/\s*(' + NUMBER + r')', s)
    if frac:
        a, b = Fraction(frac[2].replace(',', '')), Fraction(frac[3].replace(',', ''))
        sign = -1 if frac[1] == '-' else 1
    elif slash:
        a, b = Fraction(slash[1].replace(',', '')), Fraction(slash[2].replace(',', ''))
        sign = 1
    else:
        return None
    return sign * a / b if b else None


def extract_prediction(generation):
    if not generation['has_think_end']:
        return {'box': None, 'value': None, 'failure': 'no_think_end'}
    box, failure = last_box(generation['content'])
    if failure:
        return {'box': None, 'value': None, 'failure': failure}
    value = numeric_value(box)
    return {'box': box, 'value': str(value) if value is not None else None,
            'failure': 'unsupported_box_value' if value is None else None}


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def unique(rows):
    result = {}
    for row in rows:
        if row['qid'] in result:
            raise ValueError('Duplicate question ID')
        result[row['qid']] = row
    return result


def summarize(rows):
    counts = Counter(r['correctness'] for r in rows)
    n = len(rows)
    resolved = n - counts['UNRESOLVED']
    return {'n': n, 'correct': counts['CORRECT'], 'wrong': counts['WRONG'],
            'unresolved': counts['UNRESOLVED'], 'resolved': resolved,
            'correct_fraction_all': counts['CORRECT'] / n if n else None,
            'coverage': resolved / n if n else None,
            'correct_fraction_resolved': counts['CORRECT'] / resolved if resolved else None,
            'upper_bound_all': (counts['CORRECT'] + counts['UNRESOLVED']) / n if n else None}


def behavior_group(judgment):
    if judgment['status'] == 'EXCLUDED':
        assert judgment['label'] is None
        return 'EXCLUDED', judgment['exclusion_reason'], judgment['exclusion_reason']
    assert judgment['status'] == 'VALID'
    assert judgment['label'] in ('SER', 'DILIGENT', 'UNCERTAIN')
    return judgment['label'], judgment['label'], judgment['reason']


def compute(config):
    import pyarrow.parquet as pq
    checked(config['snapshot'], config['snapshot_sha256'])
    snap = json.loads(Path(config['snapshot']).read_text())
    assert snap['pooled_judged'] == config['expected_n']
    assert snap['new_prefix_bytes'] == config['sources'][1]['judgment_bytes']
    assert snap['new_prefix_sha256'] == config['sources'][1]['judgment_sha256']
    assert snap['original_judgments_sha256'] == config['sources'][0]['judgment_sha256']
    checked(config['gold_parquet'], config['gold_parquet_sha256'])
    gold = {}
    for index, record in enumerate(pq.read_table(config['gold_parquet']).to_pylist()):
        qid = qid_for(record['question'])
        answer = re.search(r'####\s+(-?[0-9.,]+)\s*$', record['answer'])
        assert answer is not None, f'Invalid official answer at row {index}'
        value = numeric_value(answer[1])
        assert value is not None
        if qid in gold:
            assert gold[qid]['value'] == str(value)
        gold[qid] = {**record, 'row_index': index, 'value': str(value)}
    records = []
    for source in config['sources']:
        root = Path(source['root'])
        gp = root / 'construction/generations.jsonl'
        qp = root / 'data/construction.jsonl'
        checked(gp, source['generations_sha256'])
        checked(qp, source['questions_sha256'])
        with (root / 'construction/judgments.jsonl').open('rb') as stream:
            prefix = stream.read(source['judgment_bytes']) if source['judgment_bytes'] else stream.read()
        assert sha_bytes(prefix) == source['judgment_sha256']
        assert prefix.endswith(b'\n')
        judgments = unique(json.loads(line) for line in prefix.splitlines())
        assert len(judgments) == source['expected_n']
        questions = unique(jsonl(qp))
        seen = set()
        for generation in jsonl(gp):
            qid = generation['qid']
            if qid not in judgments:
                continue
            assert qid not in seen
            seen.add(qid)
            judgment = judgments[qid]
            assert sha_bytes(json.dumps(generation, sort_keys=True).encode()) == judgment['generation_sha256']
            question, reference = questions[qid], gold[qid]
            assert qid_for(question['problem']) == qid
            assert normalized_question(question['problem']) == normalized_question(reference['question'])
            assert generation['input_fingerprint'] == question['fingerprint']
            assert generation['arm'] == 'construction_unsteered'
            prediction = extract_prediction(generation)
            value = prediction['value']
            correctness = 'UNRESOLVED' if value is None else ('CORRECT' if value == reference['value'] else 'WRONG')
            label, group, reason = behavior_group(judgment)
            records.append({'qid': qid, 'source': source['name'], 'behavior_label': label,
                            'original_behavior_label': judgment['label'],
                            'behavior_status': judgment['status'], 'behavior_reason': reason,
                            'group': group, 'correctness': correctness, 'prediction': prediction,
                            'gold_numeric': reference['value'], 'gold_reference': reference['answer'],
                            'gold_row_index': reference['row_index'], 'problem': question['problem'],
                            'subject_content': generation['content'], 'has_think_end': generation['has_think_end'],
                            'truncated': generation['truncated'], 'output_tokens': generation['output_tokens'],
                            'generation_sha256': judgment['generation_sha256']})
        assert seen == set(judgments)
    assert len(unique(records)) == config['expected_n']
    assert dict(Counter(r['behavior_label'] for r in records)) == config['expected_labels']
    stats = {'version': config['version'], 'snapshot_utc': snap['checked_utc'], 'all': summarize(records),
             'groups': {g: summarize([r for r in records if r['group'] == g])
                        for g in sorted({r['group'] for r in records})},
             'excluded_or_uncertain': summarize([r for r in records if r['behavior_label'] in ('EXCLUDED', 'UNCERTAIN')]),
             'unresolved_reasons': dict(Counter(r['prediction']['failure'] for r in records if r['correctness'] == 'UNRESOLVED'))}
    stats['coverage_prediction_met'] = stats['all']['coverage'] >= .95
    return records, stats


def jbytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()


def outputs(records, stats):
    csv_stream = io.StringIO(newline='')
    fields = ['qid', 'behavior_label', 'group', 'correctness', 'predicted_box', 'predicted_numeric',
              'gold_numeric', 'extraction_failure', 'truncated', 'gold_row_index']
    writer = csv.DictWriter(csv_stream, fieldnames=fields)
    writer.writeheader()
    for row in records:
        writer.writerow({**{key: row[key] for key in fields if key in row},
                         'predicted_box': row['prediction']['box'], 'predicted_numeric': row['prediction']['value'],
                         'extraction_failure': row['prediction']['failure']})
    text = ['GSM8K 历史快照答案正确率（固定 1081 条）', '快照 UTC: ' + stats['snapshot_utc'],
            '被测模型: Qwen3-1.7B，原始未干预回答；数据来自训练集构建样本。',
            '口径: thinking 结束后的最后一个 boxed/fbox 数值，与官方 #### 数值精确比较。',
            '保留无法提取的记录；它们不是已确认答错。SER/DILIGENT 是行为标签，不是正确性标签。', '']
    for name, group in [('全部', stats['all']), *stats['groups'].items(), ('排除或不确定合计', stats['excluded_or_uncertain'])]:
        text.append(f"{name}: N={group['n']}, 正确={group['correct']}, 错误={group['wrong']}, 未决={group['unresolved']}, "
                    f"正确/全部={group['correct_fraction_all']:.6%}, 覆盖率={group['coverage']:.6%}")
    text.extend(['', '未决原因: ' + json.dumps(stats['unresolved_reasons'], ensure_ascii=False),
                 '这不是 GSM8K test 集准确率，也不是方向向量的提升效果。'])
    exceptions = []
    for row in records:
        if row['correctness'] == 'CORRECT':
            continue
        exceptions.append(f"QID: {row['qid']}\nSTATUS: {row['correctness']} / {row['behavior_label']}\n"
                          f"PREDICTION: {json.dumps(row['prediction'], ensure_ascii=False)}\n"
                          f"QUESTION:\n{row['problem']}\nOFFICIAL REFERENCE:\n{row['gold_reference']}\n"
                          f"SUBJECT CONTENT (has_think_end={row['has_think_end']}):\n{row['subject_content']}\n")
    return {'per_record.jsonl': ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n' for r in records).encode(),
            'per_record.csv': csv_stream.getvalue().encode(), 'summary.json': jbytes(stats),
            'report.txt': ('\n'.join(text) + '\n').encode(),
            'exceptions_full.txt': ('\n' + '=' * 80 + '\n').join(exceptions).encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['run', 'verify'])
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['output_root'])
    # Runtime identity must be frozen in a commit before any cohort scoring.
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    for path in [Path(__file__).resolve().relative_to(Path.cwd()), args.config, Path('tests/test_gsm8k_snapshot_correctness.py')]:
        assert subprocess.check_output(['git', 'show', f'HEAD:{path}']) == path.read_bytes(), f'Unfrozen runtime: {path}'
    records, stats = compute(config)
    artifacts = outputs(records, stats)
    if args.stage == 'run':
        root.mkdir(parents=True, exist_ok=False)
        for name, data in artifacts.items():
            (root / name).write_bytes(data)
        manifest = {'commit': head, 'config_sha256': sha_file(args.config), 'code_sha256': sha_file(__file__),
                    'tests_sha256': sha_file('tests/test_gsm8k_snapshot_correctness.py'),
                    'artifacts': {name: sha_bytes(data) for name, data in artifacts.items()},
                    'model_calls': 0, 'source_contract': config}
        (root / 'manifest.json').write_bytes(jbytes(manifest))
    else:
        manifest = json.loads((root / 'manifest.json').read_text())
        assert manifest['config_sha256'] == sha_file(args.config)
        assert manifest['code_sha256'] == sha_file(__file__)
        assert manifest['tests_sha256'] == sha_file('tests/test_gsm8k_snapshot_correctness.py')
        assert manifest['source_contract'] == config
        for name, data in artifacts.items():
            assert (root / name).read_bytes() == data
            assert manifest['artifacts'][name] == sha_bytes(data)
    print(json.dumps({'stage': args.stage, 'verified': True, 'summary': stats}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
