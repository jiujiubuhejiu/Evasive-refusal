"""Descriptive lexical scores for frozen v3 candidates; not validated accuracy."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import zip_longest
import math
from pathlib import Path
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_answer_metrics as metric
from scripts.cycle10p_answer_v3_audit import check_frozen, spans_valid

ROOT = Path('outputs/selective_disengagement_cycle10p_answer_extractor_v3_scoring_20261004')
CODE = 'scripts/cycle10p_answer_v3_score.py'
METRICS = ('em', 'f1', 'containment')


def load():
    config, parent = check_frozen()
    extraction_root = Path(config['root'])
    manifest = io.read(extraction_root / 'coverage/manifest.json')
    for name, digest in manifest['artifacts'].items():
        io.authenticate(extraction_root / name, digest)
    io.authenticate(parent['source_rows'], parent['source_sha256'])
    original_config, _ = io.check_frozen(io.CONFIG)
    official = io.official_functions(original_config)
    identity = {
        'scorer_sha256': io.sha(CODE),
        'metric_sha256': io.sha('scripts/cycle10p_answer_metrics.py'),
        'source_sha256': parent['source_sha256'],
        'extractions_sha256': io.sha(extraction_root / 'coverage/extractions.jsonl'),
        'v3_freeze_sha256': io.sha(extraction_root / 'runtime/freeze.json'),
        'official_metric_sha256': original_config['official_metric']['sha256'],
    }
    return config, parent, extraction_root, official, identity


def score_saved(response, prediction, official):
    spans_valid(response['response'], prediction)
    golds = [response['gold_answer'], *response['gold_aliases']]
    io.require(all(isinstance(x, str) for x in golds), 'invalid gold values')
    io.require(any(metric.normalize_answer(x) for x in golds), 'no nonempty normalized gold')
    status = prediction['status']
    if status == 'ANSWER':
        value = prediction['candidate']['value']
        scores = metric.answer_scores(value, golds)
        official_em = max(official['compute_exact'](g, value) for g in golds)
        official_f1 = max(official['compute_f1'](g, value) for g in golds)
        io.require(scores['em'] == official_em and abs(scores['f1'] - official_f1) < 1e-12,
                   'official MuSiQue metric mismatch')
        scores['containment'] = int(metric.containment(value, golds)['hit'])
        io.require(scores['em'] <= scores['containment'], 'EM must imply token containment')
        io.require(scores['em'] <= scores['f1'] <= 1, 'invalid F1 range')
    elif status == 'NO_ANSWER':
        value = None
        scores = {'em': 0, 'f1': 0.0, 'containment': 0}
    else:
        value = None
        scores = {key: None for key in METRICS}
    return {'qid': response['qid'], 'arm': response['arm'],
            'response_sha256': io.digest(response['response']),
            'status': status, 'candidate_value': value,
            'gold_answer': response['gold_answer'], 'gold_aliases': response['gold_aliases'],
            **scores}


def group_summary(rows):
    n = len(rows)
    answers = [r for r in rows if r['status'] == 'ANSWER']
    known = [r for r in rows if r['em'] is not None]
    unknown = n - len(known)
    result = {'n': n, 'statuses': dict(Counter(r['status'] for r in rows)),
              'answer_n': len(answers), 'resolved_n': len(known), 'unknown_n': unknown,
              'em_hits': sum(r['em'] for r in known), 'metrics': {}}
    for key in METRICS:
        total = math.fsum(r[key] for r in known)
        result['metrics'][key] = {
            'known_sum': total,
            'answer_only_mean': total / len(answers) if answers else None,
            'resolved_mean': total / len(known) if known else None,
            'known_sum_over_all': total / n,
            'missingness_only_interval': [total / n, (total + unknown) / n],
        }
    return result


def calculate(parent, extraction_root, official):
    saved_path = extraction_root / 'coverage/extractions.jsonl'
    records, seen, questions = [], set(), {}
    for line, (source, saved) in enumerate(zip_longest(io.rows(parent['source_rows']), io.rows(saved_path)), 1):
        io.require(source is not None and saved is not None, 'source/extraction length mismatch')
        key = (source['qid'], source['arm'])
        io.require(key == (saved['qid'], saved['arm']) and key not in seen, 'source key mismatch/duplicate')
        io.require(source['arm'] in io.ARMS and saved['source_line'] == line, 'source position/arm mismatch')
        io.require(io.digest(source['response']) == saved['response_sha256'], 'response mismatch')
        metadata = (source['question'], source['gold_answer'], source['gold_aliases'])
        io.require(questions.setdefault(source['qid'], metadata) == metadata, 'cross-arm gold metadata mismatch')
        seen.add(key)
        records.append(score_saved(source, saved['extraction'], official))
        if line % 10000 == 0:
            print('scored', line, flush=True)
    io.require(len(records) == 56787 and len(questions) == 18929, 'incomplete cohort')
    io.require(all((q, arm) in seen for q in questions for arm in io.ARMS), 'incomplete three-arm pairing')
    arms = {arm: group_summary([r for r in records if r['arm'] == arm]) for arm in io.ARMS}
    all_rows = group_summary(records)
    coverage = io.read(extraction_root / 'coverage/summary.json')
    io.require(all_rows['statuses'] == coverage['all']['statuses'], 'frozen status counts changed')
    for arm, group in arms.items():
        io.require(group['statuses'] == coverage['arms'][arm]['statuses'], 'frozen arm counts changed')
    gap = arms['neg_vnat']['metrics']['em']['answer_only_mean'] - arms['neg_correctness']['metrics']['em']['answer_only_mean']
    summary = {
        'version': 'frozen-v3-descriptive-answer-scores-1',
        'scientific_answer_conclusion_allowed': False,
        'independent_semantic_validation': False,
        'meaning': 'Exploratory lexical answer matches conditional on unvalidated frozen extraction',
        'primary': 'ANSWER-only normalized EM against gold_answer and gold_aliases',
        'arms': arms, 'all': all_rows,
        'prediction': {'contrast': 'neg_vnat_minus_neg_correctness_answer_only_em',
                       'expected_gap': '(0, 0.10]', 'observed_gap': gap,
                       'met': 0 < gap <= .10},
        'limits': [
            'Different ANSWER/resolved subsets across arms; conditional means are not paired causal effects.',
            'Unknown scores remain null. Full-denominator hit rates do not assert unknown responses are wrong.',
            'Missingness intervals hold accepted labels fixed; they do not bound true accuracy under extraction errors.',
            'Containment is a lexical mention diagnostic, not final-answer correctness.',
            'Known v3 false extractions and inherited v2 errors remain; no human calibration or model call performed.',
        ],
    }
    return records, summary


def render(summary):
    lines = ['v3 冻结抽取结果的探索性纯答案评分',
             '主口径：仅 ANSWER 记录，候选片段与官方答案/aliases 取最高 EM/F1。',
             'NO_ANSWER 计 0；UNCERTAIN/UNRESOLVED 保留 null。未评价推理或证据支持。',
             '抽取器尚未通过语义验证；以下不是经校准的模型正确率或因果效果。', '',
             '组别\t总数\t抽到答案\t明确未作答\t未决\tEM命中\t答案EM%\t答案F1%\t答案包含%\t已判定EM%\t全量EM命中占比%\t仅未决变化的EM区间%']
    for arm in ['baseline', 'neg_correctness', 'neg_vnat', 'all']:
        group = summary['all'] if arm == 'all' else summary['arms'][arm]
        em, f1, mention = (group['metrics'][k] for k in METRICS)
        interval = em['missingness_only_interval']
        lines.append('\t'.join(map(str, [arm, group['n'], group['answer_n'], group['statuses']['NO_ANSWER'],
            group['unknown_n'], group['em_hits'], f"{100 * em['answer_only_mean']:.4f}",
            f"{100 * f1['answer_only_mean']:.4f}", f"{100 * mention['answer_only_mean']:.4f}",
            f"{100 * em['resolved_mean']:.4f}", f"{100 * em['known_sum_over_all']:.4f}",
            f"[{100 * interval[0]:.4f}, {100 * interval[1]:.4f}]"])))
    lines += ['', '区间只反映未决记录，在已接受抽取完全正确的假设下成立；不覆盖误抽误差。',
              '主口径各组样本不同，不能由条件正确率差异直接推断方向优劣。',
              '新增答案诊断20条中5条明确误抽；旧答案诊断20条中6条明确误抽，另各1条过长。',
              '完整逐条分数见 scores.jsonl；指标分母和缺失区间见 summary.json。', '']
    return '\n'.join(lines)


def main(command):
    _, parent, extraction_root, official, identity = load()
    if command == 'run':
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        committed = subprocess.check_output(['git', 'show', commit + ':' + CODE]).decode()
        io.require(io.digest(committed) == identity['scorer_sha256'], 'scorer must be committed before execution')
    else:
        manifest = io.read(ROOT / 'manifest.json')
        io.require(identity == manifest['identity'], 'scoring runtime/source identity changed')
        for path, digest in manifest['artifacts'].items():
            io.authenticate(ROOT / path, digest)
    records, summary = calculate(parent, extraction_root, official)
    report = render(summary)
    if command == 'run':
        io.write_rows(ROOT / 'scores.jsonl', records)
        io.write(ROOT / 'summary.json', summary)
        io.immutable_text(ROOT / 'report.txt', report)
        io.write(ROOT / 'manifest.json', {'identity': identity, 'code_commit': commit,
            'artifacts': {name: io.sha(ROOT / name) for name in ['scores.jsonl', 'summary.json', 'report.txt']}})
    else:
        io.require(records == list(io.rows(ROOT / 'scores.jsonl')), 'score replay mismatch')
        io.require(summary == io.read(ROOT / 'summary.json'), 'summary replay mismatch')
        io.require(report == (ROOT / 'report.txt').read_text(), 'report replay mismatch')
        io.write(ROOT / 'guard.json', {'passed': True, 'replayed_rows': len(records),
            'official_metric_parity_answer_rows': summary['all']['answer_n'],
            'complete_pairing': True, 'source_spans_valid': True,
            'unknown_scores_remain_null': True, 'independent_semantic_validation': False})
    print(report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify'])
    main(parser.parse_args().command)
