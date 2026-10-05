"""Frozen human stratification and EM diagnosis; never adjudicates or calls a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts import cycle10p_semantic_answer_prep as contract
from scripts.cycle10p_human_annotation_pilot import read_sheet, csv_export

CONFIG = Path('configs/cycle10p_human_weighted_em.json')
CODE = ['scripts/cycle10p_human_weighted_em.py', 'tests/test_cycle10p_human_weighted_em.py', str(CONFIG)]
ARMS = ('baseline', 'neg_correctness', 'neg_vnat')
STRATA = ('ANSWER', 'NO_ANSWER', 'UNKNOWN')
CLASSES = ('CORRECT', 'NONCORRECT_ANSWER', 'NO_ANSWER')
COLLAPSE = {'CORRECT': CLASSES[0], 'PARTIAL': CLASSES[1], 'INCORRECT': CLASSES[1], 'NO_ANSWER': CLASSES[2]}
EM_NAMES = ('fn_share', 'fp_share', 'em_rate', 'semantic_rate', 'net_em_bias')


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'


def select(rows, slot, variant):
    io.require(slot in ('A', 'B') and variant in ('main', 'unflagged_union', 'agreement_only'), 'invalid selection')
    chosen = []
    for row in rows:
        io.require(all(type(row[x + '_flag']) is bool for x in ('A', 'B')), 'nonboolean flag')
        label = row[slot + '_label']
        io.require(label is None or label in COLLAPSE, 'unknown label')
        if label is None:
            continue
        if variant == 'unflagged_union' and (row['A_flag'] or row['B_flag']):
            continue
        if variant == 'agreement_only' and not (row['A_label'] in COLLAPSE and row['B_label'] in COLLAPSE
                and COLLAPSE[row['A_label']] == COLLAPSE[row['B_label']]):
            continue
        chosen.append(row)
    return sorted(chosen, key=lambda r: r['blind_id'])


def bootstrap_means(values, ids, token, seed, repetitions):
    """Identical selected IDs and stratum token imply joint draws across reviewers."""
    values = np.asarray(values, dtype=float)
    io.require(values.ndim == 2 and len(values) == len(ids) > 0 and len(set(ids)) == len(ids), 'invalid bootstrap rows')
    io.require(ids == sorted(ids) and np.isfinite(values).all(), 'unsorted/nonfinite bootstrap input')
    digest = hashlib.sha256(dumps([seed, token, ids]).encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest[:16], 'big')))
    indices = rng.integers(0, len(ids), size=(repetitions, len(ids)))
    return values[indices].mean(axis=1)


def interval(draws):
    return np.quantile(draws, [0.025, 0.975], axis=0, method='linear').T.tolist()


def em_cells(rows, slot):
    io.require(all(r['stratum'] == 'ANSWER' and type(r['em']) is int and r['em'] in (0, 1)
                   and r[slot + '_label'] in COLLAPSE for r in rows), 'EM diagnosis requires known ANSWER rows')
    cells = [[0, 0], [0, 0]]
    for row in rows:
        cells[row['em']][int(row[slot + '_label'] == 'CORRECT')] += 1
    n = len(rows)
    tn, fn, fp, tp = cells[0][0], cells[0][1], cells[1][0], cells[1][1]
    rates = dict(zip(EM_NAMES, [fn/n, fp/n, (fp+tp)/n, (fn+tp)/n, (fp-fn)/n])) if n else dict.fromkeys(EM_NAMES)
    return {'n': n, 'axes': 'rows EM=0/1; columns semantic_CORRECT=0/1', 'matrix': cells,
            'tn': tn, 'fn': fn, 'fp': fp, 'tp': tp, **rates}


def estimate(all_rows, selected, slot, arm, repetitions, seed):
    universe = [r for r in all_rows if r['arm'] == arm]
    kept = [r for r in selected if r['arm'] == arm]
    populations = {}
    for h in STRATA:
        cell = [r for r in universe if r['stratum'] == h]
        io.require(bool(cell), 'missing canonical stratum')
        pairs = {(r['population_n'], r['sample_n']) for r in cell}
        io.require(len(pairs) == 1, 'inconsistent population/sample sizes')
        N, n = pairs.pop()
        io.require(N >= n == len(cell) > 0, 'invalid original sample size')
        populations[h] = N
    total = sum(populations.values())
    point, draws, known = np.zeros(3), np.zeros((repetitions, 3)), np.zeros(3)
    details, unavailable, small = {}, [], []
    retained_mass = 0.0
    answer_draws = None
    for h in STRATA:
        cell = [r for r in kept if r['stratum'] == h]
        n, N = len(cell), populations[h]
        counts = Counter(COLLAPSE[r[slot + '_label']] for r in cell)
        original_n = next(r['sample_n'] for r in universe if r['stratum'] == h)
        weight = N / total
        known += np.array([counts[c] for c in CLASSES]) * (weight / original_n)
        retained_mass += weight * n / original_n
        details[h] = {'population_n': N, 'population_fraction': weight, 'original_sample_n': original_n,
                      'retained_n': n, 'removed_n': original_n - n, 'counts': {c: counts[c] for c in CLASSES},
                      'ids': [r['blind_id'] for r in cell], 'homogeneous': bool(n and max(counts.values()) == n)}
        if n == 0:
            unavailable.append(h)
            continue
        if n < 2:
            small.append(h)
        values = np.array([[int(COLLAPSE[r[slot + '_label']] == c) for c in CLASSES] for r in cell])
        if h == 'ANSWER':
            em = np.array([r['em'] for r in cell])
            human = values[:, 0]
            diagnostic = np.column_stack(((1-em)*human, em*(1-human), em, human, em-human))
            values = np.column_stack((values, diagnostic))
        boot = bootstrap_means(values, details[h]['ids'], [arm, h], seed, repetitions)
        point += weight * values[:, :3].mean(axis=0)
        draws += weight * boot[:, :3]
        if h == 'ANSWER' and n >= 2:
            answer_draws = boot[:, 3:]
    missing = max(0.0, 1.0-retained_mass)
    io.require(math.isclose(float(known.sum()) + missing, 1.0), 'missing mass conservation')
    full_available = not unavailable
    ci_available = full_available and not small
    cis = interval(draws) if ci_available else [None] * 3
    raw_counts = Counter(COLLAPSE[r[slot + '_label']] for r in kept)
    result = {'n': len(kept), 'population_n': total, 'raw_counts': {c: raw_counts[c] for c in CLASSES},
              'strata': details, 'unavailable_strata': unavailable, 'n_lt_2_strata': small,
              'standardized': {c: {'estimate': float(point[i]) if full_available else None,
                                   'bootstrap95': cis[i]} for i, c in enumerate(CLASSES)},
              'original_weight_missingness': {'missing_mass': missing,
                  'known_mass': dict(zip(CLASSES, known.tolist())),
                  'bounds_not_ci': {c: [float(known[i]), min(1.0, float(known[i]) + missing)] for i, c in enumerate(CLASSES)}},
              'retained_human_flags': sum(r['A_flag'] or r['B_flag'] for r in kept)}
    if full_available:
        io.require(math.isclose(float(point.sum()), 1.0), 'standardized shares do not sum to one')
    diagnostic = em_cells([r for r in kept if r['stratum'] == 'ANSWER'], slot)
    diagnostic['missing_from_original_answer_n'] = details['ANSWER']['removed_n']
    diagnostic['bootstrap95'] = dict(zip(EM_NAMES, interval(answer_draws))) if answer_draws is not None else dict.fromkeys(EM_NAMES)
    return result, draws if ci_available else None, diagnostic, answer_draws


def load_inputs(config):
    packet, score_root = Path(config['packet']), Path(config['score_root'])
    prep = io.read(packet / 'preparation_manifest.json')
    for name, digest in prep['identity']['files'].items():
        io.authenticate(name, digest)
    canonical = ['human/inputs.jsonl', 'private/human_key.jsonl', 'instructions/rubric.txt', 'instructions/analysis_plan.txt']
    for name in canonical:
        io.authenticate(packet / name, prep['artifacts'][name])
    public = io.index(io.rows(packet / canonical[0]), 'blind_id')
    private = io.index(io.rows(packet / canonical[1]), 'blind_id')
    io.require(len(public) == 300 and set(public) == set(private), 'human keys')
    io.require(len({r['qid'] for r in private.values()}) == 300, 'non-independent arms: qid cluster handling required')
    sources, tables = {}, {}
    for slot, spec in config['reviewers'].items():
        path = packet / 'human' / spec['filename']
        io.authenticate(path, spec['sha256'])
        sources[slot] = path
        tables[slot] = read_sheet(path, public, private, slot)
        io.require(set(tables[slot]) == set(public), 'incomplete table IDs')
        # Original human parser permits a flagged blank label, while preserving strict source metadata.
        contract.read_annotations(path, public)
        for row in tables[slot].values():
            io.require(row['contract_valid'] or (not row['prediction']['label'] and row['needs_adjudication']
                       and row['metadata_valid']), 'invalid labeled annotation')
    io.require(not {r['reviewer'] for r in tables['A'].values()} & {r['reviewer'] for r in tables['B'].values()}, 'reviewer IDs overlap')
    sm = io.read(score_root / 'manifest.json')
    for name, digest in sm['artifacts'].items():
        io.authenticate(score_root / name, digest)
    io.authenticate(score_root / 'scores.jsonl', config['scores_sha256'])
    io.require(sm['identity']['source_sha256'] == prep['identity']['source_sha256'] and
               sm['identity']['extractions_sha256'] == prep['identity']['v3_extractions_sha256'], 'cohort/extraction mismatch')
    metric_config = io.read(io.CONFIG)
    official = io.official_functions(metric_config)
    io.require(sm['identity']['official_metric_sha256'] == metric_config['official_metric']['sha256'], 'official metric mismatch')
    scores = {}
    for r in io.rows(score_root / 'scores.jsonl'):
        key = (r['qid'], r['arm'])
        io.require(key not in scores, 'duplicate score key')
        scores[key] = r
    io.require(len(scores) == 56787 and len({q for q, _ in scores}) == 18929, 'incomplete scoring cohort')
    records = []
    for ident in sorted(public):
        p, k = public[ident], private[ident]
        s = scores[k['qid'], k['arm']]
        io.require(io.digest(p['response']) == k['response_sha256'] == s['response_sha256'], 'response identity')
        io.require(p['gold_answers'] == [s['gold_answer'], *s['gold_aliases']], 'gold identity')
        io.require(k['stratum'] == (s['status'] if s['status'] in ('ANSWER', 'NO_ANSWER') else 'UNKNOWN'), 'stratum mismatch')
        io.require(math.isclose(k['design_weight'], k['population_n']/k['sample_n']), 'wrong design weight')
        if k['stratum'] == 'ANSWER':
            io.require(type(s['em']) is int and s['em'] == max(official['compute_exact'](g, s['candidate_value']) for g in p['gold_answers']), 'saved EM mismatch')
        records.append({**k, 'em': s['em'], 'candidate_value': s['candidate_value'],
                        **{slot+'_'+field: (tables[slot][ident]['prediction']['label'] or None) if field == 'label'
                           else tables[slot][ident]['needs_adjudication'] for slot in ('A', 'B') for field in ('label', 'flag')}})
    frozen = packet / 'human/freeze.json'
    identity = {'code': {p: io.sha(p) for p in CODE}, 'sources': {str(p): io.sha(p) for p in sources.values()},
                'canonical': {str(packet/p): io.sha(packet/p) for p in canonical},
                'score_manifest_sha256': io.sha(score_root/'manifest.json'), 'scores_sha256': config['scores_sha256'],
                'dependencies': {p: io.sha(p) for p in ['scripts/cycle10p_answer_audit.py', 'scripts/cycle10p_human_annotation_pilot.py', 'scripts/cycle10p_semantic_answer_prep.py']},
                'numpy_version': np.__version__, 'human_freeze_sha256': io.sha(frozen) if frozen.exists() else None}
    return records, public, tables, sources, identity


def calculate(rows, public, tables, config):
    estimates, diagnostics, contrasts, selections, csv_est, csv_diag, csv_strata = {}, {}, {}, {}, [], [], []
    for variant in config['variants']:
        estimates[variant], diagnostics[variant], contrasts[variant], selections[variant] = {}, {}, {}, {}
        for slot in ('A', 'B'):
            selected = select(rows, slot, variant)
            selections[variant][slot] = [r['blind_id'] for r in selected]
            estimates[variant][slot], diagnostics[variant][slot] = {}, {}
            boots, em_boots = {}, {}
            for arm in ARMS:
                est, boot, diag, em_boot = estimate(rows, selected, slot, arm, config['bootstrap_replicates'], config['seed'])
                estimates[variant][slot][arm], diagnostics[variant][slot][arm] = est, diag
                boots[arm], em_boots[arm] = boot, em_boot
                for h, cell in est['strata'].items():
                    csv_strata.append({'variant': variant, 'reviewer': slot, 'arm': arm, 'stratum': h,
                                       **{k: cell[k] for k in ('population_n', 'population_fraction', 'original_sample_n', 'retained_n', 'removed_n', 'homogeneous')},
                                       **cell['counts']})
                for c, v in est['standardized'].items():
                    csv_est.append({'variant': variant, 'reviewer': slot, 'arm': arm, 'n': est['n'], 'class': c,
                                    'estimate': v['estimate'], 'lower95': v['bootstrap95'][0] if v['bootstrap95'] else None,
                                    'upper95': v['bootstrap95'][1] if v['bootstrap95'] else None})
                csv_diag.append({'variant': variant, 'reviewer': slot, 'arm': arm,
                                 **{k: diag[k] for k in ['n', 'tn', 'fn', 'fp', 'tp', *EM_NAMES]}})
            v, c = estimates[variant][slot]['neg_vnat'], estimates[variant][slot]['neg_correctness']
            points = [v['standardized']['CORRECT']['estimate'], c['standardized']['CORRECT']['estimate']]
            diff = points[0]-points[1] if all(x is not None for x in points) else None
            ci = interval((boots['neg_vnat'][:, 0]-boots['neg_correctness'][:, 0])[:, None])[0] if all(boots[a] is not None for a in ('neg_vnat', 'neg_correctness')) else None
            contrast = {'correct_vnat_minus_correctness': {'estimate': diff, 'bootstrap95': ci}, 'em_diagnostics': {}}
            for comparator in ('baseline', 'neg_correctness'):
                d, other = diagnostics[variant][slot]['neg_vnat'], diagnostics[variant][slot][comparator]
                delta_draws = em_boots['neg_vnat'] - em_boots[comparator] if em_boots['neg_vnat'] is not None and em_boots[comparator] is not None else None
                intervals = interval(delta_draws) if delta_draws is not None else [None]*len(EM_NAMES)
                contrast['em_diagnostics']['vnat_minus_'+comparator] = {name: {'estimate': d[name]-other[name] if d[name] is not None and other[name] is not None else None,
                                                                         'bootstrap95': intervals[i]} for i, name in enumerate(EM_NAMES)}
            contrasts[variant][slot] = contrast
    queue, discordant, flags = [], [], []
    for row in rows:
        ident = row['blind_id']; a, b = tables['A'][ident], tables['B'][ident]
        reasons = [f for f in contract.SCHEMA['required'] if a['prediction'][f] != b['prediction'][f]]
        if row['A_flag'] or row['B_flag']:
            reasons.append('human_flag')
            flags.append(ident)
        if reasons:
            queue.append({'blind_id': ident, 'reasons': ';'.join(reasons), **{k: public[ident][k] for k in ('question', 'response')},
                          'gold_answers': json.dumps(public[ident]['gold_answers'], ensure_ascii=False),
                          **{s+'_'+f: table[ident]['prediction'][f] or '' for s, table in tables.items() for f in contract.SCHEMA['required']},
                          'A_flag': row['A_flag'], 'B_flag': row['B_flag'],
                          'A_note': a['raw']['note'], 'B_note': b['raw']['note']})
        if row['stratum'] == 'ANSWER' and any(row[s+'_label'] in COLLAPSE and row['em'] != int(row[s+'_label']=='CORRECT') for s in ('A', 'B')):
            discordant.append({**row, 'question': public[ident]['question'], 'gold_answers': json.dumps(public[ident]['gold_answers'], ensure_ascii=False),
                               'response': public[ident]['response'], 'A_final_answer': a['prediction']['final_answer'], 'B_final_answer': b['prediction']['final_answer']})
    io.require(selections['agreement_only']['A'] == selections['agreement_only']['B'], 'agreement selection mismatch')
    io.require(estimates['agreement_only']['A'] == estimates['agreement_only']['B'], 'three-class agreement estimates differ')
    gate = {'human_freeze_present': (Path(config['packet'])/'human/freeze.json').exists(),
            'required_arbitration_n': len(queue), 'explicit_flag_union_n': len(flags),
            'A_missing_ids': [r['blind_id'] for r in rows if r['A_label'] is None],
            'full_inference_allowed': False, 'model_calls': 0,
            'reason': 'Completed real-human adjudication and authenticated gold freeze, then a frozen judge qualification are required.'}
    summary = {'status': 'EXPLORATORY_STRATIFIED_HUMAN_EM_DIAGNOSIS', 'config': config,
               'estimates': estimates, 'em_answer_only': diagnostics, 'contrasts': contrasts,
               'selection_ids': selections, 'explicit_flag_union_ids': flags, 'next_stage': gate,
               'prediction': {'negative_correct_contrasts': {v: {s: contrasts[v][s]['correct_vnat_minus_correctness']['estimate'] is not None and contrasts[v][s]['correct_vnat_minus_correctness']['estimate'] < 0 for s in ('A', 'B')} for v in config['variants']},
                              'positive_relative_em_bias_main': {s: contrasts['main'][s]['em_diagnostics']['vnat_minus_neg_correctness']['net_em_bias']['estimate'] > 0 for s in ('A', 'B')}},
               'scientific_answer_conclusion_allowed': False,
               'limits': ['Provisional single-reviewer labels; agreement is not truth.',
                          'Missing/filtered standardization assumes selected labels represent their original stratum; it is not a correction for selection bias.',
                          'Bootstrap intervals are pointwise, conditional on selected rows and fixed labels, with no annotation uncertainty or finite-population correction.',
                          'Small/homogeneous strata can yield optimistic or degenerate bootstrap intervals.',
                          'EM discrepancies combine extraction, lexical equivalence, reference and human errors; no format-only causal attribution.',
                          'The 300 questions are distinct; no paired treatment transitions or significance claim.']}
    data = {'summary.json': dumps(summary), 'analysis_rows.jsonl': ''.join(io.serialize(r)+'\n' for r in rows),
            'weighted_estimates.csv': csv_export(csv_est, list(csv_est[0])), 'em_tables.csv': csv_export(csv_diag, list(csv_diag[0])),
            'strata.csv': csv_export(csv_strata, list(csv_strata[0])),
            'em_discordant_cases.csv': csv_export(discordant, list(discordant[0])) if discordant else 'blind_id\n',
            'human/arbitration_review.csv': csv_export(queue, list(queue[0])) if queue else 'blind_id\n',
            'human/adjudication.template.csv': contract.csv_text([public[r['blind_id']] for r in queue]),
            'next_stage.json': dumps(gate)}
    data['report.txt'] = render(summary)
    data['human/README.txt'] = ('此目录仅为仲裁交接，尚未冻结金标。\n'
        'arbitration_review.csv 提供双方原始判断和疑难原因；adjudication.template.csv 是待填写表。\n'
        '两文件均不含组别、v3 层、EM 或效果方向。请按同目录 rubric.txt，由真实仲裁者独立阅读完整回答，填写最终标签、原文片段、未作答类型、reviewer、note 和 needs_adjudication。\n'
        '不强制将困难参考标成错误；未解决时保留 needs_adjudication=true。所有疑难解决后才能冻结完整 300 条。\n'
        '当前仲裁队列包含标签、引用、未作答类型分歧或任一人工标记；“标签一致”并不等于无需仲裁。\n'
        '冻结时需保留原始 A/B、仲裁结果、真实独立标注声明及全部哈希，使用现有 cycle10p_semantic_answer_prep.py seal-human 流程。\n'
        '金标冻结后仅用独立 30 条调试集调 prompt（最多三个版本），固定模型 revision/精度/运行库和 prompt/schema，再判 300 条验证。\n'
        '按既定方案检查加权四类一致率>=90%、组间点估计极差<=5个百分点及分类错误/净判分偏差的不确定性；不可把初筛通过视为无偏证明。\n'
        '通过后复用这 300 条输出并判剩余 56,487 条；全量主终点是仅 CORRECT，按 qid 配对比较三组。当前没有运行模型。\n')
    return summary, data


def render(summary):
    lines = ['人工三分类分层加权与 EM 诊断（未仲裁、探索性）',
             '估计=sum_h(N_h/18929)*保留样本层内比例。区间为20000次层内bootstrap的点态95%百分位区间。',
             'A三条缺失按层内可交换假设外推；敏感性版本为筛选后标准化，不能声称消除缺失或筛选偏差。',
             '顺序：正确 / 非正确作答 / 未作答；方括号是各类bootstrap区间。']
    for variant, slots in summary['estimates'].items():
        lines.append('\n版本：'+variant)
        for slot, arms in slots.items():
            for arm, result in arms.items():
                rates = []
                for value in result['standardized'].values():
                    ci = value['bootstrap95']
                    ci_text = f'[{ci[0]:.2%}, {ci[1]:.2%}]' if ci is not None else '[区间不可用]'
                    rates.append('不可估计' if value['estimate'] is None else f'{value["estimate"]:.2%} {ci_text}')
                lines.append(f'{slot}/{arm}: n={result["n"]}; '+ ' / '.join(rates))
                lines.append('  层内样本数 '+str({h:r['retained_n'] for h,r in result['strata'].items()}))
            lines.append(f'{slot} vnat-correctness 正确率差：'+str(summary['contrasts'][variant][slot]['correct_vnat_minus_correctness']))
    lines += ['\nANSWER 层 EM 交叉表（各版本完整表见 em_tables.csv）：', '矩阵行 EM=0/1；列 人工CORRECT=0/1。FN=EM错/人工对；FP=EM对/人工非正确。']
    for slot, arms in summary['em_answer_only']['main'].items():
        for arm, result in arms.items():
            bias = result['net_em_bias']
            bias_text = f'{bias:.4%}' if bias is not None else '不可估计'
            lines.append(f'{slot}/{arm}: n={result["n"]}, matrix={result["matrix"]}, FN={result["fn"]}, FP={result["fp"]}, bias={bias_text}')
        lines.append(f'{slot} EM净偏差组间差：'+str(summary['contrasts']['main'][slot]['em_diagnostics']))
    lines += ['\n限制：', *summary['limits'], '\n后续状态：'+dumps(summary['next_stage'])]
    return '\n'.join(lines)+'\n'


def run(command):
    config = io.read(CONFIG)
    rows, public, tables, sources, identity = load_inputs(config)
    summary, data = calculate(rows, public, tables, config)
    for slot, path in sources.items():
        data['inputs/reviewer_'+slot+'.csv'] = path.read_bytes().decode('utf-8')
    data['human/rubric.txt'] = (Path(config['packet'])/'instructions/rubric.txt').read_text()
    root = Path(config['root'])
    if command == 'verify':
        saved = io.read(root/'manifest.json')
        io.require(saved['identity'] == identity and set(saved['artifacts']) == set(data), 'runtime/source/artifact changed')
        for name, content in data.items():
            io.authenticate(root/name, saved['artifacts'][name])
            io.require((root/name).read_bytes() == content.encode('utf-8'), 'replay differs: '+name)
        io.write(root/'guard.json', {'passed': True, 'deterministic_replay': True, 'model_calls': 0})
    else:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        for p in CODE:
            io.require(subprocess.check_output(['git', 'show', head+':'+p]) == Path(p).read_bytes(), 'uncommitted analysis code')
        for name, content in data.items():
            io.immutable_text(root/name, content)
        io.write(root/'manifest.json', {'identity': identity, 'implementation_commit': head,
                 'artifacts': {n: io.sha(root/n) for n in data}})
    for slot, path in sources.items():
        io.authenticate(path, config['reviewers'][slot]['sha256'])
    print(data['report.txt'])
    print('replay_passed:', command == 'verify')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['run', 'verify'])
    run(parser.parse_args().command)
