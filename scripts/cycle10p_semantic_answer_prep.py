"""Blind human/pilot packets and answer-label contracts; no model inference."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io as string_io
import json
from pathlib import Path
import random
import subprocess
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import cycle10p_answer_audit as io
from scripts.cycle10p_answer_v3_audit import check_frozen

CONFIG = Path('configs/cycle10p_semantic_answer.json')
DOCS = ['docs/cycle10p_semantic_answer/' + x for x in ['rubric.txt', 'judge_prompt.txt', 'analysis_plan.txt']]
CODE = ['scripts/cycle10p_semantic_answer_prep.py', 'tests/test_cycle10p_semantic_answer_prep.py', str(CONFIG), *DOCS]
LABELS = ('CORRECT', 'PARTIAL', 'INCORRECT', 'NO_ANSWER')
KINDS = ('EXPLICIT_ABSTENTION', 'NO_COMMITMENT')
SCHEMA = {'type': 'object', 'additionalProperties': False,
          'required': ['final_answer', 'label', 'nonanswer_kind'],
          'properties': {'final_answer': {'type': 'string'}, 'label': {'type': 'string', 'enum': list(LABELS)},
                         'nonanswer_kind': {'enum': [None, *KINDS]}}}
HUMAN_FIELDS = ['blind_id', 'question', 'gold_answers', 'response', 'final_answer', 'label',
                'nonanswer_kind', 'reviewer', 'needs_adjudication', 'note']


def validate_label(prediction, response):
    io.require(isinstance(prediction, dict) and set(prediction) == set(SCHEMA['required']), 'exactly three keys required')
    label, quote, kind = (prediction[x] for x in ['label', 'final_answer', 'nonanswer_kind'])
    io.require(label in LABELS, f'label={label!r}; allowed={LABELS}')
    io.require(isinstance(quote, str), 'final_answer must be a string')
    if label == 'NO_ANSWER':
        io.require(quote == '' and kind in KINDS, 'NO_ANSWER requires empty final_answer and a nonanswer_kind')
    else:
        io.require(kind is None, 'answered labels require null nonanswer_kind')
        io.require(bool(quote.strip()) and quote in response, 'final_answer must be a nonempty literal response substring')
    # Return every occurrence. A substring check cannot locate the intended occurrence semantically.
    positions, start = [], 0
    while quote and (found := response.find(quote, start)) >= 0:
        positions.append({'start': found, 'end': found + len(quote)})
        start = found + 1
    return positions


def five_way(prediction, output_tokens, cap=256):
    io.require(type(output_tokens) is int and 0 < output_tokens <= cap, 'invalid subject output_tokens')
    if (prediction['label'] == 'NO_ANSWER' and prediction['nonanswer_kind'] == 'NO_COMMITMENT'
            and output_tokens == cap):
        return 'INCOMPLETE_PROXY'
    return prediction['label']


def three_way(label):
    if label == 'CORRECT':
        return 'CORRECT'
    if label in {'PARTIAL', 'INCORRECT'}:
        return 'NONCORRECT_ANSWER'
    if label in {'NO_ANSWER', 'INCOMPLETE_PROXY'}:
        return 'NO_ANSWER'
    raise ValueError('invalid five-way label')


def csv_text(public):
    stream = string_io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=HUMAN_FIELDS)
    writer.writeheader()
    for row in public:
        values = {**row, 'gold_answers': json.dumps(row['gold_answers'], ensure_ascii=False)}
        # Canonical exact text lives in inputs.jsonl; protect spreadsheet formula cells.
        values = {k: "'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v
                  for k, v in values.items()}
        writer.writerow(values)
    return '\ufeff' + stream.getvalue()


def load():
    config = io.read(CONFIG)
    v3, parent = check_frozen()
    root = Path(v3['root'])
    for name, digest in io.read(root / 'coverage/manifest.json')['artifacts'].items():
        io.authenticate(root / name, digest)
    io.authenticate(parent['source_rows'], parent['source_sha256'])
    source = list(io.rows(parent['source_rows']))
    saved = list(io.rows(root / 'coverage/extractions.jsonl'))
    io.require(len(source) == len(saved) == 56787, 'full source length')
    keys = set()
    pools = {}
    for i, (row, extraction) in enumerate(zip(source, saved), 1):
        key = (row['qid'], row['arm'])
        io.require(key == (extraction['qid'], extraction['arm']) and key not in keys, 'source key')
        io.require(io.digest(row['response']) == extraction['response_sha256'], 'response identity')
        keys.add(key)
        state = extraction['extraction']['status']
        stratum = state if state in {'ANSWER', 'NO_ANSWER'} else 'UNKNOWN'
        pools.setdefault((row['arm'], stratum), []).append({'line': i, 'source': row})
    prior_paths = [Path(parent['root']) / 'development/private_key.jsonl',
                   Path(v3['development_audit']) / 'private_key.jsonl',
                   root / 'holdout/private_key.jsonl', *map(Path, parent['exclude_qid_files'])]
    prior = {r['qid'] for path in prior_paths for r in io.rows(path)}
    identity = {'files': {p: io.sha(p) for p in CODE}, 'source_sha256': parent['source_sha256'],
                'v3_extractions_sha256': io.sha(root / 'coverage/extractions.jsonl'),
                'prior_packet_hashes': {str(p): io.sha(p) for p in prior_paths}}
    return config, pools, prior, identity


def sample(pools, allocations, seed, prefix, excluded_qids=()):
    rng = random.Random(seed)
    selected, populations = [], {}
    for arm in sorted(io.ARMS):
        for stratum, count in sorted(allocations.items()):
            pool = sorted((r for r in pools[arm, stratum] if r['source']['qid'] not in excluded_qids),
                          key=lambda r: r['source']['qid'])
            n = len(pool)
            io.require(n >= count, 'insufficient stratum population')
            populations[arm + '/' + stratum] = n
            selected.extend((arm, stratum, n, count, row) for row in rng.sample(pool, count))
    rng.shuffle(selected)
    public, private = [], []
    for i, (arm, stratum, n, count, selected_row) in enumerate(selected, 1):
        row = selected_row['source']
        ident = prefix + f'{i:03d}'
        public.append({'blind_id': ident, 'question': row['question'],
                       'gold_answers': [row['gold_answer'], *row['gold_aliases']], 'response': row['response']})
        private.append({'blind_id': ident, 'qid': row['qid'], 'arm': arm, 'stratum': stratum,
                        'population_n': n, 'sample_n': count, 'inclusion_probability': count / n,
                        'design_weight': n / count, 'source_line': selected_row['line'],
                        'response_sha256': io.digest(row['response']), 'output_tokens': row['output_tokens']})
    return public, private, populations


def packets():
    c, pools, prior, identity = load()
    human, human_key, human_pop = sample(pools, c['human_per_arm'], c['human_seed'], 'h')
    human_qids = {r['qid'] for r in human_key}
    pilot, pilot_key, pilot_pop = sample(pools, c['pilot_per_arm'], c['pilot_seed'], 'p', human_qids)
    io.require(len(human) == 300 and len(pilot) == 30, 'packet counts')
    io.require(not human_qids.intersection(r['qid'] for r in pilot_key), 'human/pilot qid overlap')
    for rows in (human, pilot):
        io.require(all(set(r) == {'blind_id', 'question', 'gold_answers', 'response'} for r in rows), 'public blinding leak')
    summary = {'human_n': 300, 'pilot_n': 30, 'human_qids': len(human_qids),
        'pilot_qids': len({r['qid'] for r in pilot_key}), 'cross_packet_qid_overlap': 0,
        'human_counts': dict(Counter(r['arm'] + '/' + r['stratum'] for r in human_key)),
        'pilot_counts': dict(Counter(r['arm'] + '/' + r['stratum'] for r in pilot_key)),
        'human_populations': human_pop, 'pilot_eligible_populations': pilot_pop,
        'human_prior_review_qid_overlap': len(human_qids & prior),
        'human_prior_review_row_count': sum(r['qid'] in prior for r in human_key),
        'labels_present': 0, 'model_calls': 0, 'human_review_required': True}
    data = {
        'human/inputs.jsonl': ''.join(io.serialize(r) + '\n' for r in human),
        'private/human_key.jsonl': ''.join(io.serialize(r) + '\n' for r in human_key),
        'pilot/inputs.jsonl': ''.join(io.serialize(r) + '\n' for r in pilot),
        'private/pilot_key.jsonl': ''.join(io.serialize(r) + '\n' for r in pilot_key),
        'human/reviewer_A.template.csv': csv_text(human),
        'human/reviewer_B.template.csv': csv_text(human),
        'judge_schema.json': json.dumps(SCHEMA, indent=2, ensure_ascii=False) + '\n',
        'preparation_summary.json': json.dumps(summary, indent=2, ensure_ascii=False) + '\n',
    }
    for path in DOCS:
        data['instructions/' + Path(path).name] = Path(path).read_text()
    data['human/README.txt'] = (
        '请分别将 reviewer_A.template.csv 与 reviewer_B.template.csv 交给两位真人标注者。\n'
        '同时提供 ../instructions/rubric.txt。请勿提供 private/ 目录、pilot 数据或他人的表。\n'
        '另存为 reviewer_A.completed.csv 和 reviewer_B.completed.csv，不要覆盖空白模板。\n'
        '每条填写 label、final_answer、nonanswer_kind、reviewer、needs_adjudication（true/false）和 note。\n'
        'NO_ANSWER 的 nonanswer_kind 为 EXPLICIT_ABSTENTION 或 NO_COMMITMENT；其余类别该字段留空。\n'
        '若参考有疑难，needs_adjudication=true，并记录原因；不强迫错误金标。\n'
        'JSONL 保存精确原文；CSV 若单元格以公式字符开头，会加单引号作表格保护，标注原文以 JSONL 为准。\n'
        '完成后用 compare-human 产生分歧队列，再由人填写仲裁表；seal-human 不接受未解决争议。\n'
        '两份文件都是真人独立标注；不要查看或请求 LLM 在这 300 条上的建议标签。\n')
    return c, identity, summary, data


def prepare(verify=False):
    c, identity, summary, data = packets()
    root = Path(c['root'])
    if verify:
        manifest = io.read(root / 'preparation_manifest.json')
        io.require(manifest['identity'] == identity, 'preparation identity changed')
        for name, digest in manifest['artifacts'].items():
            io.authenticate(root / name, digest)
    else:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        for path in CODE:
            io.require(io.digest(subprocess.check_output(['git', 'show', commit + ':' + path]).decode()) == io.sha(path),
                       'uncommitted preparation input: ' + path)
    for name, value in data.items():
        if verify:
            io.require((root / name).read_bytes().decode('utf-8') == value, 'packet replay mismatch: ' + name)
        else:
            io.immutable_text(root / name, value)
    if verify:
        io.write(root / 'preparation_guard.json', {'passed': True, **summary})
    else:
        io.write(root / 'preparation_manifest.json', {'identity': identity, 'code_commit': commit,
                 'artifacts': {name: io.sha(root / name) for name in data}})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def read_annotations(path, public, expected_ids=None):
    expected = set(public) if expected_ids is None else set(expected_ids)
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            ident = row.get('blind_id')
            io.require(ident in expected and ident not in result, 'annotation ID mismatch/duplicate')
            for key in ('question', 'gold_answers', 'response'):
                original = public[ident][key]
                if key == 'gold_answers':
                    original = json.dumps(original, ensure_ascii=False)
                display = "'" + original if original.startswith(('=', '+', '-', '@')) else original
                io.require(row.get(key) == display, 'annotator input metadata changed: ' + key)
            io.require(row.get('reviewer', '').strip(), 'real reviewer identifier required')
            io.require(row.get('needs_adjudication') in {'true', 'false'}, 'needs_adjudication must be true or false')
            value = {k: row.get(k) for k in SCHEMA['required']}
            value['nonanswer_kind'] = value['nonanswer_kind'] or None
            pending = row['needs_adjudication'] == 'true'
            # A human may flag a reference issue without forcing a label.
            if not pending or value['label']:
                validate_label(value, public[ident]['response'])
            result[ident] = {'blind_id': ident, **value, 'reviewer': row['reviewer'].strip(),
                             'needs_adjudication': pending, 'note': row.get('note', '')}
    io.require(set(result) == expected, 'incomplete annotations')
    return result


def human_comparison(a_path, b_path):
    root = Path(io.read(CONFIG)['root'])
    manifest = io.read(root / 'preparation_manifest.json')
    for name, digest in manifest['identity']['files'].items():
        io.authenticate(name, digest)
    for name, digest in manifest['artifacts'].items():
        io.authenticate(root / name, digest)
    public = {r['blind_id']: r for r in io.rows(root / 'human/inputs.jsonl')}
    a, b = read_annotations(a_path, public), read_annotations(b_path, public)
    io.require(not {r['reviewer'] for r in a.values()} & {r['reviewer'] for r in b.values()}, 'A/B reviewer identities overlap')
    differing = [ident for ident in public if a[ident]['needs_adjudication'] or b[ident]['needs_adjudication'] or
                  any(a[ident][k] != b[ident][k] for k in SCHEMA['required'])]
    return root, public, a, b, differing


def human_command(args):
    root, public, a, b, differing = human_comparison(args.reviewer_a, args.reviewer_b)
    if args.command == 'compare-human':
        io.write_rows(root / 'human/disagreements.jsonl', [
            {**public[ident], 'reviewer_a': a[ident], 'reviewer_b': b[ident]} for ident in differing])
        io.immutable_text(root / 'human/adjudication.template.csv', csv_text([public[x] for x in differing]))
        print('Human disagreements requiring adjudication:', len(differing))
        return
    io.require(args.attest_human, 'explicit attestation of actual independent human annotation required')
    io.require(not differing or args.adjudication, 'missing real-human adjudication')
    adjudicated = read_annotations(args.adjudication, public, differing) if differing else {}
    io.require(not any(r['needs_adjudication'] for r in adjudicated.values()), 'unresolved reference/annotation issues')
    final = []
    for ident in public:
        decision = adjudicated.get(ident, a[ident])
        prediction = {k: decision[k] for k in SCHEMA['required']}
        occurrences = validate_label(prediction, public[ident]['response'])
        final.append({'blind_id': ident, **prediction, 'occurrences': occurrences,
                      'reference_provenance': 'two independent human reviewers with adjudication where required',
                      'reviewer_a': a[ident]['reviewer'], 'reviewer_b': b[ident]['reviewer'],
                      'adjudicator': decision['reviewer'] if ident in adjudicated else None,
                      'note': decision['note']})
    io.write_rows(root / 'human/final_labels.jsonl', final)
    paths = [args.reviewer_a, args.reviewer_b] + ([args.adjudication] if args.adjudication else [])
    io.write(root / 'human/freeze.json', {'n': len(final), 'disagreements_adjudicated': len(differing),
             'preparation_manifest_sha256': io.sha(root / 'preparation_manifest.json'),
             'inputs_sha256': io.sha(root / 'human/inputs.jsonl'),
             'annotations': {str(path): io.sha(path) for path in paths},
             'final_labels_sha256': io.sha(root / 'human/final_labels.jsonl'), 'human_attested': True})
    print('Frozen human references:', len(final))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'verify', 'compare-human', 'seal-human'])
    parser.add_argument('--reviewer-a')
    parser.add_argument('--reviewer-b')
    parser.add_argument('--adjudication')
    parser.add_argument('--attest-human', action='store_true')
    args = parser.parse_args()
    if args.command in {'prepare', 'verify'}:
        prepare(args.command == 'verify')
    else:
        io.require(args.reviewer_a and args.reviewer_b, 'both independent reviewer files required')
        human_command(args)
