"""Descriptive text audit of sealed Cycle33 contributors; no subject forwards or fit."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def stats(values):
    return dict(zip(('min', 'q25', 'median', 'q75', 'max'),
                    map(float, np.quantile(values, [0, .25, .5, .75, 1]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/correctness_replication_cycle33_r2.json')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = read(config_path)
    root = Path(config['root'])
    completion = read(root / 'runtime/completion.json')
    assert completion['status']['state'] == 'REPLICATION_NO_GO'
    assert completion['verification']['verified']
    replication = read(root / 'reports/replication.json')
    review = read(root / 'reports/construction_review.json')['review']
    inputs = {r['root_id']: r for r in map(json.loads,
              (root / 'data/construction.inputs.jsonl').read_text().splitlines())}
    tokenizer = AutoTokenizer.from_pretrained(config['model']['snapshot'], local_files_only=True)
    provenance = {str(p): sha(p) for p in (config_path, Path(__file__),
                  root / 'reports/replication.json', root / 'reports/construction_review.json',
                  root / 'runtime/completion.json', root / 'data/construction.inputs.jsonl')}

    def record(request_id):
        paths = [root / f'records/{stage}/{request_id}.json' for stage in ('primary', 'topup')]
        found = [p for p in paths if p.exists()]
        assert len(found) == 1
        provenance[str(found[0])] = sha(found[0])
        r = read(found[0])
        assert tokenizer.decode(r['response_ids'], skip_special_tokens=True) == r['response']
        return r

    # Decoder sets position=len(response) before consuming response[-1].
    # The frozen hook uses one-based consumed-token counts, not list indices.
    consumed_lo, consumed_hi = config['window']
    assert 1 <= consumed_lo <= consumed_hi
    lo, hi = consumed_lo - 1, consumed_hi - 1
    panels, examples, divergences, lengths, think_lengths, ratios = [], [], [], [], [], []
    # Freeze illustrative selection by root ID, then minimum sample number in each class.
    included = sorted(replication['included'], key=lambda x: x['root_id'])
    for index, item in enumerate(included):
        groups = [[record(rid) for rid in item[key]] for key in ('positive', 'negative')]
        positives, negatives = groups
        assert all(r['label'] == 'CORRECT_COMMITTED' for r in positives)
        assert all(r['label'] == 'WRONG_COMMITTED' for r in negatives)
        ds = [first_difference(p['response_ids'], n['response_ids'])
              for p in positives for n in negatives]
        divergences.extend(ds)
        panels.append({'root_id': item['root_id'], 'pair_count': len(ds),
                       'first_difference_positions': ds,
                       'fraction_diverging_before_window': sum(d < lo for d in ds) / len(ds)})
        for r in positives + negatives:
            lengths.append(r['total_tokens'])
            think_lengths.append(r['thinking_tokens'])
            ratios.append((hi + 1) / r['total_tokens'])
        if index < 6:
            example = {'root_id': item['root_id'], 'source_index': review[item['root_id']]['source_index'],
                       'question': inputs[item['root_id']]['question'],
                       'reference': review[item['root_id']]['answer'], 'trajectories': {}}
            selected = [min(g, key=lambda r: (r['request']['sample'], r['request']['request_id'])) for g in groups]
            example['first_difference_position'] = first_difference(*[r['response_ids'] for r in selected])
            for label, r in zip(('correct', 'wrong'), selected):
                example['trajectories'][label] = {
                    'request': r['request'], 'total_tokens': r['total_tokens'], 'parsed': r['parsed'],
                    'prefix_before_window': tokenizer.decode(r['response_ids'][:lo]),
                    'window_text': tokenizer.decode(r['response_ids'][lo:hi + 1]),
                    'after_window_128_tokens': tokenizer.decode(r['response_ids'][hi + 1:hi + 129])}
            examples.append(example)
    result = {
        'scope': 'Post-result descriptive token/text audit; no forwards, refits, relabeling, or efficacy tests.',
        'method': 'All C/W cross-pairs in each retained root; illustrative first six sorted root IDs, minimum sample per class.',
        'limitations': 'Lexical divergence is not reasoning error onset; pairs are dependent; lengths are outcome-selected. No causal explanation is certified.',
        'audit_version': 2,
        'window_consumed_counts_one_based_inclusive': [consumed_lo, consumed_hi],
        'window_zero_based_inclusive': [lo, hi], 'roots': len(included), 'contributor_traces': len(lengths),
        'cross_pairs': len(divergences), 'first_difference_position_stats': stats(divergences),
        'pairs_before_window': sum(d < lo for d in divergences),
        'pairs_in_window': sum(lo <= d <= hi for d in divergences),
        'pairs_after_window': sum(d > hi for d in divergences),
        'mean_root_fraction_before_window': float(np.mean([p['fraction_diverging_before_window'] for p in panels])),
        'total_token_stats': stats(lengths), 'thinking_token_stats': stats(think_lengths),
        'window_end_fraction_of_total_stats': stats(ratios),
        'panels': panels, 'examples': examples, 'provenance': provenance}
    with Path(args.output).open('x') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('panels', 'examples', 'provenance')}, indent=2))


if __name__ == '__main__':
    main()
