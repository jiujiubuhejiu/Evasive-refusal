"""Independent CPU arithmetic and integrity check of the frozen P4 result.

Does not import the experiment's analysis functions, change labels, or generate.
This is a same-Codex verification, not an independent human review.
"""
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lazymode.mip_budget.common import CONFIG, authenticate, immutable, read, rows


def exact_p(better, worse):
    total = better + worse
    return min(1., 2 * sum(math.comb(total, j) for j in range(min(better, worse) + 1)) / 2**total)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def main():
    root = Path('outputs/mip_budget_p4')
    for name in ['data/frozen.json', 'runtime/generation_verified.json',
                 'audit/completed.json', 'runtime/finalized.json']:
        authenticate(root / name, CONFIG)
    labels = list(rows(root / 'labels.jsonl'))
    report = read(root / 'reports/results.json')
    boot = np.load(root / 'reports/bootstrap.npz')
    counts = boot['root_bootstrap_counts']
    keys = sorted({r['root_id'] for r in labels})
    n = len(keys)
    assert n == 128 and len(labels) == 4 * n
    assert counts.shape == (5000, n) and np.all(counts.sum(axis=1) == n)
    by = {(r['root_id'], r['condition'], r['arm']): r for r in labels}
    records = [read(p) for p in (root / 'records').glob('*.json')]
    raw = {(r['request']['root_id'], r['request']['condition'], r['request']['arm']): r for r in records}
    assert len(raw) == 512
    fired = 0
    summaries = {}
    for condition in ['A', 'U']:
        native = [by[k, condition, 'N'] for k in keys]
        forced = [by[k, condition, 'F'] for k in keys]
        for k in keys:
            a, b = raw[k, condition, 'N'], raw[k, condition, 'F']
            assert a['gpu'] == b['gpu'] and a['request']['seed'] == b['request']['seed']
            assert a['request']['prompt_sha256'] == b['request']['prompt_sha256']
            for r in [a, b]:
                assert len(r['response_ids']) == r['total_tokens']
            if b['intervention']:
                fired += 1
                assert a['response_ids'][:512] == b['response_ids'][:512]
                assert b['response_ids'][512:515] == [198, 151668, 271]
                assert b['controls'] == [512, 513, 514]
            else:
                assert a['response_ids'] == b['response_ids']
        nv = np.array([r['success'] or 0 for r in native])
        fv = np.array([r['success'] or 0 for r in forced])
        diff = fv - nv
        effect = report['paired_effects'][condition]
        close(diff.mean(), effect['difference'])
        draws = counts.dot(diff) / n
        close(draws, boot[condition + '_success_difference'])
        close(np.quantile(draws, [.025, .975]), effect['ci95'])
        unknown = [i for i, r in enumerate(native + forced) if r['success'] is None]
        # All five unresolved outputs in this cohort have distinct identities.
        assert len({r['blind_id'] for r in native + forced if r['success'] is None}) == len(unknown)
        possibilities, p_values, deltas, distributions = set(), [], [], []
        for bits in itertools.product([0, 1], repeat=len(unknown)):
            values = np.r_[nv, fv].copy()
            values[unknown] = bits
            x, y = values[:n], values[n:]
            better = int(((x == 0) & (y == 1)).sum())
            worse = int(((x == 1) & (y == 0)).sum())
            possibilities.add((better, worse))
            p_values.append(exact_p(better, worse))
            deltas.append((y - x).mean())
            distributions.append(counts.dot(y - x) / n)
        close([min(deltas), max(deltas)], effect['identification_bounds'])
        close([min(p_values), max(p_values)], effect['p_value_range'])
        assert sorted(possibilities) == [tuple(x) for x in effect['feasible_discordant_counts']]
        close([np.quantile(np.min(distributions, axis=0), .025),
               np.quantile(np.max(distributions, axis=0), .975)], effect['unknown_adverse_ci95'])
        for arm, items in [('N', native), ('F', forced)]:
            cell = report['cells'][condition + '_' + arm]
            close(np.mean([r['total_tokens'] for r in items]), cell['mean_tokens'])
            assert sum(r['success'] == 1 for r in items) == cell['success_count_lower']
            assert dict(Counter(r['state'] for r in items)) == cell['states']
        td = np.array([b['total_tokens'] - a['total_tokens'] for a, b in zip(native, forced)])
        close(td.mean(), effect['mean_token_difference'])
        close(np.quantile(counts.dot(td) / n, [.025, .975]), effect['mean_token_difference_ci95'])
        summaries[condition] = {'known_transitions': effect['known_transitions'],
            'p_value_range_independent': [min(p_values), max(p_values)],
            'token_reduction_fraction': 1 - report['cells'][condition + '_F']['mean_tokens'] / report['cells'][condition + '_N']['mean_tokens']}
    close((boot['A_success_difference'] + boot['U_success_difference']) / 2,
          boot['balanced_success_difference'])
    assert fired == 240 and sum(r['total_tokens'] for r in records) == 873527
    audit = read(root / 'audit/output_selection.json')
    reviews = list(rows(root / 'audit/output_reviews.jsonl'))
    assert len(reviews) == 244
    changed_resolved = sum(r['state'] != audit['all_automatic'][r['blind_id']]['state']
                           for r in reviews if r['blind_id'] in audit['resolved_sample'])
    assert changed_resolved == 0
    result = {'status': 'PASS', 'reviewer': 'Codex_not_human_gold', 'paired_prefix_checks': 256,
        'fired': fired, 'generated_tokens': 873527, 'arithmetic': summaries,
        'unchanged_resolved_audit_states': 64, 'frozen_source_and_artifact_seals': 'PASS',
        'balanced_token_reduction_fraction': 1 - report['balanced']['F']['mean_tokens'] / report['balanced']['N']['mean_tokens']}
    immutable(root / 'reports/independent_verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
