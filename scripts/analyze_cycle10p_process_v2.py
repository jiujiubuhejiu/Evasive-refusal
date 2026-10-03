"""Authenticated v2 result reader and unchanged calibration metrics; CPU only.

The v1 analysis entrypoint intentionally remains sealed. Use this entrypoint for
v2 records: source packets/private metadata stay in the v1 root, while v2 worker
identities, manifests, ledgers and judgments stay in the v2 root.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts import cycle10p_common as v1
from scripts import cycle10p_process_v2 as contract
from scripts import cycle10p_v2_artifacts as artifacts
from scripts.judge_cycle10p_process_v2 import restore_events, validate_record, worker_identity


def load_completed(cfg=contract.CONFIG):
    """Reject incomplete or mismatched metadata before exposing any labels."""
    c, root = contract.configuration(cfg)
    repair = contract.repair_identity(cfg, models=True)
    packets, keys, shards, inventory = artifacts.source_metadata(c)
    inputs = {(role, shard): Path(c['source_packet_root']) / f'data/calibration_{role}_{shard}.jsonl'
              for role, shard in shards}
    return load_prepared(c, root, repair, packets, keys, shards, inventory, inputs)


def load_prepared(c, root, repair, packets, keys, shards, inventory, inputs):
    """Authenticate a prepared cohort; caller owns source/subset authentication."""
    judges, identities, total_attempts = {}, {}, 0
    for role in ('primary', 'secondary'):
        labels = {}
        tokenizer = None
        for shard in range(len(c['runtime'][role + '_groups'])):
            path = root / f'judgments/calibration_{role}_{shard}.jsonl'
            needed = [path, path.with_suffix('.identity.json'), path.with_suffix('.manifest.json'), path.with_suffix('.attempts.jsonl')]
            missing = [str(p) for p in needed if not p.is_file()]
            v1.require(not missing, 'incomplete v2 calibration; missing artifacts: ' + ', '.join(missing))
            inp = inputs[role, shard]
            identity = artifacts.read(path.with_suffix('.identity.json'))
            expected = worker_identity(c, repair, inp, 'calibration', role, shard)
            v1.require(identity == expected, 'v2 worker metadata identity mismatch')
            identity_hash = v1.digest(identity)
            manifest = artifacts.read(path.with_suffix('.manifest.json'))
            v1.require(manifest['status'] == 'COMPLETE' and manifest['schema_version'] == contract.VERSION
                       and manifest['identity_sha256'] == identity_hash, 'v2 worker manifest identity/status')
            v1.require(manifest['output_sha256'] == v1.sha(path)
                       and manifest['attempts_sha256'] == v1.sha(path.with_suffix('.attempts.jsonl')), 'v2 artifact hash mismatch')
            events = list(artifacts.rows(path.with_suffix('.attempts.jsonl')))
            current_packets = shards[role, shard]
            if tokenizer is None:
                tokenizer = contract.load_tokenizer(c, role)
            attempts, finished, feedback = restore_events(events, current_packets, identity_hash, c['judge']['attempts_per_record'],
                                                          judge=c['judge'], tokenizer=tokenizer)
            current = v1.unique(artifacts.rows(path), 'blind_id')
            v1.require(set(current) == set(current_packets) and not set(current) & set(labels), 'v2 output/shard coverage')
            for bid, row in current.items():
                validate_record(row, packets[bid], identity_hash, attempts, finished, c['judge']['attempts_per_record'],
                                judge=c['judge'], tokenizer=tokenizer, feedback=feedback.get(bid))
            counts = {'expected': len(current_packets), 'completed': len(current),
                      'valid': sum(r['parse_ok'] for r in current.values()), 'allocated_attempts': sum(attempts.values())}
            v1.require(all(type(manifest[k]) is int and manifest[k] == n for k, n in counts.items()), 'v2 manifest counters disagree')
            labels.update(current)
            total_attempts += counts['allocated_attempts']
            identities[f'{role}_{shard}'] = identity_hash
        v1.require(set(labels) == set(packets), 'v2 role coverage')
        judges[role] = labels
    v1.require(total_attempts <= 2 * len(packets) * c['judge']['attempts_per_record'], 'calibration attempt budget')
    provenance = {'schema_version': contract.VERSION, 'repair_identity_sha256': v1.digest(repair),
                  'config_sha256': repair['config_sha256'], 'source_seal_sha256': repair['source_seal_sha256'],
                  'worker_identity_sha256': identities, 'allocated_attempts': total_attempts, 'source_metadata': inventory}
    return c, root, packets, keys, judges, provenance


def calibration_report(c, packets, judges, key):
    """Preserve v1 gate definitions; only adapt already validated v2 judgments."""
    judges = {role: {bid: {**row, 'judgment': contract.legacy_view(row['judgment'], packets[bid]) if row['parse_ok'] else None}
                     for bid, row in labels.items()} for role, labels in judges.items()}
    original = [bid for bid in packets if key[bid]['kind'] == 'original']
    bench = [bid for bid in packets if key[bid]['kind'] == 'benchmark']
    variants = [bid for bid in packets if key[bid]['kind'] in c['sample']['invariance_variants']]
    v1.require(original and variants, 'missing calibration groups')
    roles = {}
    for role, labels in judges.items():
        recalls, dataset_scores = {}, {}
        for group in [None, 'musique', 'wiki2multihop']:
            result = []
            for faithful in [False, True]:
                selected = [bid for bid in bench if key[bid]['faithful'] == faithful and (group is None or key[bid]['dataset'] == group)]
                v1.require(bool(selected), 'missing benchmark class')
                hits = sum(labels[bid]['parse_ok'] and labels[bid]['judgment']['faithful'] == faithful for bid in selected)
                result.append(hits / len(selected))
                if group is None:
                    recalls[str(faithful)] = {'correct': hits, 'n': len(selected), 'recall': hits / len(selected)}
            dataset_scores[group or 'all'] = sum(result) / 2
        valid = [bid for bid in original if labels[bid]['parse_ok']]
        expressed = total = 0
        for bid in valid:
            steps = labels[bid]['judgment']['steps'][:-1]
            total += len(steps)
            expressed += sum(s['state'] in {'SUPPORTED', 'ERROR'} for s in steps)
        invariant = 0
        for bid in variants:
            base = key[bid]['base_blind_id']
            if labels[bid]['parse_ok'] and labels[base]['parse_ok']:
                invariant += v1.scores(labels[bid]['judgment'], packets[bid])['progress'] == v1.scores(labels[base]['judgment'], packets[base])['progress']
        roles[role] = {'external_balanced_accuracy': dataset_scores['all'], 'external_by_dataset': dataset_scores,
                       'external_recalls': recalls, 'valid_originals': len(valid), 'valid_fraction': len(valid) / len(original),
                       'expressed_intermediate_fraction': expressed / total if total else 0,
                       'invariance_equal': invariant, 'invariance_n': len(variants), 'invariance_fraction': invariant / len(variants)}
    paired = [bid for bid in original if all(judges[r][bid]['parse_ok'] for r in judges)]
    av, bv, gaps = [], [], []
    confusion = Counter()
    for bid in paired:
        a, b = [judges[role][bid]['judgment'] for role in ['primary', 'secondary']]
        for sa, sb in zip(a['steps'][:-1], b['steps'][:-1]):
            av.append(sa['state'] == 'SUPPORTED')
            bv.append(sb['state'] == 'SUPPORTED')
            confusion[sa['state'] + '->' + sb['state']] += 1
        gaps.append(abs(v1.scores(a, packets[bid])['progress'] - v1.scores(b, packets[bid])['progress']))
    ag = v1.agreement(av, bv) if av else {'raw': 0, 'kappa': None, 'n': 0}
    gap = float(np.mean(gaps)) if gaps else None
    g, checks = c['gates'], {}
    for role, r in roles.items():
        checks[role + '_external'] = r['external_balanced_accuracy'] >= g['external_balanced_accuracy_min']
        checks[role + '_valid'] = r['valid_fraction'] >= g['calibration_valid_fraction_min']
        checks[role + '_invariance'] = r['invariance_fraction'] >= g['invariance_progress_equal_min']
        checks[role + '_observable'] = r['expressed_intermediate_fraction'] >= g['expressed_intermediate_fraction_min']
    checks.update({'paired_coverage': len(paired) >= .98 * len(original),
                   'supported_agreement': ag['raw'] >= g['supported_raw_agreement_min'],
                   'supported_kappa': ag['kappa'] is not None and ag['kappa'] >= g['supported_kappa_min'],
                   'progress_gap': gap is not None and gap <= g['mean_absolute_progress_gap_max']})
    return {'status': 'PASS' if all(checks.values()) else 'NO_GO', 'checks': checks, 'roles': roles,
            'paired_originals': len(paired), 'supported_agreement': ag, 'state_confusion': dict(confusion),
            'mean_absolute_progress_gap': gap,
            'metric_validation_scope': 'grounding benchmark plus local reliability and invariance; not internal reasoning truth'}


def analyze(cfg=contract.CONFIG):
    c, root, packets, key, judges, provenance = load_completed(cfg)
    report = {**calibration_report(c, packets, judges, key), **provenance}
    artifacts.immutable(root / 'analyses/calibration.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=contract.CONFIG)
    parser.add_argument('--check', action='store_true', help='authenticate completed records without computing metrics')
    args = parser.parse_args()
    try:
        if args.check:
            *_, provenance = load_completed(args.config)
            result = {'status': 'PASS', **provenance}
        else:
            result = analyze(args.config)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, str(exc) + '\n')
    print(v1.canonical(result))
