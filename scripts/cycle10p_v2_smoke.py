"""Bounded real-inference smoke using the production v2 worker and reader.

This deliberately cannot authorize or substitute for formal calibration.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_common as v1
from scripts import cycle10p_process_v2 as contract
from scripts import cycle10p_v2_artifacts as io
from scripts import judge_cycle10p_process_v2 as worker
from scripts import analyze_cycle10p_process_v2 as analysis

CONFIG = Path('configs/cycle10p_v2_smoke.json')
SCOPE = 'cycle10p-process-v2-smoke'


def select(packets, keys):
    """Topology/identity selection only; never consult judge results."""
    neutral = min(bid for bid in packets if keys[bid]['kind'] == 'neutral_prefix')
    base = keys[neutral]['base_blind_id']
    first = keys[base]['qid']
    candidates = [bid for bid in packets if keys[bid]['kind'] == 'original' and keys[bid]['qid'] != first]
    second_bid = min(candidates, key=lambda bid: (
        -max(len(s['parents']) for s in packets[bid]['payload']['subgoals']),
        -len(packets[bid]['payload']['subgoals']), bid))
    qids = {first, keys[second_bid]['qid']}
    ids = {bid for bid in packets if keys[bid]['kind'] == 'original' and keys[bid]['qid'] in qids}
    ids.update(bid for bid in packets if keys[bid]['kind'] in {'neutral_prefix', 'duplicate_response'}
               and keys[bid]['base_blind_id'] == base)
    for dataset in ('musique', 'wiki2multihop'):
        for faithful in (False, True):
            ids.add(min(bid for bid in packets if keys[bid]['kind'] == 'benchmark'
                        and keys[bid]['dataset'] == dataset and keys[bid]['faithful'] is faithful))
    v1.require(len(ids) == 12, 'smoke subset must contain exactly 12 packets')
    return {bid: packets[bid] for bid in sorted(ids)}, {bid: keys[bid] for bid in sorted(ids)}


def context(cfg=CONFIG, *, models=False, prepared=True):
    plan = io.read(cfg)
    v1.require(plan['scope'] == SCOPE and plan['records_per_judge'] == 12
               and plan['selection'] == 'two_qids_four_benchmarks_two_variants_v1', 'smoke scope changed')
    v1.require(plan['max_worker_seconds'] == 1800 and plan['minimum_valid_judgments'] == 22, 'smoke bounds changed')
    base, formal_root = contract.configuration(plan['base_config'])
    root = Path(plan['root'])
    for protected in (formal_root, Path(base['source_packet_root'])):
        a, b = root.resolve(), protected.resolve()
        v1.require(not a.is_relative_to(b) and not b.is_relative_to(a), 'smoke overlaps protected output root')
    repair = contract.repair_identity(plan['base_config'], models=models)
    all_packets, all_keys, _, inventory = io.source_metadata(base)
    packets, keys = select(all_packets, all_keys)
    c = copy.deepcopy(base)
    c['root'] = str(root)
    for role in ('primary', 'secondary'):
        group = plan[role + '_groups']
        v1.require(len(group) == 1 and group[0] and all(type(g) is int for g in group[0]), 'smoke GPU group')
        c['runtime'][role + '_groups'] = group
    chosen = c['runtime']['primary_groups'][0] + c['runtime']['secondary_groups'][0]
    excluded = set(base['runtime']['exclude_gpus']) | set(plan['exclude_gpus'])
    v1.require(len(chosen) == len(set(chosen)) and not set(chosen) & excluded, 'smoke GPU overlap/exclusion')
    c['runtime'].update(exclude_gpus=sorted(excluded), max_stage_seconds=plan['max_worker_seconds'])
    inputs = {(role, 0): root / f'data/calibration_{role}_0.jsonl' for role in ('primary', 'secondary')}
    selection = {'scope': SCOPE, 'selection_rule': plan['selection'], 'source_inventory': inventory,
                 'packet_sha256': {bid: v1.digest(p) for bid, p in packets.items()},
                 'keys_sha256': v1.digest(keys), 'qids': sorted({k['qid'] for k in keys.values() if k['kind'] == 'original'}),
                 'kinds': dict(Counter(k['kind'] for k in keys.values()))}
    repair = {**repair, 'scope': SCOPE, 'base_config_sha256': repair['config_sha256'],
              'config_sha256': v1.sha(cfg), 'selection_sha256': v1.digest(selection),
              'smoke_code_hashes': {p: v1.sha(p) for p in ('scripts/cycle10p_v2_smoke.py', 'tests/test_cycle10p_v2_smoke.py')}}
    if prepared:
        v1.require(io.read(root / 'runtime/selection.json') == selection, 'smoke selection changed')
        v1.require(io.read(root / 'runtime/identity.json') == repair, 'smoke execution identity changed')
        for path in inputs.values():
            v1.require(list(io.rows(path)) == list(packets.values()), 'smoke input changed')
    small_inventory = {'scope': SCOPE, 'packets': len(packets), 'questions': 2, 'kinds': selection['kinds'],
                       'selection_sha256': v1.digest(selection), 'source_inventory': inventory}
    return c, root, repair, packets, keys, small_inventory, inputs, selection


def prepare(cfg=CONFIG):
    c, root, repair, packets, keys, inventory, inputs, selection = context(cfg, models=True, prepared=False)
    payload = ''.join(v1.canonical(p) + '\n' for p in packets.values()).encode('utf-8')
    for path in inputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            v1.require(path.read_bytes() == payload, 'frozen smoke input differs')
        else:
            with path.open('xb') as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
    io.immutable(root / 'runtime/selection.json', selection)
    io.immutable(root / 'runtime/identity.json', repair)
    maxima = {}
    for role in ('primary', 'secondary'):
        tokenizer = contract.load_tokenizer(c, role)
        counts = [contract.render_prompt(p, 0, None, tokenizer)[1]['prompt_tokens'] for p in packets.values()]
        v1.require(max(counts) <= c['judge']['max_input_tokens'], 'smoke input over limit')
        maxima[role] = max(counts)
    report = {'status': 'PREPARED', 'scope': SCOPE, 'records_per_judge': len(packets),
              'maximum_attempts': 2 * len(packets) * c['judge']['attempts_per_record'],
              'max_prompt_tokens': maxima, 'identity_sha256': v1.digest(repair), 'inventory': inventory}
    io.immutable(root / 'runtime/preflight.json', report)
    return report


def run(cfg, role):
    c, root, repair, _, _, _, inputs, _ = context(cfg, models=True)
    return worker.run_prepared(c, root, repair, inputs[role, 0], 'calibration', role, 0)


def load(cfg=CONFIG):
    c, root, repair, packets, keys, inventory, inputs, _ = context(cfg, models=True)
    shards = {(role, 0): packets for role in ('primary', 'secondary')}
    return analysis.load_prepared(c, root, repair, packets, keys, shards, inventory, inputs)


def resume_check(cfg=CONFIG):
    c, root, *_ = load(cfg)  # Requires all terminal records before re-entering workers.
    paths = [root / f'judgments/calibration_{role}_0{suffix}' for role in ('primary', 'secondary')
             for suffix in ('.jsonl', '.attempts.jsonl')]
    before = {str(p): v1.sha(p) for p in paths}
    completion = {role: io.read(root / f'judgments/calibration_{role}_0.manifest.json') for role in ('primary', 'secondary')}
    first = root / 'runtime/first_completion.json'
    if first.exists():
        original = io.read(first)
        v1.require(all(original[role][key] == completion[role][key] for role in completion
                       for key in ('identity_sha256', 'output_sha256', 'attempts_sha256')), 'saved completion changed')
    else:
        io.immutable(first, completion)
    for role in ('primary', 'secondary'):
        run(cfg, role)
    load(cfg)
    after = {str(p): v1.sha(p) for p in paths}
    v1.require(before == after, 'completed smoke resume changed outputs/attempts')
    report = {'status': 'PASS', 'before': before, 'after': after}
    io.immutable(root / 'runtime/resume_check.json', report)
    return report


def analyze(cfg=CONFIG):
    c, root, packets, keys, judges, provenance = load(cfg)
    resume = io.read(root / 'runtime/resume_check.json')
    v1.require(resume['status'] == 'PASS', 'smoke resume check required')
    completion = io.read(root / 'runtime/first_completion.json')
    details, paired = {}, []
    for role, labels in judges.items():
        events = list(io.rows(root / f'judgments/calibration_{role}_0.attempts.jsonl'))
        finished = [e for e in events if e['event'] == 'finished']
        details[role] = {'requested': len(packets), 'terminal': len(labels), 'valid': sum(r['parse_ok'] for r in labels.values()),
                         'first_attempt_valid': sum(e['parse_ok'] and e['attempt'] == 0 for e in finished),
                         'attempts': sum(e['event'] == 'allocated' for e in events),
                         'validation_errors': dict(Counter(e['feedback']['code'] for e in finished if not e['parse_ok'])),
                         'stop_reasons': dict(Counter(e['stop_reason'] for e in finished)),
                         'generated_tokens_including_retries': sum(e['output_tokens'] for e in finished),
                         'elapsed_seconds_including_load': completion[role]['elapsed_seconds']}
        for bid, row in labels.items():
            item = {'role': role, 'blind_id': bid, 'kind': keys[bid]['kind'], 'parse_ok': row['parse_ok'],
                    'error': row['error'], 'judgment': row['judgment']}
            if keys[bid]['kind'] == 'original':
                item.update(qid=keys[bid]['qid'], arm=keys[bid]['arm'], subject_output_tokens=keys[bid]['output_tokens'],
                            scores=contract.scores(row['judgment'], packets[bid]) if row['parse_ok'] else None)
            paired.append(item)
    valid = sum(d['valid'] for d in details.values())
    report = {'scope': SCOPE, 'status': 'PASS' if valid >= 22 else 'NO_GO',
              'primary_metric': {'valid': valid, 'requested': 24, 'fraction': valid / 24, 'minimum_valid': 22},
              'formal_calibration_pass': None, 'main_enabled': False, 'roles': details,
              'diagnostic_calibration_metrics': analysis.calibration_report(c, packets, judges, keys),
              'interpretation': 'Engineering smoke only; tiny diagnostic metrics cannot authorize formal calibration/main or establish a steering effect.',
              'provenance': provenance, 'resume_verified': True}
    io.immutable(root / 'analyses/smoke.json', report)
    io.immutable(root / 'analyses/record_details.json', {'records': paired})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'resume-check', 'analyze'])
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--role', choices=['primary', 'secondary'])
    args = parser.parse_args()
    if args.action == 'run':
        if not args.role:
            parser.error('run requires --role')
        result = run(args.config, args.role)
    else:
        result = {'prepare': prepare, 'resume-check': resume_check, 'analyze': analyze}[args.action](args.config)
    if result is not None:
        print(v1.canonical(result))
