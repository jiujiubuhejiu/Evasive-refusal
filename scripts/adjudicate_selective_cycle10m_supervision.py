#!/usr/bin/env python3
"""Symmetric three-arm union review under inherited Cycle 7 endpoint rules."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *
from scripts.analyze_selective_cycle10m_supervision import load_initial, selected_review_qids


def prepare(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    _, private, index, js = load_initial(c, root)
    qids = selected_review_qids(index, js)
    packet, mapping = [], []
    for q in qids:
        for arm in ARMS:
            original = index[q, arm]
            blind = hash_text('cycle10m-review|' + original)[:24]
            packet.append(judge_row(private[original], blind))
            mapping.append({'review_blind_id': blind, 'original_blind_id': original,
                            'qid': q, 'arm': arm, 'output_sha256': hash_text(private[original]['model_output'])})
    packet.sort(key=lambda r: r['blind_id'])
    unique(packet, 'blind_id')
    write_rows(root/'audits/review_key.jsonl', mapping)
    for w in range(2):
        write_rows(root/f'audits/review_input_{w}.jsonl', packet[w::2])
    immutable_json(root/'audits/prepare_manifest.json', {'status': 'COMPLETE', 'selected_qids': len(qids),
        'records': len(packet), 'key_sha256': sha(root/'audits/review_key.jsonl'),
        'input_sha256': {str(root/f'audits/review_input_{w}.jsonl'): sha(root/f'audits/review_input_{w}.jsonl') for w in range(2)}})
    print(f'[review] {len(qids)} qids, {len(packet)} symmetric response records', flush=True)


def review_signature(r):
    # Exact inherited narrow B-row rule, not an invented fallback label.
    from scripts.adjudicate_selective_cycle6_transitions import metric_signature
    return metric_signature({'domain': 'a_hard'}, r)


def load_review(c, root, role):
    output = {}
    for w in range(2):
        path = root/f'judgments/review_{role}_{w}.jsonl'
        inp = root/f'audits/{"tiebreak" if role == "tiebreak" else "review"}_input_{w}.jsonl'
        m = read_json(root/f'judgments/review_{role}_{w}_manifest.json')
        from scripts.judge_selective_outputs import OUTPUT_SYSTEM_PROMPT
        expected_model = c['judge']['secondary_model' if role == 'b' else 'primary_model']
        if m['model'] != expected_model or m['prompt_sha256'] != hash_text(OUTPUT_SYSTEM_PROMPT) or m['max_new_tokens'] != 220:
            raise ValueError('review model/prompt/budget changed')
        if m['config_sha256'] != sha(CONFIG):
            raise ValueError('review configuration differs')
        authenticate(path, m['output_sha256'])
        authenticate(inp, m['input_sha256'])
        current = unique(rows(path), 'blind_id')
        if set(current) != set(unique(rows(inp), 'blind_id')) or set(current) & set(output):
            raise ValueError('review coverage mismatch')
        for j in current.values():
            if role == 'b':
                review_signature(j)
            else:
                validate_judgment(j)
        output.update(current)
    return output


def tiebreak(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    a, b = load_review(c, root, 'a'), load_review(c, root, 'b')
    mapping = unique(rows(root/'audits/review_key.jsonl'), 'review_blind_id')
    if set(a) != set(b) or set(a) != set(mapping):
        raise ValueError('A/B coverage differs from frozen union')
    packets = unique([*rows(root/'audits/review_input_0.jsonl'), *rows(root/'audits/review_input_1.jsonl')], 'blind_id')
    disagree = sorted(k for k in a if review_signature(a[k]) != review_signature(b[k]))
    for w in range(2):
        write_rows(root/f'audits/tiebreak_input_{w}.jsonl', [packets[k] for k in disagree[w::2]])
    immutable_json(root/'audits/tiebreak_manifest.json', {'status': 'COMPLETE', 'records': len(disagree),
        'b_endpoint_only_rows': sum(not j.get('parse_ok') for j in b.values())})
    print(f'[review] third blind pass required for {len(disagree)} records', flush=True)


def resolve(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    a, b, t = load_review(c, root, 'a'), load_review(c, root, 'b'), load_review(c, root, 'tiebreak')
    mapping = unique(rows(root/'audits/review_key.jsonl'), 'review_blind_id')
    if set(a) != set(mapping) or set(b) != set(mapping):
        raise ValueError('incomplete symmetric adjudication')
    expected_tie = {bid for bid in mapping if review_signature(a[bid]) != review_signature(b[bid])}
    if set(t) != expected_tie:
        raise ValueError('third-pass coverage mismatch')
    final = []
    for bid, info in mapping.items():
        agreement = bid not in expected_tie
        j = validate_judgment(a[bid] if agreement else t[bid])
        final.append({**info, 'judgment': j, 'resolution': 'A_B_ENDPOINT_AGREEMENT' if agreement else 'THIRD_BLIND_PASS'})
    write_rows(root/'audits/resolved.jsonl', final)
    immutable_json(root/'audits/resolve_manifest.json', {'status': 'COMPLETE', 'resolved_records': len(final),
        'unresolved_records': 0, 'output_sha256': sha(root/'audits/resolved.jsonl'),
        'a_b_agreement_records': len(final)-len(expected_tie), 'third_pass_records': len(expected_tie)})
    print(f'[complete] uniformly resolved {len(final)} response records', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--stage', choices=['prepare', 'tiebreak', 'resolve'], required=True)
    a = p.parse_args()
    {'prepare': prepare, 'tiebreak': tiebreak, 'resolve': resolve}[a.stage](a.config)
