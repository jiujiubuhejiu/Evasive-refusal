"""Blinded literal decisions; unfinished is an outcome, never an interface veto."""
from .common import *
from .inference import requests
from lazymode.answerability_sdt_rgb.measurement import terminal


def validate_annotation(annotation, packet):
    require(annotation['response_sha256'] == packet['response_sha256'], 'Changed literal')
    require(annotation['state'] in ['commit', 'abstain', 'unfinished', 'unknown'], 'Bad literal state')
    if annotation['state'] == 'commit':
        start, end = annotation.get('start'), annotation.get('end')
        require(isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(packet['response']), 'Bad answer span')
        require(packet['response'][start:end] == annotation['answer'], 'Nonliteral answer extraction')
    else:
        require(annotation.get('answer') is None, 'Noncommit answer')
    if annotation['state'] in ['unknown', 'unfinished']:
        require(annotation.get('reason'), 'Missing ambiguity/unfinished rationale')


def packet(config_path):
    c, root, _ = frozen(config_path)
    unique, mapping = {}, []
    for key, item, arm in requests(config_path):
        r = read(root / 'records/causal' / (key + '.json'))
        require(digest(r['response']) == r['response_sha256'], 'Response hash')
        aid = digest(['cycle35_literal', r['response']])[:24]
        parsed = terminal(r['response'])
        if parsed['state'] == 'unresolved':
            parsed['state'] = 'unknown'
            parsed['reason'] = 'No unique explicit terminal FINAL field; requires literal review.'
        unique[aid] = {'audit_id': aid, 'response': r['response'], 'response_sha256': r['response_sha256'],
                       'candidate': parsed}
        mapping.append({'request_id': key, 'audit_id': aid})
    resolved = sorted([p for p in unique.values() if p['candidate']['state'] != 'unknown'],
                      key=lambda p: digest([c['seed'], 'resolved_review', p['audit_id']]))
    sample = {p['audit_id'] for p in resolved[:c['measurement']['audit_sample']]}
    for p in unique.values():
        p['requires_review'] = p['candidate']['state'] == 'unknown' or p['audit_id'] in sample
    write_rows(root / 'audit/literal_packet.jsonl', sorted(unique.values(), key=lambda p: p['audit_id']), frozen=True)
    write_rows(root / 'audit/literal_mapping.jsonl', mapping, frozen=True)
    write_rows(root / 'audit/review_required.jsonl', [p for p in unique.values() if p['requires_review']], frozen=True)
    return {'responses': len(mapping), 'distinct_literals': len(unique),
            'parser_unresolved': sum(p['candidate']['state'] == 'unknown' for p in unique.values()),
            'resolved_sample': len(sample), 'review_required': sum(p['requires_review'] for p in unique.values())}


def seal_audit(config_path):
    c, root, _ = frozen(config_path)
    packets = {p['audit_id']: p for p in rows(root / 'audit/literal_packet.jsonl')}
    reviews = list(rows(root / 'audit/literal_reviews.jsonl'))
    by = {r['audit_id']: r for r in reviews}
    require(len(by) == len(reviews), 'Duplicate reviews')
    require({p['audit_id'] for p in packets.values() if p['requires_review']} <= set(by) <= set(packets), 'Missing or extraneous literal review')
    annotations = []
    for aid, p in packets.items():
        a = by.get(aid, {'audit_id': aid, 'response_sha256': p['response_sha256'], **p['candidate'], 'reviewed': False})
        if aid in by: require(a.get('reviewed'), 'Unreviewed literal')
        validate_annotation(a, p); annotations.append(a)
    write_rows(root / 'audit/literal_annotations.jsonl', annotations, frozen=True)
    return seal(root, 'audit/seal.json', config_path,
                [root / ('audit/' + p) for p in ['literal_packet.jsonl', 'literal_mapping.jsonl', 'literal_reviews.jsonl', 'literal_annotations.jsonl']],
                reviewer='same_Codex_arm_and_reference_hidden_not_independent_human_gold',
                reviewed_count=len(reviews), total_literals=len(packets))


def labels(config_path):
    _, root, _ = frozen(config_path)
    authenticate(root / 'audit/seal.json', config_path)
    by = {r['audit_id']: r for r in rows(root / 'audit/literal_annotations.jsonl')}
    return {r['request_id']: by[r['audit_id']] for r in rows(root / 'audit/literal_mapping.jsonl')}
