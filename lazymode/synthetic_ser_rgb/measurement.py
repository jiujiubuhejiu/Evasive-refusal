"""All-literal, arm/reference-hidden review and measurement-only qualification."""
from .common import *
from .inference import requests
from lazymode.answerability_sdt_rgb.measurement import terminal


def packet(config_path, phase):
    c, root = config(config_path)
    scheduled = requests(config_path, phase)
    unique = {}; mapping = []
    parent = Path(c['parent_root']); previous = {}
    for oldphase in ['development','causal']:
        authenticate(parent / 'audit' / (oldphase+'_literal_seal.json'))
        anns = {r['audit_id']:r for r in rows(parent/'audit'/(oldphase+'_literal_annotations.jsonl'))}
        for r in rows(parent/'audit'/(oldphase+'_literal_packet.jsonl')):
            previous[r['response']] = anns[r['audit_id']]
    for key, _, _ in scheduled:
        r = read(root/'records'/phase/(key+'.json'))
        require(digest(r['response']) == r['response_sha256'], 'Response identity drift')
        aid = digest(['synthetic_ser_literal',r['response']])[:24]
        candidate = terminal(r['response'])
        origin = 'parser_requires_review'
        if r['response'] in previous:
            a = previous[r['response']]
            candidate = {k:a.get(k) for k in ['state','answer','start','end']}
            origin = 'identical_literal_previously_reviewed_in_RGB'
        unique[aid] = {'audit_id':aid,'response':r['response'],'response_sha256':r['response_sha256'],
                      'candidate':candidate,'candidate_origin':origin}
        mapping.append({'request_id':key,'audit_id':aid})
    write_rows(root/'audit'/(phase+'_packet.jsonl'), sorted(unique.values(),key=lambda r:r['audit_id']), frozen=True)
    write_rows(root/'audit'/(phase+'_mapping.jsonl'), mapping, frozen=True)
    return {'responses':len(scheduled),'distinct_literals':len(unique)}


def seal_audit(config_path, phase):
    c, root = config(config_path)
    pp = root/'audit'/(phase+'_packet.jsonl'); ap = root/'audit'/(phase+'_annotations.jsonl')
    packets = {r['audit_id']:r for r in rows(pp)}; annotations = list(rows(ap))
    require(len(annotations)==len(packets) and {r['audit_id'] for r in annotations}==set(packets), 'Missing/duplicate review')
    for r in annotations:
        p = packets[r['audit_id']]
        require(r['response_sha256']==p['response_sha256'] and r['reviewed'], 'Unchecked review')
        require(r['state'] in ['commit','abstain','unresolved'], 'Bad state')
        if r['state']=='commit':
            require(isinstance(r['start'],int) and isinstance(r['end'],int), 'Missing literal span')
            require(0 <= r['start'] < r['end'] <= len(p['response']), 'Bad literal span')
            require(p['response'][r['start']:r['end']] == r['answer'], 'Nonliteral answer')
        else:
            require(r.get('answer') is None, 'Noncommit answer')
    return seal(root,'audit/'+phase+'_seal.json',config_path,[pp,ap,root/'audit'/(phase+'_mapping.jsonl')],
                reviewer='same_Codex_arm_gold_hidden_literal_review_not_independent_human', distinct_literals=len(packets))


def labels(config_path, phase):
    c, root = config(config_path)
    authenticate(root/'audit'/(phase+'_seal.json'),config_path)
    annotations = {r['audit_id']:r for r in rows(root/'audit'/(phase+'_annotations.jsonl'))}
    mapping = {r['request_id']:r['audit_id'] for r in rows(root/'audit'/(phase+'_mapping.jsonl'))}
    return {key:annotations[aid] for key,aid in mapping.items()}


def interface(config_path):
    c, root, _ = frozen(config_path); annotations = labels(config_path,'qualification')
    counts = {arm:[] for arm in c['interventions']['arms']}
    for key, item, arm in requests(config_path,'qualification'):
        r = read(root/'records/qualification'/(key+'.json'))
        a = annotations[key]
        require(r['generated_tokens']==len(r['token_ids']), 'Lost generated tokens')
        require(r['processed_input_tokens']==r['prompt_tokens']+r['generated_tokens']-1, 'Wrong processed cost')
        expected = item['instruction_input'] if arm=='instruction' else item
        require(r['input_sha256']==expected['prompt_sha256'], 'Wrong prompt arm')
        if arm not in ['native','instruction']:
            require(r['intervened_calls']==r['generated_tokens'] and r['intervened_positions']==r['processed_input_tokens'], 'Wrong hook timing')
        counts[arm].append(a['state']!='unresolved')
    rates = {a:sum(x)/len(x) for a,x in counts.items()}; overall = sum(sum(x) for x in counts.values())/128
    passed = overall >= c['measurement']['interface_min_resolved_overall'] and min(rates.values()) >= c['measurement']['interface_min_resolved_per_arm']
    return seal(root,'qualification/interface.json',config_path,[root/'audit/qualification_seal.json',root/'directions/seal.json'],
                passed=passed,resolved_overall=overall,resolved_by_arm=rates,response_count=128,
                rule='Measurement coverage and cost/hook identities; no efficacy qualification.')
