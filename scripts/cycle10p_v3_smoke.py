"""Bounded real-inference smoke using the isolated v3 worker and reader.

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
from scripts import cycle10p_process_v3 as contract
from scripts import cycle10p_v2_artifacts as io
from scripts import judge_cycle10p_process_v3 as worker
from scripts import analyze_cycle10p_process_v3 as analysis

CONFIG = Path('configs/cycle10p_v3_smoke.json')
SCOPE = 'cycle10p-process-v3-smoke'


def reference_check(packet, audit):
    source={k:packet['payload'][k] for k in ('question','context','subgoals')}
    v1.require(audit['source_sha256']==v1.digest(source),'reference source changed')
    contract.slots(packet)
    v1.require(audit['status']=='PASS','reference quarantined: '+audit['rationale'])
    refs=audit['support_refs']; cats=contract.catalogs(packet)['evidence']
    v1.require(len(refs)==len(source['subgoals']) and all(r and all(i in cats for i in r) for r in refs),'missing audited reference support')
    return True


def select(packets,keys,audit):
    ids=audit['source_ids']
    v1.require(len(ids)==15 and len(set(ids))==15,'source selection count')
    selected={bid:packets[bid] for bid in ids}; selected_keys={bid:keys[bid] for bid in ids}
    for bid,p in audit['synthetic_packets'].items():
        v1.require(bid not in packets,'synthetic ID collision')
        selected[bid]=p; selected_keys[bid]={'kind':'synthetic','qid':bid,'packet_sha256':v1.digest(p)}
    # Authenticate every recorded quarantine as well as the included reference audit.
    for qid,check in audit['references'].items():
        candidates=[p for b,p in packets.items() if keys[b].get('qid')==qid and keys[b]['kind']=='original']
        p=audit['synthetic_packets'][qid] if qid in audit['synthetic_packets'] else candidates[0]
        source={k:p['payload'][k] for k in ('question','context','subgoals')}
        v1.require(v1.digest(source)==check['source_sha256'],'screened source changed')
    for bid,p in selected.items():
        if p['task']=='process':
            key=selected_keys[bid]
            qid=key['qid'] if 'qid' in key else keys[key['base_blind_id']]['qid']
            reference_check(p,audit['references'][qid])
    v1.require(set(audit['expected'])=={b for b,p in selected.items() if p['task']=='process'},'local expectation coverage')
    v1.require(len(selected)==18,'smoke must have 18 packets')
    return dict(sorted(selected.items())),dict(sorted(selected_keys.items()))


def context(cfg=CONFIG, *, models=False, prepared=True):
    plan = io.read(cfg)
    v1.require(plan['scope'] == SCOPE and plan['records_per_judge'] == 18, 'smoke scope changed')
    v1.require(plan['max_worker_seconds'] == 1800 and plan['minimum_audit_matches'] == 25, 'smoke bounds changed')
    base, formal_root = contract.configuration(plan['base_config'])
    root = Path(plan['root'])
    for protected in (formal_root, Path(base['source_packet_root']),
                      Path('outputs/selective_disengagement_cycle10p_process_v2'),
                      Path('outputs/selective_disengagement_cycle10p_process_v2_smoke_20261003'),
                      Path('outputs/selective_disengagement_cycle10p_process_v3_smoke_20261003')):
        a, b = root.resolve(), protected.resolve()
        v1.require(not a.is_relative_to(b) and not b.is_relative_to(a), 'smoke overlaps protected output root')
    repair = contract.repair_identity(plan['base_config'], models=models)
    all_packets, all_keys, _, inventory = io.source_metadata(base)
    audit=io.read(plan['audit'])
    packets, keys = select(all_packets, all_keys,audit)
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
    policy={'model_placement':'balanced','single_record_prefill_threshold':3000,
            'cuda_allocator':'expandable_segments:True'}
    v1.require(plan['memory_policy']==policy,'corrective memory policy changed')
    c['runtime'].update(policy)
    inputs = {(role, 0): root / f'data/calibration_{role}_0.jsonl' for role in ('primary', 'secondary')}
    selection = {'scope': SCOPE, 'selection_rule': audit['selection_rule'], 'source_inventory': inventory,
                 'audit_sha256': v1.sha(plan['audit']),
                 'packet_sha256': {bid: v1.digest(p) for bid, p in packets.items()},
                 'keys_sha256': v1.digest(keys), 'qids': sorted({k['qid'] for k in keys.values() if k['kind'] == 'original'}),
                 'kinds': dict(Counter(k['kind'] for k in keys.values()))}
    repair = {**repair, 'scope': SCOPE, 'base_config_sha256': repair['config_sha256'],
              'config_sha256': v1.sha(cfg), 'selection_sha256': v1.digest(selection),
              'smoke_code_hashes': {p: v1.sha(p) for p in ('scripts/cycle10p_v3_smoke.py', 'tests/test_cycle10p_process_v3.py')}}
    if prepared:
        v1.require(io.read(root / 'runtime/selection.json') == selection, 'smoke selection changed')
        v1.require(io.read(root / 'runtime/identity.json') == repair, 'smoke execution identity changed')
        for path in inputs.values():
            v1.require(list(io.rows(path)) == list(packets.values()), 'smoke input changed')
    small_inventory = {'scope': SCOPE, 'packets': len(packets), 'questions': 3, 'kinds': selection['kinds'],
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


def audit_label(value, expected, packet):
    states=[s['state'] for s in value['steps'].values()]
    links=[s['link_status'] for s in value['steps'].values()]
    checks={'states':states==expected['states'],'links':links==expected['links'],
            'first_answer':value['answer']=={'status':'ABSENT' if expected['answer_ref']=='NONE' else 'PRESENT','ref':expected['answer_ref']},
            'redundancy':value['redundant']['status']==('PRESENT' if expected['redundant'] else 'ABSENT')}
    citation_checks={}
    for n,s in enumerate(value['steps'].values()):
        for f,e in [('response_refs','response_ref_any'),('evidence_refs','evidence_ref_any')]:
            choices=expected[e][n]
            if choices: citation_checks[f'{n+1}.{f}']=bool(set(s[f]) & set(choices))
    return {'pass':all(checks.values()),'checks':checks,'citation_pass':all(citation_checks.values()),'citation_checks':citation_checks}


def analyze(cfg=CONFIG):
    c,root,packets,keys,judges,provenance=load(cfg)
    audit=io.read(io.read(cfg)['audit'])
    v1.require(io.read(root/'runtime/resume_check.json')['status']=='PASS','resume proof required')
    completion=io.read(root/'runtime/first_completion.json')
    roles={};records=[]
    for role,labels in judges.items():
        events=list(io.rows(root/f'judgments/calibration_{role}_0.attempts.jsonl'))
        finished=[e for e in events if e['event']=='finished']
        role_records=[]
        for bid,row in labels.items():
            p=packets[bid]; item={'role':role,'blind_id':bid,'kind':keys[bid]['kind'],'parse_ok':row['parse_ok'],'judgment':row['judgment']}
            if p['task']=='process':
                item.update(audit=audit_label(row['judgment'],audit['expected'][bid],p) if row['parse_ok'] else {'pass':False,'citation_pass':False},
                            scores=contract.scores(row['judgment'],p) if row['parse_ok'] else None,
                            resolved=contract.resolved(row['judgment'],p) if row['parse_ok'] else None)
            if keys[bid]['kind']=='original': item.update(qid=keys[bid]['qid'],arm=keys[bid]['arm'],transition=keys[bid]['transition'],subject_output_tokens=keys[bid]['output_tokens'])
            role_records.append(item)
        records.extend(role_records)
        roles[role]={'requested':len(packets),'valid':sum(r['parse_ok'] for r in labels.values()),
             'process_audit_matches':sum(x.get('audit',{}).get('pass',False) for x in role_records),
             'citation_audit_matches':sum(x.get('audit',{}).get('citation_pass',False) for x in role_records),
             'process_requested':14,'attempts':sum(e['event']=='allocated' for e in events),
             'first_attempt_valid':sum(e['parse_ok'] and e['attempt']==0 for e in finished),
             'retry_recovered':sum(r['parse_ok'] and r['attempt']>0 for r in labels.values()),
             'validation_errors':dict(Counter(x['code'] for e in finished if not e['parse_ok'] for x in e['feedback']['errors'])),
             'generated_tokens_including_retries':sum(e['output_tokens'] for e in finished),
             'stop_reasons':dict(Counter(e['stop_reason'] for e in finished)),
             'elapsed_seconds_including_load':completion[role]['elapsed_seconds']}
    matches=sum(x['process_audit_matches'] for x in roles.values())
    pairs=[]
    for role in roles:
        for qid in audit['selected_qids']:
            group={r['arm']:r for r in records if r['role']==role and r.get('qid')==qid}
            baseline,ser=group['baseline'],group['neg_vnat']
            usable=all(x['parse_ok'] and x['audit']['pass'] and x['audit']['citation_pass'] for x in [baseline,ser])
            pairs.append({'role':role,'qid':qid,'transition':baseline['transition'],'locally_audited_usable':usable,
                          'subject_token_delta':ser['subject_output_tokens']-baseline['subject_output_tokens'],
                          'progress_delta_descriptive':ser['scores']['progress']-baseline['scores']['progress'] if usable else None,
                          'first_answer_span_delta_descriptive':ser['scores']['answer_position']-baseline['scores']['answer_position'] if usable and all(x['scores']['answer_position'] is not None for x in [baseline,ser]) else None})
    report={'scope':SCOPE,'status':'PASS' if matches>=25 else 'NO_GO',
            'primary_metric':{'local_audit_matches':matches,'requested':28,'minimum':25,'fraction':matches/28},
            'formal_calibration_pass':None,'main_enabled':False,'roles':roles,
            'diagnostic_calibration_metrics':analysis.calibration_report(c,packets,judges,keys),
            'reference_screen':{'reviewed':len(audit['references']),'quarantined':sum(x['status']=='QUARANTINED' for x in audit['references'].values()),'local_review_only':True},
            'historical_outcome_caution':audit['historical_outcome_caution'],
            'paired_diagnostics':pairs,'provenance':provenance,
            'interpretation':'Small selected development sample; local audit is not independent human gold. Format integrity, semantic reliability, subject token count and evaluator cost are separate. No population or causal process-effect claim.'}
    io.immutable(root/'analyses/smoke.json',report)
    io.immutable(root/'analyses/record_details.json',{'records':records})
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
