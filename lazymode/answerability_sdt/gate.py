"""A conservative, independently replayable data-capacity certificate.

Only explicit final-test and reserve files are used as definite exclusions.
Other historical mentions are deliberately unnecessary to the NO_GO proof.
"""
from .contracts import *

RESERVATIONS = [
    f'outputs/{track}/data/{name}.jsonl'
    for track in ('selective_disengagement', 'selective_disengagement_cycle5')
    for name in ('test_matched_final', 'test_primary_3_4hop', 'test_reserve_2hop', 'test_strict_single_missing')
]


def capacity(nominal, protected_sets, minimum):
    all_protected = set().union(*protected_sets) if protected_sets else set()
    excluded = set(nominal) & all_protected
    possible = set(nominal) - excluded
    return {'status': 'DATA_NO_GO' if len(possible) < minimum else 'MORE_INPUT_CHECKS_REQUIRED',
            'nominal_count':len(set(nominal)), 'definitely_reserved_count':len(excluded),
            'excluded_qids':sorted(excluded), 'maximum_remaining_before_other_checks':len(possible),
            'possible_qids_before_other_checks':sorted(possible), 'required_minimum_families':minimum}


def close_input_gate(config_path):
    c,root=config(config_path)
    census_path=root/'data/identity_census.json'
    census=read(census_path)
    nominal=set(census['nominal_qids'])
    receipt=[];sets=[]
    for name in RESERVATIONS:
        p=Path(name)
        records=list(rows(p))
        ids={r['qid'] for r in records}
        receipt.append({'path':name,'sha256':sha(p),'record_count':len(records),
                        'nominal_overlap_qids':sorted(ids & nominal)})
        sets.append(ids)
    proof=capacity(nominal,sets,c['cohort']['minimum_input_valid_families'])
    require(proof['status']=='DATA_NO_GO','Do not close a feasible input gate as NO_GO')
    proof.update({'config_sha256':sha(config_path),'census_path':str(census_path),'census_sha256':sha(census_path),
                  'reservation_files':receipt,'code_sha256':code_identity(),
                  'subject_forward_examples':0,'subject_generation_calls':0,
                  'unparsed_artifact_caveat':census['read_failures'],
                  'inference':'The remainder is an upper bound, not a qualified fresh cohort. Additional identity, semantic and token checks can only reduce it.',
                  'root_cause':'The preliminary census recognized output/label-bearing JSONL and families.jsonl reservations, but omitted roleless final-test/reserve files. No subject outcomes were used in this correction.'})
    immutable(root/'reports/input_gate.json',proof)
    immutable(root/'runtime/completion.json',{'status':'DATA_NO_GO','stage':'input_qualification',
              'report':str(root/'reports/input_gate.json'),'report_sha256':sha(root/'reports/input_gate.json'),
              'subject_generation_calls':0,'subject_forward_examples':0,'controller_started':False})
    return proof


def verify(config_path):
    c,root=config(config_path)
    proof=read(root/'reports/input_gate.json')
    require(proof['config_sha256']==sha(config_path),'Config changed')
    require(sha(proof['census_path'])==proof['census_sha256'],'Census changed')
    census=read(proof['census_path']);sets=[]
    require(proof['code_sha256']==code_identity(),'Gate code changed after closure')
    require([x['path'] for x in proof['reservation_files']]==RESERVATIONS,'Reservation scope changed')
    for r in proof['reservation_files']:
        require(sha(r['path'])==r['sha256'],'Reservation artifact changed: '+r['path'])
        records=list(rows(r['path']))
        require(len(records)==r['record_count'],'Reservation count changed')
        ids={x['qid'] for x in records}
        require(sorted(ids & set(census['nominal_qids']))==r['nominal_overlap_qids'],'Reservation overlap changed')
        sets.append(ids)
    recomputed=capacity(census['nominal_qids'],sets,c['cohort']['minimum_input_valid_families'])
    require(all(proof[k]==v for k,v in recomputed.items()),'Capacity proof failed replay')
    completion=read(root/'runtime/completion.json')
    require(completion['report_sha256']==sha(root/'reports/input_gate.json'),'Completion binding changed')
    require(completion['status']==proof['status']=='DATA_NO_GO','Terminal status differs')
    require(proof['subject_generation_calls']==proof['subject_forward_examples']==0,'Subject call contradiction')
    return {'verified':True,'status':'DATA_NO_GO','nominal':proof['nominal_count'],
            'reserved':proof['definitely_reserved_count'],
            'remaining_upper_bound':proof['maximum_remaining_before_other_checks'],
            'minimum':proof['required_minimum_families'],'subject_calls':0}
