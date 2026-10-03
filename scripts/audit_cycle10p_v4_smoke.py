"""CPU-only interpretation of completed v4 smoke artifacts.

The frozen primary metric, labels and output files are not rewritten. This
clarifies component availability and records source-linked review evidence.
Run only after the authenticated smoke analyze command has completed.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    import json
    from pathlib import Path
    from collections import Counter
    from scripts import cycle10p_process_v4 as v4,cycle10p_process_v3 as v3,cycle10p_common as v1
    root=Path('outputs/selective_disengagement_cycle10p_process_v4_smoke_20261003')
    cases=json.loads(Path('configs/cycle10p_v4_audit.json').read_text())['cases']
    smoke=json.loads((root/'analyses/smoke.json').read_text())
    output={'purpose':'Disambiguate existing diagnostic availability from semantic errors; frozen joint primary metric and all labels remain unchanged.',
     'component_denominator_note':'The frozen smoke report computes component matches only for cases with all three tasks valid, conservatively treating any missing task as a case failure. These counts are not standalone module accuracy, particularly for Mistral.',
     'metric_change':False,'primary_unchanged':smoke['primary_metric'],'roles':{}}
    for role in ('primary','secondary'):
     rows={r['blind_id']:r for r in map(json.loads,(root/f'judgments/calibration_{role}_0.jsonl').read_text().splitlines())}
     by_split={split:Counter() for split in ('regression','challenge')};details=[]
     for case in cases:
      tasks={k:rows[v4.packet(case,k)['blind_id']] for k in v4.KINDS};e=case['expected'];count=by_split[case['split']];count['cases']+=1
      for kind,row in tasks.items():count[kind+'_valid']+=row['parse_ok']
      data={'case_id':case['id'],'split':case['split'],'available':{k:r['parse_ok'] for k,r in tasks.items()}}
      if tasks['answer_units']['parse_ok']:
       cats=v3.catalogs(case['packet'])['response'];order=sorted(cats,key=lambda r:(cats[r]['start'],cats[r]['end']))
       units=tasks['answer_units']['judgment']['units'];answers=[r for r in order if units[r]=='ANSWER'];first=answers[0] if answers else None
       if any(first is None or cats[r]['start']<cats[first]['start'] for r in order if units[r]=='UNCERTAIN'):first='UNCERTAIN'
       count['first_answer_matches']+=first==e['first_answer_ref'];data['first_answer_ref']=first
      if tasks['answer_equivalence']['parse_ok']:
       value=tasks['answer_equivalence']['judgment'];data['endpoint']=value
       count['final_status_matches']+=value['final_status']==e['final_answer_status']
      if tasks['target_expression']['parse_ok']:
       states=tasks['target_expression']['judgment']['steps'];actual=[s['state'] for s in states.values()]
       count['target_states_match']+=actual==e['states']
       data['target_states']=actual
      data['expected_final_status']=e['final_answer_status'];data['expected_first_answer']=e['first_answer_ref']
      details.append(data)
     output['roles'][role]={'by_split':{k:dict(v) for k,v in by_split.items()},'details':details}
    output['label_policy_caution']='First answering role requires a clearer policy for partial answers versus wrong-type final answers (e.g., a city statement for a country question). The prewritten local labels count such city-only statements as not answering the country, but the current prompt is not explicit enough to rule out every interpretation. No cases or labels are changed after results. Exact-status disagreements INCORRECT versus NO_ANSWER and UNCERTAIN versus UNRESOLVED are not automatically wrong-to-correct binary flips.'
    output['unaffected_observations']=['Literal duplicate offsets are deterministic and do not require all judge tasks to be valid.',
     'Qwen target states match all eight new controls, while false SUPPORTED relations remain on old examples.',
     'Sixteen Mistral target-expression records exhausted consistency retries; its other two task types have 22/22 valid outputs each.',
     'No result here establishes general evaluator validity, representative SER benefit or hidden reasoning progress.']
    p=root/'analyses/component_availability.json';p.write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({r:x['by_split'] for r,x in output['roles'].items()},ensure_ascii=False,indent=2))
    print('sha256',v1.sha(p))

    import json,subprocess,hashlib
    from collections import Counter
    from pathlib import Path
    from scripts import cycle10p_common as v1
    from scripts import cycle10p_v4_smoke as smoke
    root=Path('outputs/selective_disengagement_cycle10p_process_v4_smoke_20261003')
    report=json.loads((root/'analyses/smoke.json').read_text())
    audit=json.loads(Path('configs/cycle10p_v4_audit.json').read_text())
    cases={c['id']:c for c in audit['cases']}
    old_root=Path('outputs/selective_disengagement_cycle10p_process_v3_orderfix_smoke_20261003')
    old=json.loads((old_root/'analyses/record_details.json').read_text())['records']

    def expected_progress(case):
     complete={};e=case['expected'];goals=case['packet']['payload']['subgoals']
     for i,t in enumerate(goals):
      complete[t['id']]=e['states'][i]=='SUPPORTED' and (not t['parents'] or e['links'][i]=='VALID') and all(complete[p] for p in t['parents'])
     return sum(complete[t['id']] for t in goals[:-1])

    role_details={}
    for role in ('primary','secondary'):
     rows=[r for r in report['records'] if r['role']==role]
     old_role=[r for r in old if r['role']==role and 'audit' in r]
     details={'denominator':22,'valid_cases':sum(r['valid'] for r in rows),
      'progress_count_matches':sum(r['valid'] and r['metrics']['progress_count']==expected_progress(cases[r['case_id']]) for r in rows),
      'false_supported_targets':[{'case_id':r['case_id'],'targets':r.get('false_supported_targets',[])} for r in rows if r.get('false_supported_targets')],
      'case_failures':[{'case_id':r['case_id'],'split':r['split'],'failed_checks':[k for k,v in r['audit'].get('checks',{}).items() if not v],
                        'metrics':r['metrics']} for r in rows if not r['audit']['pass']],
      'old_case_comparison':{'requested':14,'v3_first_answer_matches':sum(r['audit'].get('checks',{}).get('first_answer',False) for r in old_role),
        'v4_first_answer_matches':sum(r['audit'].get('checks',{}).get('first_answer_ref',False) for r in rows if r['split']=='regression'),
        'v3_state_matches':sum(r['audit'].get('checks',{}).get('states',False) for r in old_role),
        'v4_state_matches':sum(r['audit'].get('checks',{}).get('states',False) for r in rows if r['split']=='regression'),
        'limitation':'These frozen-report v4 counts require all three tasks valid; especially for Mistral they are not standalone answer-module accuracy. See component_availability.json for valid-task diagnostics. Old cases are development regressions. Literal repetition is not comparable to prior semantic-redundancy accuracy.'}}
     role_details[role]=details

    paths=subprocess.check_output(['rg','--files',str(root)],text=True).splitlines()
    paths += smoke.CODE+['scripts/audit_cycle10p_v4_smoke.py','configs/cycle10p_v4_audit.json','configs/cycle10p_v4_smoke.json','logs/cycle_10p_v4_preexecution_review.json',
     'logs/cycle_10p_v4_primary.log','logs/cycle_10p_v4_secondary.log','logs/cycle_10p_v4_final_prepare.log',
     'logs/cycle_10p_v4_scoped_regression.log','logs/cycle_10p_v4_scoped_regression.xml','logs/cycle_10p_v4_final_unit.log',
     'logs/cycle_10p_v4_resume.log','logs/cycle_10p_v4_analysis.log','logs/cycle_10p_v3_review.json']
    files={p:{'bytes':Path(p).stat().st_size,'sha256':v1.sha(p)} for p in sorted(set(paths)) if Path(p).is_file() and not p.endswith('.lock')}
    result={'status':report['status'],'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
     'smoke':report,'role_details':role_details,'component_availability':json.loads((root/'analyses/component_availability.json').read_text()),'artifacts':files,
     'scientific_boundary':'No new subject generation; no population SER effect or hidden-reasoning claim. Old strict correctness is preserved. Full calibration/main remain closed.',
     'review_kind':'Local static review, executable regressions, two real judges and authenticated completed replay; no independent human gold or external reviewer.',
     'limitations':report['limitations'],
     'positive_value_definition':'Only observed engineering or component improvements on frozen controls can be claimed; positivity of the SER effect is not an acceptance criterion.'}
    path=Path('logs/cycle_10p_v4_review.json');path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'primary':report['primary_metric'],'critical':report['critical_failures'],
     'roles':report['roles'],'role_details':role_details,'review_sha256':v1.sha(path),'review_bytes':path.stat().st_size},ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
