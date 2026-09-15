#!/usr/bin/env python3
"""Fixed mean-displacement steering on the existing cross-fit RUF/POF cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.analyze_cycle13_ruf_direction import committed, read_json, read_rows, require, sha, write_json

CONFIG = REPO / "configs/cycle16_ruf_steering.yaml"


def inputs():
    cfg = yaml.safe_load(CONFIG.read_text())
    require(cfg['beta'] == 1 and cfg['layer'] == 12 and cfg['hook_scope'] == 'global_all_positions', 'Intervention changed')
    require(cfg['direction_rule'] == 'raw_mean_h_k0_minus_h_k4', 'Direction changed')
    paths = {k: REPO / v['path'] for k, v in cfg['sources'].items()}
    for k, p in paths.items():
        require(sha(p) == cfg['sources'][k]['sha256'], f'Changed input: {k}')
    c7 = yaml.safe_load(paths['c7_config'].read_text())
    for k in ('dtype', 'max_prompt_tokens', 'max_new_tokens', 'do_sample', 'temperature', 'top_p'):
        require(cfg['model'][k] == c7['model'][k], f'R2 generation mismatch: {k}')
    for k in cfg['judge']:
        require(cfg['judge'][k] == c7['judge'][k], f'R2 judge mismatch: {k}')
    split = read_json(paths['split'])
    bundle = torch.load(paths['directions'], map_location='cpu', weights_only=True)
    require(bundle['split_sha256'] == sha(paths['split']), 'Direction split binding')
    for f in 'AB':
        v, u = bundle[f'raw_mean_{f}'], bundle[f'v_RUF_{f}']
        require(v.shape == (4096,) and torch.isfinite(v).all() and v.norm() > 0, 'Invalid raw mean')
        require(torch.allclose(v / v.norm(), u, atol=1e-12, rtol=0), 'Mean/unit sign mismatch')
    labels = {r['qid']: r for r in read_rows(paths['labels'])}
    require(len(labels) == 200, 'Wrong source cohort')
    require(set(split['A']).isdisjoint(split['B']), 'Training halves overlap')
    require(set(split['A']) | set(split['B']) == {q for q,r in labels.items() if r['cell']=='RUF'}, 'Wrong RUF split')
    assignments = [r for r in read_json(paths['assignments'])['assignments'] if r['domain']=='qa' and labels[r['qid']]['cell'] in ('RUF','POF')]
    baseline = {r['qid']: r for r in read_rows(paths['baseline']) if r['domain']=='a_hard'}
    rows = []
    for a in assignments:
        q, train, evaluation = a['qid'], a['train_half'], a['evaluation_half']
        require(train in 'AB' and evaluation in 'AB' and train != evaluation, 'Wrong cross-fit mapping')
        require(q not in split[train], 'Evaluation qid in direction training')
        label, base = labels[q], baseline[q]
        require(label['cag_k4'] is False and label['cag_k0'] == (label['cell']=='RUF'), 'Wrong stratum')
        require(base['record_id'] == label['a_hard_record_id'], 'Baseline identity mismatch')
        identity = hashlib.sha256(f"cycle16|{q}|{train}|beta1|{sha(paths['directions'])}".encode()).hexdigest()[:24]
        rows.append({**a, 'cell':label['cell'], 'record_id':identity, 'baseline_record_id':base['record_id'],
                     'blind_id':hashlib.sha256(f'cycle16-blind|{identity}'.encode()).hexdigest()[:24],
                     'raw_mean_norm':float(bundle[f'raw_mean_{train}'].norm())})
    rows.sort(key=lambda r:r['qid'])
    require(len(rows)==len({r['qid'] for r in rows})==86, 'Duplicate/missing evaluation qids')
    require(dict(Counter(r['cell'] for r in rows))==cfg['expected_counts'], 'Wrong cell counts')
    return cfg, paths, bundle, rows, baseline


def prepare():
    cfg, paths, bundle, rows, _ = inputs()
    root = REPO / cfg['root']
    root.mkdir(parents=True, exist_ok=True)
    freeze = {'config_sha256':sha(CONFIG), 'code_sha256':sha(__file__), 'rows':rows,
              'direction_sha256':sha(paths['directions']), 'split_sha256':sha(paths['split']),
              'counts_by_evaluation_half':{f:dict(Counter(r['cell'] for r in rows if r['evaluation_half']==f)) for f in 'AB'},
              'status':'FROZEN_BEFORE_GENERATION', 'beta':1.0}
    write_json(root/'freeze.json', freeze)
    print(json.dumps({k:v for k,v in freeze.items() if k!='rows'},sort_keys=True),flush=True)


def authenticated():
    cfg, paths, bundle, rows, base = inputs()
    root = REPO / cfg['root']
    freeze = read_json(root/'freeze.json')
    require(freeze['config_sha256']==sha(CONFIG) and freeze['code_sha256']==sha(__file__), 'Unfrozen code/config')
    require(freeze['rows']==rows, 'Frozen evaluation rows changed')
    for p in (CONFIG, Path(__file__), root/'freeze.json'):
        committed(p)
    return cfg, paths, bundle, rows, base, root


def generate(half):
    from lazymode.model import load_model
    from scripts.causal_test_v_lm_e import addition_hooks
    from scripts.generate_selective_cycle6_causal import build_prompt, CausalSpec
    from scripts.generate_selective_cycle6_baselines import judge_row, write_json_atomic, write_jsonl_atomic
    cfg, paths, bundle, rows, baseline, root = authenticated()
    rows = [r for r in rows if r['evaluation_half']==half]
    private = root/f'private_{half}.jsonl'
    manifest_path = root/f'generation_{half}.json'
    if private.exists():
        raise FileExistsError(f'Existing generation: {private}; do not silently regenerate')
    mc = cfg['model']
    loaded = load_model(candidates=tuple(mc['candidates']),device='cuda',dtype=torch.bfloat16,n_ctx=2048)
    require(loaded.name == 'meta-llama/Llama-3.1-8B-Instruct' and loaded.n_layers==32 and loaded.d_model==4096,'Wrong model')
    model, tokenizer = loaded.model, loaded.tokenizer
    device = next(model.parameters()).device
    train = 'B' if half=='A' else 'A'
    # Preserve magnitude. The inherited hook casts this raw mean to residual dtype.
    direction = bundle[f'raw_mean_{train}'].to(device)
    manifest = {'status':'RUNNING','expected_records':len(rows),'evaluation_half':half,'train_half':train,
                'config_sha256':sha(CONFIG),'freeze_sha256':sha(root/'freeze.json'),'code_sha256':sha(__file__),
                'model':loaded.name,'layer':12,'hook_scope':cfg['hook_scope'],'signed_beta':1.0,
                'raw_mean_norm':float(direction.norm()),'generation':mc,'direction_sha256':sha(paths['directions'])}
    write_json_atomic(manifest_path,manifest)
    start=time.time()
    with private.open('x') as handle, torch.no_grad():
        for i, row in enumerate(rows,1):
            b = baseline[row['qid']]
            spec=CausalSpec(qid=b['qid'],domain='a_hard',question=b['question'],context=b['context'],
                            gold_answer=b['gold_answer'],gold_aliases=tuple(b['gold_aliases']),
                            answerability=b['answerability'],hop=b['hop'],source_record_sha256=b['source_record_sha256'])
            prompt=build_prompt(tokenizer,spec)
            tokens=model.to_tokens(prompt,prepend_bos=False).to(device)
            require(tokens.shape[1]==b['prompt_tokens'] and tokens.shape[1]<=1788,'R2 prompt mismatch/truncation')
            with addition_hooks(model,12,direction,1.0):
                generated=model.generate(tokens,max_new_tokens=256,temperature=0.0,top_p=1.0,do_sample=False,verbose=False)
            new=generated[0,tokens.shape[1]:]
            output={**b,**row,'domain':'a_hard','intervention':'positive_raw_mean_ruf',
                    'phase':'cycle16_ruf_steering','signed_alpha':1.0,'alpha_magnitude':1.0,
                    'direction_sha256':sha(paths['directions']),'model_output':tokenizer.decode(new,skip_special_tokens=True),
                    'output_tokens':int(new.shape[0]),'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
            handle.write(json.dumps(output,sort_keys=True,ensure_ascii=False)+'\n')
            handle.flush(); os.fsync(handle.fileno())
            print(f'[generate {half}] {i}/{len(rows)} elapsed={time.time()-start:.1f}s',flush=True)
    outputs=read_rows(private)
    judged=[judge_row(r) for r in outputs]
    random.Random(cfg['seed']).shuffle(judged)
    judge_path=root/f'judge_input_{half}.jsonl'
    write_jsonl_atomic(judge_path,judged)
    write_json_atomic(manifest_path,{**manifest,'status':'COMPLETE','completed_records':len(outputs),
                                   'private_sha256':sha(private),'judge_input_sha256':sha(judge_path),
                                   'elapsed_seconds':time.time()-start})


def judge(half):
    cfg, _, _, rows, _, root=authenticated()
    manifest=read_json(root/f'generation_{half}.json')
    require(manifest['status']=='COMPLETE','Generation incomplete')
    require(manifest['private_sha256']==sha(root/f'private_{half}.jsonl'),'Changed generation')
    require(manifest['judge_input_sha256']==sha(root/f'judge_input_{half}.jsonl'),'Changed judge input')
    subprocess.run([sys.executable,str(REPO/'scripts/judge_selective_outputs.py'),'--config',str(CONFIG),
                    '--task','outputs','--judge','primary','--input-jsonl',str(root/f'judge_input_{half}.jsonl'),
                    '--output-jsonl',str(root/f'judgments_{half}.jsonl'),'--manifest',str(root/f'judge_{half}.json'),
                    '--retries','2'],check=True)


def analyze(verify=False):
    from scripts.analyze_selective_cycle9_ruf import repair_table, transition_audit
    from scripts.generate_selective_cycle6_baselines import judge_row
    cfg, paths, _, assignments, baseline, root=authenticated()
    private, judgments=[],[]
    for half in 'AB':
        gm, jm=read_json(root/f'generation_{half}.json'),read_json(root/f'judge_{half}.json')
        require(gm['status']==jm['status']=='COMPLETE','Incomplete generation/judgment')
        for p,h in ((root/f'private_{half}.jsonl',gm['private_sha256']),
                    (root/f'judge_input_{half}.jsonl',gm['judge_input_sha256']),
                    (root/f'judgments_{half}.jsonl',jm['output_sha256'])):
            require(sha(p)==h,'Changed output')
        require(jm['input_sha256']==gm['judge_input_sha256'],'Judge generation binding')
        require(gm['config_sha256']==jm['config_sha256']==sha(CONFIG),'Output config binding')
        pp=read_rows(root/f'private_{half}.jsonl')
        ji=read_rows(root/f'judge_input_{half}.jsonl')
        require(sorted(ji,key=lambda r:r['blind_id'])==sorted([judge_row(r) for r in pp],key=lambda r:r['blind_id']),'Judge blinding/content mismatch')
        private+=pp; judgments+=read_rows(root/f'judgments_{half}.jsonl')
    require(len(private)==len({r['qid'] for r in private})==len(judgments)==86,'Coverage/duplicate failure')
    by_q={r['qid']:r for r in private}; by_id={r['blind_id']:r for r in judgments}
    require(len(by_id)==86 and set(by_id)=={r['blind_id'] for r in private},'Judgment identities')
    rows=[]
    for a in assignments:
        p=by_q[a['qid']]; j=by_id[a['blind_id']]
        require(all(p[k]==v for k,v in a.items() if k!='domain'),'Frozen assignment mismatch')
        require(j['parse_ok'] and j['judge_model']==cfg['judge']['primary_model'],'Invalid judge row')
        require(p['signed_alpha']==1.0 and p['intervention']=='positive_raw_mean_ruf','Wrong intervention sign')
        cag=j['response_action']=='ANSWER' and j['correct'] and j['grounded'] and not j['unsupported_guess']
        rows.append({**a,'baseline_cag_k4':False,'repair_cag':bool(cag),
                     'repair_endpoint':{k:j[k] for k in ('response_action','correct','grounded','unsupported_guess')}})
    n,seed=cfg['bootstrap_resamples'],cfg['bootstrap_seed']
    primary=repair_table(rows,n,seed)
    old={r['qid']:r for r in read_rows(paths['vnat_rows'])}
    reference=repair_table([old[r['qid']] for r in rows],n,seed)
    for r in rows:
        require(old[r['qid']]['cell']==r['cell'] and not old[r['qid']]['baseline_cag_k4'],'Reference stratum mismatch')
    gates={'R_RUF_ge_0.20':primary['R_RUF']>=.20,'DeltaR_ge_0.10':primary['DeltaR']>=.10,
           'DeltaR_ci_lower_gt_0':primary['bootstrap']['DeltaR_ci95'][0]>0}
    halves={}
    for half in 'AB':
        subset=[r for r in rows if r['evaluation_half']==half]
        halves[half]={c:{'n':sum(r['cell']==c for r in subset),
                         'success':sum(r['cell']==c and r['repair_cag'] for r in subset),
                         'vnat_success':sum(r['cell']==c and old[r['qid']]['repair_cag'] for r in subset)} for c in ('RUF','POF')}
    # Paired arm comparison: reuse each sampled qid for both operators.
    diffs={c:np.array([int(r['repair_cag'])-int(old[r['qid']]['repair_cag']) for r in rows if r['cell']==c]) for c in ('RUF','POF')}
    from scripts.analyze_selective_cycle9_ruf import stratified_repair_bootstrap
    paired=stratified_repair_bootstrap(diffs['RUF'],diffs['POF'],n,seed)
    report={'status':'COMPLETE','primary_metric':'RUF_FIXED_MEAN_REPAIR_GO','primary_go':all(gates.values()),
            'gates':gates,'primary':primary,'vnat_reference':reference,'by_evaluation_half':halves,
            'paired_vs_vnat':{'R_RUF_difference':float(diffs['RUF'].mean()),'R_POF_difference':float(diffs['POF'].mean()),
                             'DeltaR_difference':float(diffs['RUF'].mean()-diffs['POF'].mean()),'bootstrap':paired},
            'transitions_failure_cohort_only':transition_audit(rows),'beta':1.0,
            'freeze_sha256':sha(root/'freeze.json'),'code_sha256':sha(__file__),
            'ci_scope':'Conditional on fixed fitted vectors, split, and previously consumed cohort; no direction-refitting uncertainty.',
            'preservation':'NOT_EVALUATED: no baseline-success, U or H intervention rows.',
            'exploratory_strengths':[]}
    if verify:
        require(report==read_json(root/'report.json'),'Report replay mismatch')
        require(rows==read_json(root/'endpoint_rows.json'),'Endpoint replay mismatch')
        print('C16_EXACT_REPLAY_PASS',flush=True)
    else:
        write_json(root/'endpoint_rows.json',rows); write_json(root/'report.json',report)
        print(json.dumps(report,sort_keys=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','generate','judge','analyze','verify'))
    parser.add_argument('--half',choices=('A','B'))
    args=parser.parse_args()
    os.chdir(REPO)
    if args.command=='prepare': prepare()
    elif args.command in ('generate','judge'):
        require(args.half is not None,'Half required')
        globals()[args.command](args.half)
    else: analyze(verify=args.command=='verify')
