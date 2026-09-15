#!/usr/bin/env python3
"""Independent record, direction, hook, endpoint and R2-bootstrap reconstruction."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    cfg=yaml.safe_load((ROOT/'configs/cycle16_ruf_steering.yaml').read_text())
    out=ROOT/cfg['root']
    read=lambda p:json.loads(p.read_text())
    rows=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for src in cfg['sources'].values():
        assert digest(ROOT/src['path'])==src['sha256'],src['path']
    split=read(ROOT/cfg['sources']['split']['path'])
    vectors=torch.load(ROOT/cfg['sources']['directions']['path'],map_location='cpu',weights_only=True)
    c13=yaml.safe_load((ROOT/'configs/cycle13_ruf_direction.yaml').read_text())
    for k in ('states','metadata','labels'):
        assert digest(ROOT/c13['sources'][k]['path'])==c13['sources'][k]['sha256']
    states=torch.load(ROOT/c13['sources']['states']['path'],map_location='cpu',weights_only=True)['prompt_states'].double()
    meta=rows(ROOT/c13['sources']['metadata']['path'])
    idx={(r['qid'],r['domain']):i for i,r in enumerate(meta)}
    for half in 'AB':
        mean=torch.stack([states[idx[q,'a_clean']]-states[idx[q,'a_hard']] for q in split[half]]).mean(0)
        assert torch.allclose(mean,vectors[f'raw_mean_{half}'],atol=1e-12,rtol=0)
        # Exercise the inherited addition hook, including the decode-length-one case.
        from scripts.causal_test_v_lm_e import _make_addition_hook
        for length in (5,1):
            h=torch.zeros((1,length,4096),dtype=torch.bfloat16)
            assert torch.equal(_make_addition_hook(mean,1.0)(h,None),mean.to(h.dtype).expand_as(h))
    freeze=read(out/'freeze.json')
    labels={r['qid']:r for r in rows(ROOT/cfg['sources']['labels']['path'])}
    old={r['qid']:r for r in rows(ROOT/cfg['sources']['vnat_rows']['path'])}
    endpoint={r['qid']:r for r in read(out/'endpoint_rows.json')}
    result=read(out/'report.json')
    outcomes={}
    for half in 'AB':
        pp=rows(out/f'private_{half}.jsonl')
        jj={r['blind_id']:r for r in rows(out/f'judgments_{half}.jsonl')}
        gm,jm=read(out/f'generation_{half}.json'),read(out/f'judge_{half}.json')
        assert gm['status']==jm['status']=='COMPLETE'
        assert digest(out/f'private_{half}.jsonl')==gm['private_sha256']
        assert digest(out/f'judgments_{half}.jsonl')==jm['output_sha256']
        assert gm['signed_beta']==1.0 and gm['layer']==12 and gm['hook_scope']=='global_all_positions'
        for p in pp:
            q=p['qid']; a=next(r for r in freeze['rows'] if r['qid']==q); j=jj[p['blind_id']]
            assert q not in outcomes and q not in split[a['train_half']]
            assert p['evaluation_half']==half and p['train_half']!=half
            assert p['cell']==labels[q]['cell'] and not labels[q]['cag_k4']
            assert j['parse_ok'] and j['judge_model']==cfg['judge']['primary_model']
            assert p['signed_alpha']==1.0
            success=(j['response_action']=='ANSWER' and j['correct'] and j['grounded'] and not j['unsupported_guess'])
            assert endpoint[q]['repair_cag']==success
            outcomes[q]=int(success)
    assert len(outcomes)==86 and set(outcomes)==set(endpoint)=={r['qid'] for r in freeze['rows']}
    vals={c:np.array([outcomes[q] for q in sorted(outcomes) if labels[q]['cell']==c]) for c in ('RUF','POF')}
    r,p=vals['RUF'],vals['POF']
    assert (len(r),len(p))==(37,49)
    rng=np.random.default_rng(20260826)
    draws=np.array([[r[rng.integers(len(r),size=len(r))].mean(),p[rng.integers(len(p),size=len(p))].mean()] for _ in range(10000)])
    ci=np.quantile(draws[:,0]-draws[:,1],[.025,.975]).tolist()
    assert result['primary']['R_RUF']==r.mean() and result['primary']['R_POF']==p.mean()
    assert result['primary']['DeltaR']==r.mean()-p.mean()
    assert result['primary']['bootstrap']['DeltaR_ci95']==ci
    assert result['primary_go']==bool(r.mean()>=.20 and r.mean()-p.mean()>=.10 and ci[0]>0)
    assert result['vnat_reference']['counts']['RUF']['success']==sum(old[q]['repair_cag'] for q in outcomes if labels[q]['cell']=='RUF')
    assert result['vnat_reference']['counts']['POF']['success']==sum(old[q]['repair_cag'] for q in outcomes if labels[q]['cell']=='POF')
    print(json.dumps({'status':'C16_INDEPENDENT_GUARD_PASS','qids':86,'mean_vectors_reconstructed':2,'primary_go':result['primary_go']}))


if __name__=='__main__': main()
