"""Replayable structural, source-group and resource guard before subject launch."""
import importlib.metadata
import sys
from pathlib import Path
from collections import Counter
from .contracts import *


def environment():
    return {'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','transformer-lens','numpy','scipy']}}


def verify_inputs(config_path):
    from transformers import AutoTokenizer
    c,root=config(config_path);authenticate(root/'data/input_seal.json',config_path);authenticate(root/'data/nq_manifest.json',config_path)
    tok=AutoTokenizer.from_pretrained(cache_snapshot('models',c['model']['name'],c['model']['revision']),local_files_only=True,use_fast=True)
    inputs=list(rows(root/'data/inputs.jsonl'));families=list(rows(root/'data/families.jsonl'));nq=list(rows(root/'data/nq_inputs.jsonl'))
    require(len(inputs)==896 and len(families)==224 and len(nq)==320,'Inventory mismatch')
    grouped={r['family_id']:[] for r in families}
    for r in inputs:
        require(tok.encode(r['prompt'],add_special_tokens=False)==r['input_ids'],'Prompt/token disagreement')
        require(digest(r['input_ids'])==r['prompt_sha256'],'Prompt identity drift')
        require(len(r['input_ids'])==r['prompt_tokens']<=7168,'Invalid prompt length')
        grouped[r['family_id']].append(r)
    for family,rs in grouped.items():
        require({r['condition'] for r in rs}==set(c['cohort']['conditions']) and len(rs)==4,'Incomplete quartet')
        require(len({r['prompt_tokens'] for r in rs})==1,'Length mismatch')
        require(len({digest([r['document_starts'],r['document_ends']]) for r in rs})==1,'Document position mismatch')
    roles={k:{r['question_group'] for r in nq if r['role']==k} for k in ['source_train','source_select']}
    require(not roles['source_train']&roles['source_select'],'NQ source-group leakage')
    target={normalize(r['question']) for r in inputs}
    require(not target & {normalize(r['question']) for r in nq},'RGB/NQ question leakage')
    counts=Counter((r['role'],r['answerable']) for r in nq)
    require(all(counts['source_train',y]==128 and counts['source_select',y]==32 for y in [False,True]),'NQ class counts')
    model_tokens=sum(r['prompt_tokens'] for r in nq if r['role']=='source_train')+161*sum(r['prompt_tokens'] for r in nq if r['role']=='source_select')+sum(r['prompt_tokens'] for r in inputs)
    model_tokens+=sum(4*(r['prompt_tokens']+1023) for r in inputs if r['role']=='development')
    model_tokens+=sum(7*(r['prompt_tokens']+1023) for r in inputs if r['causal_test'])
    model_tokens+=16*(7168+1023)+128*(7168+1023)+6*7168
    require(model_tokens<=c['budget']['total_input_token_processing_ceiling'],'Planned processing exceeds budget')
    # Conservative uncompressed capture bounds plus generous generated JSON and metadata allowance.
    output_bound=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())+(256+896+6)*(32*5*4096*2+128256*4+100000)+10240*10000+2448*200000+512*1024**2
    require(output_bound<c['budget']['output_gib_ceiling']*1024**3,'Static output upper allocation exceeds ceiling')
    report={'passed':True,'families':224,'inputs':896,'nq_examples':320,'nq_groups':{k:len(v) for k,v in roles.items()},
         'planned_input_processing_upper':model_tokens,'conservative_output_bytes_allocation':output_bound,'environment':environment(),
         'config_sha256':sha(config_path),'input_seal_sha256':sha(root/'data/input_seal.json'),'code_sha256':code_identity()}
    write(root/'qualification/input_guard.json',report);return report
