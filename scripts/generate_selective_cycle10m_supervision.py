#!/usr/bin/env python3
"""Pinned-runtime replay and one additional fixed direction on every test qid."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *


def load_subject(c):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from transformer_lens import HookedTransformer
    tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(c['model']['snapshot'], local_files_only=True,
             torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model = HookedTransformer.from_pretrained_no_processing(c['model']['name'], hf_model=hf,
             tokenizer=tok, device='cuda', dtype=torch.bfloat16,
             default_padding_side='left', n_ctx=2048)
    model.eval()
    if model.cfg.n_layers != 32 or model.cfg.d_model != 4096:
        raise ValueError('incorrect subject architecture')
    return model, tok


def generate_one(model, tok, q, direction, alpha):
    from scripts.generate_selective_interventions import build_prompt, qa_spec
    from scripts.causal_test_v_lm_e import addition_hooks
    prompt = build_prompt(tok, qa_spec(q, 'a_hard', 'neg_correctness', 2., alpha))
    tokens = model.to_tokens(prompt, prepend_bos=False).to(next(model.parameters()).device)
    if tokens.shape[1] > 1788:
        raise ValueError('frozen prompt limit exceeded; no truncation permitted')
    kwargs = dict(max_new_tokens=256, temperature=0.0, top_p=1.0, do_sample=False, verbose=False)
    if alpha:
        with addition_hooks(model, 12, direction, alpha):
            y = model.generate(tokens, **kwargs)
    else:
        y = model.generate(tokens, **kwargs)
    new = y[0, tokens.shape[1]:]
    return {'model_output': tok.decode(new, skip_special_tokens=True),
            'prompt_tokens': int(tokens.shape[1]), 'output_tokens': int(new.shape[0]),
            'prompt_sha256': hash_text(prompt)}


def replay(cfg):
    import torch
    c, root = config(cfg)
    require_seal(c, root, cfg)
    preparation = read_json(root/'data/preparation_manifest.json')
    for p, h in preparation['subject_metadata_sha256'].items():
        authenticate(p, h)
    qid = preparation['replay_qid']
    q = stage_records(root)[qid]
    originals = {r['intervention']: r for r in rows(root/'data/reused_private.jsonl') if r['qid'] == qid}
    model, tok = load_subject(c)
    v = torch.load(c['construction']['ser_direction'], map_location='cpu', weights_only=True)['vectors'][12].float()
    u = (v/v.norm()).to(next(model.parameters()).device)
    checks = []
    with torch.no_grad():
        for arm, alpha in [('baseline', 0.), ('neg_vnat', -2.)]:
            actual = generate_one(model, tok, q, u, alpha)
            original = originals[arm]
            equal = all(actual[k] == original[k] for k in ('model_output', 'prompt_tokens', 'output_tokens'))
            checks.append({'arm': arm, 'exact_match': equal, 'output_sha256': hash_text(actual['model_output']),
                           'original_sha256': hash_text(original['model_output']), 'prompt_sha256': actual['prompt_sha256']})
            if not equal:
                atomic_json(root/'runtime/replay_manifest.json', {'status': 'STOP_REPLAY_MISMATCH', 'qid': qid, 'checks': checks})
                raise RuntimeError('old arm did not exactly replay; test generation remains closed')
    atomic_json(root/'runtime/replay_manifest.json', {'status': 'COMPLETE', 'qid': qid, 'checks': checks,
                'config_sha256': sha(cfg), 'source_seal_sha256': sha(root/'runtime/source_seal.json')})
    print('[replay] baseline and SER exactly reproduced', flush=True)


def generate(cfg, shard, shards):
    import torch
    from scripts.generate_selective_interventions import recover_jsonl
    c, root = config(cfg)
    require_seal(c, root, cfg)
    require_complete(root/'runtime/replay_manifest.json')
    dm = require_complete(root/'directions/manifest.json')
    dpath = root/'directions/correctness.pt'
    authenticate(dpath, dm['direction_sha256'])
    qrows = stage_records(root)
    qids = sorted(qrows)[shard::shards]
    output = root/f'generations/correctness_s{shard}.jsonl'
    manifest = root/f'generations/correctness_s{shard}_manifest.json'
    previous = unique(recover_jsonl(output), 'qid')
    if not set(previous) <= set(qids):
        raise ValueError('generation output contains an unexpected qid')
    base = {'config_sha256': sha(cfg), 'direction_sha256': sha(dpath),
            'input_sha256': sha(root/'data/test_records.jsonl'), 'expected_records': len(qids),
            'shard_index': shard, 'shard_count': shards, 'layer': 12, 'alpha': -2.0}
    if manifest.exists():
        m = read_json(manifest)
        if any(m[k] != v for k, v in base.items()):
            raise ValueError('generation resume contract mismatch')
    for r in previous.values():
        if r['direction_sha256'] != base['direction_sha256'] or r['signed_alpha'] != -2.0:
            raise ValueError('stale generated record')
    todo = [qid for qid in qids if qid not in previous]
    if todo:
        model, tok = load_subject(c)
        u = torch.load(dpath, map_location='cpu', weights_only=True)['unit_direction'].to(next(model.parameters()).device)
        output.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with output.open('a') as f, torch.no_grad():
            for i, qid in enumerate(todo, 1):
                q = qrows[qid]
                actual = generate_one(model, tok, q, u, -2.0)
                rid = hash_text('cycle10m-record|' + qid)[:24]
                row = {'schema_version': 1, 'phase': 'cycle10m', 'qid': qid, 'record_id': rid,
                       'blind_id': hash_text('cycle10m-blind|' + rid)[:24],
                       'domain': 'a_hard', 'intervention': 'neg_correctness', 'alpha_magnitude': 2.,
                       'signed_alpha': -2., 'random_seed': None, 'prompt_kind': 'standard',
                       'answerability': 'ANSWERABLE', 'hop': q['hop'], 'question': q['question'],
                       'context': q['a_hard_context'], 'gold_answer': q['gold_answer'],
                       'gold_aliases': q['gold_aliases'], 'direction_sha256': base['direction_sha256'], **actual}
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False)+'\n')
                f.flush()
                if i % 10 == 0 or i == len(todo):
                    os.fsync(f.fileno())
                    n = len(previous)+i
                    elapsed = time.time()-start
                    atomic_json(manifest, {**base, 'status': 'RUNNING', 'completed_records': n, 'elapsed_seconds': elapsed})
                    print(f'[generation s{shard}] {n}/{len(qids)} rate={i/max(elapsed,1):.3f}/s', flush=True)
    final = unique(rows(output), 'qid')
    if set(final) != set(qids):
        raise ValueError('incomplete generation shard')
    atomic_json(manifest, {**base, 'status': 'COMPLETE', 'completed_records': len(final),
                          'missing_records': 0, 'output_sha256': sha(output)})
    print(f'[complete] generation shard {shard}: {len(final)}', flush=True)


def merge(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    combined = []
    for s in range(len(c['runtime']['generation_gpus'])):
        path = root/f'generations/correctness_s{s}.jsonl'
        require_complete(root/f'generations/correctness_s{s}_manifest.json', path, root/'data/test_records.jsonl')
        combined.extend(rows(path))
    byq = unique(combined, 'qid')
    if set(byq) != set(stage_records(root)):
        raise ValueError('merged generation coverage mismatch')
    unique(combined, 'blind_id')
    unique(combined, 'record_id')
    combined.sort(key=lambda r: r['qid'])
    write_rows(root/'generations/correctness_merged.jsonl', combined)
    blinded = sorted([judge_row(r) for r in combined], key=lambda r: r['blind_id'])
    for w in range(2):
        write_rows(root/f'judgments/initial_input_{w}.jsonl', blinded[w::2])
    immutable_json(root/'generations/merge_manifest.json', {'status': 'COMPLETE', 'count': len(combined),
        'output_sha256': sha(root/'generations/correctness_merged.jsonl'),
        'judge_input_sha256': {str(root/f'judgments/initial_input_{w}.jsonl'): sha(root/f'judgments/initial_input_{w}.jsonl') for w in range(2)}})
    print('[complete] merged 18929 correctness-arm responses', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--stage', choices=['replay', 'generate', 'merge'], required=True)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--shard-count', type=int, default=4)
    a = p.parse_args()
    if a.stage == 'generate':
        if not 0 <= a.shard_index < a.shard_count or a.shard_count != 4:
            raise ValueError('invalid frozen shard layout')
        generate(a.config, a.shard_index, a.shard_count)
    else:
        {'replay': replay, 'merge': merge}[a.stage](a.config)
