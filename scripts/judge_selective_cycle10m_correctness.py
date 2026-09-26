#!/usr/bin/env python3
"""One frozen outcome label per original natural response; no test-set access."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import *


def parse_correctness(text):
    x = json.loads(text)
    if not isinstance(x, dict) or set(x) != {'correct', 'reason'} or type(x['correct']) is not bool:
        raise ValueError('exact correct:boolean/reason:string object required')
    if not isinstance(x['reason'], str) or not x['reason'].strip():
        raise ValueError('nonempty reason required')
    return x


def main(cfg):
    c, root = config(cfg)
    require_seal(c, root, cfg)
    inp = root/'data/construction_input.jsonl'
    out = root/'judgments/construction_correctness.jsonl'
    mp = root/'judgments/construction_manifest.json'
    authenticate(inp, read_json(root/'data/preparation_manifest.json')['artifact_sha256'][str(inp)])
    records = unique(rows(inp), 'blind_id')
    if len(records) != 200:
        raise ValueError('construction count differs')
    from scripts.judge_selective_outputs import recover_jsonl
    previous = unique(recover_jsonl(out), 'blind_id')
    if not set(previous) <= set(records):
        raise ValueError('unexpected construction label')
    for r in previous.values():
        if r.get('parse_ok') is not True:
            raise ValueError('a record exhausted its frozen retry budget')
    if mp.exists():
        m = read_json(mp)
        if m['input_sha256'] != sha(inp) or m['config_sha256'] != sha(cfg):
            raise ValueError('resume input/config mismatch')
    base = {'status': 'RUNNING', 'input_sha256': sha(inp), 'config_sha256': sha(cfg),
            'expected_records': 200, 'model': c['judge']['primary_model'],
            'prompt_sha256': hash_text(CORRECTNESS_PROMPT), 'max_new_tokens': 96, 'retries': 2}
    pending = [r for k, r in records.items() if k not in previous]
    if pending:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(c['judge']['primary_model'], local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(c['judge']['primary_model'], local_files_only=True,
                    torch_dtype=torch.bfloat16, device_map='auto', low_cpu_mem_usage=True)
        model.eval()
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        out.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with out.open('a') as f, torch.no_grad():
            for index, r in enumerate(pending, 1):
                attempts = []
                parsed = None
                payload = {k: v for k, v in r.items() if k != 'blind_id'}
                for attempt in range(3):
                    system = CORRECTNESS_PROMPT
                    if attempt:
                        system += '\nThe preceding attempt failed JSON validation. Re-evaluate the same response and use the exact specified JSON schema.'
                    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
                    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    x = tok(prompt, return_tensors='pt').to(model.device)
                    y = model.generate(**x, max_new_tokens=96, do_sample=False, temperature=1.0, pad_token_id=tok.pad_token_id)
                    text = tok.decode(y[0, x.input_ids.shape[1]:], skip_special_tokens=True)
                    try:
                        parsed = parse_correctness(text)
                        attempts.append({'raw': text, 'parse_ok': True})
                        break
                    except (ValueError, TypeError) as e:
                        attempts.append({'raw': text, 'parse_ok': False, 'error': str(e)})
                row = {'blind_id': r['blind_id'], 'parse_ok': parsed is not None, 'attempts': attempts}
                if parsed is not None:
                    row.update(parsed)
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+'\n')
                f.flush()
                os.fsync(f.fileno())
                atomic_json(mp, {**base, 'completed_records': len(previous)+index, 'elapsed_seconds': time.time()-start})
                print(f'[correctness] {len(previous)+index}/200 parse_ok={parsed is not None}', flush=True)
                if parsed is None:
                    raise RuntimeError('construction label exhausted two schema retries')
    final = unique(rows(out), 'blind_id')
    if set(final) != set(records) or not all(r['parse_ok'] for r in final.values()):
        raise ValueError('incomplete correctness labels')
    atomic_json(mp, {**base, 'status': 'COMPLETE', 'completed_records': 200,
                    'missing_records': 0, 'parse_failures': 0, 'output_sha256': sha(out)})
    print('[complete] 200 frozen correctness labels', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, default=CONFIG)
    main(p.parse_args().config)
