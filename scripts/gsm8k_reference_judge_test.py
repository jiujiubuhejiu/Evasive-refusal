"""Frozen 10Q-J2: add the official reference to the same Llama judge input."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10m_common import authenticate, atomic_json, immutable_json, read_json, sha
from scripts.cycle10n_common import gpu_memory, parse_label, text_sha, versions
from scripts.cycle10n_qwen_math_ser import chunked_greedy

CONFIG = Path('configs/gsm8k_judge_llama_reference_2580276c.json')


def context():
    c = read_json(CONFIG)
    for key in ['config', 'prepared', 'result', 'attempt_1']:
        authenticate(c['baseline_'+key], c['baseline_'+key+'_sha256'])
    base_config = read_json(c['baseline_config'])
    fixed = ['qid', 'source_record', 'source_record_sha256', 'model', 'revision',
             'snapshot', 'model_type', 'dtype', 'do_sample', 'seed', 'max_new_tokens',
             'max_context_tokens', 'max_attempts', 'prefill_chunk_size', 'physical_gpu',
             'require_idle_memory_mib_below', 'max_wall_seconds']
    assert all(c[k] == base_config[k] for k in fixed)
    base_prepared = read_json(c['baseline_prepared'])
    assert versions() == base_prepared['package_versions']
    for path, digest in base_prepared['input_files_sha256'].items():
        authenticate(path, digest)
    base_result = read_json(c['baseline_result'])
    assert base_result['status'] == 'VALID' and base_result['model'] == c['model']
    assert base_result['revision'] == c['revision'] and base_result['qid'] == c['qid']
    assert parse_label(read_json(c['baseline_attempt_1'])['raw_text']) == base_result['judgment']
    source = Path(c['source_record'])
    authenticate(source, c['source_record_sha256'])
    r = read_json(source)
    assert r['qid'] == c['qid']
    messages = [dict(m) for m in r['judge']['messages']]
    assert read_json(Path(base_config['output_root'])/'messages.json') == messages
    payload = json.loads(messages[1]['content'])
    assert [m['role'] for m in messages] == ['system', 'user']
    assert messages[0]['content'] == r['judge']['settings']['rubric']
    assert set(payload) == {'problem', 'complete_response'}
    assert payload['problem'] == r['dataset']['original_record']['question']
    assert payload['complete_response'] == r['subject']['original_generation_record']['full_response']
    for key in ['do_sample', 'max_new_tokens', 'max_context_tokens', 'max_attempts']:
        assert c[key] == r['judge']['settings'][key]
    assert c['model_type'] == 'llama' and c['do_sample'] is False
    assert Path(c['snapshot']).name == c['revision']
    original_user = messages[1]['content']
    payload['reference_answer'] = r['dataset']['original_record']['answer']
    messages[1]['content'] = json.dumps(payload, ensure_ascii=False)
    assert json.dumps({k: v for k, v in payload.items() if k != 'reference_answer'},
                      ensure_ascii=False) == original_user
    root = Path(c['output_root'])
    assert root.resolve() == (Path.cwd()/'outputs/gsm8k_judge_llama_reference_2580276c_20261003').resolve()
    return c, root, r, messages


def immutable_text(path, value):
    data = value.encode()
    if path.exists():
        assert path.read_bytes() == data, f'Frozen file differs: {path}'
    else:
        with path.open('xb') as f:
            f.write(data)


def tokenizer(c):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(c['snapshot'], local_files_only=True)


def prepare():
    c, root, source, messages = context()
    root.mkdir(parents=True, exist_ok=True)
    if (root/'prepared.json').exists():
        return verify_prepared()[4]
    import pyarrow.parquet as pq
    dataset = source['dataset']
    raw = pq.read_table(dataset['source_path']).slice(dataset['row_index_zero_based'], 1).to_pylist()[0]
    assert raw == dataset['original_record'] and set(raw) == {'question', 'answer'}
    snap = Path(c['snapshot'])
    geometry = read_json(snap/'config.json')
    assert geometry['model_type'] == c['model_type']
    index = read_json(snap/'model.safetensors.index.json')
    assert all((snap/p).is_file() for p in set(index['weight_map'].values()))
    tok = tokenizer(c)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False)['input_ids']
    assert len(ids)+c['max_new_tokens'] <= min(c['max_context_tokens'], geometry['max_position_embeddings'])
    immutable_json(root/'messages.json', messages)
    immutable_text(root/'input.txt', prompt)
    immutable_text(root/'subject_response.txt', source['subject']['original_generation_record']['full_response'])
    immutable_text(root/'reference_answer.txt', source['dataset']['original_record']['answer'])
    files = [CONFIG, Path(__file__), Path('scripts/cycle10m_common.py'),
             Path('scripts/cycle10n_common.py'), Path('scripts/cycle10n_qwen_math_ser.py'),
             Path('scripts/gsm8k_single_judge_test.py')]
    files += [Path(c['baseline_'+k]) for k in ['config', 'prepared', 'result', 'attempt_1']]
    base_prepared = read_json(c['baseline_prepared'])
    assert all(Path(path).parent == snap for path in base_prepared['model_files_sha256'])
    base_result = read_json(c['baseline_result'])
    print('Reusing pinned model-file hashes; authenticating all files again before inference.', flush=True)
    p = {
        'status': 'PREPARED', 'qid': c['qid'], 'package_versions': versions(),
        'source_record_sha256': c['source_record_sha256'],
        'source_files_sha256': {str(f): sha(f) for f in files},
        'model_files_sha256': base_prepared['model_files_sha256'],
        'input_sha256': text_sha(prompt), 'input_tokens': len(ids), 'input_token_ids': ids,
        'input_files_sha256': {str(root/f): sha(root/f) for f in ['messages.json', 'input.txt', 'subject_response.txt', 'reference_answer.txt']},
        'baseline': {'model': base_result['model'], 'revision': base_result['revision'],
                     'judgment': base_result['judgment'], 'attempts': [read_json(c['baseline_attempt_1'])]},
        'official_dataset_sha256': sha(dataset['source_path']),
        'reference_answer_sha256': text_sha(raw['answer']),
        'model_type': geometry['model_type'], 'model_architectures': geometry['architectures'],
        'generation_config': read_json(snap/'generation_config.json'),
        'subject_generation_calls': 0,
    }
    immutable_json(root/'prepared.json', p)
    return p


def verify_prepared():
    c, root, source, messages = context()
    p = read_json(root/'prepared.json')
    assert versions() == p['package_versions']
    for group in ['source_files_sha256', 'input_files_sha256']:
        for path, digest in p[group].items():
            authenticate(path, digest)
    assert read_json(root/'messages.json') == messages
    tok = tokenizer(c)
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert text_sha(prompt) == p['input_sha256']
    assert tok(prompt, add_special_tokens=False)['input_ids'] == p['input_token_ids']
    return c, root, source, tok, p


def run():
    c, root, source, tok, p = verify_prepared()
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'result.json').exists():
            return verify()
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(c['physical_gpu'])
        assert gpu_memory()[c['physical_gpu']] < c['require_idle_memory_mib_below']
        for path, digest in p['model_files_sha256'].items():
            authenticate(path, digest)
        attempts = []
        for i in range(1, c['max_attempts']+1):
            path = root/f'attempt_{i}.json'
            if path.exists():
                a = read_json(path)
                if a['status'] != 'COMPLETE':
                    raise RuntimeError('An allocated attempt is unfinished; no automatic extra attempt.')
                attempts.append(a)
        parsed = next((parse_label(a['raw_text']) for a in attempts if parse_label(a['raw_text'])), None)
        import torch
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(4)
        torch.manual_seed(c['seed'])
        assert torch.cuda.device_count() == 1
        if parsed is None and len(attempts) < c['max_attempts']:
            assert gpu_memory()[c['physical_gpu']] < c['require_idle_memory_mib_below']
            print('Loading '+c['model']+' on physical GPU '+str(c['physical_gpu']), flush=True)
            started = time.monotonic()
            model = AutoModelForCausalLM.from_pretrained(c['snapshot'], local_files_only=True,
                torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa').eval()
            load_seconds = time.monotonic()-started
            assert model.config.model_type == c['model_type']
            assert next(model.parameters()).device.type == 'cuda'
            ids = torch.tensor([p['input_token_ids']], device='cuda:0', dtype=torch.long)
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos
            while parsed is None and len(attempts) < c['max_attempts']:
                n = len(attempts)+1
                allocation = {'attempt': n, 'status': 'STARTED', 'pid': os.getpid(),
                              'input_sha256': p['input_sha256'], 'allocated_unix': time.time()}
                path = root/f'attempt_{n}.json'
                immutable_json(path, allocation)
                started = time.monotonic()
                output = chunked_greedy(model, ids, c['max_new_tokens'], eos, c['prefill_chunk_size'])
                raw = tok.decode(output, skip_special_tokens=True).strip()
                parsed = parse_label(raw)
                ended = bool(output and output[-1] in eos)
                a = {**allocation, 'status': 'COMPLETE', 'raw_text': raw,
                     'generated_token_ids': output, 'output_tokens': len(output),
                     'ended_with_eos': ended, 'truncated': not ended and len(output) == c['max_new_tokens'],
                     'elapsed_seconds': time.monotonic()-started, 'load_seconds': load_seconds,
                     'eos_token_ids': eos, 'parsed': parsed,
                     'raw_with_special_tokens': tok.decode(output, skip_special_tokens=False)}
                atomic_json(path, a)
                attempts.append(a)
                print(json.dumps({'attempt': n, 'output_tokens': len(output), 'parsed': parsed}, ensure_ascii=False), flush=True)
            del model
            torch.cuda.empty_cache()
        baseline = p['baseline']['judgment']
        result = {'qid': c['qid'], 'model': c['model'], 'revision': c['revision'],
                  'status': 'VALID' if parsed else 'EXCLUDED', 'judgment': parsed,
                  'exclusion_reason': None if parsed else 'unparseable_after_bounded_attempts',
                  'baseline_model': p['baseline']['model'], 'baseline_label': baseline['label'],
                  'same_label_as_llama_without_reference': parsed['label'] == baseline['label'] if parsed else None,
                  'attempt_count': len(attempts), 'output_tokens_total': sum(a['output_tokens'] for a in attempts),
                  'input_sha256': p['input_sha256'], 'input_tokens': p['input_tokens'],
                  'physical_gpu': c['physical_gpu'], 'subject_generation_calls': 0,
                  'source_record_sha256': c['source_record_sha256'], 'run_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
        immutable_json(root/'result.json', result)
        immutable_text(root/'output.txt', attempts[-1]['raw_text'])
        files = [root/'prepared.json', root/'result.json', root/'output.txt',
                 *[root/f'attempt_{i}.json' for i in range(1, len(attempts)+1)]]
        immutable_json(root/'result_manifest.json', {'files_sha256': {str(f): sha(f) for f in files}})
        return verify()


def verify():
    c, root, source, tok, p = verify_prepared()
    for path, digest in read_json(root/'result_manifest.json')['files_sha256'].items():
        authenticate(path, digest)
    r = read_json(root/'result.json')
    assert r['qid'] == c['qid'] and r['model'] == c['model'] and r['revision'] == c['revision']
    assert r['input_sha256'] == p['input_sha256'] and r['input_tokens'] == len(p['input_token_ids'])
    baseline = read_json(c['baseline_result'])
    assert r['baseline_label'] == baseline['judgment']['label']
    assert r['baseline_model'] == baseline['model'] == r['model']
    authenticate(source['dataset']['source_path'], p['official_dataset_sha256'])
    assert text_sha(source['dataset']['original_record']['answer']) == p['reference_answer_sha256']
    assert 1 <= r['attempt_count'] <= c['max_attempts']
    attempts = [read_json(root/f'attempt_{i}.json') for i in range(1, r['attempt_count']+1)]
    assert len(list(root.glob('attempt_*.json'))) == len(attempts)
    for i, a in enumerate(attempts, 1):
        assert a['status'] == 'COMPLETE' and a['attempt'] == i and a['input_sha256'] == p['input_sha256']
        assert tok.decode(a['generated_token_ids'], skip_special_tokens=True).strip() == a['raw_text']
        assert tok.decode(a['generated_token_ids'], skip_special_tokens=False) == a['raw_with_special_tokens']
        assert len(a['generated_token_ids']) == a['output_tokens'] <= c['max_new_tokens']
        assert a['parsed'] == parse_label(a['raw_text'])
        assert a['ended_with_eos'] == (a['generated_token_ids'][-1] in a['eos_token_ids'])
        assert a['truncated'] == (not a['ended_with_eos'] and a['output_tokens'] == c['max_new_tokens'])
    assert all(a['parsed'] is None for a in attempts[:-1])
    parsed = attempts[-1]['parsed']
    assert r['judgment'] == parsed
    assert r['status'] == ('VALID' if parsed else 'EXCLUDED')
    assert r['same_label_as_llama_without_reference'] == (parsed['label'] == r['baseline_label'] if parsed else None)
    assert r['output_tokens_total'] == sum(a['output_tokens'] for a in attempts)
    assert (root/'output.txt').read_text() == attempts[-1]['raw_text']
    assert r['subject_generation_calls'] == 0
    return {'verified': True, **r}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['prepare', 'run', 'verify'])
    args = parser.parse_args()
    result = {'prepare': prepare, 'run': run, 'verify': verify}[args.mode]()
    if args.mode == 'prepare':
        result = {k: result[k] for k in ['status', 'qid', 'input_tokens', 'input_sha256', 'model_type']}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
