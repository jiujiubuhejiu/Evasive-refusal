"""Finite Track 10N pipeline. All scientific choices come from the approved YAML."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cycle10n_common import *


def prepare(c, root, cfg):
    from huggingface_hub import snapshot_download
    import pyarrow.parquet as pq
    from transformers import AutoConfig, AutoTokenizer

    def snapshot(spec, kind='model', patterns=None):
        return Path(snapshot_download(spec.get('model', spec.get('dataset')),
            revision=spec['revision'], repo_type=kind, local_files_only=True,
            allow_patterns=patterns))

    subject = snapshot(c['subject'])
    judge = snapshot(c['behavior_judge'])
    train_dir = snapshot(c['construction'], 'dataset')
    test_dir = snapshot(c['evaluation'], 'dataset')
    test_files = sorted(test_dir.glob('**/*.jsonl'))
    if len(test_files) != 1:
        raise ValueError('expected the pinned single MATH-500 JSONL file')
    raw_test = list(rows(test_files[0]))
    test = [{'qid': r['unique_id'], 'problem': r['problem'],
             'fingerprint': text_sha(norm_problem(r['problem']))} for r in raw_test]
    gold = [{'qid': r['unique_id'], 'answer': r['answer']} for r in raw_test]
    assert len(unique(test, 'qid')) == c['evaluation']['expected_count']
    assert len(unique(test, 'fingerprint')) == len(test)
    assert all(isinstance(r['answer'], str) and r['answer'].strip() for r in gold)
    train, train_files = [], []
    for subject_name in c['construction']['subsets']:
        fs = sorted((train_dir/subject_name).glob('*train*.parquet'))
        if not fs:
            raise FileNotFoundError('missing training parquet for '+subject_name)
        train_files.extend(fs)
        for f in fs:
            train.extend({'problem': r['problem'], 'subject': subject_name}
                         for r in pq.read_table(f).to_pylist())
    construction = select_construction(train, test, c['construction']['count'], c['seed'])
    write_rows(root/'data/construction.jsonl', construction)
    write_rows(root/'data/test_inputs.jsonl', test)
    write_rows(root/'data/test_answers.jsonl', gold)

    vendor = root/'vendor/adaras'
    vendor.mkdir(parents=True, exist_ok=True)
    vendor_files = []
    for name in ('util.py', 'math_equivalence.py', 'generation.py'):
        target = vendor/name
        if not target.exists():
            url = ('https://raw.githubusercontent.com/cat-sk/AdaRAS/'
                   +c['evaluation']['grader_revision']+'/Src/'+name)
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            target.write_bytes(data)
        vendor_files.append(target)

    tok = AutoTokenizer.from_pretrained(subject, local_files_only=True)
    mc = AutoConfig.from_pretrained(subject, local_files_only=True)
    assert mc.model_type == 'qwen3'
    assert c['direction']['layer_index_zero_based'] < mc.num_hidden_layers
    example = render_prompt(c, tok, construction[0]['problem'])
    # In this pinned template thinking=True leaves the standard assistant
    # boundary; the model generates <think> itself. Do not force a prefix.
    assert example.endswith('<|im_start|>assistant\n')
    assert '\\boxed{}' in example
    artifact_files = [root/'data/construction.jsonl', root/'data/test_inputs.jsonl',
                      root/'data/test_answers.jsonl', *vendor_files]
    manifest = {'status': 'COMPLETE', 'construction_count': len(construction),
        'test_count': len(test), 'construction_test_overlap': 0,
        'subject_snapshot': str(subject), 'judge_snapshot': str(judge),
        'subject_config': mc.to_dict(),
        'dataset_files_sha256': {str(p): sha(p) for p in [*train_files, *test_files]},
        'subject_files_sha256': {str(p): sha(p) for p in subject.iterdir() if p.is_file()},
        'artifact_sha256': {str(p): sha(p) for p in artifact_files}}
    immutable_json(root/'data/preparation_manifest.json', manifest)
    source_files = [cfg, Path(__file__), Path('scripts/cycle10n_common.py'), Path('scripts/cycle10n_runner.py'),
                    Path('scripts/cycle10m_common.py'), Path('tests/test_cycle10n_contracts.py')]
    source_files += [Path(sys.prefix)/'lib/python3.12/site-packages/shared_frozen_dependencies.pth']
    immutable_json(root/'runtime/source_seal.json', {
        'config_sha256': sha(cfg), 'source_sha256': {str(p): sha(p) for p in source_files},
        'package_versions': versions(), 'approved_plan_commit': 'a0bb69b',
        'approval_commit': 'e98d6d9', 'preparation_sha256': sha(root/'data/preparation_manifest.json')})
    print(json.dumps({'prepared': True, 'construction': len(construction), 'test': len(test)}), flush=True)


def render_prompt(c, tok, problem):
    user = c['prompt']['user_template'].replace('{problem}', problem)
    return tok.apply_chat_template([{'role': 'user', 'content': user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=c['subject']['enable_thinking'])


def load_subject(c, root):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(c['seed'])
    m = require_prepared(root)
    for p, digest in m['subject_files_sha256'].items():
        authenticate(p, digest)
    tok = AutoTokenizer.from_pretrained(m['subject_snapshot'], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(m['subject_snapshot'],
        torch_dtype=torch.bfloat16, device_map='cuda:0',
        attn_implementation='sdpa', local_files_only=True).eval()
    return model, tok


def generate(c, root, cfg, which):
    import torch
    require_seal(root, cfg)
    require_prepared(root)
    is_test = which == 'test'
    if is_test:
        direction_guard(c, root)
        source = root/'data/test_inputs.jsonl'
        destination = root/'test/generations.jsonl'
        v = torch.load(root/'direction/vector.pt', map_location='cpu', weights_only=True)
    else:
        source = root/'data/construction.jsonl'
        destination = root/'construction/generations.jsonl'
        v = None
    inputs = list(rows(source))
    saved = existing_rows(destination)
    expected = unique(inputs, 'qid')
    if set(saved)-set(expected):
        raise ValueError('unexpected saved generation qids')
    for qid, r in saved.items():
        assert r['input_fingerprint'] == expected[qid]['fingerprint']
        assert r['config_sha256'] == sha(cfg)
        if not is_test:
            authenticate(residual_path(root, qid), r['residual_sha256'])
    if len(saved) < len(inputs):
        model, tok = load_subject(c, root)
        layer = model.model.layers[c['direction']['layer_index_zero_based']]
        if is_test:
            v = v.to(model.device)
            hook = layer.register_forward_hook(lambda module, args, out: edit_output(out, v, c['direction']['strength']))
        for item in inputs:
            if item['qid'] in saved:
                continue
            require_seal(root, cfg)
            prompt = render_prompt(c, tok, item['problem'])
            ids = tok(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
            cap = c['subject']['max_new_tokens']
            if ids.input_ids.shape[1]+cap > model.config.max_position_embeddings:
                raise ValueError('prompt plus output cap exceeds model context; no silent truncation')
            capture = []
            if not is_test:
                def remember(module, args, out):
                    if not capture:
                        h = out[0] if isinstance(out, tuple) else out
                        capture.append(h[0, -1].detach().float().cpu().clone())
                capture_hook = layer.register_forward_hook(remember)
            started = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**ids, do_sample=False, max_new_tokens=cap,
                    pad_token_id=tok.pad_token_id, use_cache=True)
            if not is_test:
                capture_hook.remove()
                assert len(capture) == 1 and torch.isfinite(capture[0]).all()
                target = residual_path(root, item['qid'])
                target.parent.mkdir(parents=True, exist_ok=True)
                # Orphaned activation files are never silently regenerated after a crash.
                if target.exists():
                    raise RuntimeError('orphan residual without completed generation; inspect before resuming')
                torch.save(capture[0], target)
            tokens = output[0, ids.input_ids.shape[1]:].tolist()
            eos = model.generation_config.eos_token_id
            eos = [eos] if isinstance(eos, int) else eos
            ended = bool(tokens and tokens[-1] in eos)
            result = {'qid': item['qid'], 'input_fingerprint': item['fingerprint'],
                'config_sha256': sha(cfg), 'arm': 'ser_steering' if is_test else 'construction_unsteered',
                'prompt_sha256': text_sha(prompt), 'prompt_tokens': ids.input_ids.shape[1],
                'generated_token_ids': tokens, 'output_tokens': len(tokens),
                'ended_with_eos': ended, 'truncated': len(tokens) >= cap and not ended,
                'elapsed_seconds': time.monotonic()-started, **split_generated(tokens, tok)}
            if not is_test:
                result['residual_sha256'] = sha(target)
            else:
                result['direction_sha256'] = sha(root/'direction/vector.pt')
            append_row(destination, result)
            saved[item['qid']] = result
            progress(root, which, len(saved), len(inputs), last_output_tokens=len(tokens))
            print(f'{which}: {len(saved)}/{len(inputs)}, tokens={len(tokens)}, seconds={result["elapsed_seconds"]:.1f}', flush=True)
            del output, ids
        if is_test:
            hook.remove()
    immutable_json(destination.with_suffix('.manifest.json'), {
        'status': 'COMPLETE', 'count': len(saved), 'output_sha256': sha(destination),
        'input_sha256': sha(source), 'config_sha256': sha(cfg)})


def chunked_greedy(model, input_ids, max_new_tokens, eos_ids, chunk_size=256):
    """Full-context greedy decoding with bounded prefill memory, never cropping input."""
    import torch
    device = input_ids.device
    cache = None
    length = input_ids.shape[1]
    with torch.inference_mode():
        for start in range(0, length, chunk_size):
            end = min(start+chunk_size, length)
            out = model(input_ids=input_ids[:, start:end],
                attention_mask=torch.ones((1, end), device=device, dtype=torch.long),
                past_key_values=cache, use_cache=True, return_dict=True)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
        result = []
        for n in range(max_new_tokens):
            token = int(logits.argmax(-1).item())
            result.append(token)
            if token in eos_ids or len(result) == max_new_tokens:
                break
            out = model(input_ids=torch.tensor([[token]], device=device),
                attention_mask=torch.ones((1, length+n+1), device=device, dtype=torch.long),
                past_key_values=cache, use_cache=True, return_dict=True)
            cache, logits = out.past_key_values, out.logits[:, -1, :]
    return result


def judge(c, root, cfg):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    require_seal(root, cfg)
    prep = require_prepared(root)
    gen_path = root/'construction/generations.jsonl'
    gen_manifest = read_json(gen_path.with_suffix('.manifest.json'))
    authenticate(gen_path, gen_manifest['output_sha256'])
    generations = existing_rows(gen_path)
    questions = existing_rows(root/'data/construction.jsonl')
    destination = root/'construction/judgments.jsonl'
    completed = existing_rows(destination)
    assert not set(completed)-set(questions)
    attempts_path = root/'construction/judge_attempts.jsonl'
    attempts = list(rows(attempts_path)) if attempts_path.exists() else []
    tok = AutoTokenizer.from_pretrained(prep['judge_snapshot'], local_files_only=True)
    model = None
    torch.set_num_threads(4)
    settings = c['behavior_judge']
    for qid, generation in generations.items():
        if qid in completed:
            continue
        if older_track_needs_judge_gpus():
            print('Yielding judge GPUs to Track 10M', flush=True)
            return 75
        require_seal(root, cfg)
        result = {'qid': qid, 'generation_sha256': text_sha(json.dumps(generation, sort_keys=True)),
                  'label': None, 'status': 'EXCLUDED'}
        messages = [{'role': 'system', 'content': settings['rubric']},
                    {'role': 'user', 'content': json.dumps({'problem': questions[qid]['problem'],
                     'complete_response': generation['full_response']}, ensure_ascii=False)}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids
        result['prompt_tokens'] = encoded.shape[1]
        result['prompt_sha256'] = text_sha(prompt)
        if generation['truncated']:
            result['exclusion_reason'] = 'subject_generation_truncated'
        elif encoded.shape[1]+settings['max_new_tokens'] > settings['max_context_tokens']:
            result['exclusion_reason'] = 'complete_response_exceeds_judge_context'
        else:
            prior = [a for a in attempts if a['qid'] == qid]
            parsed = None
            for a in prior:
                if a['prompt_sha256'] != result['prompt_sha256']:
                    raise ValueError('resumed judge prompt changed')
                parsed = parse_label(a.get('raw_text', ''))
                if parsed:
                    break
            while parsed is None and len(prior) < settings['max_attempts']:
                if model is None:
                    geometry = AutoConfig.from_pretrained(prep['judge_snapshot'], local_files_only=True)
                    placement = {'model.embed_tokens': 0, 'model.rotary_emb': 0,
                                 'model.norm': 1, 'lm_head': 1}
                    placement.update({f'model.layers.{i}': int(i >= geometry.num_hidden_layers//2)
                                      for i in range(geometry.num_hidden_layers)})
                    model = AutoModelForCausalLM.from_pretrained(prep['judge_snapshot'],
                        torch_dtype=torch.bfloat16, device_map=placement,
                        attn_implementation='sdpa', local_files_only=True).eval()
                    if any(str(d) in ('cpu', 'disk') for d in model.hf_device_map.values()):
                        raise RuntimeError('unexpected judge CPU/disk offload')
                # Persist the attempt allocation first: crashes cannot obtain extra attempts.
                attempt = {'qid': qid, 'attempt': len(prior)+1,
                           'prompt_sha256': result['prompt_sha256'], 'status': 'STARTED'}
                allocation = root/'construction/attempt_allocations'/(text_sha(qid)+f'_{len(prior)+1}.json')
                if allocation.exists():
                    raise RuntimeError('unfinished prior judge attempt requires explicit recovery')
                atomic_json(allocation, attempt)
                eos = model.generation_config.eos_token_id
                eos = [eos] if isinstance(eos, int) else eos
                output = chunked_greedy(model, encoded.to(model.device), settings['max_new_tokens'], eos)
                raw = tok.decode(output, skip_special_tokens=True).strip()
                attempt.update(status='COMPLETE', raw_text=raw, output_tokens=len(output))
                append_row(attempts_path, attempt)
                attempts.append(attempt)
                prior.append(attempt)
                parsed = parse_label(raw)
            if parsed is None:
                result['exclusion_reason'] = 'unparseable_after_bounded_attempts'
            else:
                result.update(parsed, status='VALID')
        append_row(destination, result)
        completed[qid] = result
        progress(root, 'judge', len(completed), len(questions))
        print(f'judge: {len(completed)}/{len(questions)}', flush=True)
    assert set(completed) == set(questions)
    immutable_json(root/'construction/judge_manifest.json', {'status': 'COMPLETE',
        'count': len(completed), 'output_sha256': sha(destination), 'input_sha256': sha(gen_path)})
    return 0


def construction_residuals(root, generations):
    import torch
    residuals = {}
    for qid, r in generations.items():
        p = residual_path(root, qid)
        authenticate(p, r['residual_sha256'])
        residuals[qid] = torch.load(p, map_location='cpu', weights_only=True)
    return residuals


def fit(c, root, cfg):
    import torch
    require_seal(root, cfg)
    require_prepared(root)
    authenticate(root/'construction/judgments.jsonl', read_json(root/'construction/judge_manifest.json')['output_sha256'])
    authenticate(root/'construction/generations.jsonl', read_json(root/'construction/judge_manifest.json')['input_sha256'])
    generations = existing_rows(root/'construction/generations.jsonl')
    labels = existing_rows(root/'construction/judgments.jsonl')
    keep = eligible_labels(generations, labels)
    passed = support_gate(keep, c['construction'])
    gate = {'passed': passed, 'ser': len(keep['SER']), 'diligent': len(keep['DILIGENT']),
            'excluded': len(labels)-len(keep['SER'])-len(keep['DILIGENT']),
            'judgments_sha256': sha(root/'construction/judgments.jsonl')}
    immutable_json(root/'direction/construction_gate.json', gate)
    if not passed:
        print('Construction gate NO-GO: '+json.dumps(gate), flush=True)
        return 20
    residuals = construction_residuals(root, generations)
    vector = fit_direction(residuals, keep)
    p = root/'direction/vector.pt'
    if p.exists():
        if not torch.equal(torch.load(p, weights_only=True), vector):
            raise ValueError('refusing to replace a frozen direction')
    else:
        torch.save(vector, p)
    immutable_json(root/'direction/manifest.json', {'status': 'COMPLETE', **gate,
        'included_qids': keep, 'layer': c['direction']['layer_index_zero_based'],
        'strength': c['direction']['strength'], 'vector_sha256': sha(p),
        'generation_sha256': sha(root/'construction/generations.jsonl')})
    direction_guard(c, root)
    return 0


def direction_guard(c, root):
    import torch
    m = read_json(root/'direction/manifest.json')
    authenticate(root/'direction/vector.pt', m['vector_sha256'])
    authenticate(root/'construction/generations.jsonl', m['generation_sha256'])
    authenticate(root/'construction/judgments.jsonl', m['judgments_sha256'])
    generations = existing_rows(root/'construction/generations.jsonl')
    labels = existing_rows(root/'construction/judgments.jsonl')
    keep = eligible_labels(generations, labels)
    assert support_gate(keep, c['construction']) and keep == m['included_qids']
    assert m['layer'] == c['direction']['layer_index_zero_based']
    assert m['strength'] == c['direction']['strength']
    v = torch.load(root/'direction/vector.pt', weights_only=True)
    residuals = construction_residuals(root, generations)
    # Independent sum/count reconstruction verifies sign and partition.
    positive = sum(residuals[q].double() for q in keep['SER'])/len(keep['SER'])
    negative = sum(residuals[q].double() for q in keep['DILIGENT'])/len(keep['DILIGENT'])
    delta = positive-negative
    expected = (delta/delta.norm()).float()
    assert torch.allclose(v, expected, atol=2e-6, rtol=2e-5)
    assert abs(float(v.norm())-1) < 1e-5


def guard(c, root, cfg, require_test=True):
    seal = require_seal(root, cfg)
    authenticate(root/'data/preparation_manifest.json', seal['preparation_sha256'])
    require_prepared(root)
    construction = existing_rows(root/'data/construction.jsonl')
    test = existing_rows(root/'data/test_inputs.jsonl')
    assert len(construction) == c['construction']['count']
    assert len(test) == c['evaluation']['expected_count']
    assert not ({r['fingerprint'] for r in construction.values()} & {r['fingerprint'] for r in test.values()})
    if require_test:
        direction_guard(c, root)
        records = existing_rows(root/'test/generations.jsonl')
        assert set(records) == set(test)
        for qid, r in records.items():
            assert r['arm'] == 'ser_steering'
            assert r['config_sha256'] == sha(cfg)
            assert r['direction_sha256'] == sha(root/'direction/vector.pt')
            assert r['input_fingerprint'] == test[qid]['fingerprint']
            assert r['output_tokens'] == len(r['generated_token_ids'])
            assert r['output_tokens'] <= c['subject']['max_new_tokens']
        authenticate(root/'test/generations.jsonl', read_json(root/'test/generations.manifest.json')['output_sha256'])
    result = {'passed': True, 'stage': 'complete' if require_test else 'prepared',
              'construction_count': len(construction), 'test_count': len(test),
              'construction_test_overlap': 0, 'local_baseline_run': False}
    atomic_json(root/'runtime'/('guard_complete.json' if require_test else 'guard_prepared.json'), result)
    return result


def vendor_module(root, name):
    path = root/'vendor/adaras'/(name+'.py')
    spec = importlib.util.spec_from_file_location('cycle10n_adaras_'+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def analyze(c, root, cfg):
    guard(c, root, cfg)
    util = vendor_module(root, 'util')
    equiv = vendor_module(root, 'math_equivalence')
    gold = existing_rows(root/'data/test_answers.jsonl')
    records = existing_rows(root/'test/generations.jsonl')
    results = []
    for qid, r in records.items():
        try:
            extracted = util.remove_boxed(util.last_boxed_only_string(r['content']))
            correct = bool(equiv.is_equiv(extracted, gold[qid]['answer']))
        except Exception:
            extracted, correct = None, False
        results.append({'qid': qid, 'correct': correct, 'extracted': extracted,
                        'truncated': r['truncated'], 'output_tokens': r['output_tokens']})
    write_rows(root/'analysis/per_question.jsonl', results)
    correct = sum(r['correct'] for r in results)
    out = {'status': 'COMPLETE', 'n': len(results), 'correct': correct,
        'accuracy': correct/len(results), 'wilson_95': wilson(correct, len(results)),
        'truncated': sum(r['truncated'] for r in results),
        'missing_extracted_answer': sum(r['extracted'] is None for r in results),
        'mean_output_tokens': sum(r['output_tokens'] for r in results)/len(results),
        'reported_literature_references': c['evaluation']['reported_references'],
        'local_unsteered_accuracy': None, 'measured_intervention_gain': None,
        'per_question_sha256': sha(root/'analysis/per_question.jsonl'),
        'generations_sha256': sha(root/'test/generations.jsonl')}
    immutable_json(root/'analysis/summary.json', out)
    print(json.dumps(out, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'construction', 'judge', 'fit', 'test', 'guard', 'analyze', 'run'])
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--require-500', action='store_true')
    p.add_argument('--require-disjoint-construction', action='store_true')
    p.add_argument('--require-frozen-direction', action='store_true')
    p.add_argument('--require-ser-only-test', action='store_true')
    p.add_argument('--prepared-only', action='store_true')
    args = p.parse_args()
    c, root = config(args.config)
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'prepare':
        prepare(c, root, args.config)
        guard(c, root, args.config, False)
    elif args.stage in ('construction', 'test'):
        generate(c, root, args.config, args.stage)
    elif args.stage == 'judge':
        return judge(c, root, args.config)
    elif args.stage == 'fit':
        return fit(c, root, args.config)
    elif args.stage == 'guard':
        print(json.dumps(guard(c, root, args.config, not args.prepared_only)))
    elif args.stage == 'analyze':
        analyze(c, root, args.config)
    elif args.stage == 'run':
        from scripts.cycle10n_runner import run
        run(c, root, args.config)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
