"""Frozen data and resource contracts for the approved Qwen3 SER screen."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unicodedata

import yaml

from scripts.cycle10m_common import (atomic_json, authenticate, immutable_json,
                                   read_json, rows, sha, unique, write_rows)

CONFIG = Path('configs/selective_disengagement_cycle10n_qwen_math_ser.yaml')
OLD_STATUS = Path('outputs/selective_disengagement_cycle10m_supervision/runtime/pipeline_status.json')
PACKAGES = ('torch', 'transformers', 'tokenizers', 'huggingface-hub',
            'accelerate', 'safetensors', 'numpy', 'pyarrow')


def config(path=CONFIG):
    c = yaml.safe_load(Path(path).read_text())
    assert c['track'] == '10N'
    assert c['evaluation']['arms'] == ['ser_steering']
    assert not c['evaluation']['run_unsteered_test_arm']
    assert not c['evaluation']['run_adaras']
    assert c['direction']['tuning'] == 'none'
    root = Path(c['output_root'])
    assert root.resolve() == (Path.cwd()/'outputs/selective_disengagement_cycle10n_qwen_math_ser').resolve()
    subprocess.run(['git', 'merge-base', '--is-ancestor', 'e98d6d9', 'HEAD'], check=True)
    return c, root


def norm_problem(s):
    return ' '.join(unicodedata.normalize('NFKC', s).split())


def text_sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def select_construction(train, test, count, seed):
    test_fps = {text_sha(norm_problem(x['problem'])) for x in test}
    candidates = {}
    for r in train:
        norm = norm_problem(r['problem'])
        fp = text_sha(norm)
        if fp in test_fps:
            continue
        candidates.setdefault(fp, {'qid': 'math_train_'+fp, 'problem': r['problem'],
                                   'fingerprint': fp, 'subject': r['subject']})
    ordered = sorted(candidates.values(), key=lambda r: (
        text_sha(str(seed)+'\n'+norm_problem(r['problem'])), r['fingerprint']))
    if len(ordered) < count:
        raise ValueError('insufficient unique disjoint construction questions')
    return ordered[:count]


def versions():
    return {p: importlib.metadata.version(p) for p in PACKAGES}


def require_seal(root, cfg):
    seal = read_json(root/'runtime/source_seal.json')
    authenticate(cfg, seal['config_sha256'])
    for p, digest in seal['source_sha256'].items():
        authenticate(p, digest)
    if versions() != seal['package_versions']:
        raise RuntimeError('runtime package versions changed')
    return seal


def require_prepared(root):
    m = read_json(root/'data/preparation_manifest.json')
    for p, digest in m['artifact_sha256'].items():
        authenticate(p, digest)
    return m


def append_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(row, ensure_ascii=False)+'\n')
        f.flush()
        os.fsync(f.fileno())


def existing_rows(path):
    return unique(rows(path), 'qid') if Path(path).exists() else {}


def split_generated(ids, tokenizer):
    # Exact content split used by the pinned AdaRAS evaluator.
    end_think = tokenizer.convert_tokens_to_ids('</think>')
    last = max((i for i, t in enumerate(ids) if t == end_think), default=-1)
    index = last+1 if last >= 0 else 0
    return {
        'full_response': tokenizer.decode(ids, skip_special_tokens=True),
        'thinking_content': tokenizer.decode(ids[:index], skip_special_tokens=True).strip(),
        'content': tokenizer.decode(ids[index:], skip_special_tokens=True).strip(),
        'has_think_end': last >= 0,
    }


def parse_label(raw):
    try:
        r = json.loads(raw.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(r, dict) or set(r) != {'label', 'reason'}:
        return None
    if r['label'] not in ('SER', 'DILIGENT', 'UNCERTAIN'):
        return None
    if not isinstance(r['reason'], str) or not r['reason'].strip():
        return None
    return r


def eligible_labels(generations, labels):
    if set(generations) != set(labels):
        raise ValueError('judge coverage does not match construction')
    keep = {'SER': [], 'DILIGENT': []}
    for qid, r in labels.items():
        if r.get('generation_sha256') != text_sha(json.dumps(generations[qid], sort_keys=True)):
            raise ValueError('judgment source mismatch')
        if generations[qid]['truncated'] or r.get('status') != 'VALID':
            continue
        if r.get('label') in keep:
            keep[r['label']].append(qid)
    return {label: sorted(ids) for label, ids in keep.items()}


def support_gate(keep, settings):
    a, b = len(keep['SER']), len(keep['DILIGENT'])
    return (a >= settings['minimum_ser'] and b >= settings['minimum_diligent']
            and a+b >= settings['minimum_total_labeled'])


def fit_direction(residuals, keep):
    import torch
    pos = torch.stack([residuals[q].float() for q in keep['SER']])
    neg = torch.stack([residuals[q].float() for q in keep['DILIGENT']])
    delta = pos.mean(0)-neg.mean(0)
    norm = torch.linalg.vector_norm(delta)
    if not torch.isfinite(delta).all() or norm <= 1e-10:
        raise ValueError('degenerate or nonfinite direction')
    return delta/norm


def edit_output(output, vector, strength):
    h = output[0] if isinstance(output, tuple) else output
    shifted = h + strength*vector.to(device=h.device, dtype=h.dtype)
    return (shifted, *output[1:]) if isinstance(output, tuple) else shifted


def gpu_memory():
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    return {int(r.split(',')[0]): int(r.split(',')[1]) for r in out.strip().splitlines()}


def older_track_needs_judge_gpus():
    if not OLD_STATUS.exists():
        return False
    r = read_json(OLD_STATUS)
    return r.get('status') == 'RUNNING' and (
        r.get('stage') == 'M5_review' or bool(set(r.get('waiting_for_gpus', [])) & {5, 6}))


def resources_ready(c, kind):
    gpus = c['runtime'][kind+'_gpu_candidates']
    memory = gpu_memory()
    if any(memory[g] >= c['runtime']['require_idle_gpu_memory_mib_below'] for g in gpus):
        return False
    return kind != 'judge' or not older_track_needs_judge_gpus()


def wait_resources(c, kind, root, timeout=None):
    deadline = time.monotonic()+(timeout if timeout is not None else c['runtime']['resource_wait_hours']*3600)
    while not resources_ready(c, kind):
        atomic_json(root/'runtime/resource_wait.json', {'kind': kind, 'time': time.time(),
                    'gpu_memory_mib': gpu_memory(), 'priority_track': '10M'})
        if time.monotonic() >= deadline:
            raise TimeoutError('bounded GPU resource wait exhausted')
        time.sleep(20)


def residual_path(root, qid):
    return root/'construction/residuals'/(text_sha(qid)+'.pt')


def progress(root, stage, completed, total, **extra):
    atomic_json(root/'runtime'/f'{stage}_progress.json', {
        'stage': stage, 'completed': completed, 'total': total,
        'pid': os.getpid(), 'updated_unix': time.time(), **extra})


def wilson(correct, total):
    from math import sqrt
    z = 1.959963984540054
    p = correct/total
    d = 1+z*z/total
    center = (p+z*z/(2*total))/d
    half = z*sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return [center-half, center+half]
