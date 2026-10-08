"""Cycle34 bounded, read-only-parent repair-target and actuator-space audit."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from fractions import Fraction
import hashlib
import json
import operator
from pathlib import Path
import re
import time

import numpy as np

CONFIG = 'configs/correctness_repair_audit_cycle34.json'
SOURCES = ['lazymode/repair_target_audit.py', 'scripts/audit_correctness_repair_targets.py',
           'tests/test_repair_target_audit.py']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def seal(root, name, paths):
    save(root / f'{name}.seal.json', {str(p): sha(p) for p in paths})


def check_seal(root, name):
    for path, digest in read(root / f'{name}.seal.json').items():
        require(sha(path) == digest, f'Changed sealed artifact: {path}')


def setup(path):
    c = read(path)
    require(c['cycle'] == 34 and c['top_k'] == 50 and c['threads'] == 2, 'Wrong audit contract')
    return c, Path(c['root'])


def authenticate(path):
    from lazymode.correctness_replication_v2 import authenticate as parent_auth
    c, root = setup(path)
    pc, parent, _ = parent_auth(c['parent_config'])
    manifest = read(root / 'manifest.json')
    require(manifest['config_sha256'] == sha(path), 'Audit config changed')
    for p, digest in manifest['sources'].items():
        require(sha(p) == digest, f'Audit source changed: {p}')
    for p, digest in manifest['parents'].items():
        require(sha(p) == digest, f'Parent artifact changed: {p}')
    check_seal(root, 'prepare')
    return c, root, pc, parent


def records(parent, contributor_ids):
    result = {}
    for rid in contributor_ids:
        found = [p for stage in ('primary', 'topup')
                 if (p := parent / f'records/{stage}/{rid}.json').exists()]
        require(len(found) == 1, 'Missing/duplicate contributor')
        result[rid] = (found[0], read(found[0]))
    return result


def segments(text):
    out, start = [], 0
    for m in re.finditer(r'\n[ \t]*\n', text):
        if text[start:m.end()].strip():
            out.append({'start': start, 'end': m.end(), 'text': text[start:m.end()]})
        start = m.end()
    if text[start:].strip():
        out.append({'start': start, 'end': len(text), 'text': text[start:]})
    return out


def prepare(path=CONFIG):
    from transformers import AutoTokenizer
    from lazymode.correctness_replication_v2 import authenticate as parent_auth
    from lazymode.sparse_correctness import check_seal as parent_seal
    c, root = setup(path)
    require(not root.exists(), 'Audit preparation overwrite')
    pc, parent, _ = parent_auth(c['parent_config'])
    for name in ('primary', 'topup', 'construction_review', 'replication'):
        parent_seal(parent, name)
    rep = read(parent / 'reports/replication.json')
    require(rep['passed'] is False, 'Wrong completed parent')
    inc = sorted(rep['included'], key=lambda x: x['root_id'])
    require(len(inc) == c['expected_roots'], 'Root inventory changed')
    ids = [rid for item in inc for group in ('positive', 'negative') for rid in item[group]]
    require(len(set(ids)) == len(ids) == c['expected_contributors'], 'Contributor inventory differs')
    rs = records(parent, ids)
    inputs = {x['root_id']: x for x in map(json.loads,
              (parent / 'data/construction.inputs.jsonl').read_text().splitlines())}
    reviews = read(parent / 'reports/construction_review.json')['review']
    raw = read(pc['dataset']['path'])
    tok = AutoTokenizer.from_pretrained(pc['model']['snapshot'], local_files_only=True)
    parent_paths = [parent / f for f in ('data/manifest.json', 'data/construction.inputs.jsonl',
                    'data/construction.references.jsonl', 'reports/construction_review.json',
                    'reports/replication.json', 'anchor/means.npz', 'anchor/report.json')]
    parent_paths += [Path(pc['dataset']['path']), Path(c['parent_config'])]
    inventory, selected, views = [], [], []
    for rid, (record_path, r) in rs.items():
        require(tok.decode(r['response_ids'], skip_special_tokens=True) == r['response'], 'Decode mismatch')
        parent_paths += [record_path, Path(r['activation_path'])]
        pars = segments(r['response'])
        inventory.append({'request_id': rid, 'request': r['request'], 'label': r['label'],
                          'total_tokens': r['total_tokens'], 'thinking_tokens': r['thinking_tokens'],
                          'parsed': r['parsed'], 'paragraphs': pars,
                          'literal_box_count': r['response'].count('\\boxed')})
    for i, item in enumerate(inc):
        q = item['root_id']
        meta = reviews[q]
        pair = {'root_id': q, 'source_index': meta['source_index'], 'views': {}}
        for group, letter in (('positive', 'C'), ('negative', 'W')):
            rid = min(item[group], key=lambda k: (rs[k][1]['request']['sample'], k))
            _, r = rs[rid]
            view_id = f'{i:02d}{letter}'
            ids = r['response_ids']
            close = ids.index(pc['thinking']['close_id'])
            thinking_end = len(tok.decode(ids[:close], skip_special_tokens=True))
            view = {'view_id': view_id, 'root_id': q, 'source_index': meta['source_index'],
                    'request_id': rid, 'question': inputs[q]['question'], 'reference': meta,
                    'source_solution': raw[meta['source_index']].get('answer', ''),
                    'response': r['response'], 'response_sha256': r['response_sha256'],
                    'thinking_char_end': thinking_end, 'parsed': r['parsed'],
                    'total_tokens': r['total_tokens'], 'paragraphs': segments(r['response']),
                    'previously_window_exposed': i < 6}
            save(root / f'views/{view_id}.json', view)
            text = f"VIEW {view_id} SOURCE {meta['source_index']} TOKENS {r['total_tokens']}\nQUESTION: {view['question']}\nREFERENCE: {meta['answer']} {meta['unit']}\nTHINKING_END_CHAR: {thinking_end}\n"
            text += '\n'.join(f"[{j:03d} chars {p['start']}:{p['end']}] {p['text']}"
                              for j, p in enumerate(view['paragraphs']))
            (root / f'views/{view_id}.txt').write_text(text)
            pair['views'][letter] = view_id
            views.append(view_id)
        selected.append(pair)
    save(root / 'selection.json', selected)
    save(root / 'inventory.json', inventory)
    manifest = {'config_sha256': sha(path), 'sources': {p: sha(p) for p in SOURCES},
                'parents': {str(p): sha(p) for p in parent_paths},
                'new_subject_forwards': 0, 'new_generations': 0}
    save(root / 'manifest.json', manifest)
    seal(root, 'prepare', [root / 'selection.json', root / 'inventory.json', root / 'manifest.json'] +
         [root / f'views/{v}.{ext}' for v in views for ext in ('json', 'txt')])
    return {'roots': len(selected), 'views': len(views), 'contributors': len(inventory),
            'selected_total_tokens': sum(read(root / f'views/{v}.json')['total_tokens'] for v in views)}


def cos(a, b):
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a.ravel(), b.ravel()) / den) if den else None


def effect(vectors, weight):
    require(vectors.shape[-1] == weight.shape[-1], 'Projection dimensions differ')
    return vectors @ weight.T


def geometry(path=CONFIG):
    import torch
    from safetensors import safe_open
    from lazymode.correctness_replication_v2 import means, stage_records, panel_direction
    c, root, pc, parent = authenticate(path)
    torch.set_num_threads(c['threads'])
    require(not (root / 'geometry.json').exists(), 'Geometry rerun forbidden')
    started = time.monotonic()
    with np.load(parent / 'anchor/means.npz', allow_pickle=False) as z:
        ap, an = z['positive'], z['negative']
    allowed = {x['root_id'] for x in read(root / 'selection.json')}
    bp, bn, inc = means(stage_records(parent, 'primary') + stage_records(parent, 'topup'), allowed)
    anchor = read(parent / 'anchor/report.json')
    anchor_ids = [x['root_id'] for x in anchor['included']]
    require(len(anchor_ids) == len(ap) == len(an) == 25, 'Anchor inventory changed')
    arrays, labels, deleted, full = [], [], [], {}
    for panel, p, n, qids in (('anchor', ap, an, anchor_ids),
                             ('fresh', bp, bn, [x['root_id'] for x in inc])):
        raw, sparse = panel_direction(p, n)
        require(sparse is not None, 'Frozen panel polarity differs')
        full[panel] = len(arrays)
        arrays += [raw, sparse]
        labels += [f'{panel}:raw', f'{panel}:sparse']
        for j, q in enumerate(qids):
            keep = np.arange(len(p)) != j
            raw, sparse = panel_direction(p[keep], n[keep])
            deleted.append({'panel': panel, 'root_id': q, 'index': len(arrays),
                            'selector_valid': sparse is not None,
                            'question_raw_contrast_norm': float(np.linalg.norm(p[j] - n[j]))})
            arrays += [raw, np.zeros_like(raw) if sparse is None else sparse]
            labels += [f'{panel}:minus:{q}:raw', f'{panel}:minus:{q}:sparse']
    arrays = np.asarray(arrays)
    snapshot = Path(pc['model']['snapshot'])
    index_path = snapshot / 'model.safetensors.index.json'
    weights = read(index_path)['weight_map']
    mapped = np.empty((len(arrays), 28, 2048), dtype=np.float32)
    provenance, dtypes = {str(index_path): sha(index_path)}, {}
    for layer in range(28):
        require(time.monotonic() - started < c['max_audit_seconds'], 'Geometry time limit')
        name = f'model.layers.{layer}.mlp.down_proj.weight'
        file = snapshot / weights[name]
        if str(file) not in provenance:
            provenance[str(file)] = sha(file)
        with safe_open(file, framework='pt', device='cpu') as f:
            w = f.get_tensor(name)
        dtypes[name] = str(w.dtype)
        w = w.float().numpy()
        require(w.shape == (2048, 6144) and np.isfinite(w).all(), 'Wrong down projection')
        mapped[:, layer] = effect(arrays[:, layer], w)
        print(json.dumps({'projected_layer': layer, 'seconds': round(time.monotonic()-started, 2)}), flush=True)
    ia, ib = full['anchor'], full['fresh']
    original, projected, per_layer = {}, {}, []
    for offset, key in ((0, 'raw'), (1, 'sparse')):
        original[key] = cos(arrays[ia+offset], arrays[ib+offset])
        projected[key] = cos(mapped[ia+offset], mapped[ib+offset])
    expected = read(parent / 'reports/replication.json')
    require(np.isclose(original['raw'], expected['raw_cosine'], atol=1e-7), 'Raw reconstruction differs')
    require(np.isclose(original['sparse'], expected['sparse_cosine'], atol=1e-7), 'Sparse reconstruction differs')
    for layer in range(28):
        entry = {'layer': layer}
        for offset, key in ((0, 'raw'), (1, 'sparse')):
            x, y = mapped[ia+offset, layer], mapped[ib+offset, layer]
            entry[key] = {'cosine': cos(x, y), 'anchor_norm': float(np.linalg.norm(x)),
                          'fresh_norm': float(np.linalg.norm(y))}
        per_layer.append(entry)
    for d in deleted:
        base = full[d['panel']]
        other = full['fresh' if d['panel'] == 'anchor' else 'anchor']
        k = d['index']
        for space, data in (('neurons', arrays), ('effect', mapped)):
            d[space] = {key: {'self_cosine': cos(data[k+o], data[base+o]),
                              'cross_panel_cosine': cos(data[k+o], data[other+o])}
                        for o, key in ((0, 'raw'), (1, 'sparse'))}
        selected = arrays[k+1] != 0
        original_selected = arrays[base+1] != 0
        d['coordinate_overlap'] = int(np.count_nonzero(selected & original_selected))
    result = {'original_cosines': original, 'effect_cosines': projected,
              'per_layer': per_layer, 'leave_one_question_out': deleted,
              'weights': provenance, 'checkpoint_dtypes': dtypes, 'algebra_dtype': 'float32',
              'seconds': time.monotonic()-started, 'new_subject_forwards': 0,
              'note': 'Descriptive effect geometry; no fit selection, efficacy test or parent gate revision.'}
    save(root / 'geometry.json', result)
    np.savez(root / 'geometry_vectors.npz', neurons=arrays, effect=mapped, labels=np.asarray(labels))
    seal(root, 'geometry', [root / 'geometry.json', root / 'geometry_vectors.npz'])
    return {'original_cosines': original, 'effect_cosines': projected, 'loo_cases': len(deleted)}


def arithmetic(expression):
    require(len(expression) <= 150, 'Arithmetic expression too long')
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * evaluate(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](evaluate(node.left), evaluate(node.right))
        raise ValueError('Unsupported arithmetic syntax')
    return evaluate(ast.parse(expression, mode='eval').body)


def locate_event(text, event, thinking_end):
    quote = event['quote']
    require(isinstance(quote, str) and quote.strip(), 'Empty quote')
    hits = [m.start() for m in re.finditer(re.escape(quote), text)]
    occurrence = event.get('occurrence', 0)
    require(0 <= occurrence < len(hits), 'Event occurrence missing')
    if 'occurrence' not in event:
        require(len(hits) == 1, 'Repeated quote needs explicit occurrence')
    start = hits[occurrence]
    end = start + len(quote)
    require(event['type'] in ('error', 'valid', 'repair', 'uncertain', 'hypothesis'), 'Unknown event type')
    require(event.get('rationale') and event.get('quantity'), 'Event justification absent')
    m = re.search(r'\n[ \t]*\n', text[end:thinking_end]) if end <= thinking_end else None
    boundary = end + m.end() if m else None
    checks = []
    for check in event.get('arithmetic', []):
        left, right = arithmetic(check['lhs']), arithmetic(check['rhs'])
        require((left == right) == check['equal'], 'Arithmetic annotation disagrees with exact calculation')
        checks.append({**check, 'evaluated_lhs': str(left), 'evaluated_rhs': str(right)})
    return {**event, 'start': start, 'end': end, 'thinking': end <= thinking_end,
            'next_paragraph_boundary': boundary, 'checked_arithmetic': checks}


def summarize_reviews(root, review, minimum):
    selection = read(root / 'selection.json')
    expected = {v for p in selection for v in p['views'].values()}
    require(set(review['views']) == expected, 'Need all42 trace reviews')
    require(set(review['pairs']) == {p['root_id'] for p in selection}, 'Need all21 pair reviews')
    resolved = {}
    for vid in sorted(expected):
        view = read(root / f'views/{vid}.json')
        r = review['views'][vid]
        require(r['status'] in ('clear_error', 'no_clear_error', 'uncertain'), 'Invalid process status')
        require(r.get('note') and isinstance(r['events'], list), 'Incomplete trace review')
        require(r['final_answer'] == view['parsed']['value'], 'Terminal answer differs from frozen field')
        events = {e['id']: locate_event(view['response'], e, view['thinking_char_end']) for e in r['events']}
        require(len(events) == len(r['events']), 'Duplicate event IDs')
        first = r.get('first_error')
        if first is not None:
            require(first in events and events[first]['type'] == 'error', 'Invalid first-error reference')
            require(all(events[first]['start'] <= e['start'] for e in events.values() if e['type'] == 'error'),
                    'First annotated error is not earliest')
        require((r['status'] == 'clear_error') == (first is not None), 'Process status/error mismatch')
        resolved[vid] = {**r, 'events': events, 'request_id': view['request_id']}
    pairs = []
    for item in selection:
        q = item['root_id']
        p = review['pairs'][q]
        require(isinstance(p['eligible'], bool) and p.get('reason'), 'Incomplete pair decision')
        if p['eligible']:
            require(p.get('same_quantity') and p.get('unambiguous') and not p.get('terminal_only', True),
                    'Unqualified semantic pair')
            for side, kind in (('valid', 'valid'), ('error', 'error')):
                ref = p[side]
                require(ref['view'] in item['views'].values(), 'Cross-root event borrowing')
                event = resolved[ref['view']]['events'][ref['event']]
                require(event['type'] == kind and event['thinking'] and event['next_paragraph_boundary'] is not None,
                        'Local pair requires thinking event and observable following boundary')
        pairs.append({'root_id': q, 'source_index': item['source_index'], **p})
    n = sum(p['eligible'] for p in pairs)
    return {'reviewer': 'Same-Codex full-text review; not independent human/process gold',
            'views': resolved, 'pairs': pairs, 'aligned_roots': n, 'minimum': minimum,
            'state': 'LOCAL_CONTRAST_QUALIFIED' if n >= minimum else 'LOCAL_CONTRAST_NO_GO',
            'trace_status_counts': dict(Counter(r['status'] for r in resolved.values()))}


def report(path=CONFIG):
    c, root, _, _ = authenticate(path)
    check_seal(root, 'geometry')
    result = summarize_reviews(root, read(root / 'reviews/manual.json'), c['min_aligned_roots'])
    save(root / 'report.json', result)
    seal(root, 'report', [root / 'reviews/manual.json', root / 'report.json'])
    return {k: v for k, v in result.items() if k not in ('views', 'pairs')}


def verify(path=CONFIG):
    c, root, _, _ = authenticate(path)
    for name in ('geometry', 'report'):
        if (root / f'{name}.seal.json').exists():
            check_seal(root, name)
    if (root / 'geometry.json').exists():
        g = read(root / 'geometry.json')
        for p, digest in g['weights'].items():
            require(sha(p) == digest, 'Projection checkpoint changed')
        with np.load(root / 'geometry_vectors.npz', allow_pickle=False) as z:
            labels = z['labels'].tolist()
            a, b = labels.index('anchor:raw'), labels.index('fresh:raw')
            for space, key in (('neurons', 'original_cosines'), ('effect', 'effect_cosines')):
                data = z[space]
                require(np.isfinite(data).all(), 'Nonfinite geometry')
                for o, kind in ((0, 'raw'), (1, 'sparse')):
                    require(np.isclose(cos(data[a+o], data[b+o]), g[key][kind], atol=1e-7),
                            'Saved geometry cosine mismatch')
                for d in g['leave_one_question_out']:
                    base, other = (a, b) if d['panel'] == 'anchor' else (b, a)
                    for o, kind in ((0, 'raw'), (1, 'sparse')):
                        for endpoint, index in (('self_cosine', base), ('cross_panel_cosine', other)):
                            actual = cos(data[d['index']+o], data[index+o])
                            expected = d[space][kind][endpoint]
                            require(actual == expected or (actual is not None and expected is not None
                                    and np.isclose(actual, expected, atol=1e-7)), 'Deletion cosine mismatch')
            require(len(g['leave_one_question_out']) == 46, 'Deletion inventory mismatch')
    if (root / 'report.json').exists():
        require(read(root / 'report.json') == summarize_reviews(root, read(root / 'reviews/manual.json'),
                c['min_aligned_roots']), 'Review report replay mismatch')
    require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) <= c['max_artifact_bytes'], 'Artifact budget exceeded')
    return {'verified': True, 'state': read(root / 'report.json')['state'] if (root / 'report.json').exists()
            else 'AUDIT_IN_PROGRESS', 'new_subject_forwards': 0, 'new_generations': 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('prepare', 'geometry', 'report', 'verify', 'guard'))
    p.add_argument('--config', default=CONFIG)
    args = p.parse_args()
    fn = verify if args.action == 'guard' else globals()[args.action]
    print(json.dumps(fn(args.config), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
