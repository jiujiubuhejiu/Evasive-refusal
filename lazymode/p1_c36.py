"""One explicitly authorized exploratory rebuild; original Cycle31 stays immutable."""
from pathlib import Path

import numpy as np

from lazymode import sparse_correctness as parent
from lazymode.evidence_steering.contracts import immutable, read, require, sha

ROOT = Path('outputs/p1_deadline_v3a')
FIT_HASH = '3638871fa6d901b5c82a757fc2895b16a297b31bacd0a1ded5b3b441e7c5e700'


def inputs():
    """Authenticate every fixed contributor, without opening validation outcomes."""
    _, pr, _ = parent.authenticate()
    parent.check_seal(pr, 'construction')
    parent.check_seal(pr, 'literal_audit')
    require(read(pr/'reports/literal_audit.json')['passed'], 'Parent literal audit failed')
    require(sha(pr/'reports/fit.json') == FIT_HASH, 'Original 36-root inventory changed')
    fit = read(pr/'reports/fit.json')
    require(not fit['passed'] and fit['minimum'] == 40 and fit['mixed_questions'] == 36,
            'Original construction stop differs')
    require(not (pr/'candidate/vectors.npz').exists(), 'Unexpected parent candidate')
    require(len(fit['included']) == 36 and len({x['root_id'] for x in fit['included']}) == 36,
            'Exploratory root inventory differs')
    hashes = {str(pr/'reports/fit.json'): FIT_HASH,
              str(pr/'reports/construction.completed.json'): sha(pr/'reports/construction.completed.json'),
              parent.CONFIG: sha(parent.CONFIG), __file__: sha(__file__)}
    hashes.update(parent.identity())
    plus, minus = [], []
    seen = set()
    for item in fit['included']:
        for side, label, dest in [('positive', parent.C, plus), ('negative', parent.W, minus)]:
            require(bool(item[side]), 'Empty contrast side')
            arrays = []
            for rid in item[side]:
                require(rid not in seen, 'Repeated contributor')
                seen.add(rid)
                rp = pr/f'records/construction/{rid}.json'
                r = read(rp)
                require(r['request']['request_id'] == rid and r['request']['root_id'] == item['root_id'],
                        'Contributor identity differs')
                require(r['label'] == label and r['collected_states'] == 64,
                        'Contributor outcome/window differs')
                ap = Path(r['activation_path'])
                require(sha(ap) == r['activation_sha256'], 'Contributor activation changed')
                a = np.load(ap, allow_pickle=False)
                require(a.shape == (28, 6144) and np.isfinite(a).all(), 'Invalid contributor geometry')
                hashes[str(rp)] = sha(rp)
                hashes[str(ap)] = r['activation_sha256']
                arrays.append(a)
            dest.append(np.mean(arrays, axis=0))
    return np.stack(plus), np.stack(minus), fit['included'], hashes


def build(root=ROOT):
    root = Path(root)
    require(not (root/'candidate/build.json').exists(), 'Candidate build cannot be repeated')
    plus, minus, inventory, hashes = inputs()
    # Exactly the original algorithm; do not tune coordinates or fit alternatives.
    vector, details = parent.construct(plus, minus, 50)
    require(vector.dtype == np.float32, 'Candidate precision differs')
    target = root/'candidate/C36.npy'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as f:
        np.save(f, vector, allow_pickle=False)
    report = {'name': 'C36', 'exploratory': True, 'original_minimum': 40,
              'authorized_minimum': 36, 'mixed_questions': 36, 'included': inventory,
              'window': [64, 127], 'alpha': .3, 'top_k': 50, **details,
              'vector_path': str(target), 'vector_sha256': sha(target), 'contributors': hashes}
    immutable(root/'candidate/build.json', report)
    parent.seal(root, 'candidate', [target, root/'candidate/build.json'])
    return {k: v for k, v in report.items() if k not in {'included', 'contributors'}}


def verify(root=ROOT, recompute=False):
    root = Path(root)
    parent.check_seal(root, 'candidate')
    r = read(root/'candidate/build.json')
    for name, digest in r['contributors'].items():
        require(sha(name) == digest, 'C36 provenance changed: '+name)
    v = np.load(r['vector_path'], allow_pickle=False)
    require(v.shape == (28, 6144) and np.isfinite(v).all() and np.count_nonzero(v) == 50,
            'C36 geometry changed')
    if recompute:
        plus, minus, _, _ = inputs()
        regenerated, details = parent.construct(plus, minus, 50)
        require(np.array_equal(v, regenerated), 'C36 reconstruction differs')
        require(all(r[k] == value for k, value in details.items()), 'C36 metadata differs')
    return {'verified': True, 'recomputed': recompute, 'mixed_questions': 36,
            'vector_sha256': sha(r['vector_path']), 'raw_norm': float(np.linalg.norm(v))}
