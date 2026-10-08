"""Local protocol contracts, reusing reviewed immutable I/O primitives."""
from pathlib import Path
from lazymode.evidence_steering.contracts import (
    GuardError, require, canonical, digest, sha, read, rows, write,
    immutable, write_rows, normalize, atomic_bytes,
)


def config(path):
    c = read(path)
    require(c['track'] == 'parallel_answerability_sdt_v1', 'Wrong track')
    require(c['cohort']['minimum_input_valid_families'] == 224, 'Minimum changed')
    require(c['cohort']['readout_test_target'] == 256, 'Target changed')
    return c, Path(c['output_root'])


def code_identity():
    paths = sorted(Path('lazymode/answerability_sdt').glob('*.py'))
    paths += [Path('lazymode/evidence_steering/contracts.py'), Path('lazymode/evidence_steering/data.py')]
    return {str(p): sha(p) for p in paths}


def cache_snapshot(kind, name, revision):
    base = Path('/research/cbim/vast/wx139/.cache/huggingface/hub')
    p = base / (kind + '--' + name.replace('/', '--')) / 'snapshots' / revision
    require(p.is_dir(), f'Missing local snapshot: {p}')
    return p
