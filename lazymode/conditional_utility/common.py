"""Cycle35 identity and immutable reuse of the closed synthetic-SER actuator."""
from pathlib import Path
from lazymode.evidence_steering.contracts import (
    GuardError, require, digest, sha, read, rows, write, immutable, write_rows,
    normalize, atomic_bytes,
)
from lazymode.answerability_sdt.contracts import cache_snapshot
from lazymode.answerability_sdt_rgb.contracts import authenticate
from lazymode.answerability_sdt_rgb.guard import environment


def config(path):
    c = read(path)
    require(c['track'] == 'conditional_utility_cycle35', 'Wrong track')
    rgb = c['data'].get('source_kind') == 'qualified_rgb_development'
    require(c['data']['roots'] == (64 if rgb else 448), 'Changed root count')
    require(c['budget']['subject_generation_call_ceiling'] == (2048 if rgb else 14336), 'Changed budget')
    require(c['interventions']['alpha'] == 2 and c['interventions']['post_block'] == 12, 'Changed operator')
    return c, Path(c['output_root'])


def code_identity():
    files = []
    for package in ['conditional_utility', 'synthetic_ser_rgb', 'answerability_sdt_rgb']:
        files += list(Path('lazymode', package).glob('*.py'))
    files += [Path('lazymode/evidence_steering', s) for s in ['contracts.py', 'data.py']]
    files += [Path('lazymode/answerability_sdt/contracts.py')]
    return {str(p): sha(p) for p in sorted(files)}


def seal(root, name, config_path, files, **extra):
    result = {'config_sha256': sha(config_path), 'artifacts': {str(p): sha(p) for p in files}, **extra}
    immutable(root / name, result)
    return result


def frozen(config_path):
    c, root = config(config_path)
    m = authenticate(root / 'execution_manifest.json', config_path)
    require(m['code_sha256'] == code_identity(), 'Frozen code changed')
    require(m['environment'] == environment(), 'Runtime environment changed')
    authenticate(root / 'data/seal.json', config_path)
    authenticate(root / 'directions/seal.json', config_path)
    return c, root, m
