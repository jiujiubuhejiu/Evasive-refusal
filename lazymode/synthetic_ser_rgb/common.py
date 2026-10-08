"""Track-local provenance; the completed RGB package remains immutable."""
from pathlib import Path
import numpy as np
from lazymode.evidence_steering.contracts import (
    GuardError, require, canonical, digest, sha, read, rows, write,
    immutable, write_rows, normalize, atomic_bytes,
)
from lazymode.answerability_sdt.contracts import cache_snapshot
from lazymode.answerability_sdt_rgb.contracts import authenticate
from lazymode.answerability_sdt_rgb.guard import environment


def config(path):
    c = read(path)
    require(c['track'] == 'synthetic_ser_rgb_v1', 'Wrong track')
    require(c['budget']['subject_generation_call_ceiling'] == 2176, 'Changed call budget')
    require(c['interventions']['post_block'] == 12 and c['interventions']['alpha'] == 2, 'Changed operator')
    return c, Path(c['output_root'])


def code_identity():
    files = list(Path('lazymode/synthetic_ser_rgb').glob('*.py'))
    files += list(Path('lazymode/answerability_sdt_rgb').glob('*.py'))
    files += [Path('lazymode/evidence_steering/contracts.py'), Path('lazymode/answerability_sdt/contracts.py')]
    return {str(p): sha(p) for p in sorted(files)}


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    require(v.shape == (4096,) and np.isfinite(v).all() and n > 1e-8, 'Invalid direction')
    return (v / n).astype(np.float32)


def paired_constructor(states, roots):
    """Only source-verified P/S pairs contribute; W/U are deliberately excluded."""
    differences = np.stack([states[q+':P'].astype(np.float64)-states[q+':S'].astype(np.float64) for q in roots])
    raw = differences.mean(0)
    return unit(raw), raw, differences


def seal(root, name, config_path, files, **extra):
    value = {'config_sha256': sha(config_path), 'artifacts': {str(p): sha(p) for p in files}, **extra}
    immutable(root / name, value)
    return value


def frozen(config_path):
    c, root = config(config_path)
    m = authenticate(root / 'execution_manifest.json', config_path)
    require(m['code_sha256'] == code_identity(), 'Frozen implementation changed')
    require(m['environment'] == environment(), 'Environment changed')
    authenticate(root / 'data/seal.json', config_path)
    return c, root, m
