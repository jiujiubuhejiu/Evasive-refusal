"""Immutable contracts and resource leases for the isolated P5 track."""
import fcntl
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

from lazymode.evidence_steering.contracts import (
    GuardError, atomic_bytes, canonical, digest, immutable, read, require,
    rows, sha, unique, write, write_rows,
)


def config(path):
    c = read(path)
    require(c['track'] == 'musique_forced_confidence_p5', 'Wrong track')
    return c, Path(c['output_root'])


def identity(names):
    paths = [Path(__file__).parent / (n + '.py') for n in names]
    paths += [Path('lazymode/evidence_steering/contracts.py'),
              Path('lazymode/answerability_sdt_rgb/budget.py'), Path('lazymode/data.py')]
    return {str(p): sha(p) for p in paths}


def authenticate(path, config_path, code=False):
    m = read(path)
    require(m['config_sha256'] == sha(config_path), 'Config drift')
    for p, h in m['artifacts'].items():
        require(sha(p) == h, 'Artifact drift: ' + p)
    if code:
        for p, h in m['code_sha256'].items():
            require(sha(p) == h, 'Code drift: ' + p)
    return m


def seal(path, config_path, files, **extra):
    m = {'config_sha256': sha(config_path),
         'artifacts': {str(p): sha(p) for p in files}, **extra}
    immutable(path, m)
    return m


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def gpu_lease(c, wait_seconds=1800):
    """Never displace a process; acquire existing project leases and recheck."""
    deadline = time.time() + wait_seconds
    while True:
        for d in c['budget']['permitted_gpus']:
            require(d != 0, 'GPU0 protected')
            def idle():
                v = subprocess.check_output(['nvidia-smi', f'--id={d}',
                    '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True)
                return int(v.strip()) < 256
            if not idle():
                continue
            handles = []
            try:
                paths = [f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{d}.lock',
                         f'/tmp/lazymode_rgb_gpu_{d}.lock']
                if d == 7:
                    paths.append('/tmp/lazymode_p1_gpu7.lock')
                for p in paths:
                    h = open(p, 'a'); handles.append(h)
                    fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                require(idle(), 'GPU occupied while leasing')
            except (BlockingIOError, GuardError):
                for h in handles:
                    h.close()
                continue
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = str(d)
                yield d
            finally:
                for h in handles:
                    h.close()
            return
        require(time.time() < deadline, 'No idle GPU lease within finite wait')
        print('WAIT_IDLE_GPU', flush=True)
        time.sleep(30)


def environment():
    import torch, transformers, numpy
    return {'torch': torch.__version__, 'transformers': transformers.__version__,
            'numpy': numpy.__version__}
