"""Finite continuation of launched subject workers; two local judges then CPU reports."""
import subprocess
import sys
import time
from .common import *


def run(config_path='configs/musique_forced_confidence_p5.json'):
    c, root = config(config_path)
    with exclusive(root / 'runtime/pipeline.lock'):
        authenticate(root / 'pipeline_manifest.json', config_path, code=True)
        deadline = time.time() + 48 * 3600
        launch = read(root / 'runtime/subject_launch.json')
        write(root / 'runtime/pipeline.launch.json', {'pid': os.getpid(), 'started_unix': time.time(),
              'commands': ['verify', 'judge:qwen7b', 'judge:mistral7b', 'labels', 'anchors', 'analyze']})
        while not all((root / f'runtime/subject_worker{s}.complete.json').exists() for s in [0, 1]):
            require(time.time() < deadline, 'Finite pipeline wait exhausted')
            for w in launch['workers']:
                if (root / f'runtime/subject_worker{w["shard"]}.complete.json').exists():
                    continue
                proc = Path('/proc') / str(w['pid'])
                require(proc.exists(), 'Subject worker exited before completion: ' + str(w))
                require(proc.joinpath('stat').read_text().split(') ')[1].split()[0] != 'Z',
                        'Subject worker became zombie before completion')
            time.sleep(30)

        def command(cmd, suffix='', extra=None):
            authenticate(root / 'pipeline_manifest.json', config_path, code=True)
            args = [sys.executable, '-m', 'lazymode.forced_confidence.cli', cmd, '--config', config_path]
            args += extra or []
            log = open(f'logs/p5_{cmd}{suffix}.log', 'ab')
            p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            return p

        def wait(p, name):
            while p.poll() is None:
                require(time.time() < deadline, 'Pipeline walltime exhausted')
                time.sleep(15)
            require(p.returncode == 0, name + ' failed; inspect its log; no automatic retry')

        wait(command('verify'), 'subject verify')
        jobs = [(j['name'], command('judge', '_' + j['name'], ['--judge-name', j['name']])) for j in c['judges']]
        for name, p in jobs:
            wait(p, 'judge ' + name)
        for cmd in ['labels', 'anchors', 'analyze']:
            wait(command(cmd), cmd)
        write(root / 'runtime/pipeline.complete.json', {'completed_unix': time.time(),
            'human_labels_pending': True, 'P1_policy_executed': False})


if __name__ == '__main__':
    try:
        run()
    except Exception as exc:
        c, root = config('configs/musique_forced_confidence_p5.json')
        write(root / 'runtime/pipeline.failed.json', {'error': repr(exc), 'unix': time.time()})
        raise
