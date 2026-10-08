"""Complete fixed-grid causal calls; only technical failures stop the controller."""
import fcntl
import os
import subprocess
import sys
import time
from contextlib import ExitStack
import numpy as np
from .common import *
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.synthetic_ser_rgb.inference import Subject as OriginalSubject


def freeze(config_path):
    from .data import verify
    c, root = config(config_path)
    verify(config_path)
    review = read(root / 'audit/input_review.json')
    packet = list(rows(root / 'audit/input_packet.jsonl'))
    require(review['passed'] and set(review['reviewed_roots']) == {r['family_id'] for r in packet}, 'Missing input review')
    prepared = authenticate(root / 'data/prepared.json', config_path)
    seal(root, 'data/seal.json', config_path, [Path(p) for p in prepared['artifacts']] + [root / 'data/prepared.json', root / 'audit/input_review.json'], roots=prepared['roots'], excluded_counts=prepared['excluded_counts'])
    return seal(root, 'execution_manifest.json', config_path,
                [root / 'data/seal.json', root / 'directions/seal.json', root / 'audit/input_review.json'],
                code_sha256=code_identity(), environment=environment(), model=c['model'],
                authorization='User: 启动因果实验; then explicitly selected 先运行64题完整因果筛查', created_unix=time.time())


class Subject(OriginalSubject):
    """Reuse original generation, hook accounting, forward and direction methods verbatim."""
    def __init__(self, config_path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.c, self.root, self.manifest = frozen(config_path)
        self.config_path = config_path
        torch.set_num_threads(4)
        snapshot = cache_snapshot('models', self.c['model']['name'], self.c['model']['revision'])
        self.tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            snapshot, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation=self.c['model']['attention_implementation']).to('cuda').eval()
        require(self.model.config.num_hidden_layers == 32 and self.model.config.hidden_size == 4096, 'Wrong model')
        self.budget = Budget(self.root, self.c['budget'])
        self.eos = self.model.generation_config.eos_token_id
        if isinstance(self.eos, int): self.eos = [self.eos]
        self.dirs = None


def requests(config_path):
    c, root = config(config_path)
    values = [(digest([c['track'], r['item_id'], a])[:24], r, a)
              for r in rows(root / 'data/inputs.jsonl') for a in c['interventions']['arms']]
    expected = c['budget']['subject_generation_call_ceiling']
    require(len(values) == expected and len({x[0] for x in values}) == expected, 'Request grid mismatch')
    return sorted(values, key=lambda x: x[0])


def worker(config_path, shard, shards):
    s = Subject(config_path)
    technical = s.root / 'runtime/technical.json'
    if shard == 0 and not technical.exists():
        first = next(rows(s.root / 'data/inputs.jsonl'))
        native = s.forward('coordinate_native', first, keep_logits=True)
        zero = s.forward('coordinate_zero', first, zero=True, keep_logits=True)
        require(np.array_equal(native['logits'], zero['logits']), 'Zero addition logits mismatch')
        require(np.array_equal(native['state'], zero['state']), 'Zero addition state mismatch')
        seal(s.root, 'runtime/technical.json', config_path, list((s.root / 'forwards').glob('*.npz')),
             passed=True, post12_pre13_exact=True, zero_alpha_logits_exact=True)
    start = time.monotonic()
    while not technical.exists():
        require(time.monotonic() - start < 600, 'Technical checkpoint timeout')
        time.sleep(1)
    require(authenticate(technical, config_path)['passed'], 'Technical checkpoint failed')
    jobs = requests(config_path)[shard::shards]
    for i, (key, item, arm) in enumerate(jobs):
        record = s.generate(key, item, arm, 'causal')
        print('COMPLETE', i + 1, '/', len(jobs), key, record['generated_tokens'], flush=True)


def run(config_path):
    c, root, _ = frozen(config_path)
    (root / 'runtime').mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root / 'runtime/controller.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (root / 'runtime/completion.json').exists(), 'Track already terminated')
        output = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True)
        memory = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.stdout.splitlines()}
        devices = []
        for device in c['budget']['permitted_gpus']:
            if device == 0 or memory.get(device, 99999) >= 256: continue
            paths = [f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{device}.lock', f'/tmp/lazymode_rgb_gpu_{device}.lock']
            if device == 7: paths.append('/tmp/lazymode_p1_gpu7.lock')
            held = []
            try:
                for p in paths:
                    h = open(p, 'a'); held.append(h)
                    fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                used = subprocess.run(['nvidia-smi', f'--id={device}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                                      capture_output=True, text=True, check=True)
                require(int(used.stdout.strip()) < 256, 'Device became occupied')
            except (BlockingIOError, GuardError):
                for h in held: h.close()
                continue
            for h in held: stack.enter_context(h)
            devices.append(device)
        require(devices, 'No idle permitted leased GPU')
        processes = []
        try:
            for shard, device in enumerate(devices):
                p = root / 'logs' / f'causal.gpu{device}.log'; p.parent.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context(p.open('a'))
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TOKENIZERS_PARALLELISM='false',
                           OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
                cmd = [sys.executable, '-m', 'lazymode.conditional_utility.cli', 'worker', '--config', str(config_path),
                       '--shard', str(shard), '--shards', str(len(devices))]
                processes.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
            write(root / 'runtime/launch.json', {'devices': devices, 'pids': [p.pid for p in processes],
                  'controller_pid': os.getpid(), 'started_unix': time.time(), 'scheduled_generations': c['budget']['subject_generation_call_ceiling']})
            last_size_check = 0
            while any(p.poll() is None for p in processes):
                require(all(p.poll() in [None, 0] for p in processes), 'Worker failed')
                require(Budget(root, c['budget']).summary()['elapsed_hours'] < c['budget']['subject_walltime_hours'], 'Time exhausted')
                if time.monotonic() - last_size_check > 30:
                    require(sum(p.stat().st_size for p in root.rglob('*') if p.is_file()) < c['budget']['output_gib_ceiling']*1024**3, 'Disk budget exhausted')
                    last_size_check = time.monotonic()
                time.sleep(2)
            require(all(p.returncode == 0 for p in processes), 'Worker failed')
        except BaseException as exc:
            write(root / 'runtime/failure.json', {'type': type(exc).__name__, 'reason': str(exc), 'time': time.time()})
            raise
        finally:
            for p in processes:
                if p.poll() is None: p.terminate()
            for p in processes:
                try: p.wait(timeout=10)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
    from .analysis import guard
    from .measurement import packet
    verification = guard(config_path)
    audit = packet(config_path)
    result = {'status': 'GENERATION_COMPLETE_AWAITING_LITERAL_AUDIT', 'verification': verification,
              'audit': audit, 'finished_unix': time.time()}
    immutable(root / 'runtime/completion.json', result)
    return result
