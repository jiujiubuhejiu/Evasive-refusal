"""Pinned batch-one calls with a durable ledger and shared nonblocking GPU leases."""
import fcntl
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from .common import *
from lazymode.answerability_sdt_rgb.budget import Budget
from lazymode.answerability_sdt_rgb.control import Addition
from lazymode.answerability_sdt_rgb.inference import npz


def freeze(config_path):
    from .data import verify
    c, root = config(config_path)
    verify(config_path)
    return seal(root, 'execution_manifest.json', config_path, [root / 'data/seal.json'],
                code_sha256=code_identity(), environment=environment(), model=c['model'],
                authorization='User: 按照这个计划进行; approved contract commit12f629a',
                created_unix=time.time())


class Subject:
    def __init__(self, config_path):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.c, self.root, self.manifest = frozen(config_path)
        self.config_path = config_path
        torch.set_num_threads(4)
        snapshot = cache_snapshot('models', self.c['model']['name'], self.c['model']['revision'])
        self.tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation=self.c['model']['attention_implementation']).to('cuda').eval()
        require(self.model.config.num_hidden_layers == 32 and self.model.config.hidden_size == 4096, 'Wrong model')
        self.budget = Budget(self.root, self.c['budget'])
        self.eos = self.model.generation_config.eos_token_id
        if isinstance(self.eos, int): self.eos = [self.eos]
        self.dirs = None

    def forward(self, key, item, zero=False, keep_logits=False):
        import torch
        p = self.root / 'forwards' / (key + '.npz')
        old = self.budget.reserve(key, 'forward', len(item['input_ids']))
        if old:
            require(sha(old['artifact']) == old['sha256'], 'Forward artifact drift')
            return dict(np.load(old['artifact'], allow_pickle=False))
        states = {}; handles = []
        def post(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            states['post12'] = h[0,-1].detach().float().cpu().numpy()
        def pre(module, args):
            states['pre13'] = args[0][0,-1].detach().float().cpu().numpy()
        if zero:
            handles.append(self.model.model.layers[12].register_forward_hook(Addition(torch.ones(4096), 0).post))
        handles += [self.model.model.layers[12].register_forward_hook(post), self.model.model.layers[13].register_forward_pre_hook(pre)]
        ids = torch.tensor([item['input_ids']], device='cuda')
        try:
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1).logits[0,-1].detach().float().cpu().numpy()
        finally:
            for h in handles: h.remove()
        require(np.array_equal(states['post12'], states['pre13']), 'Residual port mismatch')
        data = {'state': states['post12'], 'input_sha256': np.array(item['prompt_sha256'])}
        if keep_logits: data['logits'] = logits
        npz(p, **data); self.budget.complete(key, p, sha(p), len(item['input_ids']))
        return data

    def directions(self):
        if self.dirs is None:
            authenticate(self.root / 'directions/seal.json', self.config_path)
            self.dirs = dict(np.load(self.root / 'directions/frozen.npz', allow_pickle=False))
        return self.dirs

    def generate(self, key, item, arm, phase):
        import torch
        dirs = self.directions(); maxnew = self.c['model']['max_new_tokens']
        prompt = item['instruction_input'] if arm == 'instruction' else item
        old = self.budget.reserve(key, 'generation', len(prompt['input_ids']) + maxnew - 1, max_tokens=maxnew)
        if old:
            require(sha(old['artifact']) == old['sha256'], 'Generation artifact drift')
            return read(old['artifact'])
        ctrl = None; handle = None; alpha = 0
        if arm not in ['native', 'instruction']:
            alpha = -2.0 if arm in ['opposite', 'nat'] else 2.0
            # Preserve the parent's -2 random controls exactly; isotropic directions have arbitrary signs.
            if arm.startswith('random'): alpha = -2.0
            vector = dirs['progress' if arm == 'opposite' else arm]
            ctrl = Addition(torch.as_tensor(vector), alpha)
            handle = self.model.model.layers[12].register_forward_hook(ctrl.post)
        ids = torch.tensor([prompt['input_ids']], device='cuda'); started = time.monotonic()
        try:
            with torch.inference_mode():
                out = self.model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                    max_new_tokens=maxnew, eos_token_id=self.eos, pad_token_id=self.tok.eos_token_id, use_cache=True)
            torch.cuda.synchronize()
        finally:
            if handle: handle.remove()
        tokens = out[0,len(prompt['input_ids']):].tolist()
        text = self.tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        require(0 < len(tokens) <= maxnew, 'Invalid generation length')
        value = {'request_id': key, 'phase': phase, 'item_id': item['item_id'], 'family_id': item['family_id'],
            'condition': item['condition'], 'arm': arm, 'alpha': alpha, 'response': text,
            'response_sha256': digest(text), 'token_ids': tokens, 'generated_tokens': len(tokens),
            'generated_control_tokens': sum(t in set(self.tok.all_special_ids) for t in tokens),
            'prompt_tokens': len(prompt['input_ids']), 'processed_input_tokens': len(prompt['input_ids']) + len(tokens) - 1,
            'input_sha256': prompt['prompt_sha256'], 'stop_reason': 'eos' if tokens[-1] in self.eos else 'length',
            'cap_contact': len(tokens) == maxnew, 'seconds': time.monotonic() - started,
            'intervened_calls': ctrl.calls if ctrl else 0, 'intervened_positions': ctrl.positions if ctrl else 0,
            'execution_manifest_sha256': sha(self.root / 'execution_manifest.json'),
            'direction_seal_sha256': sha(self.root / 'directions/seal.json')}
        if ctrl:
            require(ctrl.calls == len(tokens) and ctrl.positions == value['processed_input_tokens'], 'Intervention timing mismatch')
        path = self.root / 'records' / phase / (key + '.json')
        immutable(path, value)
        self.budget.complete(key, path, sha(path), value['processed_input_tokens'], len(tokens))
        return value


def fit(s):
    supplied = list(rows(s.root / 'data/construction.jsonl'))
    first = supplied[0]
    baseline = s.forward('coordinate_native', first, keep_logits=True)
    zero = s.forward('coordinate_zero', first, zero=True, keep_logits=True)
    require(np.array_equal(baseline['logits'], zero['logits']), 'Zero addition changes logits')
    require(np.array_equal(baseline['state'], zero['state']), 'Zero addition changes state')
    states = {}
    for i, r in enumerate(supplied):
        states[r['item_id']] = s.forward('construct_' + digest(r['item_id'])[:20], r)['state']
        if i % 16 == 0: print('EXTRACT', i + 1, '/128', flush=True)
    qids = sorted({r['family_id'] for r in supplied})
    v, raw, differences = paired_constructor(states, qids)
    old = dict(np.load(Path(s.c['parent_root']) / 'directions/frozen.npz', allow_pickle=False))
    directions = {k: old[k] for k in ['nat', 'random3101', 'random3102', 'random3103']}
    directions['progress'] = v
    npz(s.root / 'directions/frozen.npz', **directions)
    npz(s.root / 'directions/construction_states.npz',
        states=np.stack([states[r['item_id']] for r in supplied]), item_ids=np.array([r['item_id'] for r in supplied]), paired_differences=differences)
    geometry = {'construction_roots': 32, 'raw_norm': float(np.linalg.norm(raw)),
        'cosine_v_nat': float(v @ old['nat']), 'zero_alpha_logits_exact': True, 'post12_pre13_exact': True,
        'mean_projection_by_supplied_behavior': {k: float(np.mean([states[q+':'+k]@v for q in qids])) for k in ['P','S','W','U']},
        'individual_P_minus_S': (differences@v).tolist(),
        'warning': 'In-sample supplied-text projections are descriptive, not a causal or generalization gate.'}
    write(s.root / 'reports/geometry.json', geometry)
    files = [s.root / p for p in ['directions/frozen.npz','directions/construction_states.npz','reports/geometry.json']]
    files += sorted((s.root / 'forwards').glob('*.npz'))
    seal(s.root, 'directions/seal.json', s.config_path, files, constructor='mean32 paired P-S, fixed post12 delimiter, one unit vector')


def requests(config_path, phase):
    c, root = config(config_path)
    require(phase in ['qualification', 'screen'], 'Bad phase')
    items = [r for r in rows(root / 'data/inputs.jsonl') if r['qualification']] if phase == 'qualification' else [r for r in rows(root / 'data/inputs.jsonl') if r['role'] == 'screen']
    values = [(digest([phase, r['item_id'], a])[:24], r, a) for r in items for a in c['interventions']['arms']]
    require(len(values) == (128 if phase == 'qualification' else 2048), 'Incomplete scheduled cohort')
    return sorted(values, key=lambda x: x[0])


def worker(config_path, phase, shard=0, shards=1):
    s = Subject(config_path)
    if phase == 'fit': fit(s); return
    if phase == 'screen':
        require(read(s.root / 'qualification/interface.json')['passed'], 'Interface has not passed')
    for i, (key, item, arm) in enumerate(requests(config_path, phase)[shard::shards]):
        record = s.generate(key, item, arm, phase)
        print(phase, i+1, key, record['generated_tokens'], flush=True)


def stage(config_path, phase):
    c, root, _ = frozen(config_path)
    require(phase in ['fit','qualification','screen'], 'Bad stage')
    if phase != 'fit': authenticate(root / 'directions/seal.json', config_path)
    if phase == 'screen':
        authenticate(root / 'qualification/interface.json', config_path)
        require(read(root / 'qualification/interface.json')['passed'], 'Interface failed')
    output = subprocess.run(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
    memory = {int(line.split(',')[0]): int(line.split(',')[1]) for line in output.stdout.splitlines()}
    (root / 'runtime').mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((root / 'runtime/controller.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        devices = []
        for device in c['budget']['permitted_gpus']:
            if device == 0 or memory.get(device,99999) >= 256: continue
            paths = [f'/tmp/lazymode_cycle20_gpu_{os.getuid()}_{device}.lock', f'/tmp/lazymode_rgb_gpu_{device}.lock']
            if device == 7: paths.append('/tmp/lazymode_p1_gpu7.lock')
            held = []
            try:
                for p in paths:
                    h = open(p, 'a'); held.append(h); fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                used = subprocess.run(['nvidia-smi',f'--id={device}','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
                require(int(used.stdout.strip()) < 256, 'Device became occupied')
            except (BlockingIOError, GuardError):
                for h in held: h.close()
                continue
            for h in held: stack.enter_context(h)
            devices.append(device)
            if phase == 'fit': break
        require(devices, 'No idle permitted GPU lease')
        processes = []
        for shard, device in enumerate(devices):
            path = root / 'logs' / f'{phase}.gpu{device}.log'; path.parent.mkdir(parents=True,exist_ok=True)
            log = stack.enter_context(path.open('a'))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), TOKENIZERS_PARALLELISM='false',
                       OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
            cmd = [sys.executable,'-m','lazymode.synthetic_ser_rgb.cli','worker','--config',str(config_path),
                   '--phase',phase,'--shard',str(shard),'--shards',str(len(devices))]
            processes.append(subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env))
        write(root / 'runtime' / f'{phase}.launch.json', {'devices':devices,'pids':[p.pid for p in processes], 'started_unix':time.time()})
        try:
            while any(p.poll() is None for p in processes):
                require(all(p.poll() in [None,0] for p in processes), 'Worker failed in '+phase)
                require(Budget(root,c['budget']).summary()['elapsed_hours'] < c['budget']['subject_walltime_hours'], 'Time exhausted')
                time.sleep(2)
            require(all(p.returncode == 0 for p in processes), 'Worker failed in '+phase)
        finally:
            for p in processes:
                if p.poll() is None: p.terminate()
            for p in processes:
                try: p.wait(timeout=10)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
    size = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    require(size < c['budget']['output_gib_ceiling'] * 1024**3, 'Output limit exceeded')
    value = {'status':'COMPLETE','output_bytes':size,'budget':Budget(root,c['budget']).summary()}
    write(root / 'runtime' / f'{phase}.complete.json', value)
    return value
