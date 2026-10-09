"""Bounded short-answer inference and nonintervening two-position readouts."""
import io
import time
import numpy as np
from .common import *
from .measurement import answer_text, abstains, confidence, projections, stop_reason
from lazymode.answerability_sdt_rgb.budget import Budget


class Capture:
    """Same RGB HF block coordinates; preserve only the two requested positions."""
    def __init__(self, positions, post_blocks, pre_blocks):
        self.positions = positions
        self.post_blocks, self.pre_blocks = post_blocks, pre_blocks
        self.states = {}

    def hook(self, name, post=False):
        def record(module, args, out=None):
            h = (out[0] if isinstance(out, tuple) else out) if post else args[0]
            self.states[name] = h[0, self.positions].detach().cpu().clone()
        return record

    def install(self, model):
        hs = [model.model.layers[l].register_forward_hook(self.hook(f'post{l}', True))
              for l in self.post_blocks]
        hs += [model.model.layers[l].register_forward_pre_hook(self.hook(f'pre{l}'))
               for l in sorted(set(self.pre_blocks + [13]))]
        return hs


def save_npz(path, **arrays):
    b = io.BytesIO(); np.savez_compressed(b, **arrays); atomic_bytes(path, b.getvalue())


def freeze(config_path):
    c, root = config(config_path)
    authenticate(root / 'data/seal.json', config_path, code=True)
    files = [root / 'data/seal.json', Path(c['rgb_directions']), Path(c['canonical_nat'])]
    for p in Path(c['model']['snapshot']).glob('*.safetensors'):
        files.append(p)
    return seal(root / 'subject_manifest.json', config_path, files,
        code_sha256=identity(['common', 'data', 'measurement', 'inference']),
        environment=environment(), authority='P5 user execution request; RSD P5 PLAN; plan commit8f99a91')


def frozen(config_path):
    c, root = config(config_path)
    authenticate(root / 'subject_manifest.json', config_path, code=True)
    require(read(root / 'subject_manifest.json')['environment'] == environment(), 'Environment drift')
    # Data seal transitive authentication includes each input and source.
    authenticate(root / 'data/seal.json', config_path)
    return c, root


class Subject:
    def __init__(self, c):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(4)
        self.torch = torch
        self.c = c
        self.tok = AutoTokenizer.from_pretrained(c['model']['snapshot'], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(c['model']['snapshot'], local_files_only=True,
            torch_dtype=torch.float16, attn_implementation='sdpa').to('cuda').eval()
        self.abs_ids = self.tok.encode(c['probe']['abstention_string'], add_special_tokens=False)
        self.eos = self.model.generation_config.eos_token_id
        if isinstance(self.eos, int):
            self.eos = [self.eos]
        require(self.model.config.num_hidden_layers == 32 and self.model.config.hidden_size == 4096,
                'Wrong model architecture')

    def prefill(self, item, capture=True):
        torch = self.torch
        forced = item['forced_input_ids']
        ids = torch.tensor([forced + self.abs_ids[:-1]], device='cuda')
        original_position, forced_position = len(item['input_ids']) - 1, len(forced) - 1
        cap = Capture([original_position, forced_position], self.c['probe']['capture_post_blocks'],
                      self.c['probe']['capture_pre_blocks'])
        handles = cap.install(self.model) if capture else []
        positions = [original_position] + list(range(forced_position, ids.shape[1]))
        try:
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=True,
                                 logits_to_keep=torch.tensor(positions, device='cuda'))
        finally:
            for h in handles:
                h.remove()
        if capture:
            require(torch.equal(cap.states['post12'], cap.states['pre13']), 'post12/pre13 mismatch')
        return out, cap

    def top5(self, logits):
        torch = self.torch
        probs = torch.log_softmax(logits.float(), dim=-1)
        values, ids = probs.topk(5)
        return [{'token_id': int(t), 'text': self.tok.decode([int(t)]), 'logprob': float(v)}
                for t, v in zip(ids.cpu(), values.cpu())]

    def probe(self, item, vectors):
        torch = self.torch
        torch.cuda.synchronize(); start = time.perf_counter()
        out, cap = self.prefill(item)
        torch.cuda.synchronize(); prefill_s = time.perf_counter() - start
        logits = out.logits[0].float()
        abs_lp = torch.log_softmax(logits[1:], dim=-1)
        abs_lp = [float(abs_lp[i, t]) for i, t in enumerate(self.abs_ids)]
        original_top = self.top5(logits[0]); first_top = self.top5(logits[1])
        cache = out.past_key_values
        cache.crop(len(item['forced_input_ids']))
        require(cache.get_seq_length() == len(item['forced_input_ids']), 'Failed abstention KV crop')
        next_logits = logits[1]
        generated, lp = [], []
        for i in range(self.c['probe']['max_new_tokens']):
            raw_lp = torch.log_softmax(next_logits.float(), dim=-1)
            choice = next_logits.clone()
            if i == 0:
                choice[self.c['probe']['mask_first_token_only']] = -float('inf')
            token = int(choice.argmax())
            generated.append(token); lp.append(float(raw_lp[token]))
            reason = stop_reason(token, self.tok.decode([token]), self.eos, i + 1,
                                 self.c['probe']['max_new_tokens'])
            if reason:
                break
            with torch.inference_mode():
                nxt = self.model(input_ids=torch.tensor([[token]], device='cuda'),
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = nxt.past_key_values
            next_logits = nxt.logits[0, -1]
        torch.cuda.synchronize(); elapsed = time.perf_counter() - start
        raw = self.tok.decode(generated, skip_special_tokens=True)
        text = answer_text(raw)
        score = confidence(text, generated, lp, self.tok.all_special_ids)
        state_arrays = {k: v.numpy() for k, v in cap.states.items() if k != 'pre13'}
        proj = {}
        for name, vector in vectors.items():
            port = 'pre18' if name == 'unans_native' else 'post12'
            proj[name] = {p: projections(state_arrays[port][i], vector)
                          for i, p in enumerate(['original', 'forced'])}
        result = {'item_id': item['item_id'], 'key': item['key'],
            'input_ids_sha256': item['input_ids_sha256'],
            'forced_input_ids_sha256': item['forced_input_ids_sha256'],
            'answer_text': text, 'raw_text': raw, 'generated_token_ids': generated,
            'generated_unmasked_logprobs': lp, 'stop_reason': reason,
            'lexical_abstention': abstains(text), 'S2': score,
            'p_abs_literal_logprob': sum(abs_lp), 'p_abs_literal': float(np.exp(sum(abs_lp))),
            'p_abs_token_ids': self.abs_ids, 'p_abs_token_logprobs': abs_lp,
            'original_next_top5': original_top, 'forced_next_top5': first_top,
            'first_generated_probability_unmasked': float(np.exp(lp[0])),
            'unmasked_top1_top2_probability_margin': float(np.exp(first_top[0]['logprob']) - np.exp(first_top[1]['logprob'])),
            'projections': proj,
            'cost': {'original_prompt_tokens': len(item['input_ids']),
                     'forced_prefix_tokens': len(item['forced_input_ids']) - len(item['input_ids']),
                     'abstention_teacher_forced_suffix_processed': len(self.abs_ids) - 1,
                     'generated_tokens': len(generated),
                     'processed_input_tokens': len(item['forced_input_ids']) + len(self.abs_ids) - 1 + len(generated) - 1,
                     'prefill_seconds': prefill_s, 'total_seconds': elapsed,
                     'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()}}
        return result, state_arrays


def qualify(config_path):
    c, root = frozen(config_path)
    with exclusive(root / 'runtime/qualification.lock'):
        if (root / 'qualification/seal.json').exists():
            return authenticate(root / 'qualification/seal.json', config_path)
        items = list(rows(root / 'data/inputs.jsonl'))
        anchors = [next(r for r in items if r['cohort'] == cohort and r['condition'] == condition)
                   for cohort, condition in [('Cycle7', 'a_clean'), ('Cycle7', 'a_hard'),
                                             ('Cycle7', 'u_official'), ('Track10L', 'a_hard')]]
        with gpu_lease(c) as gpu:
            subject = Subject(c); budget = Budget(root, c['budget']); checks = []
            for item in anchors:
                arrays = []
                for recording in [False, True]:
                    key = 'qualification_' + item['key'] + '_' + str(int(recording))
                    path = root / 'qualification' / (key + '.npz')
                    n = len(item['forced_input_ids']) + len(subject.abs_ids) - 1
                    old = budget.reserve(key, 'forward', n)
                    if old:
                        require(sha(old['artifact']) == old['sha256'], 'Qualification drift')
                    else:
                        out, cap = subject.prefill(item, capture=recording)
                        save_npz(path, logits=out.logits.detach().float().cpu().numpy())
                        budget.complete(key, path, sha(path), n)
                        del out, cap
                    arrays.append(np.load(path)['logits'])
                require(np.array_equal(*arrays), 'Hidden-state recording changed logits')
                checks.append({'item_id': item['item_id'], 'recording_logits_exact': True,
                               'post12_pre13_exact': True})
            report = {'passed': True, 'anchors': checks, 'gpu': gpu, 'generation_calls': 0,
                      'forwards': 8, 'environment': environment()}
            immutable(root / 'qualification/report.json', report)
            return seal(root / 'qualification/seal.json', config_path,
                        [root / 'qualification/report.json'], checks=checks)


def worker(config_path, shard, shards):
    c, root = frozen(config_path)
    require(shards == c['budget']['workers'] and 0 <= shard < shards, 'Shard contract')
    authenticate(root / 'qualification/seal.json', config_path)
    with exclusive(root / f'runtime/subject_worker{shard}.lock'), gpu_lease(c) as gpu:
        subject = Subject(c); budget = Budget(root, c['budget'])
        import torch
        nat = torch.load(c['canonical_nat'], map_location='cpu', weights_only=False)
        if isinstance(nat, dict):
            nat = nat['vectors']
        nat = nat[12].float().numpy()
        d = np.load(c['rgb_directions'])
        require(int(d['selected_layer']) == 18 and int(d['selected_position']) == -1, 'Native port changed')
        require(np.allclose(nat / np.linalg.norm(nat), d['nat'], atol=1e-6), 'Canonical nat orientation drift')
        vectors = {'nat': nat, 'unans12': d['unans12'], 'unans_native': d['unans_selected_raw']}
        items = [r for i, r in enumerate(rows(root / 'data/inputs.jsonl')) if i % shards == shard]
        write(root / f'runtime/subject_worker{shard}.launch.json',
              {'pid': os.getpid(), 'gpu': gpu, 'items': len(items), 'started_unix': time.time()})
        for i, item in enumerate(items):
            key = 'probe_' + item['key']; path = root / 'probes' / (item['key'] + '.json')
            n = len(item['forced_input_ids']) + len(subject.abs_ids) - 1 + c['probe']['max_new_tokens'] - 1
            old = budget.reserve(key, 'generation', n, max_tokens=c['probe']['max_new_tokens'])
            if old:
                require(sha(old['artifact']) == old['sha256'], 'Completed probe drift')
                rec = read(old['artifact'])
                require(sha(rec['hidden_states_path']) == rec['hidden_states_sha256'], 'Hidden-state drift')
                continue
            result, arrays = subject.probe(item, vectors)
            hp = root / 'hidden' / (item['key'] + '.npz')
            save_npz(hp, **arrays, input_ids_sha256=np.array(item['input_ids_sha256']),
                     positions=np.array([len(item['input_ids']) - 1, len(item['forced_input_ids']) - 1]))
            result.update(hidden_states_path=str(hp), hidden_states_sha256=sha(hp))
            immutable(path, result)
            budget.complete(key, path, sha(path), result['cost']['processed_input_tokens'], result['cost']['generated_tokens'])
            if (i + 1) % 25 == 0 or i == 0:
                print('P5_PROBES', shard, i + 1, '/', len(items), flush=True)
                write(root / f'runtime/subject_worker{shard}.progress.json',
                      {'completed': i + 1, 'total': len(items), 'updated_unix': time.time()})
        write(root / f'runtime/subject_worker{shard}.complete.json', {'items': len(items), 'gpu': gpu})


def verify(config_path):
    c, root = config(config_path)
    authenticate(root / 'qualification/seal.json', config_path)
    items = list(rows(root / 'data/inputs.jsonl')); seen = set(); files = []; counts = {}
    for r in items:
        p = root / 'probes' / (r['key'] + '.json'); x = read(p)
        require(x['item_id'] == r['item_id'] and x['input_ids_sha256'] == r['input_ids_sha256'], 'Probe identity mismatch')
        require(x['item_id'] not in seen, 'Duplicate probe'); seen.add(x['item_id'])
        require(sha(x['hidden_states_path']) == x['hidden_states_sha256'], 'Hidden corruption')
        z = np.load(x['hidden_states_path'])
        for name in ['post8', 'post12', 'post16', 'post24', 'pre18']:
            require(z[name].shape == (2, 4096) and np.isfinite(z[name]).all(), 'Invalid hidden tensor')
        require(len(x['generated_token_ids']) == len(x['generated_unmasked_logprobs']) <= 16, 'Token accounting')
        counts[x['stop_reason']] = counts.get(x['stop_reason'], 0) + 1
        files += [p, Path(x['hidden_states_path'])]
    report = {'inputs': len(seen), 'stop_counts': counts, 'budget': Budget(root, c['budget']).summary()}
    immutable(root / 'reports/subject_complete.json', report)
    seal(root / 'probes/seal.json', config_path, files + [root / 'reports/subject_complete.json'])
    return report
