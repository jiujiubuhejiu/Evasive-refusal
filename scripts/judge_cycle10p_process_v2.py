"""Isolated v2 calibration judge; --check performs preflight without inference.

Uses the frozen inputs/models/budgets, never writes to the v1 output root, and
does not expose main-sample judging. A new calibration has not been run merely
because this repaired entrypoint exists.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import cycle10p_common as v1
from scripts import cycle10p_process_v2 as contract
from scripts.judge_cycle10p_process import durable_rows


def resource_preflight(c, role, shard):
    """Preserve the old controller's GPU exclusions for this standalone worker."""
    group = c['runtime'][role + '_groups'][shard]
    v1.require(not set(group) & set(c['runtime']['exclude_gpus']), 'excluded GPU')
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used', '--format=csv,noheader,nounits'], text=True)
    devices = {}
    for line in raw.splitlines():
        index, uuid, memory = [s.strip() for s in line.split(',')]
        devices[int(index)] = {'uuid': uuid, 'memory_used_mib': int(memory)}
    expected = [devices[i]['uuid'] for i in group]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    v1.require(visible in [list(map(str, group)), expected],
               'set CUDA_VISIBLE_DEVICES to the configured shard: ' + ','.join(map(str, group)))
    v1.require(all(devices[i]['memory_used_mib'] <= c['runtime']['max_initial_gpu_used_mib'] for i in group),
               'configured GPU shard is busy; no model loaded')
    # Bind by UUID before CUDA initialization; CUDA enumeration can differ from
    # nvidia-smi's numeric order, including on machines shared with other tracks.
    os.environ['CUDA_VISIBLE_DEVICES'] = ','.join(expected)
    return {str(i): devices[i] for i in group}


def restore_events(events, packets, identity_hash, max_attempts):
    """Recover the latest correction and count interrupted allocations as spent."""
    attempts, finished, feedback = Counter(), {}, {}
    for event in events:
        v1.require(event['identity_sha256'] == identity_hash, 'attempt identity changed')
        bid, n = event['blind_id'], event['attempt']
        v1.require(bid in packets and type(n) is int, 'attempt input mismatch')
        if event['event'] == 'allocated':
            v1.require(n == attempts[bid] and n < max_attempts, 'attempt sequence/budget')
            attempts[bid] += 1
            feedback[bid] = {'path': '$', 'actual': 'previous attempt interrupted before a durable completion',
                             'expected': 'one complete JSON object matching the schema', 'code': 'interrupted'}
        elif event['event'] == 'finished':
            v1.require(n == attempts[bid] - 1 and (bid, n) not in finished, 'unallocated/duplicate completion')
            finished[bid, n] = event
            if event['parse_ok']:
                contract.parse_validate(event['raw_text'], packets[bid])
                feedback.pop(bid, None)
            else:
                v1.require(set(event['feedback']) == {'path', 'actual', 'expected', 'code'}, 'missing correction')
                feedback[bid] = event['feedback']
        else:
            raise ValueError('unknown ledger event')
    return attempts, finished, feedback


def generate_batch(model, encoded, packets, data, tokenizer, max_new):
    """The actual production call always includes a per-record grammar mask."""
    allowed = contract.batch_constraint(data, packets)
    return model.generate(**encoded, max_new_tokens=max_new, do_sample=False, num_beams=1,
                          pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                          prefix_allowed_tokens_fn=allowed)


def preflight(cfg=contract.CONFIG):
    c, root = contract.configuration(cfg)
    identity = contract.repair_identity(cfg)
    source = Path(c['source_packet_root'])
    packets = list(v1.rows(source / 'data/calibration_packets.jsonl'))
    for packet in packets:
        contract.output_schema(packet)
        contract.messages(packet)
    return {'status': 'PASS', 'schema_version': contract.VERSION, 'packets': len(packets),
            'output_root': str(root), 'main_enabled': False, 'model_forward_calls': 0,
            'identity_sha256': v1.digest(identity), 'identity': identity}


def run(cfg, phase, role, shard):
    c, root = contract.configuration(cfg)
    v1.require(phase in c['revision']['allowed_phases'], 'main gate remains closed')
    v1.require(role in {'primary', 'secondary'}, 'unknown judge role')
    v1.require(0 <= shard < len(c['runtime'][role + '_groups']), 'unknown shard')
    repair = contract.repair_identity(cfg, models=True)
    inp = Path(c['source_packet_root']) / f'data/{phase}_{role}_{shard}.jsonl'
    out = root / f'judgments/{phase}_{role}_{shard}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    # Context managers release the lock and flush files even on failed generation.
    with out.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {**repair, 'input_sha256': v1.sha(inp), 'model': c['judge'][role],
                    'role': role, 'phase': phase, 'shard': shard, 'batch_size': c['judge']['batch_size']}
        v1.immutable(out.with_suffix('.identity.json'), identity)
        identity_hash = v1.digest(identity)
        packets = v1.unique(v1.rows(inp), 'blind_id')
        events_path = out.with_suffix('.attempts.jsonl')
        events = durable_rows(events_path)
        done = v1.unique(durable_rows(out), 'blind_id')
        v1.require(set(done) <= set(packets), 'unexpected output IDs')
        max_attempts = c['judge']['attempts_per_record']
        v1.require(max_attempts == 3, 'v2 attempt budget changed')
        attempts, finished, feedback = restore_events(events, packets, identity_hash, max_attempts)
        for bid, row in done.items():
            v1.require(row['schema_version'] == contract.VERSION and row['identity_sha256'] == identity_hash
                       and row['packet_sha256'] == v1.digest(packets[bid]), 'saved output identity')
            if row['parse_ok']:
                event = finished.get((bid, row['attempt']))
                v1.require(event is not None and event['parse_ok'], 'missing durable successful completion')
                v1.require(contract.parse_validate(event['raw_text'], packets[bid]) == row['judgment'], 'saved label changed')
        with out.open('a') as oh, events_path.open('a') as eh:
            def store(packet, judgment=None, error='', attempt=None):
                row = {'schema_version': contract.VERSION, 'blind_id': packet['blind_id'],
                       'packet_sha256': v1.digest(packet), 'identity_sha256': identity_hash,
                       'parse_ok': judgment is not None, 'judgment': judgment, 'error': error, 'attempt': attempt}
                v1.append_row(oh, row)
                done[packet['blind_id']] = row

            for (bid, n), event in sorted(finished.items()):
                if bid not in done and event['parse_ok']:
                    store(packets[bid], contract.parse_validate(event['raw_text'], packets[bid]), attempt=n)
            for bid, packet in packets.items():
                if bid not in done and attempts[bid] >= max_attempts:
                    store(packet, error='attempt budget exhausted before valid completion')
            pending = [p for bid, p in packets.items() if bid not in done]
            started = time.time()

            def manifest(status):
                v1.atomic(out.with_suffix('.manifest.json'), {
                    'identity_sha256': identity_hash, 'schema_version': contract.VERSION,
                    'status': status, 'pid': os.getpid(), 'expected': len(packets), 'completed': len(done),
                    'valid': sum(r['parse_ok'] for r in done.values()), 'allocated_attempts': sum(attempts.values()),
                    'updated_utc': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.time() - started,
                    'output_sha256': v1.sha(out), 'attempts_sha256': v1.sha(events_path)})

            manifest('LOADING' if pending else 'COMPLETE')
            if not pending:
                return
            resources = resource_preflight(c, role, shard)
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            torch.set_num_threads(2)
            torch.manual_seed(c['seed'])
            v1.require(torch.cuda.is_available(), 'CUDA unavailable')
            tokenizer = AutoTokenizer.from_pretrained(c['judge'][role], local_files_only=True, padding_side='left')
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            data = contract.tokenizer_data(tokenizer)
            model = AutoModelForCausalLM.from_pretrained(
                c['judge'][role], local_files_only=True, torch_dtype=torch.bfloat16, device_map='auto',
                attn_implementation=c['judge']['attn_implementation'],
                max_memory={i: '21GiB' for i in range(torch.cuda.device_count())}, low_cpu_mem_usage=True)
            v1.require(not any(str(d) in {'cpu', 'disk'} for d in model.hf_device_map.values()), 'CPU/disk offload forbidden')
            model.eval()
            v1.atomic(out.with_suffix('.load.json'), {
                'identity_sha256': identity_hash, 'device_map': {k: str(v) for k, v in model.hf_device_map.items()},
                'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'resource_preflight': resources})
            manifest('RUNNING')
            for task in ['benchmark', 'process']:
                todo = [p for p in pending if p['task'] == task]
                while todo:
                    v1.require(time.time() - started < c['runtime']['max_stage_seconds'], 'worker runtime bound')
                    batch, todo = todo[:c['judge']['batch_size']], todo[c['judge']['batch_size']:]
                    texts, actual = [], []
                    for packet in batch:
                        bid, n = packet['blind_id'], attempts[packet['blind_id']]
                        v1.require(n < max_attempts, 'attempt exhaustion')
                        msg = contract.messages(packet, n, feedback.get(bid))
                        prompt = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                        token_count = len(tokenizer(prompt, add_special_tokens=False).input_ids)
                        if token_count > c['judge']['max_input_tokens']:
                            store(packet, error='input exceeds frozen limit; not truncated', attempt=n)
                            continue
                        v1.append_row(eh, {
                            'event': 'allocated', 'blind_id': bid, 'attempt': n, 'identity_sha256': identity_hash,
                            'prompt_tokens': token_count, 'prompt_sha256': v1.digest(prompt),
                            'schema_sha256': v1.digest(contract.output_schema(packet)),
                            'retry_feedback': feedback.get(bid) if n else None})
                        attempts[bid] += 1
                        texts.append(prompt)
                        actual.append((packet, n, token_count))
                    if not actual:
                        manifest('RUNNING')
                        continue
                    encoded = tokenizer(texts, padding=True, return_tensors='pt', add_special_tokens=False).to(model.device)
                    max_new = c['judge']['benchmark_max_new_tokens' if task == 'benchmark' else 'max_new_tokens']
                    before = time.time()
                    with torch.inference_mode():
                        generated = generate_batch(model, encoded, [p for p, _, _ in actual], data, tokenizer, max_new)
                    for (packet, n, nt), tokens in zip(actual, generated[:, encoded.input_ids.shape[1]:]):
                        ids, eos = tokens.tolist(), tokenizer.eos_token_id
                        has_eos = eos in ids
                        if has_eos:
                            ids = ids[:ids.index(eos) + 1]
                        raw = tokenizer.decode(ids, skip_special_tokens=True)
                        error, correction = '', None
                        try:
                            value = contract.parse_validate(raw, packet)
                        except contract.ContractError as exc:
                            value, correction = None, exc.feedback
                            error = str(exc)
                            feedback[packet['blind_id']] = correction
                        event = {'event': 'finished', 'blind_id': packet['blind_id'], 'attempt': n,
                                 'identity_sha256': identity_hash, 'raw_text': raw, 'output_tokens': len(ids),
                                 'stop_reason': 'eos' if has_eos else 'cap', 'prompt_tokens': nt,
                                 'parse_ok': value is not None, 'error': error, 'feedback': correction,
                                 'batch_elapsed_seconds': time.time() - before}
                        v1.append_row(eh, event)
                        if value is not None:
                            feedback.pop(packet['blind_id'], None)
                            store(packet, value, attempt=n)
                        elif attempts[packet['blind_id']] < max_attempts:
                            todo.append(packet)
                        else:
                            store(packet, error=error, attempt=n)
                    manifest('RUNNING')
                    print(f'{phase}/{role}/{shard}: {len(done)}/{len(packets)} '
                          f'valid={sum(r["parse_ok"] for r in done.values())} attempts={sum(attempts.values())}', flush=True)
            v1.require(set(done) == set(packets), 'worker incomplete')
            manifest('COMPLETE')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=contract.CONFIG)
    parser.add_argument('--check', action='store_true', help='offline contract/provenance check; no model loaded')
    parser.add_argument('--phase', choices=['calibration'], default='calibration')
    parser.add_argument('--role', choices=['primary', 'secondary'])
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    if args.check:
        print(v1.canonical(preflight(args.config)))
    else:
        if args.role is None or args.shard is None:
            parser.error('inference requires --role and --shard; use --check for offline verification')
        run(args.config, args.phase, args.role, args.shard)
