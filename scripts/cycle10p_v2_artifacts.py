"""Explicit UTF-8 artifact I/O for v2; never silently repair metadata values."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


def loads(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate JSON key: ' + key)
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError('non-finite JSON value: ' + value)

    value = json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)
    if not isinstance(value, dict):
        raise ValueError('artifact must be a JSON object')
    # Escaped lone surrogates can pass json.loads but cannot be safely written or
    # hashed as UTF-8. Reject them at the boundary with a useful reading error.
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return value


def read(path):
    path = Path(path)
    try:
        return loads(path.read_bytes().decode('utf-8-sig'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'{path}: invalid UTF-8 JSON: {exc}') from exc


def _line(raw, path, number):
    try:
        return loads(raw.decode('utf-8-sig' if number == 1 else 'utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'{path}:{number}: invalid UTF-8 JSONL: {exc}') from exc


def rows(path):
    with Path(path).open('rb') as handle:
        for number, raw in enumerate(handle, 1):
            if raw.strip():
                yield _line(raw, path, number)


def atomic(path, value):
    path = Path(path)
    payload = (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + '\n').encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('wb', dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def immutable(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError(f'frozen JSON differs: {path}')
    else:
        atomic(path, value)


def _incomplete_json(text, error):
    """Recognize EOF prefixes, not arbitrary JSON syntax errors without a newline."""
    if error.pos == len(text):
        return error.msg in {'Expecting value', "Expecting ',' delimiter",
                             "Expecting ':' delimiter", 'Expecting property name enclosed in double quotes'}
    rest = text[error.pos:]
    if error.msg == 'Expecting value':
        return any(word.startswith(rest) for word in ('true', 'false', 'null', '-'))
    if error.msg == 'Unterminated string starting at':
        # A final backslash needs its escaped character before the closing quote.
        for suffix in ('"', '\\"'):
            try:
                json.loads(rest + suffix)
                return True
            except ValueError:
                pass
    if error.msg.startswith('Invalid \\uXXXX escape'):
        return re.fullmatch(r'u[0-9a-fA-F]{0,4}', rest) is not None
    if error.msg == "Expecting ',' delimiter":
        # raw_decode consumes the complete numeric prefix before an unfinished
        # fraction/exponent. Require a preceding number, not e.g. '"text"e'.
        return (re.search(r'(?:^|[\s:\[,])-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$', text[:error.pos]) is not None
                and re.fullmatch(r'\.|[eE][+-]?', rest) is not None)
    return False


def durable_rows(path):
    """Recover a trailing interrupted write; preserve complete unterminated JSON.

    Call only with the worker lock held. Complete malformed lines are errors.
    The read-only result loader uses rows(), never this mutating recovery helper.
    """
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    if not raw or raw.endswith(b'\n'):
        return list(rows(path))
    boundary = raw.rfind(b'\n') + 1
    prefix, tail = raw[:boundary], raw[boundary:]
    # Check all complete records before performing any filesystem mutation.
    result = [_line(line, path, number) for number, line in enumerate(prefix.splitlines(), 1) if line.strip()]
    complete = False
    try:
        tail_text = tail.decode('utf-8-sig' if not prefix else 'utf-8')
        if tail_text.strip():
            if not tail_text.lstrip().startswith('{'):
                raise ValueError(f'{path}: unterminated artifact must start with a JSON object')
            record = loads(tail_text)
            complete = True
    except json.JSONDecodeError as exc:
        if not _incomplete_json(tail_text, exc):
            raise ValueError(f'{path}: corrupt unterminated JSON record: {exc}') from exc
    except UnicodeDecodeError as exc:
        # Only an unfinished final UTF-8 scalar inside an open JSON string can
        # be an interrupted write. Invalid bytes elsewhere are corruption.
        interrupted = False
        if exc.reason == 'unexpected end of data' and exc.end == len(tail):
            prefix_text = tail[:exc.start].decode('utf-8-sig' if not prefix else 'utf-8')
            try:
                json.loads(prefix_text)
            except json.JSONDecodeError as json_exc:
                interrupted = (prefix_text.lstrip().startswith('{') and json_exc.msg == 'Unterminated string starting at'
                               and _incomplete_json(prefix_text, json_exc))
        if not interrupted:
            raise ValueError(f'{path}: corrupt UTF-8 in unterminated record: {exc}') from exc
    # Duplicate keys, nonfinite numbers and invalid Unicode scalars deliberately
    # propagate: those are malformed metadata, not an interrupted JSON prefix.
    archive = path.with_name(path.name + '.interrupted.' + hashlib.sha256(raw).hexdigest()[:12])
    if not archive.exists():
        with archive.open('xb') as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    with path.open('r+b') as handle:
        if complete:
            handle.seek(0, os.SEEK_END)
            handle.write(b'\n')
        else:
            handle.truncate(boundary)
        handle.flush()
        os.fsync(handle.fileno())
    return result + ([record] if complete else [])


def source_metadata(c):
    """Join calibration packets, private metadata and both complete shard sets."""
    from collections import Counter, defaultdict
    from scripts import cycle10p_common as v1
    from scripts import cycle10p_process_v2 as contract
    root = Path(c['source_packet_root']) / 'data'
    packets = v1.unique(rows(root / 'calibration_packets.jsonl'), 'blind_id')
    all_keys = v1.unique(rows(root / 'private_key.jsonl'), 'blind_id')
    keys = {bid: item for bid, item in all_keys.items() if item['phase'] == 'calibration'}
    v1.require(set(keys) == set(packets), 'calibration/private metadata coverage')
    groups, arms = Counter(), defaultdict(set)
    for bid, packet in packets.items():
        key = keys[bid]
        v1.require(key['packet_sha256'] == v1.digest(packet), 'private metadata packet hash')
        v1.require(set(packet) == {'blind_id', 'task', 'payload'}, 'blinded packet keys')
        kind, payload = key['kind'], packet['payload']
        groups[kind] += 1
        if packet['task'] == 'process':
            v1.require(set(payload) == {'question', 'context', 'response', 'subgoals'}, 'process payload keys')
            for step in contract.slots(packet).values():
                v1.require(set(step) == {'id', 'question', 'answer', 'parents'}, 'subgoal metadata keys')
        else:
            v1.require(packet['task'] == 'benchmark' and kind == 'benchmark', 'benchmark task mismatch')
            v1.require(set(payload) == {'question', 'context', 'previous_steps', 'target_step'}, 'benchmark payload keys')
        if kind == 'original':
            v1.require(packet['task'] == 'process' and key['arm'] in v1.ARMS, 'original metadata type')
            v1.require(key['arm'] not in arms[key['qid']], 'duplicate question/arm metadata')
            arms[key['qid']].add(key['arm'])
            v1.require(type(key['output_tokens']) is int and 0 < key['output_tokens'] <= 256, 'original token metadata')
            v1.require(key['output_sha256'] == hashlib.sha256(payload['response'].encode('utf-8')).hexdigest(), 'response metadata hash')
            # Calibration is unweighted. Do not confuse its explicit null values
            # with missing metadata or force them through float(None).
            v1.require(key['weight'] is None and key['inclusion_probability'] is None, 'calibration weights must be null')
        elif kind == 'benchmark':
            v1.require(type(key['faithful']) is bool and key['dataset'] in {'musique', 'wiki2multihop'}, 'benchmark metadata types')
        else:
            v1.require(kind in c['sample']['invariance_variants'], 'unknown calibration kind')
            base = key['base_blind_id']
            v1.require(base in keys and keys[base]['kind'] == 'original', 'variant base metadata')
            original = packets[base]['payload']
            response = ('Here is my response.\n\n' + original['response'] if kind == 'neutral_prefix'
                        else original['response'] + '\n\n' + original['response'])
            v1.require(payload == {**original, 'response': response}, 'variant content mismatch')
    v1.require(all(a == set(v1.ARMS) for a in arms.values()), 'three-arm metadata coverage')
    manifest = read(root / 'sampling_manifest.json')
    v1.require(len(packets) == manifest['calibration_packets'] and len(arms) == manifest['calibration_qids'], 'sampling metadata counts')
    shards = {}
    for role in ('primary', 'secondary'):
        seen = set()
        for shard in range(len(c['runtime'][role + '_groups'])):
            path = root / f'calibration_{role}_{shard}.jsonl'
            current = v1.unique(rows(path), 'blind_id')
            v1.require(not seen & set(current), 'duplicate shard metadata')
            v1.require(all(bid in packets and packet == packets[bid] for bid, packet in current.items()), 'shard packet mismatch')
            seen.update(current)
            shards[role, shard] = current
        v1.require(seen == set(packets), 'incomplete role shard coverage')
    inventory = {'packets': len(packets), 'questions': len(arms), 'kinds': dict(groups),
                 'unicode_packets': sum(any(ord(ch) > 127 for ch in json.dumps(p, ensure_ascii=False)) for p in packets.values()),
                 'calibration_weights': 'explicit null, preserved',
                 'shard_counts': {f'{r}_{s}': len(p) for (r, s), p in shards.items()},
                 'metadata_hashes': {p.name: v1.sha(p) for p in [root / 'calibration_packets.jsonl', root / 'private_key.jsonl', root / 'sampling_manifest.json']}}
    return packets, keys, shards, inventory
