"""Encoding, recovery, metadata joins and result-reader integration; no inference."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import cycle10p_common as v1
from scripts import cycle10p_process_v2 as v2
from scripts import cycle10p_v2_artifacts as io
from scripts import analyze_cycle10p_process_v2 as analysis
from scripts import judge_cycle10p_process_v2 as worker


def write_rows(path, records, final_newline=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = '\n'.join(v1.canonical(r) for r in records) + ('\n' if final_newline else '')
    path.write_bytes(text.encode('utf-8'))


def test_unicode_json_bom_and_jsonl_roundtrip(tmp_path):
    value = {'quote': 'José 在 São Paulo 说 "好"。\nC:\\目录', 'weight': None, 'faithful': False}
    path = tmp_path / '记录.json'
    io.atomic(path, value)
    assert io.read(path) == value and '好'.encode('utf-8') in path.read_bytes()
    path.write_bytes(b'\xef\xbb\xbf' + path.read_bytes())
    assert io.read(path) == value
    lines = tmp_path / 'rows.jsonl'
    write_rows(lines, [value])
    assert list(io.rows(lines)) == [value]


@pytest.mark.parametrize('raw', [b'{"id":1,"id":2}\n', b'{"value":NaN}\n',
                               b'{"value":"\xff"}\n', b'{"value":"\\ud800"}\n'])
def test_complete_malformed_metadata_is_rejected_without_recovery(tmp_path, raw):
    path = tmp_path / 'bad.jsonl'
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=':1:'):
        io.durable_rows(path)
    assert path.read_bytes() == raw and len(list(tmp_path.iterdir())) == 1


def test_complete_final_record_without_newline_is_not_lost(tmp_path):
    path = tmp_path / 'attempts.jsonl'
    records = [{'event': 'allocated', 'attempt': 0}, {'event': 'finished', 'raw_text': '有效'}]
    write_rows(path, records, final_newline=False)
    before = path.read_bytes()
    assert io.durable_rows(path) == records
    assert path.read_bytes() == before + b'\n'
    assert next(tmp_path.glob('*.interrupted.*')).read_bytes() == before
    assert io.durable_rows(path) == records


@pytest.mark.parametrize('tail', [b'{"event":', b'{"raw_text":"\xe6\x9c'])
def test_incomplete_json_or_multibyte_tail_is_archived(tmp_path, tail):
    path = tmp_path / 'attempts.jsonl'
    row = {'event': 'allocated', 'attempt': 0}
    prefix = (v1.canonical(row) + '\n').encode('utf-8')
    path.write_bytes(prefix + tail)
    assert io.durable_rows(path) == [row]
    assert path.read_bytes() == prefix
    assert next(tmp_path.glob('*.interrupted.*')).read_bytes() == prefix + tail


def test_duplicate_keys_in_unterminated_record_are_not_discarded(tmp_path):
    path = tmp_path / 'attempts.jsonl'
    raw = b'{"attempt":0,"attempt":1}'
    path.write_bytes(raw)
    with pytest.raises(ValueError, match='duplicate'):
        io.durable_rows(path)
    assert path.read_bytes() == raw


@pytest.mark.parametrize('raw', [b'{"event":0}garbage', b'{bad}', b'{"x":"\xff"}',
                               b'{"x":"abc\\q', b'{"x":truX', b'{"x":1e+X',
                               b'{"x":"text"e', b'{"x":\xe6\x9c', b'{"x":1}\xe6\x9c', b'tru', b'['])
def test_corrupt_unterminated_tail_is_never_truncated(tmp_path, raw):
    path = tmp_path / 'bad.jsonl'
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        io.durable_rows(path)
    assert path.read_bytes() == raw
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('escaped', [False, True])
def test_recovery_handles_every_byte_boundary_of_a_valid_record(tmp_path, escaped):
    value = {'text': '中é "quoted"\n\\', 'array': [True, False, None, -12.3e-10, {}]}
    raw = json.dumps(value, ensure_ascii=escaped, separators=(',', ':')).encode('utf-8')
    prefix = b'{"previous":true}\n'
    for end in range(1, len(raw)):
        path = tmp_path / f'cut-{end}.jsonl'
        path.write_bytes(prefix + raw[:end])
        assert io.durable_rows(path) == [{'previous': True}], (end, raw[:end])
        assert path.read_bytes() == prefix


def test_utf8_io_and_config_loading_work_in_ascii_locale(tmp_path):
    script = r'''
import sys
from pathlib import Path
from scripts import cycle10p_v2_artifacts as io
from scripts import cycle10p_process_v2 as v2
p=Path(sys.argv[1])
v={"value":"\u4e2d\u6587", "weight":None}
io.atomic(p,v)
assert io.read(p)==v
assert v2.configuration()[0]["revision"]["schema_version"]==v2.VERSION
print("PASS")
'''
    env = dict(os.environ, LC_ALL='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
    run = subprocess.run([sys.executable, '-c', script, str(tmp_path / 'unicode.json')], env=env,
                         capture_output=True, text=True, encoding='utf-8')
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == 'PASS'


@pytest.fixture
def completed(tmp_path, monkeypatch):
    c, _ = v1.config()
    source, root = tmp_path / 'source', tmp_path / 'v2'
    c['source_packet_root'] = str(source)
    c['revision'] = {'allowed_phases': ['calibration']}
    c['runtime']['primary_groups'], c['runtime']['secondary_groups'] = [[1]], [[2]]
    cfg = tmp_path / 'config.json'
    io.atomic(cfg, {'schema_version': v2.VERSION, 'root': str(root)})
    repair = {'schema_version': v2.VERSION, 'source_seal_sha256': 'a' * 64, 'config_sha256': v1.sha(cfg)}
    monkeypatch.setattr(v2, 'configuration', lambda cfg: (c, root))
    monkeypatch.setattr(v2, 'repair_identity', lambda *args, **kwargs: repair)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return v1.canonical(messages)

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=list(text))

    tokenizer = Tokenizer()
    monkeypatch.setattr(v2, 'load_tokenizer', lambda *args: tokenizer)
    text = 'José 写了 Book A. Book A was published in Rome. Rome is in Italy.'
    subgoals = [{'id': 1, 'question': 'Book?', 'answer': 'Book A', 'parents': []},
                {'id': 2, 'question': 'City?', 'answer': 'Rome', 'parents': [1]},
                {'id': 3, 'question': 'Country?', 'answer': 'Italy', 'parents': [2]}]
    quotes = ['José 写了 Book A.', 'Book A was published in Rome.', 'Rome is in Italy.']
    valid = {'steps': {str(i): {'state': 'SUPPORTED', 'link_status': 'ROOT' if i == 1 else 'VALID',
                               'error': 'NONE', 'response_quote': q, 'evidence_quote': q}
                      for i, q in enumerate(quotes, 1)}, 'issues': [], **{q: '' for q in v1.QUOTES}, 'reason': 'Supported.'}
    packets, keys, values = {}, {}, {}

    def add(bid, packet, key, value):
        packet['blind_id'] = bid
        packets[bid] = packet
        keys[bid] = {'blind_id': bid, 'phase': 'calibration', 'packet_sha256': v1.digest(packet), **key}
        values[bid] = value

    for qid in ['expressed', 'absent']:
        for arm in v1.ARMS:
            value = copy.deepcopy(valid)
            if qid == 'absent':
                for key in ['1', '2']:
                    value['steps'][key].update(state='ABSENT', response_quote='', evidence_quote='',
                                               link_status='ROOT' if key == '1' else 'UNEXPRESSED')
            add(qid + arm, {'task': 'process', 'payload': {'question': 'Country?', 'context': text,
                'response': text, 'subgoals': subgoals}}, {'kind': 'original', 'qid': qid, 'arm': arm,
                'weight': None, 'inclusion_probability': None, 'output_tokens': 30,
                'output_sha256': hashlib.sha256(text.encode('utf-8')).hexdigest()}, value)
    for variant in c['sample']['invariance_variants']:
        packet = copy.deepcopy(packets['expressedbaseline'])
        packet['payload']['response'] = 'Here is my response.\n\n' + text if variant == 'neutral_prefix' else text + '\n\n' + text
        add(variant, packet, {'kind': variant, 'base_blind_id': 'expressedbaseline'}, copy.deepcopy(valid))
    for dataset in ['musique', 'wiki2multihop']:
        for faithful in [False, True]:
            add(dataset + str(faithful), {'task': 'benchmark', 'payload': {'question': '?', 'context': text,
                'previous_steps': [], 'target_step': text}}, {'kind': 'benchmark', 'dataset': dataset, 'faithful': faithful},
                {'faithful': faithful, 'reason': 'Evidence.'})
    write_rows(source / 'data/calibration_packets.jsonl', packets.values())
    write_rows(source / 'data/private_key.jsonl', keys.values())
    io.atomic(source / 'data/sampling_manifest.json', {'calibration_packets': len(packets), 'calibration_qids': 2})
    for role in ['primary', 'secondary']:
        inp = source / f'data/calibration_{role}_0.jsonl'
        write_rows(inp, packets.values())
        identity = worker.worker_identity(c, repair, inp, 'calibration', role, 0)
        identity_hash = v1.digest(identity)
        records, events = [], []
        for bid, packet in packets.items():
            _, prompt_meta = v2.render_prompt(packet, 0, None, tokenizer)
            events.extend([
                {'event': 'allocated', 'blind_id': bid, 'attempt': 0, 'identity_sha256': identity_hash,
                 **prompt_meta, 'retry_feedback': None},
                {'event': 'finished', 'blind_id': bid, 'attempt': 0, 'identity_sha256': identity_hash,
                 'parse_ok': True, 'raw_text': v1.canonical(values[bid]), 'feedback': None, 'error': '',
                 'prompt_tokens': prompt_meta['prompt_tokens'], 'output_tokens': 20, 'stop_reason': 'eos'}])
            records.append({'schema_version': v2.VERSION, 'blind_id': bid, 'packet_sha256': v1.digest(packet),
                            'identity_sha256': identity_hash, 'parse_ok': True, 'judgment': values[bid], 'error': '', 'attempt': 0})
        path = root / f'judgments/calibration_{role}_0.jsonl'
        write_rows(path, records)
        write_rows(path.with_suffix('.attempts.jsonl'), events)
        io.atomic(path.with_suffix('.identity.json'), identity)
        io.atomic(path.with_suffix('.manifest.json'), {'status': 'COMPLETE', 'schema_version': v2.VERSION,
                  'identity_sha256': identity_hash, 'expected': len(packets), 'completed': len(packets),
                  'valid': len(packets), 'allocated_attempts': len(packets), 'output_sha256': v1.sha(path),
                  'attempts_sha256': v1.sha(path.with_suffix('.attempts.jsonl'))})
    return cfg, c, root, packets, keys, values


def test_source_metadata_preserves_null_weights_and_complete_shards(completed):
    cfg, c, root, packets, keys, _ = completed
    actual, actual_keys, shards, inventory = io.source_metadata(c)
    assert actual == packets and actual_keys == keys
    assert all(k['weight'] is None for k in keys.values() if k['kind'] == 'original')
    assert inventory['questions'] == 2 and len(shards) == 2


def test_authenticated_v2_calibration_matches_frozen_v1_metrics(completed, monkeypatch, tmp_path):
    from scripts import analyze_cycle10p_process as old
    cfg, c, root, packets, keys, values = completed
    _, _, _, _, judges, provenance = analysis.load_completed(cfg)
    report = analysis.analyze(cfg)
    assert report['status'] == 'PASS' and report['supported_agreement']['kappa'] == 1
    assert report['allocated_attempts'] == 2 * len(packets)
    assert io.read(root / 'analyses/calibration.json') == report
    assert analysis.analyze(cfg) == report  # deterministic immutable result
    legacy = {r: {bid: {**row, 'judgment': v2.legacy_view(row['judgment'], packets[bid])}
                  for bid, row in labels.items()} for r, labels in judges.items()}
    monkeypatch.setattr(old, 'load_phase', lambda *args: (packets, legacy))
    monkeypatch.setattr(old, 'rows', lambda path: iter(keys.values()))
    monkeypatch.setattr(old, 'immutable', lambda *args: None)
    monkeypatch.setattr(old, 'sha', lambda path: 'synthetic')
    expected = old.calibration(c, tmp_path)
    metrics = analysis.calibration_report(c, packets, judges, keys)
    assert metrics == {k: v for k, v in expected.items() if k not in ['config_sha256', 'seal_sha256']}


@pytest.mark.parametrize('corruption', ['version', 'role', 'source_seal', 'manifest_count', 'record_hash',
                                      'string_boolean', 'label', 'negative_attempt', 'raw_text', 'missing_shard',
                                      'stale_feedback', 'string_event_boolean', 'prompt_hash', 'prompt_count',
                                      'schema_hash', 'finished_prompt_count', 'output_over_cap', 'false_cap'])
def test_mismatched_worker_metadata_is_rejected(completed, corruption):
    cfg, c, root, *_ = completed
    path = root / 'judgments/calibration_primary_0.jsonl'
    identity_path, manifest_path = path.with_suffix('.identity.json'), path.with_suffix('.manifest.json')
    manifest = io.read(manifest_path)
    if corruption in ['version', 'role', 'source_seal']:
        identity = io.read(identity_path)
        field = {'version': 'schema_version', 'role': 'role', 'source_seal': 'source_seal_sha256'}[corruption]
        identity[field] = 'incorrect'
        io.atomic(identity_path, identity)
    elif corruption == 'manifest_count':
        manifest['valid'] -= 1
    elif corruption == 'missing_shard':
        path.unlink()
    elif corruption in ['negative_attempt', 'raw_text', 'stale_feedback', 'string_event_boolean',
                        'prompt_hash', 'prompt_count', 'schema_hash', 'finished_prompt_count', 'output_over_cap', 'false_cap']:
        ledger = path.with_suffix('.attempts.jsonl')
        events = list(io.rows(ledger))
        if corruption == 'negative_attempt':
            events[0]['attempt'] = -1
        elif corruption == 'stale_feedback':
            events[0]['retry_feedback'] = {'code': 'unrelated_previous_record'}
        elif corruption == 'string_event_boolean':
            events[1]['parse_ok'] = 'true'
        elif corruption == 'prompt_hash':
            events[0]['prompt_sha256'] = 'c' * 64
        elif corruption == 'schema_hash':
            events[0]['schema_sha256'] = 'd' * 64
        elif corruption == 'prompt_count':
            events[0]['prompt_tokens'] -= 1
        elif corruption == 'finished_prompt_count':
            events[1]['prompt_tokens'] -= 1
        elif corruption == 'output_over_cap':
            events[1]['output_tokens'] = 897
        elif corruption == 'false_cap':
            events[1]['stop_reason'] = 'cap'
        else:
            events[1]['raw_text'] = '{}'
        write_rows(ledger, events)
        manifest['attempts_sha256'] = v1.sha(ledger)
    else:
        records = list(io.rows(path))
        if corruption == 'record_hash':
            records[0]['packet_sha256'] = 'incorrect'
        elif corruption == 'string_boolean':
            records[0]['parse_ok'] = 'true'
        else:
            records[0]['judgment']['reason'] = 'tampered label'
        write_rows(path, records)
        manifest['output_sha256'] = v1.sha(path)
    io.atomic(manifest_path, manifest)
    with pytest.raises(ValueError):
        analysis.load_completed(cfg)
    assert not (root / 'analyses/calibration.json').exists()


def test_missing_calibration_returns_specific_error_instead_of_reading_v1(completed):
    cfg, c, root, *_ = completed
    path = root / 'judgments/calibration_secondary_0.jsonl'
    before = v1.sha(root / 'judgments/calibration_primary_0.jsonl')
    path.unlink()
    with pytest.raises(ValueError, match='incomplete v2 calibration; missing artifacts'):
        analysis.analyze(cfg)
    assert v1.sha(root / 'judgments/calibration_primary_0.jsonl') == before


def test_false_failure_flag_cannot_discard_successful_raw_result(completed):
    cfg, _, root, *_ = completed
    path = root / 'judgments/calibration_primary_0.attempts.jsonl'
    events = list(io.rows(path))
    events[1].update(parse_ok=False, feedback={'path': '$', 'actual': '', 'expected': '', 'code': 'json'}, error='fake')
    write_rows(path, events)
    manifest = io.read(path.with_suffix('').with_suffix('.manifest.json'))
    manifest['attempts_sha256'] = v1.sha(path)
    io.atomic(path.with_suffix('').with_suffix('.manifest.json'), manifest)
    with pytest.raises(ValueError, match='success metadata disagrees'):
        analysis.load_completed(cfg)


def test_false_input_limit_failure_is_rejected_by_prompt_replay(completed):
    cfg, c, root, *_ = completed
    path = root / 'judgments/calibration_primary_0.jsonl'
    records = list(io.rows(path))
    bid = records[0]['blind_id']
    records[0].update(parse_ok=False, judgment=None, error='input exceeds frozen limit; not truncated', attempt=0)
    write_rows(path, records)
    ledger = path.with_suffix('.attempts.jsonl')
    write_rows(ledger, [e for e in io.rows(ledger) if e['blind_id'] != bid])
    manifest = io.read(path.with_suffix('.manifest.json'))
    manifest.update(valid=manifest['valid'] - 1, allocated_attempts=manifest['allocated_attempts'] - 1,
                    output_sha256=v1.sha(path), attempts_sha256=v1.sha(ledger))
    io.atomic(path.with_suffix('.manifest.json'), manifest)
    with pytest.raises(ValueError, match='false input-limit failure'):
        analysis.load_completed(cfg)


@pytest.mark.parametrize('boundary', ['after_finished', 'during_output', 'exhausted_allocations'])
def test_worker_crash_recovery_never_rejudges_durable_completions(completed, monkeypatch, boundary):
    import transformers
    cfg, c, root, packets, *_ = completed
    path = root / 'judgments/calibration_primary_0.jsonl'
    rows = list(io.rows(path))
    removed = rows.pop()
    bid = removed['blind_id']
    write_rows(path, rows)
    if boundary == 'during_output':
        with path.open('ab') as handle:
            handle.write(b'{"schema_version":"cycle10p-')
    elif boundary == 'exhausted_allocations':
        ledger = path.with_suffix('.attempts.jsonl')
        events = [event for event in io.rows(ledger) if event['blind_id'] != bid]
        tokenizer = v2.load_tokenizer(c, 'primary')
        feedback = None
        for n in range(3):
            _, metadata = v2.render_prompt(packets[bid], n, feedback, tokenizer)
            events.append({'event': 'allocated', 'blind_id': bid, 'attempt': n,
                           'identity_sha256': removed['identity_sha256'], **metadata, 'retry_feedback': feedback})
            feedback = {'path': '$', 'actual': 'previous attempt interrupted before a durable completion',
                        'expected': 'one complete JSON object matching the schema', 'code': 'interrupted'}
        write_rows(ledger, events)

    def forbidden(*args, **kwargs):
        raise AssertionError('recovery must not load a model or request GPU resources')

    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', forbidden)
    monkeypatch.setattr(worker, 'resource_preflight', forbidden)
    worker.run(cfg, 'calibration', 'primary', 0)
    *_, judges, provenance = analysis.load_completed(cfg)
    saved = judges['primary'][bid]
    assert saved['parse_ok'] is (boundary != 'exhausted_allocations')
    assert len(judges['primary']) == len(packets)
    assert provenance['allocated_attempts'] == 2 * len(packets) + (2 if boundary == 'exhausted_allocations' else 0)
    before = path.read_bytes()
    worker.run(cfg, 'calibration', 'primary', 0)
    assert path.read_bytes() == before
