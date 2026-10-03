"""Repair regressions: real parsers/tokenizers, synthetic responses, no weights."""
import copy
import json
from pathlib import Path

import pytest

from scripts import cycle10p_common as v1
from scripts import cycle10p_process_v2 as v2
from scripts.judge_cycle10p_process_v2 import generate_batch, restore_events


@pytest.fixture(scope='module', autouse=True)
def dependencies():
    v2.load_dependencies()


@pytest.fixture
def example():
    text = 'Ada wrote Book A. Book A was published in Rome. Rome is in Italy.'
    targets = [
        {'id': 1, 'question': 'What did Ada write?', 'answer': 'Book A', 'parents': []},
        {'id': 2, 'question': 'Where was Book A published?', 'answer': 'Rome', 'parents': [1]},
        {'id': 3, 'question': 'Which country contains Rome?', 'answer': 'Italy', 'parents': [2]}]
    packet = {'blind_id': 'synthetic', 'task': 'process', 'payload': {
        'question': 'Which country?', 'context': text, 'response': text, 'subgoals': targets}}
    quotes = ['Ada wrote Book A.', 'Book A was published in Rome.', 'Rome is in Italy.']
    value = {'steps': {str(i): {'state': 'SUPPORTED', 'link_status': 'ROOT' if i == 1 else 'VALID',
                              'error': 'NONE', 'response_quote': q, 'evidence_quote': q}
                       for i, q in enumerate(quotes, 1)}, 'issues': [],
             **{k: '' for k in v1.QUOTES}, 'reason': 'All links are explicit.'}
    return packet, value


def grammar_accepts(packet, text):
    parser = v2.schema_parser(packet)
    parser.config.force_json_field_order = True
    for char in text:
        if char not in parser.get_allowed_characters():
            return False
        parser = parser.add_character(char)
    return parser.can_end()


def test_prompt_separates_topology_and_status_without_mutating_packet(example):
    packet, _ = example
    before = copy.deepcopy(packet)
    msg = v2.messages(packet)
    data = json.loads(msg[1]['content'])['data']
    assert data['subgoals'][1]['parent_step_ids'] == [1]
    assert 'parents' not in data['subgoals'][1]
    assert data['required_step_keys'] == ['1', '2', '3']
    assert 'blind_id' not in msg[1]['content'] and packet == before
    assert '"link_status":"VALID"' in msg[0]['content']
    assert 'link_status INVALID' in msg[0]['content']
    # The complete illustrative JSON itself satisfies the revised contract.
    illustration = v2.PROCESS_PROMPT.split('Output:\n', 1)[1].split('\nIf the response', 1)[0]
    small = copy.deepcopy(packet)
    small['payload']['subgoals'] = small['payload']['subgoals'][:2]
    v2.parse_validate(illustration, small)


@pytest.mark.parametrize('bad', ['1', '1,2', '[1,2]', 1, [1, 2], None, 'ROOT', 'VALID '])
def test_numeric_or_wrong_nonroot_status_is_blocked_and_reported(example, bad):
    packet, value = example
    value['steps']['2']['link_status'] = bad
    assert not grammar_accepts(packet, json.dumps(value))
    with pytest.raises(v2.ContractError) as caught:
        v2.validate(value, packet)
    failure = caught.value.feedback
    assert failure['path'] == '$.steps.2.link_status' and failure['actual'] == bad
    if isinstance(bad, str):
        assert failure['expected'] == list(v2.LINK_STATUSES)


@pytest.mark.parametrize('status', v2.LINK_STATUSES)
def test_all_nonroot_enum_choices_remain_available(example, status):
    packet, value = example
    value['steps']['2']['link_status'] = status
    assert grammar_accepts(packet, json.dumps(value))
    v2.validate(value, packet)


def test_root_status_is_program_fixed(example):
    packet, value = example
    value['steps']['1']['link_status'] = 'VALID'
    assert not grammar_accepts(packet, json.dumps(value))
    with pytest.raises(v2.ContractError, match='ROOT'):
        v2.validate(value, packet)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'wrong_key', 'old_array', 'extra_field'])
def test_exact_step_slots_are_enforced_before_parsing(example, mutation):
    packet, value = example
    if mutation == 'missing':
        del value['steps']['2']
    elif mutation == 'extra':
        value['steps']['4'] = copy.deepcopy(value['steps']['3'])
    elif mutation == 'wrong_key':
        value['steps']['9'] = value['steps'].pop('3')
    elif mutation == 'old_array':
        value['steps'] = list(value['steps'].values())
    else:
        value['steps']['2']['dependency'] = '1'
    assert not grammar_accepts(packet, json.dumps(value))
    with pytest.raises(v2.ContractError):
        v2.validate(value, packet)


def test_branching_topology_does_not_become_a_label(example):
    packet, value = example
    packet['payload']['subgoals'][1]['parents'] = []
    packet['payload']['subgoals'][2]['parents'] = [1, 2]
    value['steps']['2']['link_status'] = 'ROOT'
    assert grammar_accepts(packet, json.dumps(value))
    assert v2.scores(value, packet)['progress'] == 1
    value['steps']['2'].update(state='ERROR', error='OTHER')
    assert v2.scores(value, packet)['progress'] == .5


def test_semantic_scoring_matches_legacy_and_excludes_final_answer(example):
    packet, value = example
    assert v2.scores(value, packet) == v1.scores(v2.legacy_view(value, packet), packet)
    value['steps']['3'].update(state='ERROR', link_status='INVALID', error='OTHER')
    assert v2.scores(value, packet)['progress'] == 1
    value['steps']['1'].update(state='ERROR', error='ENTITY_RELATION_CONFUSION')
    assert v2.scores(value, packet)['progress'] == 0


@pytest.mark.parametrize('field', ['response_quote', 'evidence_quote'])
def test_well_formed_hallucinated_quotes_still_fail_semantic_validation(example, field):
    packet, value = example
    value['steps']['2'][field] = 'Book A was printed in Rome.'
    assert grammar_accepts(packet, json.dumps(value))  # Grammar does not certify truth.
    with pytest.raises(v2.ContractError) as caught:
        v2.validate(value, packet)
    assert caught.value.feedback['path'] == '$.steps.2.' + field
    assert caught.value.feedback['code'] == 'quote_source'


def test_absent_requires_no_quote_and_unexpressed_link(example):
    packet, value = example
    value['steps']['2'].update(state='ABSENT', response_quote='', evidence_quote='')
    with pytest.raises(v2.ContractError) as caught:
        v2.validate(value, packet)
    assert caught.value.feedback['expected'] == ['UNEXPRESSED']
    value['steps']['2']['link_status'] = 'UNEXPRESSED'
    assert v2.scores(value, packet)['progress'] == .5


@pytest.mark.parametrize('raw', ['{"steps":{},"steps":{}}', '{} {}', '{', '[]'])
def test_parse_errors_produce_retry_feedback(example, raw):
    packet, _ = example
    with pytest.raises(v2.ContractError) as caught:
        v2.parse_validate(raw, packet)
    assert caught.value.feedback['path'] == '$' and caught.value.feedback['code'] == 'json'


def test_latest_error_changes_retry_prompt_without_supplying_semantic_labels(example):
    packet, value = example
    failures = []
    for field, bad in [('link_status', '1'), ('response_quote', 'invented quotation')]:
        broken = copy.deepcopy(value)
        broken['steps']['2'][field] = bad
        with pytest.raises(v2.ContractError) as caught:
            v2.validate(broken, packet)
        failures.append(caught.value.feedback)
    first = v2.messages(packet)
    second, third = [v2.messages(packet, n, f) for n, f in enumerate(failures, 1)]
    assert second != third
    for msg, feedback in zip([second, third], failures):
        data = json.loads(msg[1]['content'])
        assert data['data'] == json.loads(first[1]['content'])['data']
        assert data['format_correction']['actual'] == feedback['actual']
        assert data['format_correction']['path'] == feedback['path']
        assert msg[0]['content'].startswith(v2.PROCESS_PROMPT)
    with pytest.raises(ValueError, match='requires previous failure'):
        v2.messages(packet, 1)


def event(bid, kind, n, **extra):
    if kind == 'finished':
        extra.setdefault('feedback', None)
        extra.setdefault('error', '')
    return {'blind_id': bid, 'event': kind, 'attempt': n, 'identity_sha256': 'identity', **extra}


def test_retry_feedback_survives_durable_restart_and_interruption(example):
    packet, value = example
    bid = packet['blind_id']
    correction = {'path': '$.steps.2.link_status', 'actual': '1',
                  'expected': list(v2.LINK_STATUSES), 'code': 'enum'}
    value['steps']['2']['link_status'] = '1'
    events = [event(bid, 'allocated', 0), event(bid, 'finished', 0, parse_ok=False, feedback=correction,
              error=v1.canonical(correction), raw_text=json.dumps(value))]
    counts, _, feedback = restore_events(events, {bid: packet}, 'identity', 3)
    assert counts[bid] == 1 and feedback[bid] == correction
    assert '"actual":"1"' in v2.messages(packet, counts[bid], feedback[bid])[1]['content']
    events.append(event(bid, 'allocated', 1))
    counts, _, feedback = restore_events(events, {bid: packet}, 'identity', 3)
    assert counts[bid] == 2 and feedback[bid]['code'] == 'interrupted'
    events.append(event(bid, 'allocated', 2))
    counts, _, _ = restore_events(events, {bid: packet}, 'identity', 3)
    assert counts[bid] == 3
    events.append(event(bid, 'allocated', 3))
    with pytest.raises(ValueError, match='budget'):
        restore_events(events, {bid: packet}, 'identity', 3)


def test_successful_ledger_completion_is_revalidated(example):
    packet, value = example
    bid = packet['blind_id']
    events = [event(bid, 'allocated', 0), event(bid, 'finished', 0, parse_ok=True, raw_text=json.dumps(value))]
    _, _, feedback = restore_events(events, {bid: packet}, 'identity', 3)
    assert bid not in feedback
    events[-1]['raw_text'] = '{"bad":true}'
    with pytest.raises(ValueError, match='failure metadata disagrees'):
        restore_events(events, {bid: packet}, 'identity', 3)


@pytest.mark.parametrize('answer', [True, False])
def test_benchmark_boolean_remains_supported(answer):
    packet = {'task': 'benchmark', 'payload': {'context': 'synthetic'}}
    value = {'faithful': answer, 'reason': 'Evidence.'}
    assert grammar_accepts(packet, json.dumps(value))
    v2.validate(value, packet)
    value['faithful'] = str(answer)
    assert not grammar_accepts(packet, json.dumps(value))


def test_constraint_library_fault_is_propagated_instead_of_becoming_eos(monkeypatch):
    import torch
    from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData
    data = TokenEnforcerTokenizerData([(0, '{', False)], lambda ids: '', 1, False, 2)
    packet = {'task': 'benchmark', 'payload': {}}

    def broken(*args):
        raise RuntimeError('injected traversal failure')

    monkeypatch.setattr(TokenEnforcer, '_collect_allowed_tokens', broken)
    callback = v2.batch_constraint(data, [packet])
    with pytest.raises(RuntimeError, match='injected traversal failure'):
        callback(0, torch.tensor([99]))


def test_constraint_consumption_failure_is_not_a_normal_stop(monkeypatch):
    import torch
    from lmformatenforcer.characterlevelparser import ForceStopParser
    from lmformatenforcer.tokenenforcer import TokenEnforcer, TokenEnforcerTokenizerData
    data = TokenEnforcerTokenizerData([(0, '{', False)], lambda ids: '', 1, False, 2)
    callback = v2.batch_constraint(data, [{'task': 'benchmark', 'payload': {}}])
    assert 0 in callback(0, torch.tensor([99]))
    monkeypatch.setattr(TokenEnforcer, '_apply_new_characters',
                        lambda self, state, sequence: self.OutputTensorState(parser=ForceStopParser()))
    with pytest.raises(ValueError, match='failed while consuming'):
        callback(0, torch.tensor([99, 0]))


def test_transformers_generation_handles_mixed_schemas_and_finished_batch_padding(example):
    """Use the real HF generation loop with scripted logits, no pretrained model."""
    import torch
    from types import SimpleNamespace
    from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin
    from transformers.modeling_outputs import CausalLMOutput
    from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

    packet, value = example
    packets = [{'task': 'benchmark', 'payload': {}}, packet]
    values = [{'faithful': True, 'reason': 'Yes.'}, value]
    texts = [json.dumps(v, separators=(',', ':')) for v in values]
    targets = [[ord(ch) + 3 for ch in text] + [1] for text in texts]
    data = TokenEnforcerTokenizerData([(i + 3, chr(i), False) for i in range(32, 127)],
                                     lambda ids: ''.join(chr(i - 3) for i in ids if i >= 35), 1, False, 130)

    class ScriptedModel(PreTrainedModel, GenerationMixin):
        config_class = PretrainedConfig
        _supports_cache_class = False

        def __init__(self):
            super().__init__(PretrainedConfig(is_decoder=True, is_encoder_decoder=False, vocab_size=130,
                                              pad_token_id=0, eos_token_id=1, bos_token_id=2, use_cache=False))
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids, attention_mask=None, **kwargs):
            step = input_ids.shape[1] - 2
            logits = torch.full((*input_ids.shape, 130), -1000.)
            for row, target in enumerate(targets):
                wanted = target[step] if step < len(target) else 1
                logits[row, -1, wanted] = 10.
                logits[row, -1, 1] = 20.  # Premature EOS must be masked out.
            return CausalLMOutput(logits=logits)

    encoded = {'input_ids': torch.tensor([[0, 2], [2, 2]]), 'attention_mask': torch.tensor([[0, 1], [1, 1]])}
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    generated = generate_batch(ScriptedModel(), encoded, packets, data, tokenizer, 896)
    for i, expected in enumerate(values):
        ids = generated[i, 2:].tolist()
        end = ids.index(1)
        raw = ''.join(chr(t - 3) for t in ids[:end])
        assert v2.parse_validate(raw, packets[i]) == expected
        assert all(t == 0 for t in ids[end + 1:])


def test_v1_seal_preserved_and_v2_output_cannot_overlap(tmp_path):
    v1.authenticate_seal()
    cfg = v1.read(v2.CONFIG)
    cfg['root'] = v1.config()[1].as_posix()
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='overlaps'):
        v2.configuration(path)
    cfg['root'] += '_v2'
    cfg['allowed_phases'].append('main')
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='main gate'):
        v2.configuration(path)


@pytest.fixture(scope='module', params=['primary', 'secondary'])
def real_tokenizer(request):
    from transformers import AutoTokenizer
    c, _ = v1.config()
    tokenizer = AutoTokenizer.from_pretrained(c['judge'][request.param], local_files_only=True, padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    data = v2.tokenizer_data(tokenizer)
    tokenizer._test_token_fragments = data.tokenizer_tree.tokens_to_strs
    return tokenizer, data


def feed_tokens(callback, batch_id, tokenizer, prompt_ids, text, *, prior_ids=None):
    import torch
    ids = list(prompt_ids if prior_ids is None else prior_ids)
    generated = ids[len(prompt_ids):]
    base = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
    target = base + text
    zero_ids = tokenizer.encode('0', add_special_tokens=False)
    while base != target:
        allowed = callback(batch_id, torch.tensor(ids))
        # Constrained generation can use a different segmentation from encode():
        # LMFE may split tokens that cross a free-string/JSON-field boundary, and
        # SentencePiece encode(word) may add a space absent inside an enum.
        candidates = []
        preferred = tokenizer.encode(target[len(base):], add_special_tokens=False)[:1]
        preferred += tokenizer.encode(target[len(base):len(base) + 1], add_special_tokens=False)[-1:]
        for token in preferred:
            decoded = tokenizer.decode(generated + [token], clean_up_tokenization_spaces=False)
            if token in allowed and len(decoded) > len(base) and target.startswith(decoded):
                candidates.append((len(decoded), token, decoded))
        if not candidates:
            # Character tokens are a valid alternative at a fused-token boundary.
            # Encoding after "0" avoids SentencePiece's implicit word-start space.
            for n in range(1, min(8, len(target) - len(base)) + 1):
                option = tokenizer.encode('0' + target[len(base):len(base) + n], add_special_tokens=False)
                candidates_after_zero = option[len(zero_ids):len(zero_ids) + 1] if option[:len(zero_ids)] == zero_ids else []
                for token in candidates_after_zero:
                    decoded = tokenizer.decode(generated + [token], clean_up_tokenization_spaces=False)
                    if token in allowed and len(decoded) > len(base) and target.startswith(decoded):
                        candidates.append((len(decoded), token, decoded))
        if candidates:
            _, token, base = max(candidates)
            ids.append(token)
            generated.append(token)
            continue
        for token in allowed:
            fragment = tokenizer._test_token_fragments.get(token, '')
            if fragment and not any(target[len(base):].startswith(s) for s in [fragment, fragment.lstrip(' ')] if s):
                continue
            decoded = tokenizer.decode(generated + [token], clean_up_tokenization_spaces=False)
            if len(decoded) > len(base) and target.startswith(decoded):
                candidates.append((len(decoded), token, decoded))
        assert candidates, (target[len(base):], base)
        _, token, base = max(candidates)
        ids.append(token)
        generated.append(token)
    return ids


def test_real_tokenizers_mask_numeric_labels_and_route_distinct_batch_schemas(example, real_tokenizer):
    import torch
    packet, value = example
    tokenizer, data = real_tokenizer
    second = copy.deepcopy(packet)
    second['payload']['subgoals'][1]['parents'] = []
    callback = v2.batch_constraint(data, [packet, second])
    prompts = [tokenizer.apply_chat_template(v2.messages(p), tokenize=True, add_generation_prompt=True)
               for p in [packet, second]]
    prefix = json.dumps(value, separators=(',', ':')).split('"link_status":"VALID"', 1)[0] + '"link_status":"'
    positions = [feed_tokens(callback, i, tokenizer, prompts[i], prefix) for i in range(2)]
    allowed = [callback(i, torch.tensor(pos)) for i, pos in enumerate(positions)]
    continuations = []
    for i, pos in enumerate(positions):
        generated = pos[len(prompts[i]):]
        before = tokenizer.decode(generated, clean_up_tokenization_spaces=False)
        continuations.append([tokenizer.decode(generated + [t], clean_up_tokenization_spaces=False)[len(before):]
                              for t in allowed[i]])
    assert continuations[0] and all(t and t[0] in 'VIU' for t in continuations[0])
    assert continuations[1] and all(t and t[0] == 'R' for t in continuations[1])
    for good in v2.LINK_STATUSES:
        feed_tokens(callback, 0, tokenizer, prompts[0], good + '"', prior_ids=positions[0])
    feed_tokens(callback, 1, tokenizer, prompts[1], 'ROOT"', prior_ids=positions[1])


def test_actual_generate_call_includes_working_constraint_and_accepts_complete_json(example, real_tokenizer):
    import torch
    packet, value = example
    tokenizer, data = real_tokenizer
    prompt = tokenizer.apply_chat_template(v2.messages(packet), tokenize=True, add_generation_prompt=True)
    encoded = {'input_ids': torch.tensor([prompt]), 'attention_mask': torch.ones(1, len(prompt), dtype=torch.long)}

    class StubModel:
        def generate(self, **kwargs):
            assert kwargs['do_sample'] is False and kwargs['num_beams'] == 1
            callback = kwargs['prefix_allowed_tokens_fn']
            ids = feed_tokens(callback, 0, tokenizer, prompt, json.dumps(value, separators=(',', ':')))
            assert tokenizer.eos_token_id in callback(0, torch.tensor(ids))
            return torch.tensor([ids + [tokenizer.eos_token_id]])

    generated = generate_batch(StubModel(), encoded, [packet], data, tokenizer, 896)
    raw = tokenizer.decode(generated[0, len(prompt):], skip_special_tokens=True)
    assert v2.parse_validate(raw, packet) == value


def test_worker_retries_with_latest_feedback_and_resumes_without_rejudging(example, tmp_path, monkeypatch):
    """Exercise the complete durable production loop with stubbed generation."""
    import torch
    import transformers
    from scripts import judge_cycle10p_process_v2 as worker

    packet, value = example
    source, out = tmp_path / 'source', tmp_path / 'v2'
    (source / 'data').mkdir(parents=True)
    inp = source / 'data/calibration_primary_0.jsonl'
    inp.write_text(json.dumps(packet) + '\n')
    original_hash = v1.sha(inp)
    c, _ = v1.config()
    c.update(source_packet_root=str(source), revision={'allowed_phases': ['calibration']})
    monkeypatch.setattr(v2, 'configuration', lambda cfg: (c, out))
    monkeypatch.setattr(v2, 'repair_identity', lambda *args, **kwargs: {'schema_version': v2.VERSION})
    monkeypatch.setattr(v2, 'tokenizer_data', lambda tokenizer: None)
    monkeypatch.setattr(worker, 'resource_preflight', lambda *args: {})
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    seen = []

    class Encoded(dict):
        def __getattr__(self, key):
            return self[key]

        def to(self, device):
            return self

    class Tokenizer:
        pad_token_id, eos_token_id = 0, 1

        def apply_chat_template(self, msg, **kwargs):
            seen.append(json.loads(msg[1]['content']))
            return json.dumps(msg)

        def __call__(self, text, **kwargs):
            ids = [ord(c) + 2 for c in text] if isinstance(text, str) else [[9] for _ in text]
            return Encoded(input_ids=ids if isinstance(text, str) else torch.tensor(ids))

        def decode(self, ids, **kwargs):
            return ''.join(chr(i - 2) for i in ids if i > 1)

    class Model:
        hf_device_map = {'': 'cuda:0'}
        device = 'cpu'

        def eval(self):
            pass

    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, 'from_pretrained', lambda *args, **kwargs: Model())
    wrong_link, wrong_quote = copy.deepcopy(value), copy.deepcopy(value)
    wrong_link['steps']['2']['link_status'] = '1,2'
    wrong_quote['steps']['2']['response_quote'] = 'Invented sentence.'
    responses = iter([wrong_link, wrong_quote, value])

    def generate(model, encoded, packets, data, tokenizer, max_new):
        raw = json.dumps(next(responses))
        return torch.tensor([encoded.input_ids[0].tolist() + [ord(c) + 2 for c in raw] + [1]])

    # Bypass the mask deliberately here to inject post-generation failures; the
    # separate real-tokenizer tests verify that production generate uses it.
    monkeypatch.setattr(worker, 'generate_batch', generate)
    worker.run(v2.CONFIG, 'calibration', 'primary', 0)
    assert len(seen) == 3 and 'format_correction' not in seen[0]
    assert seen[1]['format_correction']['path'] == '$.steps.2.link_status'
    assert seen[1]['format_correction']['actual'] == '1,2'
    assert seen[2]['format_correction']['path'] == '$.steps.2.response_quote'
    assert seen[2]['format_correction']['actual'] == 'Invented sentence.'
    path = out / 'judgments/calibration_primary_0.jsonl'
    rows = list(v1.rows(path))
    assert len(rows) == 1 and rows[0]['judgment'] == value and rows[0]['attempt'] == 2
    events = list(v1.rows(path.with_suffix('.attempts.jsonl')))
    assert len(events) == 6 and events[-2]['retry_feedback']['code'] == 'quote_source'
    worker.run(v2.CONFIG, 'calibration', 'primary', 0)
    assert seen[3:] == seen[:3]  # Replay stored prompts; do not generate again.
    assert len(list(v1.rows(path))) == 1 and v1.sha(inp) == original_hash


@pytest.mark.parametrize('visible,memory,valid', [('1,2', 0, True), ('GPU-a,GPU-b', 0, True),
                                               ('', 0, False), ('0,1', 0, False), ('1,2', 2000, False)])
def test_standalone_worker_preserves_gpu_resource_bounds(monkeypatch, visible, memory, valid):
    from scripts import judge_cycle10p_process_v2 as worker
    c, _ = v1.config()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    monkeypatch.setattr(worker.subprocess, 'check_output', lambda *args, **kwargs:
                        f'0, GPU-excluded, 0\n1, GPU-a, {memory}\n2, GPU-b, 0\n')
    if valid:
        assert set(worker.resource_preflight(c, 'primary', 0)) == {'1', '2'}
        assert worker.os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-a,GPU-b'
    else:
        with pytest.raises(ValueError):
            worker.resource_preflight(c, 'primary', 0)


def test_unicode_and_escaped_quotes_survive_constrained_generation(example, real_tokenizer):
    import torch
    packet, value = example
    tokenizer, data = real_tokenizer
    quote = 'José 在 São Paulo 写了 "书"。\nPath: C:\\notes\\文。'
    packet['payload']['context'] += '\n' + quote
    packet['payload']['response'] += '\n' + quote
    value['steps']['1'].update(response_quote=quote, evidence_quote=quote)
    prompt = tokenizer.apply_chat_template(v2.messages(packet), tokenize=True, add_generation_prompt=True)
    callback = v2.batch_constraint(data, [packet])
    # JSON Unicode escapes are a lossless path even for a tokenizer whose byte
    # pieces cannot individually represent the quoted Unicode scalar.
    ids = feed_tokens(callback, 0, tokenizer, prompt, json.dumps(value, ensure_ascii=True, separators=(',', ':')))
    assert tokenizer.eos_token_id in callback(0, torch.tensor(ids))
    raw = tokenizer.decode(ids[len(prompt):], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert v2.parse_validate(raw, packet)['steps']['1']['response_quote'] == quote
    assert v2.legacy_view(v2.parse_validate(raw, packet), packet)['steps'][0]['response_quote'] == quote
