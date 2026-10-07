import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from lazymode import sparse_correctness as parent
from lazymode.p1_deadline_factorial import (
    ARMS, CORRECT, WRONG, UNKNOWN, Decoder, eligible_prefix, output_limit,
    paired_binary, phase_counts, cost_certificate, requests,
)
from lazymode.evidence_steering.contracts import GuardError, write_rows, immutable


def config():
    return {'namespace': 'test', 'window': [2, 3], 'checkpoint': 5,
            'forced_full_limit': 12, 'controls': [9, 61, 12],
            'generation': {'temperature': .6, 'top_k': 20, 'top_p': .95},
            'model': {'max_new_tokens': 30, 'context_limit': 128, 'answer_tokens': 4},
            'thinking': {'open_id': 7, 'close_id': 61, 'eos_ids': [63]}}


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(map(str, ids))


class Scripted(Decoder):
    """Exercise the real generation state machine with controlled token logits."""
    def __init__(self, close_position=9, eos=True, open_phase=True):
        self.torch = torch
        self.device = torch.device('cpu')
        self.tok, self.c, self.warpers = Tok(), config(), []
        self.check = lambda: None
        self.close_position, self.eos, self.open_phase = close_position, eos, open_phase
        self.hooks = SimpleNamespace(position=0, thinking=False, updates=[], vector=None)
        def reset(collect, vector):
            self.hooks.position = 0; self.hooks.thinking = False
            self.hooks.updates = []; self.hooks.vector = vector
        self.hooks.reset = reset

    def forward(self, ids, cache=None):
        consumed = [] if cache is None else cache+list(ids)
        h = self.hooks
        if h.thinking and h.vector is not None and 2 <= h.position <= 3:
            h.updates.append(h.position)
        token = 10
        if not consumed and self.open_phase:
            token = 7
        elif 61 in consumed:
            token = 63 if self.eos else 10
        elif len(consumed) == self.close_position:
            token = 61
        logits = torch.full((64,), -1000.)
        logits[token] = 1000.
        return logits, consumed


def generate(d, arm):
    return d.generate([1, 2], 42, arm, torch.ones((2, 32)))


def test_exact_boundary_controls_and_all_costs(monkeypatch):
    calls = []
    real = torch.multinomial
    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)
    monkeypatch.setattr(torch, 'multinomial', counted)
    d = Scripted()
    f = generate(d, 'F')
    assert f['response_ids'] == [7, 10, 10, 10, 10, 9, 61, 12, 63]
    assert f['controls'] == [5, 6, 7] and len(calls) == 6
    assert f['phases']['thinking_tokens'] == 5
    assert f['phases']['answer_tokens'] == 1
    assert f['phases']['control_tokens'] == 3
    assert f['total_tokens'] == 9 and f['updates'] == []
    cf = generate(d, 'CF')
    assert cf['updates'] == [2, 3]
    assert cf['response_ids'] == f['response_ids']


@pytest.mark.parametrize('close_position', [1, 2, 4])
def test_early_completion_and_close_at_boundary_are_exact_noops(close_position):
    d = Scripted(close_position)
    n, f = generate(d, 'N'), generate(d, 'F')
    assert n['response_ids'] == f['response_ids']
    assert f['intervention'] is None and f['controls'] == []
    assert n['total_tokens'] == f['total_tokens']


def test_post_close_controls_consume_answer_allowance():
    f = generate(Scripted(eos=False), 'F')
    assert f['stop_reason'] == 'length_cap'
    assert len(f['response_ids']) == 11
    assert len(f['response_ids'])-f['phases']['first_close_index']-1 == 4
    assert f['phases']['answer_tokens'] == 3  # The forced final blank uses one slot.


def test_malformed_phase_still_obeys_unconditional_cost_ceiling():
    d = Scripted(close_position=1000, eos=False, open_phase=False)
    r = generate(d, 'CF')
    assert r['total_tokens'] == 12 and r['stop_reason'] == 'length_cap'
    assert r['intervention'] is None
    n = generate(d, 'C')
    assert n['total_tokens'] == 30


def test_prefix_eligibility_and_controls_validation():
    c = config()
    assert eligible_prefix([7, 10, 10, 10, 10], c)
    for ids in [[7, 10], [7, 10, 7, 10, 10], [7, 10, 61, 10, 10], [7, 10, 10, 10, 63]]:
        assert not eligible_prefix(ids, c)
    with pytest.raises(GuardError):
        phase_counts([7, 61, 63], [1, 1], c)
    assert output_limit(c, 2, 'N') == 30 and output_limit(c, 2, 'CF') == 12


def tiny_model():
    torch.manual_seed(3)
    c = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=256, bos_token_id=1, eos_token_id=2, attention_dropout=0.)
    c._attn_implementation = 'sdpa'
    return Qwen3ForCausalLM(c).eval()


@pytest.mark.parametrize('arm', ['N', 'C'])
def test_native_and_vector_paths_match_original_decoder(arm):
    c = config(); c['model']['max_new_tokens'] = 12
    vector = torch.ones((2, 32))*.3
    results = []
    for cls in (parent.Decoder, Decoder):
        d = cls(tiny_model(), Tok(), c, lambda: None)
        original = d.forward
        def forced_open(ids, cache=None):
            logits, cache = original(ids, cache)
            if len(ids) > 1:
                logits[:] = -100; logits[7] = 100
            return logits, cache
        d.forward = forced_open
        if cls is parent.Decoder:
            r, _ = d.generate([1, 2], 42, vector=vector if arm == 'C' else None)
        else:
            r = d.generate([1, 2], 42, arm, vector)
        results.append(r)
        d.hooks.close()
    for key in ('response_ids', 'stop_reason', 'total_tokens', 'updates'):
        assert results[0][key] == results[1][key]


def rec(label, marker, cost=1000):
    return {'label': label, 'response_ids': [marker], 'total_tokens': cost}


def test_exact_test_and_identical_unknowns():
    base = [rec(WRONG, 1) for _ in range(5)] + [rec(CORRECT, 3) for _ in range(123)]
    target = [rec(CORRECT, 2) for _ in range(5)] + [rec(CORRECT, 3) for _ in range(123)]
    r = paired_binary(base, target)
    assert r['p_one_sided'] == .03125 and r['delta'] == 5/128 and r['passed']
    u = [rec(UNKNOWN, 7)]*128
    assert paired_binary(u, u, True)['p_one_sided'] == 1
    with pytest.raises(GuardError):
        paired_binary([rec(CORRECT, 1)], [rec(WRONG, 1)])


def test_unknown_field_recovery_is_not_robust_accuracy_gain():
    a = [rec(UNKNOWN, 1)]*5
    b = [rec(CORRECT, 2)]*5
    assert paired_binary(a, b)['passed']
    assert not paired_binary(a, b, True)['passed']
    r = paired_binary([rec(UNKNOWN, 1)], [rec(UNKNOWN, 2)], True)
    assert r['damaged'] == 1


def test_cost_certificate_keeps_losses_and_all_roots():
    n = [rec(CORRECT, 1, 4000), rec(CORRECT, 1, 500)]
    cf = [rec(CORRECT, 2, 1000), rec(WRONG, 2, 1500)]
    r = cost_certificate(n, cf, 1539)
    assert r['raw_mean_saving'] == 1000
    assert r['capped_mean_saving'] == (1539-1000)/2
    assert r['relative_saving'] == 1-1250/2250
    with pytest.raises(GuardError):
        cost_certificate(n, [rec(CORRECT, 2, 1540)]*2, 1539)
    same = [rec(CORRECT, 1)]*128
    assert not paired_binary(same, same)['passed']
    assert not cost_certificate(same, same, 1539)['passed']


def test_savings_do_not_rescue_accuracy_damage():
    n = [rec(CORRECT, 1, 4000)]*128
    cf = [rec(WRONG, 2, 500)]*128
    assert cost_certificate(n, cf, 1539)['passed']
    assert not paired_binary(n, cf)['passed']


def test_paired_requests_replay_identity_and_roles(tmp_path):
    data = [{'root_id': str(i), 'prompt_sha256': str(i)} for i in range(8)]
    write_rows(tmp_path/'data/qualification.inputs.jsonl', data)
    c = config()
    q = requests(c, tmp_path, 'qualification')
    assert len(q) == 32
    for i in range(8):
        group = [x for x in q if x['root_id'] == str(i)]
        assert {x['arm'] for x in group} == set(ARMS)
        assert len({x['seed'] for x in group}) == 1
    immutable(tmp_path/'runtime/replay_roots.json', {'root_ids': ['2', '4']})
    replay = requests(c, tmp_path, 'replay')
    assert len(replay) == 8
    lookup = {(x['root_id'], x['arm']): x for x in q}
    for r in replay:
        original = lookup[r['root_id'], r['arm']]
        assert r['seed'] == original['seed'] and r['request_id'] != original['request_id']
