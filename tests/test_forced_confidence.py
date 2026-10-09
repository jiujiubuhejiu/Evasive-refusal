import numpy as np
from lazymode.forced_confidence.measurement import (
    abstains, stop_reason, confidence, exact_match, projections,
)


def test_no_reference_substring_or_common_word_refusal():
    assert not exact_match('Yorkshire', ['York'])
    assert not abstains('The Beatles')
    assert not abstains('I, Robot')
    assert abstains('Insufficient information.')
    assert abstains('The provided context does not give this information.')
    assert exact_match('The Beatles.', ['Beatles'])


def test_token_and_stop_accounting():
    assert stop_reason(1, '3.14', [2], 1, 16) is None
    assert stop_reason(1, '.', [2], 1, 16) == 'period'
    assert stop_reason(1, '.\n', [2], 1, 16) == 'newline'
    assert stop_reason(2, 'EOS', [2], 16, 16) == 'eos'
    assert confidence('X', [1, 2], [-.25, -9], [2]) == -.25
    assert confidence('Insufficient information', [1], [-.01], []) == -100
    assert confidence('', [1], [-.01], []) == -100


def test_vector_sign_and_norm():
    p = projections([3, 4], [0, 2])
    assert p['raw_dot'] == 8 and p['unit_dot'] == 4
    assert p['cosine'] == .8


def test_causal_suffix_crop_and_capture_noninterference():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from lazymode.forced_confidence.inference import Capture
    torch.set_num_threads(1); torch.manual_seed(1)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=100, hidden_size=32, intermediate_size=48,
        num_hidden_layers=25, num_attention_heads=4, num_key_value_heads=2,
        attention_dropout=0.0)).eval()
    prefix = torch.tensor([[1, 4, 5, 6]])
    full = torch.tensor([[1, 4, 5, 6, 9, 10]])
    positions = torch.tensor([2, 3, 4, 5])
    with torch.inference_mode():
        reference = m(full, use_cache=True, logits_to_keep=positions)
        cap = Capture([2, 3], [8, 12, 16, 24], [18])
        handles = cap.install(m)
        try:
            captured = m(full, use_cache=True, logits_to_keep=positions)
        finally:
            for h in handles:
                h.remove()
        assert torch.equal(reference.logits, captured.logits)
        assert torch.equal(cap.states['post12'], cap.states['pre13'])
        fresh = m(prefix, use_cache=True)
        # Future teacher-forced abstention suffix cannot affect original logits.
        assert torch.allclose(reference.logits[:, 1], fresh.logits[:, -1], atol=1e-6)
        captured.past_key_values.crop(4)
        a = m(torch.tensor([[13]]), past_key_values=captured.past_key_values, use_cache=True).logits
        b = m(torch.tensor([[13]]), past_key_values=fresh.past_key_values, use_cache=True).logits
        assert torch.allclose(a, b, atol=1e-6)

