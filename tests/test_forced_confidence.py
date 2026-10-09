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


def test_threshold_ties_none_and_neutral():
    from lazymode.forced_confidence.statistics import threshold
    assert np.isinf(threshold([1, 1], [1, 0], [0, 1]))
    assert threshold([1, 2, 3], [0, 1, 1], [1, 0, 1]) == 2
    assert np.isinf(threshold([1, 2], [0, 0], [1, 1]))
    assert threshold([1, 2], [1, 1], [0, 0]) == 1


def test_test_labels_cannot_affect_own_fold_route():
    from lazymode.forced_confidence.statistics import crossfit
    rng = np.random.default_rng(3)
    features = rng.normal(size=(50, 2))
    folds = np.arange(50) % 5
    y = (features[:, 0] > 0).astype(float)
    a = crossfit(features, folds, y, np.zeros(50), np.zeros(50))
    changed = y.copy(); changed[folds == 0] = 1 - changed[folds == 0]
    b = crossfit(features, folds, changed, np.zeros(50), np.zeros(50))
    for name in a[0]:
        assert np.array_equal(a[0][name][folds == 0], b[0][name][folds == 0])
        assert np.array_equal(a[1][name][folds == 0], b[1][name][folds == 0])


def test_unknown_and_unanswerable_are_different_endpoints():
    from lazymode.forced_confidence.analysis import bounds
    assert bounds('UNKNOWN') == (0, 1)
    assert bounds('CORRECT', unanswerable=True) == (0, 0)
    assert bounds('ABSTAIN', unanswerable=True) == (1, 1)
    assert bounds('ABSTAIN') == (0, 0)


def test_grouped_auc_and_root_means():
    from lazymode.forced_confidence.statistics import auc_interval, root_means
    assert np.array_equal(root_means([1, -1, 1, 1], ['a', 'a', 'b', 'b']), [0, 1])
    r = auc_interval([0, 1, 0, 1], [0, 1, 0, 1], ['a', 'a', 'b', 'b'], resamples=20)
    assert r['estimate'] == 1 and r['ci95'] == [1, 1]


def test_fallback_policy_pays_probe_even_when_it_never_triggers():
    from lazymode.forced_confidence.analysis import policies
    rs = []
    for root in range(10):
        for u in [False, True]:
            rs.append({'qid': str(root), 'item_id': f'{root}/{u}', 'fold': root % 5,
                'condition': 'u_official' if u else 'a_hard', 'low': float(not u),
                'high': float(not u), 'native': 1., 'label': 'CORRECT',
                'arms': {'baseline': {'output_tokens': 20, 'final_judgment':
                    {'response_action': 'NONANSWER' if u else 'ANSWER'}}},
                'probe': {'S2': -2. if u else -.1, 'p_abs_literal_logprob': -1. if u else -8.,
                    'answer_text': 'entity', 'cost': {'generated_tokens': 3, 'original_prompt_tokens': 100,
                        'forced_prefix_tokens': 19, 'abstention_teacher_forced_suffix_processed': 3},
                    'projections': {n: {'original': {'unit_dot': float(u)}}
                                    for n in ['nat', 'unans12', 'unans_native']}}})
    result, _ = policies(rs, {'probe': {'bootstrap_resamples': 10}})
    p = result['policies']['S2/native_fallback']
    assert p['trigger_rate'] == 0
    assert p['mean_generated_tokens'] == 23
    assert p['generation_token_savings']['estimate'] == -3
    assert p['U_answer_or_nonempty_nonabstention_proposal_bounds'] == [0, 0]
    assert p['mean_input_tokens_shared'] == 122
    assert p['mean_input_tokens_no_sharing'] == 222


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
