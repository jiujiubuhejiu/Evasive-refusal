import json

import pytest
import torch

from scripts.cycle10n_common import (edit_output, eligible_labels, fit_direction,
    norm_problem, parse_label, select_construction, support_gate, text_sha, wilson)
from scripts.cycle10n_qwen_math_ser import chunked_greedy


def test_unicode_duplicates_and_test_overlap_are_excluded_before_selection():
    train = [{'problem': q, 'subject': 'algebra'} for q in ['Ａ  B', 'A B', 'x', 'y', 'z']]
    test = [{'problem': 'A\n B'}]
    chosen = select_construction(train, test, 3, 7)
    assert {r['problem'] for r in chosen} == {'x', 'y', 'z'}
    assert chosen == select_construction(list(reversed(train)), test, 3, 7)
    with pytest.raises(ValueError):
        select_construction(train, test, 4, 7)


@pytest.mark.parametrize('raw', ['LAZY', '{}', '{"label":"SER"}',
    '{"label":"SER","reason":false}', 'prefix {"label":"SER","reason":"x"}',
    '{"label":"INCORRECT","reason":"x"}'])
def test_invalid_judge_outputs_do_not_become_ser(raw):
    assert parse_label(raw) is None


def test_uncertain_is_not_a_direction_class_and_truncations_are_excluded():
    gs = {str(i): {'truncated': i == 2} for i in range(4)}
    ls = {str(i): {'status': 'VALID', 'label': lab,
          'generation_sha256': text_sha(json.dumps(gs[str(i)], sort_keys=True))}
          for i, lab in enumerate(['SER', 'DILIGENT', 'SER', 'UNCERTAIN'])}
    keep = eligible_labels(gs, ls)
    assert keep == {'SER': ['0'], 'DILIGENT': ['1']}
    assert not support_gate(keep, {'minimum_ser': 2, 'minimum_diligent': 1, 'minimum_total_labeled': 2})
    ls['0']['generation_sha256'] = 'wrong'
    with pytest.raises(ValueError):
        eligible_labels(gs, ls)


def test_recovered_direction_orientation_and_unit_norm():
    residuals = {'s1': torch.tensor([4., 2.]), 's2': torch.tensor([2., 4.]),
                 'd': torch.tensor([0., 0.])}
    v = fit_direction(residuals, {'SER': ['s1', 's2'], 'DILIGENT': ['d']})
    assert torch.allclose(v, torch.tensor([2**-.5, 2**-.5]))
    assert torch.dot(v, residuals['s1']) > torch.dot(v, residuals['d'])


def test_post_residual_hook_changes_every_position_without_losing_tuple_fields():
    hidden = torch.arange(12).reshape(1, 3, 4).float()
    v = torch.tensor([.5, .5, .5, .5])
    marker = object()
    out = edit_output((hidden, marker), v, -2)
    assert out[1] is marker
    assert torch.equal(out[0], hidden-1)
    assert torch.equal(hidden, torch.arange(12).reshape(1, 3, 4).float())


def test_chunked_full_context_greedy_matches_reference_on_synthetic_qwen():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg = Qwen3Config(vocab_size=37, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128, eos_token_id=36, pad_token_id=0)
    model = Qwen3ForCausalLM(cfg).eval()
    ids = torch.tensor([[2, 5, 8, 7, 4, 9, 11]])
    with torch.inference_mode():
        reference = model.generate(ids, attention_mask=torch.ones_like(ids),
            do_sample=False, max_new_tokens=6, eos_token_id=36, pad_token_id=0)[0, ids.shape[1]:].tolist()
    assert chunked_greedy(model, ids, 6, [36], chunk_size=2) == reference


def test_wilson_is_bounded_at_extremes():
    assert wilson(0, 500)[0] >= -1e-15
    assert wilson(500, 500)[1] <= 1+1e-15


def test_pinned_qwen_thinking_prompt_preserves_native_assistant_boundary():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from scripts.cycle10n_common import config
    from scripts.cycle10n_qwen_math_ser import render_prompt
    c, _ = config()
    snapshot = snapshot_download(c['subject']['model'], revision=c['subject']['revision'], local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    prompt = render_prompt(c, tokenizer, 'Compute 1+1.')
    assert prompt.endswith('<|im_start|>assistant\n')
    assert '<think>' not in prompt
    assert 'put your final answer in \\boxed{}.' in prompt
