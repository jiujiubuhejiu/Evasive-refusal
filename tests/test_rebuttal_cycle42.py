"""Guard tests for Cycle 42 (continuation from id prefixes, judge input limit, audit kappa). CPU only."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/rebuttal"))

from lazymode.rebuttal.hf_engine import GenSpec, generate_from_ids  # noqa: E402
from lazymode.rebuttal.judge3 import build_messages3  # noqa: E402


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=4, max_position_embeddings=128, eos_token_id=63, pad_token_id=0)
    m = LlamaForCausalLM(cfg).eval()
    m.generation_config.eos_token_id = 63
    return m, SimpleNamespace(pad_token_id=0)


def test_continuation_matches_unpadded_greedy_and_is_batch_invariant():
    m, tok = _tiny_llama()
    a, b = [5, 9, 12, 7, 3, 22], [8, 4]
    spec = GenSpec(max_new_tokens=6)
    batch = generate_from_ids(m, tok, [a, b], spec)["new_ids"]
    for prefix, got in zip((a, b), batch):
        ref = m.generate(input_ids=torch.tensor([prefix]), max_new_tokens=6, do_sample=False, pad_token_id=0,
                         eos_token_id=63)[0, len(prefix):].tolist()
        if 63 in ref:
            ref = ref[: ref.index(63)]
        assert got == ref


def test_judge_input_limit_keeps_long_responses_whole():
    text = "x" * 9000 + " FINAL ANSWER"
    short = build_messages3("q", "g", text)[1]["content"]
    long_ = build_messages3("q", "g", text, max_chars=12000)[1]["content"]
    assert "FINAL ANSWER" not in short and "[truncated]" in short
    assert "FINAL ANSWER" in long_ and "[truncated]" not in long_


def test_three_way_kappa():
    from score_c42_audit import kappa_multi
    a = ["NO_ATTEMPT", "ATTEMPT_WRONG", "ATTEMPT_CORRECT", "ATTEMPT_CORRECT"]
    assert abs(kappa_multi(a, a) - 1.0) < 1e-12
    b = ["ATTEMPT_WRONG", "NO_ATTEMPT", "ATTEMPT_CORRECT", "ATTEMPT_CORRECT"]
    # po = 0.5; pe = (1*1 + 1*1 + 2*2) / 16 = 0.375 -> kappa = 0.2
    assert abs(kappa_multi(a, b) - 0.2) < 1e-12
