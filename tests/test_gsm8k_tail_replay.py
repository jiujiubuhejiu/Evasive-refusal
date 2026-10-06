from pathlib import Path

import numpy as np
import pytest
import torch

from lazymode import gsm8k_tail_replay as run
from lazymode.evidence_steering.contracts import GuardError, digest, read, sha, write
from lazymode.evidence_steering.runtime import ResidualController, save_npz


def test_forced_cached_replay_matches_sampled_path_at_every_state():
    from transformers import LlamaConfig, LlamaForCausalLM, set_seed
    torch.set_num_threads(2)
    set_seed(7)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=67, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, eos_token_id=2, pad_token_id=0,
        attn_implementation="sdpa")).eval()
    ids = torch.tensor([[1, 4, 6, 7]])
    hook_state = ResidualController(64, None, 0.)
    handle = model.model.layers[1].register_forward_hook(hook_state)
    try:
        with torch.inference_mode():
            sampled = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=True,
                temperature=.8, top_p=.95, top_k=0, max_new_tokens=48, num_beams=1,
                suppress_tokens=[2], eos_token_id=2, pad_token_id=0, use_cache=True)
    finally:
        handle.remove()
    tokens = sampled[0, ids.shape[1]:].tolist()
    states, prompt = run.replay(model, ids[0].tolist(), tokens, 1, 0)
    assert len(tokens) == 48 and len(states) == 47
    run.exact_array(states, np.stack(hook_state.states), "tiny whole history")
    run.exact_array(prompt, hook_state.prompt_feature, "tiny prefill")
    # Appending EOS changes neither history nor the state of its preceding token.
    extended, same_prompt = run.replay(model, ids[0].tolist(), tokens+[2], 1, 0)
    assert len(extended) == 48
    run.exact_array(states, extended[:-1], "EOS is predicted, never consumed")
    run.exact_array(prompt, same_prompt, "EOS prefill")


class TextTokenizer:
    def decode(self, tokens, **kwargs):
        return "".join(tokens)


@pytest.mark.parametrize("tokens,start,width,expected", [
    (["abc", "def", "FINAL", "EOS"], 6, 2, (0, 2, True)),
    (["abc", "deFINAL", "EOS"], 5, 2, (0, 1, False)),
    (["a", "b", "c", "FINAL", "EOS"], 3, 2, (1, 3, True)),
    (["a", "b", "c"], 3, 2, (0, 2, True)),
])
def test_window_excludes_field_overlapping_token_and_unconsumed_last(tokens, start, width, expected):
    b = run.window_bounds(TextTokenizer(), {"tokens": tokens, "parsed": {"final_start": start}}, width)
    assert (b["tail_start"], b["tail_stop"], b["eligible"]) == expected


def test_no_boundary_cannot_be_replayed_as_tail():
    with pytest.raises(GuardError):
        run.window_bounds(TextTokenizer(), {"tokens": ["a"], "parsed": {"final_start": None}})


@pytest.mark.parametrize("bad", [np.ones((2, 2), dtype=np.float16), np.zeros((2, 2), dtype=np.float32),
    np.zeros((1, 4), dtype=np.float16), np.full((2, 2), np.nan, dtype=np.float16),
    np.full((2, 2), -0., dtype=np.float16)])
def test_bit_identity_rejects_value_dtype_shape_nan_and_signed_zero(bad):
    with pytest.raises(GuardError):
        run.exact_array(bad, np.zeros((2, 2), dtype=np.float16), "synthetic")


def test_forcing_ignores_scores_and_rejects_overrun():
    forced = run.SavedTokens(2, [4, 5])
    scores = forced(torch.tensor([[1, 2, 4]]), torch.randn((1, 8)))
    assert scores.argmax(1).item() == 5 and torch.isneginf(scores).sum() == 7
    with pytest.raises(GuardError):
        forced(torch.tensor([[1, 2, 4, 5]]), scores)


def test_screen_requires_all_frozen_requirements():
    c = {"minimum_families": 60, "stability_reference": .25, "permutation_p_limit": .05}
    r = {"variants": {"tail32": {"families": 72, "balanced_split_cosines": {"median": .3},
                               "original_seed_cosine": .3}}, "permutation": {"tail32": {"p_upper": .02}}}
    assert all(run.diagnostic_screen(r, c).values())
    r["variants"]["tail32"]["original_seed_cosine"] = -.1
    assert not all(run.diagnostic_screen(r, c).values())
    r["variants"]["tail32"]["original_seed_cosine"] = None
    assert not run.diagnostic_screen(r, c)["original_split_cosine"]


def test_question_weight_and_singleton_classes_use_frozen_estimator():
    def record(q, rid, label):
        return {"request": {"family_id": q, "request_id": rid}, "label": label, "prefinal_states": 64}
    groups = {"a": [record("a", "a1", run.diag.CORRECT), record("a", "a2", run.diag.CORRECT),
                    record("a", "a3", run.diag.WRONG)],
              "b": [record("b", "b1", run.diag.CORRECT), record("b", "b2", run.diag.WRONG)]}
    x = {k: np.array([v], dtype=np.float32) for k,v in dict(a1=6,a2=4,a3=2,b1=10,b2=3).items()}
    ids, d = run.diag.grouped_contrast(groups, x, 32)
    assert ids == ["a", "b"]
    np.testing.assert_array_equal(d, [[3], [7]])
    assert d.mean(0)[0] == 5


def test_saved_record_hash_and_attempt_binding(tmp_path):
    rid = "r"
    source = tmp_path/"source.json"
    old = tmp_path/"old.npz"
    save_npz(old, states=np.zeros((32, 2), dtype=np.float16), prompt=np.zeros(2))
    write(source, {"features_path": str(old), "features_sha256": sha(old), "tokens": [1, 2],
                   "label": run.diag.CORRECT, "request": {"request_id": rid}})
    e = {"source": str(source), "source_sha256": sha(source), "request_id": rid,
         "label": run.diag.CORRECT, "tokens": 2, "bounds": {"eligible": True}}
    m = {"frozen": "spec"}
    f = tmp_path/"features/r.npz"
    save_npz(f, early=np.zeros((32, 2), dtype=np.float16))
    r = {"entry_sha256": digest(e), "manifest_sha256": digest(m), "bounds": e["bounds"],
         "features_path": str(f), "features_sha256": sha(f), "tokens_sha256": digest([1, 2]),
         "early_bit_exact": True, "prompt_bit_exact": True, "consumed_states": 1}
    write(tmp_path/"records/r.json", r)
    write(tmp_path/"attempts/r.json", {"entry_sha256": digest(e), "manifest_sha256": digest(m)})
    assert run.check_saved(tmp_path, m, e) == r
    write(tmp_path/"attempts/r.json", {"entry_sha256": "changed", "manifest_sha256": digest(m)})
    with pytest.raises(GuardError, match="Attempt identity"):
        run.check_saved(tmp_path, m, e)
    with pytest.raises(GuardError, match="identity"):
        run.check_saved(tmp_path, {"frozen": "changed"}, e)
