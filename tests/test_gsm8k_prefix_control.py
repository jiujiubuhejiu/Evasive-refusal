"""Causal integrity tests: exact replay, pulse timing, no-op cost and blocking."""
import copy

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from lazymode import gsm8k_prefix_control as experiment
from lazymode.gsm8k_prefix_decoder import Decoder, checkpoint_state, no_op
from lazymode.evidence_steering.contracts import GuardError, digest


class Tokenizer:
    def decode(self, ids, **kwargs):
        return "".join("\nFINAL:" if x == 39 else f" t{x}" for x in ids if x != 40)


@pytest.fixture
def decoder():
    torch.set_num_threads(1)
    torch.manual_seed(9)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=256, eos_token_id=40, attention_dropout=0.,
        _attn_implementation="sdpa")).eval()
    # Reserve marker and EOS outside sampled support in replay tests.
    class PlainTokenizer(Tokenizer):
        def decode(self, ids, **kwargs):
            return " ".join(map(str, ids))
    return Decoder(model, PlainTokenizer(), {"layer": 1, "max_new_tokens": 40},
                   {"temperature": .8, "top_p": .95})


def test_exact_rng_and_cache_replay_at_two_checkpoints(decoder):
    native = decoder.generate([1, 2, 3], 72, (4, 8))
    for k in (4, 8):
        state = checkpoint_state(native, k)
        replay = decoder.generate([1, 2, 3], 999999, resume=state)
        assert replay["tokens"] == native["tokens"]
        assert replay["restored_state_sha256"] == state["state_sha256"]
        assert replay["charged_tokens"] == 40 - k
        assert replay["seconds"] == state["prefix_seconds"] + replay["continuation_seconds"]
        assert not replay["interventions"]


def test_changed_cache_or_prefix_blocks_before_sampling(decoder):
    native = decoder.generate([1, 2, 3], 72, (4,))
    state = copy.deepcopy(checkpoint_state(native, 4))
    state["state_sha256"]["cache"] = "tampered"
    with pytest.raises(GuardError, match="KV/logit reconstruction"):
        decoder.generate([1, 2, 3], 72, resume=state)
    state = copy.deepcopy(checkpoint_state(native, 4))
    state["prefix_ids"][0] = (state["prefix_ids"][0] + 1) % 39
    with pytest.raises(GuardError, match="Prefix identity"):
        decoder.generate([1, 2, 3], 72, resume=state)
    assert not decoder.model.model.layers[1]._forward_hooks


def test_exactly_32_consuming_updates_and_unsteered_first_prediction(decoder):
    native = decoder.generate([1, 2, 3], 72, (4,))
    direction = torch.arange(32).float()
    direction /= direction.norm()
    branch = decoder.generate([1, 2, 3], 72, resume=checkpoint_state(native, 4), direction=direction)
    assert branch["tokens"][:5] == native["tokens"][:5]
    assert [x["consumed_generated_index_1based"] for x in branch["interventions"]] == list(range(5, 37))
    assert [x["affected_prediction_index_1based"] for x in branch["interventions"]] == list(range(6, 38))
    assert all(x["effective_offset_l2"] > .99 for x in branch["interventions"])
    assert len(branch["tokens"]) == 40
    assert not decoder.model.model.layers[1]._forward_hooks


def test_terminal_marker_stops_pulse_before_consuming_marker(decoder):
    decoder.tok = Tokenizer()
    # Native never emits a terminal marker; branch emits one on its third draw.
    native_seq = iter([3] * 12 + [40])
    decoder.sample = lambda logits, generator: next(native_seq)
    native = decoder.generate([1, 2], 12, (4, 8))
    branch_seq = iter([3, 3, 39, 3, 40])
    decoder.sample = lambda logits, generator: next(branch_seq)
    branch = decoder.generate([1, 2], 12, resume=checkpoint_state(native, 4), direction=torch.ones(32) / 32**.5)
    assert [x["consumed_generated_index_1based"] for x in branch["interventions"]] == [5, 6]
    assert branch["first_marker_index_1based"] == 7
    assert len(branch["tokens"]) == 9  # Marker stops intervention, not generation.
    assert branch["stop_reason"] == "eos"


def test_early_eos_and_prior_marker_are_full_cost_noops(decoder):
    decoder.tok = Tokenizer()
    seq = iter([3, 39, 3, 3, 3, 40])
    decoder.sample = lambda logits, generator: next(seq)
    native = decoder.generate([1, 2], 12, (4, 8))
    assert checkpoint_state(native, 4) is None
    assert checkpoint_state(native, 8) is None
    noop = no_op(native)
    assert noop["tokens"] == native["tokens"]
    assert noop["seconds"] == native["seconds"]
    assert noop["generated_tokens"] == 6 and noop["charged_tokens"] == 0
    assert noop["experimental_seconds"] == 0
    assert not noop["interventions"]


def test_budget_limits_pulse_and_no_forward_for_final_cap_token(decoder):
    native = decoder.generate([1, 2], 12, (36,))
    branch = decoder.generate([1, 2], 12, resume=checkpoint_state(native, 36), direction=torch.ones(32) / 32**.5)
    assert branch["generated_tokens"] == 40 and branch["charged_tokens"] == 4
    assert [x["consumed_generated_index_1based"] for x in branch["interventions"]] == [37, 38, 39]
    assert branch["cap_contact"]


def test_question_selection_never_uses_outcomes_or_official_test():
    raw = [{"source_split": "train", "question": f"Question {i}", "answer": str(i)} for i in range(9)]
    raw += [{"source_split": "test", "question": "Question 2", "answer": "2"}]
    c = {"namespace": "fixed", "questions": 4}
    selected = experiment.select_inputs(raw, {"question 1"}, c)
    changed = [{**r, "answer": "totally changed"} for r in raw]
    assert experiment.select_inputs(changed, {"question 1"}, c) == selected
    assert not {s["source_index"] for s in selected} & {1, 2, 9}


def synthetic_record(fid, sample, label, tokens=20, noop=False):
    return {"request": {"family_id": fid, "sample": sample}, "label": label,
            "generated_tokens": tokens, "seconds": 1., "stop_reason": "eos", "cap_contact": False,
            "noop": noop, "snapshots": {}}


def test_question_bootstrap_keeps_both_seeds_and_noops():
    c = {"seed": 15, "bootstrap_resamples": 5000}
    b = [synthetic_record(f, s, experiment.CORRECT) for f in ("a", "b") for s in (0, 1)]
    t = copy.deepcopy(b)
    t[0]["label"] = "UNRESOLVED"
    t[0]["generated_tokens"] = 10
    t[1]["noop"] = True
    bg, tg = experiment.grouped(b), experiment.grouped(t)
    stats = experiment.base.paired_statistics(bg, tg, c)
    assert stats["questions"] == 2 and stats["paired_responses"] == 4
    assert stats["accuracy_delta"] == -.25 and stats["token_ratio"] == .875
    assert stats["accuracy_delta_bootstrap95"] == [-.5, 0.]
    assert stats == experiment.base.paired_statistics(bg, tg, c)
    transitions = experiment.transition_cost(bg, tg)
    assert sum(x["pairs"] for x in transitions.values()) == 4
    assert sum(x["tokens_saved"] for x in transitions.values()) == 10


def test_specificity_uses_all_five_randoms():
    own = experiment.grouped([synthetic_record("a", s, experiment.CORRECT) for s in (0, 1)])
    wrong = experiment.grouped([synthetic_record("a", s, "UNRESOLVED") for s in (0, 1)])
    cells = {"v_C": own, **{f"random_{i}": own if i == 3101 else wrong for i in range(3101, 3106)}}
    out = experiment.specificity({"seed": 1, "bootstrap_resamples": 5000}, cells)
    assert out["accuracy_delta"] == pytest.approx(.8)
    assert out["true_accuracy_delta_bounds"][0] == pytest.approx(0.)


def test_opportunity_counts_questions_not_rollouts():
    c = {"checkpoints": [64, 128], "primary_checkpoint": 128, "minimum_opportunity_questions": 2}
    records = [synthetic_record("a", s, experiment.CORRECT) for s in (0, 1)]
    for r in records:
        r.update({"response": "FINAL: 2", "parsed": experiment.contract.parse_answer("FINAL: 2", "eos")})
        r["request"]["request_id"] = digest(r["request"])
        r["snapshots"] = {"128": {"eligible": True}}
    report = experiment.opportunity_report(c, records)
    assert report["opportunities"]["128"]["eligible_parents"] == 2
    assert report["opportunities"]["128"]["eligible_questions"] == 1
    assert not report["opportunity_passed"]


def test_fork_inventory_preserves_question_gpu_and_noops():
    c, _ = experiment.configuration()
    c = {**c, "gpus": [1, 2], "replays_per_checkpoint": 1}
    items = {f"q{i}": {"prompt_sha256": str(i)} for i in range(4)}
    m = {"vectors": {a: a + ".npz" for a in c["arms"]}}
    nr = experiment.requests(c, m, items, "native")
    native = {r["request_id"]: {"snapshots": {"64": {"eligible": True}}, "request": r} for r in nr}
    forks = experiment.requests(c, m, items, "fork", native)
    assert len(forks) == 4 * 2 * 2 * 7
    assert sum(r["noop"] for r in forks) == 4 * 2 * 7
    assert all(r["gpu"] == native[r["parent_id"]]["request"]["gpu"] for r in forks)
    assert all(r["seed"] == native[r["parent_id"]]["request"]["seed"] for r in forks)
    assert forks == experiment.requests(c, m, items, "fork", native)
    replays = experiment.requests(c, m, items, "replay", native)
    assert len(replays) == 1 and replays[0]["checkpoint"] == 64


def test_verifier_checks_native_checkpoint_fork_and_tampering(decoder):
    c = {"checkpoints": [4, 8], "pulse_updates": 32}
    m = {"model": decoder.spec}
    sm, item, gold = {"stage": "test"}, {"input_ids": [1, 2]}, {"reference": {"answer": "7"}}
    nr = {"stage": "native", "request_id": "n", "gpu": 1, "noop": False}
    native = decoder.generate(item["input_ids"], 8, c["checkpoints"])
    native.update({"request": nr, "stage_sha256": digest(sm), "gpu": 1, **experiment.grade(native, gold)})
    experiment.validate_record(native, nr, sm, None, item, gold, decoder.tok, decoder.eos, c, m)
    fr = {"stage": "fork", "request_id": "f", "gpu": 1, "checkpoint": 4,
          "noop": False, "parent_sha256": digest(native)}
    fork = decoder.generate(item["input_ids"], 8, resume=checkpoint_state(native, 4), direction=torch.ones(32) / 32**.5)
    fork.update({"request": fr, "stage_sha256": digest(sm), "gpu": 1, **experiment.grade(fork, gold)})
    experiment.validate_record(fork, fr, sm, native, item, gold, decoder.tok, decoder.eos, c, m)
    forged = copy.deepcopy(fork)
    forged["interventions"][0]["consumed_generated_index_1based"] = 4
    with pytest.raises(GuardError, match="Pulse positions"):
        experiment.validate_record(forged, fr, sm, native, item, gold, decoder.tok, decoder.eos, c, m)
    forged = copy.deepcopy(fork)
    forged["charged_tokens"] += 4
    with pytest.raises(GuardError, match="Continuation accounting"):
        experiment.validate_record(forged, fr, sm, native, item, gold, decoder.tok, decoder.eos, c, m)


def test_closed_opportunity_and_replay_gates_block_fork_inventory(tmp_path, monkeypatch):
    from lazymode.evidence_steering.contracts import write
    c, _ = experiment.configuration()
    write(tmp_path / "data/manifest.json", {})
    monkeypatch.setattr(experiment, "authenticate", lambda cfg: (c, tmp_path, {}, {}, {}))
    monkeypatch.setattr(experiment, "sealed", lambda *args: {})
    monkeypatch.setattr(experiment, "parents", lambda *args: {})
    write(tmp_path / "reports/native.completed.json", {})
    write(tmp_path / "reports/native.json", {"opportunity_passed": False})
    with pytest.raises(GuardError, match="Insufficient opportunities"):
        experiment.inventory("unused", "fork", create=True)
    write(tmp_path / "reports/native.json", {"opportunity_passed": True})
    write(tmp_path / "reports/replay.json", {"passed": False})
    with pytest.raises(GuardError, match="Replay failed"):
        experiment.inventory("unused", "fork", create=True)
    assert not (tmp_path / "requests").exists()
