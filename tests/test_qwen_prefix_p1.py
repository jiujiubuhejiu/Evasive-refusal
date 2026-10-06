"""Scientific interface/selection tests; tiny random CPU Qwen, no subject weights."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lazymode import qwen_prefix_p1 as p
from lazymode.evidence_steering.contracts import GuardError, read, write_rows


@pytest.fixture
def config():
    return read(p.CONFIG)


@pytest.fixture
def tiny(config):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(1)
    torch.manual_seed(410)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=128, eos_token_id=31, pad_token_id=31)).eval()
    class Restricted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            self.generation_config = model.generation_config
        def forward(self, **kw):
            first = kw.get("past_key_values") is None
            out = self.model(**kw)
            if first:
                out.logits[:] = -10000
                out.logits[:, :, 28] = 0
            else:
                out.logits[:, :, 8:] = -10000
            return out
    class Tokenizer:
        def decode(self, ids, skip_special_tokens=True):
            return "".join({28: "<think>", 29: "</think>", 31: ""}.get(i, f"w{i}\n") for i in ids)
    c = copy.deepcopy(config)
    c["model"].update(max_new_tokens=24, context_limit=128, answer_tokens=5)
    c["generation"].update(checkpoints=[2, 4], boundary_slack=0, finalize_allowance=8)
    c["thinking"] = {"open_id": 28, "close_id": 29, "eos_ids": [31]}
    c["controls"] = {"F": {"ids": [10, 29, 10]}, "C": {"ids": [11]}}
    return p.Decoder(Restricted(), Tokenizer(), c)


def test_tiny_qwen_native_cached_prefix_rng_replay(tiny):
    n = tiny.generate([8, 9], 67, collect=True)
    assert [o["checkpoint"] for o in n["opportunities"]] == [2, 4]
    op = n["opportunities"][0]
    resume = {**op, "prefix_ids": n["response_ids"][:op["t"]]}
    replay = tiny.generate([8, 9], 67, resume=resume)
    assert n["response_ids"] == replay["response_ids"]
    assert replay["charged_tokens"] == n["total_tokens"] - op["t"]
    assert replay["replayed_prefix_tokens"] == op["t"]


def test_f_preserves_prefix_and_reserves_full_answer_allowance(tiny):
    n = tiny.generate([8, 9], 68, collect=True)
    op = n["opportunities"][0]
    prefix = n["response_ids"][:op["t"]]
    result = tiny.generate([8, 9], 68, resume={**op, "prefix_ids": prefix}, forced="F")
    assert result["response_ids"][:len(prefix)] == prefix
    assert result["charged_tokens"] == 3 + 5
    assert result["sampled_tokens"] == result["phases"]["answer_tokens"] == 5
    assert result["inserted_tokens"] == result["phases"]["control_tokens"] == 3
    assert result["phases"]["thinking_tokens"] == len(prefix)
    assert result["stop_reason"] == "length_cap"
    assert p.grade(result, "1")["label"] == "UNRESOLVED"


def test_c_stays_inside_thinking_and_one_intervention(tiny):
    n = tiny.generate([8, 9], 69, collect=True)
    op = n["opportunities"][0]
    result = tiny.generate([8, 9], 69, resume={**op, "prefix_ids": n["response_ids"][:op["t"]]}, forced="C")
    assert result["inserted_tokens"] == 1
    assert result["phases"]["answer_tokens"] == 0
    assert result["phases"]["thinking_tokens"] + 1 == result["total_tokens"]


def test_rule_noop_matches_native_with_monitoring(tiny):
    n = tiny.generate([8, 9], 71)
    never = {"feature": 0, "comparison": "lt", "threshold": -1}
    p_rule = {"kind": "rule", "F": never, "C": never, "priority": ["F", "C"]}
    r = tiny.generate([8, 9], 71, policy=p_rule)
    assert r["response_ids"] == n["response_ids"]
    assert r["intervention"] is None


def test_finalization_without_reserve_fails(tiny):
    n = tiny.generate([8, 9], 72, collect=True)
    op = n["opportunities"][0]
    tiny.c["model"]["answer_tokens"] = 100
    with pytest.raises(GuardError, match="reserved"):
        tiny.generate([8, 9], 72, resume={**op, "prefix_ids": n["response_ids"][:op["t"]]}, forced="F")


def test_sampler_respects_topk(tiny):
    tiny.c["generation"]["top_k"] = 1
    logits = torch.arange(32, dtype=torch.float32)
    generator = torch.Generator().manual_seed(4)
    assert all(tiny.sample(logits, generator) == 31 for _ in range(10))


def test_phase_cost_partition_including_control_and_eos(config):
    op, close = 151667, 151668
    native = p.phase_counts([op, 12, close, 13, 151645], None, config)
    assert [native[k] for k in ("thinking_tokens", "answer_tokens", "control_tokens")] == [3, 2, 0]
    f = p.phase_counts([op, 12, 198, close, 271, 13, 151645], {"action": "F", "t": 2}, config)
    assert [f[k] for k in ("thinking_tokens", "answer_tokens", "control_tokens")] == [2, 2, 3]
    reopened = p.phase_counts([op, close, op, 13, close, 151645], None, config)
    assert reopened["reopened_thinking"]


@pytest.mark.parametrize("prefix", [[], [12]*128, [151667]*128,
    [151667, 151668] + [12]*126, [151667, 151645] + [12]*126])
def test_opportunities_only_before_closure_and_eos(config, prefix):
    assert p.opportunity(prefix, "text\n", set(), config) is None


def test_opportunity_newline_window_and_seen(config):
    prefix = [151667] + [12]*127
    assert p.opportunity(prefix, "text\n", set(), config) == 128
    assert p.opportunity(prefix, "text", set(), config) is None
    assert p.opportunity(prefix, "text\n", {128}, config) is None
    assert p.opportunity(prefix + [12]*64, "text\n", set(), config) is None


def record(thinking, answer, controls=0, label="CORRECT_COMMITTED", reopen=False):
    return {"total_tokens": thinking + answer + controls, "label": label, "seconds": 1,
            "stop_reason": "eos", "parsed": {"status": "COMMITTED"},
            "phases": {"thinking_tokens": thinking, "answer_tokens": answer, "control_tokens": controls,
                       "open_count": 1, "close_count": 1, "reopened_thinking": reopen},
            "precommit_answer_tokens": answer - 2, "opportunities": [1]}


def families_for_report(f_record):
    return [{"root_id": str(i), "native": record(800, 100),
             "branches": {"128:F": copy.deepcopy(f_record), "128:C": record(850, 100, 9)}}
            for i in range(12)]


def test_success_does_not_mean_correctness_and_net_saving_required(config):
    family = families_for_report(record(128, 100, 3, label="WRONG_COMMITTED"))
    report = p.discovery_report(family, [{"passed": True}]*4, config, "pilot")
    assert report["passed"]
    assert report["arms"]["F"]["finalization_success_rate"] == 1
    assert report["arms"]["F"]["verified_accuracy"] == 0
    assert report["F_vs_parent_outcome_transitions"]["CORRECT_COMMITTED -> WRONG_COMMITTED"] == 12
    migrated = families_for_report(record(128, 772, 3))
    report = p.discovery_report(migrated, [{"passed": True}]*4, config, "pilot")
    assert not report["passed"] and not report["gates"]["net_cost_not_displaced"]
    assert report["migration"]["mean_answer_growth"] == 672


def test_reopened_thinking_and_missing_replays_stop(config):
    family = families_for_report(record(128, 100, 3, reopen=True))
    result = p.discovery_report(family, [], config, "pilot")
    assert not result["gates"]["F_no_reopening"]
    assert not result["gates"]["F_finalization"]
    assert not result["gates"]["exact_replay"]


def test_migration_is_equal_root_weighted_not_branch_weighted(config):
    family = families_for_report(record(128, 100, 3))
    family[0]["branches"]["512:F"] = record(512, 400, 3)
    result = p.discovery_report(family, [{"passed": True}]*4, config, "pilot")
    expected = ((231 + 915)/2 + 11*231)/12
    assert result["migration"]["F_mean_total"] == expected


def test_prior_p1_roots_excluded_and_new_roles_disjoint(tmp_path, monkeypatch, config):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "outputs/prefix_value_trackp1_v2/data/pilot.inputs.jsonl"
    write_rows(path, [{"question": f"Question {i}"} for i in range(204)])
    excluded, audit = p.prior_p1_exclusions()
    assert len(excluded) == 204 and audit[0]["gsm8k_questions"] == 204
    raw = [{"question": f"Question {i}", "source_split": "train"} for i in range(500)]
    selected, count = p.old.select_roots(raw, excluded, config["dataset"]["role_counts"], config["namespace"])
    assert count == 296 and len({r["root_id"] for r in selected}) == 204
    assert all(r["source_index"] >= 204 for r in selected)


def test_frozen_source_tamper_rejected(tmp_path, monkeypatch, config):
    config["root"] = str(tmp_path)
    monkeypatch.setattr(p, "configuration", lambda path: (config, tmp_path))
    monkeypatch.setattr(p, "read", lambda path: {"config_sha256": "changed"})
    monkeypatch.setattr(p, "sha", lambda path: "actual")
    with pytest.raises(GuardError, match="Configuration changed"):
        p.authenticate("unused")


def test_shared_gpu_lock_blocks_foreign_holder(tmp_path, monkeypatch, config):
    import fcntl
    import builtins
    from contextlib import contextmanager
    lockfile = tmp_path / "gpu.lock"
    original_open = builtins.open
    monkeypatch.setattr(p, "open", lambda *args, **kwargs: original_open(lockfile, "a"), raising=False)
    entered = []
    @contextmanager
    def old_lease(*args):
        entered.append(True)
        yield
    monkeypatch.setattr(p.old, "gpu_lease", old_lease)
    with original_open(lockfile, "a") as foreign:
        fcntl.flock(foreign, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            with p.gpu_lease(config, tmp_path, None):
                pass
    assert not entered
    with p.gpu_lease(config, tmp_path, None):
        assert entered == [True]
